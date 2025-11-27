import argparse
import builtins
import math
import os
import random
import shutil
import time
import warnings
from functools import partial
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np

import torch
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.models as torchvision_models
from torch.utils.tensorboard import SummaryWriter

from dataset import get_dataset
from model import SSL_model
from model import get_model

torchvision_model_names = sorted(name for name in torchvision_models.__dict__
                                 if name.islower() and not name.startswith("__")
                                 and callable(torchvision_models.__dict__[name]))

model_names = torchvision_model_names

parser = argparse.ArgumentParser(description='CCASR Pre-Training')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet18',
                    choices=model_names,
                    help='model architecture: ' +
                         ' | '.join(model_names) +
                         ' (default: resnet18)')
parser.add_argument('--ssl-model', default='SimSiam', type=str, choices=['SimSiam', 'BarlowTwins'])
parser.add_argument('--cl-model', default='CCASR', type=str, choices=['Finetune', 'CCASR'])
parser.add_argument('--data-name', default='seq-cifar10', type=str,
                    choices=['seq-cifar10', 'seq-cifar100', 'seq-tinyimg'])
parser.add_argument('--data-dir', default='./data', type=str)
parser.add_argument('--weight-dir', default='./weights', type=str)
parser.add_argument('--img-size', default=32, type=int)
parser.add_argument('--buffer-size', default=200, type=int, choices=[200, 256])
parser.add_argument('--knn-interval', default=10, type=int)

parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 32)')
parser.add_argument('--epochs', default=100, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=256, type=int,
                    metavar='N',
                    help='mini-batch size (default: 256), this is the total '
                         'batch size of all GPUs on all nodes when '
                         'using Data Parallel or Distributed Data Parallel')
parser.add_argument('--lr', '--learning-rate', default=0.6, type=float,
                    metavar='LR', help='initial (base) learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-6, type=float,
                    metavar='W', help='weight decay (default: 1e-6)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')

parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')

# other upgrades
parser.add_argument('--optimizer', default='sgd', type=str,
                    choices=['adamw', 'sgd'],
                    help='optimizer used (default: sgd)')
parser.add_argument('--warmup-epochs', default=10, type=int, metavar='N',
                    help='number of warmup epochs')

def main():
    args = parser.parse_args()

    if args.data_name == 'seq-cifar10':
        args.n_tasks = 5
    elif args.data_name == 'seq-cifar100' or args.data_name == 'seq-tinyimg':
        args.n_tasks = 20

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    # create model
    print("=> creating arch '{}'".format(args.arch))

    model = get_model(args)

    # infer learning rate before changing batch size
    args.lr = args.lr * args.batch_size / 256

    torch.cuda.set_device(args.gpu)
    model = model.cuda(args.gpu)

    print(model)  # print model after SyncBatchNorm

    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(model.parameters(), args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)  # args.lr = 1.5e-4, args.weight_decay = 0.05
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    summary_writer = SummaryWriter()

    cudnn.benchmark = True

    dataset = get_dataset(args)
    acc_map = torch.zeros(dataset.N_TASKS, dataset.N_TASKS)
    for t in range(0, dataset.N_TASKS):
        best_acc = 0
        train_loader, train_loader_ns, memory_loader, test_loader = dataset.get_data_loaders(args)

        for epoch in range(0, args.epochs):

            # train for one epoch
            train(train_loader, model, optimizer, summary_writer, epoch, t, args)

            if (epoch + 1) % args.knn_interval == 0:
                    results = []
                    for i in range(len(dataset.test_loaders)):
                        acc, acc_mask = knn_monitor(args, model.net, dataset,
                                                    dataset.memory_loaders[i],
                                                    dataset.test_loaders[i], task_id=t,
                                                    k=min(200, len(memory_loader.dataset)))

                        results.append(acc)

                        print('\n' + 'task' + str(i) + ': ' + str(acc))

                        if epoch == args.epochs - 1:
                            acc_map[t][i] = acc

                    mean_acc = np.mean(results)
                    if mean_acc > best_acc:
                        best_acc = mean_acc
                    print('\n' + 'mean_acc:' + str(mean_acc) + ', ' + 'best_acc:' + str(best_acc))

        acc_map.max(0)
        value, index = acc_map.max(0)
        F = (value[:-1] - acc_map[-1, :-1]).mean()

        print('\n' + 'mean_forget: ' + str(F))

        print(acc_map)

        summary_writer.close()

        # for CCASR only
        if args.cl_model in ['CCASR'] and t < dataset.N_TASKS - 1:
            model.net.eval()

            with torch.no_grad():

                whole_num = 20
                for num in range(0, whole_num):

                    idx = 0
                    for images, labels in tqdm(train_loader_ns, desc='Feature extracting', leave=False, disable=True):

                        inputs1 = images[0].cuda(args.gpu, non_blocking=True)
                        inputs2 = images[1].cuda(args.gpu, non_blocking=True)
                        norm_inputs = images[2].cuda(args.gpu, non_blocking=True)
                        notaug_inputs = images[3].cuda(args.gpu, non_blocking=True)

                        aug_sim = model.net.forward_ASR(inputs1, inputs2)

                        if idx == 0:
                            aug_sim_store = np.array(aug_sim.cpu())
                        else:
                            aug_sim_store = np.concatenate((aug_sim_store, np.array(aug_sim.cpu())), axis=0)

                        if num == 0:
                            if idx == 0:
                                notaug_images_store = np.array(notaug_inputs.cpu())
                                aug_images_store = np.array(inputs1.cpu())
                            else:
                                notaug_images_store = np.concatenate((notaug_images_store, np.array(notaug_inputs.cpu())), axis=0)
                                aug_images_store = np.concatenate((aug_images_store, np.array(inputs1.cpu())), axis=0)

                        idx += 1

                    if num == 0:
                        aug_sim_store_num = aug_sim_store[:, None]
                    else:
                        aug_sim_store_num = np.concatenate((aug_sim_store_num, np.array(aug_sim_store[:, None])), axis=1)

                aug_sim_sort = np.argsort(aug_sim_store_num.mean(1))

                size = args.buffer_size

                m = np.arange(start=0, stop=size // 2, step=1)
                len_dataloader = len(train_loader_ns.dataset.data)
                n = np.arange(start=len_dataloader - (size - size // 2), stop=len_dataloader, step=1)
                sequence = aug_sim_sort[np.concatenate((m, n), axis=0)]

                model.ccasr_buffer.add_data(
                    examples=torch.tensor(notaug_images_store[sequence]).cuda(args.gpu, non_blocking=True),
                    logits=torch.tensor(aug_images_store[sequence]).cuda(args.gpu, non_blocking=True), task=t)

                print('ASR replay strategy end!')

            model.net.train()

        save_checkpoint({
            'task': t,
            'arch': args.arch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, is_best=False, filename=args.weight_dir + '/checkpoint_task_%02d.pth.tar' % t)


def train(train_loader, model, optimizer, summary_writer, epoch, task_id, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    learning_rates = AverageMeter('LR', ':.4e')
    losses = AverageMeter('Loss', ':.4e')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, learning_rates, losses],
        prefix="Task: [{}]; Epoch: [{}]".format(task_id, epoch))

    # switch to train mode
    model.train()

    end = time.time()
    iters_per_epoch = len(train_loader)
    for i, (images, labels) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        # adjust learning rate and momentum coefficient per iteration
        lr = adjust_learning_rate(optimizer, epoch + i / iters_per_epoch, args)
        learning_rates.update(lr)

        if args.gpu is not None:
            inputs1 = images[0].cuda(args.gpu, non_blocking=True)
            inputs2 = images[1].cuda(args.gpu, non_blocking=True)
            norm_inputs = images[2].cuda(args.gpu, non_blocking=True)
            notaug_inputs = images[3].cuda(args.gpu, non_blocking=True)

        # compute output

        loss = model(inputs1, labels, inputs2, norm_inputs, notaug_inputs, task_id, epoch)

        losses.update(loss.item(), images[0].size(0))

        summary_writer.add_scalar("loss", loss.item(), epoch * iters_per_epoch + i)

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    progress.display(i)


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Decays the learning rate with half-cycle cosine after warmup"""
    if epoch < args.warmup_epochs:
        lr = args.lr * epoch / args.warmup_epochs
    else:
        lr = args.lr

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def adjust_moco_momentum(epoch, args):
    """Adjust moco momentum based on current epoch"""
    m = 1. - 0.5 * (1. + math.cos(math.pi * epoch / args.epochs)) * (1. - args.moco_m)
    return m


# code copied from https://colab.research.google.com/github/facebookresearch/moco/blob/colab-notebook/colab/moco_cifar10_demo.ipynb#scrollTo=RI1Y8bSImD7N
# test using a knn monitor
def knn_monitor(args, net, dataset, memory_data_loader, test_data_loader, task_id, k=200, t=0.1):
    net.eval()

    classes = len(memory_data_loader.dataset.classes)
    # classes = 100

    total_top1 = total_top1_mask = total_top5 = total_num = 0.0
    feature_bank = []
    with torch.no_grad():

        # generate feature bank
        for data, target in tqdm(memory_data_loader, desc='Feature extracting', leave=False, disable=True):

            feature = net.forward_base_features(data.cuda(args.gpu, non_blocking=True))

            feature = F.normalize(feature, dim=1)
            feature_bank.append(feature)

        feature_bank = torch.cat(feature_bank, dim=0).t().contiguous()

        feature_labels = torch.tensor(memory_data_loader.dataset.targets, device=feature_bank.device)

        for data, target in tqdm(test_data_loader, desc='kNN', disable=True):
            data, target = data.cuda(args.gpu, non_blocking=True), target.cuda(args.gpu, non_blocking=True)

            feature = net.forward_base_features(data)
            feature = F.normalize(feature, dim=1)

            pred_scores = knn_predict(feature, feature_bank, feature_labels, classes, k, t)

            total_num += data.shape[0]
            _, preds = torch.max(pred_scores.data, 1)
            total_top1 += torch.sum(preds == target).item()

            pred_scores[:, 0:k * dataset.N_CLASSES_PER_TASK] = -float('inf')
            pred_scores[:, (k + 1) * dataset.N_CLASSES_PER_TASK: dataset.N_TASKS * dataset.N_CLASSES_PER_TASK] = -float('inf')

            _, preds = torch.max(pred_scores.data, 1)
            total_top1_mask += torch.sum(preds == target).item()

    net.train()

    return total_top1 / total_num * 100, total_top1_mask / total_num * 100


# knn monitor as in InstDisc https://arxiv.org/abs/1805.01978
# implementation follows http://github.com/zhirongw/lemniscate.pytorch and https://github.com/leftthomas/SimCLR
def knn_predict(feature, feature_bank, feature_labels, classes, knn_k, knn_t):
    # compute cos similarity between each feature vector and feature bank ---> [B, N]
    sim_matrix = torch.mm(feature, feature_bank)
    # [B, K]
    sim_weight, sim_indices = sim_matrix.topk(k=knn_k, dim=-1)
    # [B, K]
    sim_labels = torch.gather(feature_labels.expand(feature.size(0), -1), dim=-1, index=sim_indices)
    sim_weight = (sim_weight / knn_t).exp()

    # counts for each class
    one_hot_label = torch.zeros(feature.size(0) * knn_k, classes, device=sim_labels.device)
    # [B*K, C]
    one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
    # weighted score ---> [B, C]
    pred_scores = torch.sum(one_hot_label.view(feature.size(0), -1, classes) * sim_weight.unsqueeze(dim=-1), dim=1)

    return pred_scores


# utils
@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


if __name__ == '__main__':
    main()
