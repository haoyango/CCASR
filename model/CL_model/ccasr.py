from .utils.buffer import Buffer_ASR
from torch.nn import functional as F
import torch.nn as nn
from .continual_model import ContinualModel

import numpy as np
import torch
import copy
import os
import shutil

def D(p, z, version='simplified'):  # negative cosine similarity
    if version == 'original':
        z = z.detach()  # stop gradient
        p = F.normalize(p, dim=1)  # l2-normalize
        z = F.normalize(z, dim=1)  # l2-normalize
        return 1 - (p * z).sum(dim=1).mean()

    elif version == 'simplified':  # same thing, much faster. Scroll down, speed test in __main__
        return 1 - F.cosine_similarity(p, z.detach(), dim=-1).mean()
    else:
        raise Exception

# cifar-10
class CCASR(ContinualModel):

    def __init__(self, backbone, args):
        super(CCASR, self).__init__(backbone, args)
        self.args = args
        self.ccasr_buffer = Buffer_ASR(args, args.buffer_size)

        if args.data_name == 'seq-tinyimg':
            self.alpha = 0.4
        else:
            self.alpha = 0.1

        self.ccasr_predictor_past = nn.Sequential(
            nn.Linear(self.net.feature_dim, 4096, bias=False), # bias=False
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, self.net.feature_dim),
        )
        self.ccasr_predictor_now = nn.Sequential(
            nn.Linear(self.net.feature_dim, 4096, bias=False),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, self.net.feature_dim),
        )
        self.net_copy = copy.deepcopy(self.net)
        for param in self.net_copy.parameters():
            param.requires_grad = False

    def forward(self, inputs1, labels, inputs2, norm_inputs, notaug_inputs, task_id, epoch):

        if task_id == 0:

            loss = self.net.forward(inputs1, inputs2, task_id, epoch, self.args)

        else:

            buf_inputs1_whole, buf_inputs2_whole, buf_inputs_norm_whole = self.ccasr_buffer.get_SSL_data('whole', task_id, task_id, 0, inputs1.device, transform=None)  # task_id
            buf_inputs1_cat = buf_inputs1_whole
            buf_inputs2_cat = buf_inputs2_whole

            lam = np.random.beta(self.alpha, self.alpha)
            choice = np.random.choice(buf_inputs1_whole.shape[0], size=inputs1.shape[0], replace=False)
            mixed_1 = lam * inputs1 + (1 - lam) * buf_inputs1_cat[choice]
            mixed_2 = lam * inputs2 + (1 - lam) * buf_inputs2_cat[choice]
            loss = self.net.forward(mixed_1, mixed_2, task_id, epoch, self.args)

            for t in range(max(task_id - 2, 0), task_id):
                model_path = self.args.weight_dir + '/checkpoint_task_%02d.pth.tar' % t
                ckpt = torch.load(model_path, map_location='cpu')
                self.net_copy.load_state_dict({k[4:]: v for k, v in ckpt['state_dict'].items()}, strict=False)

                with torch.no_grad():
                    buf_inputs1_task, buf_inputs2_task, buf_inputs_norm_task = self.ccasr_buffer.get_SSL_data('single', task_id, t, 0, inputs1.device, transform=None)

                    past_past1 = self.net_copy.forward_features(buf_inputs1_task, buf_inputs2_task, task_id, epoch, self.args)
                    past_past2 = self.net_copy.forward_features(buf_inputs2_task, buf_inputs1_task, task_id, epoch, self.args)

                now_past1 = self.ccasr_predictor_past(self.net.forward_features(buf_inputs1_task, buf_inputs2_task, task_id, epoch, self.args))
                now_past2 = self.ccasr_predictor_past(self.net.forward_features(buf_inputs2_task, buf_inputs1_task, task_id, epoch, self.args))

                loss += 0.1 * (1 / 2) * (
                        1 - (F.normalize(now_past1, dim=1) * F.normalize(past_past2.detach(), dim=1)).sum(dim=1).mean() +
                        1 - (F.normalize(now_past2, dim=1) * F.normalize(past_past1.detach(), dim=1)).sum(dim=1).mean()
                )

                choice = np.random.choice(inputs1.shape[0], size=inputs1.shape[0], replace=False)

                with torch.no_grad():
                    past_now1 = self.net_copy.forward_features(inputs1[choice], norm_inputs[choice], task_id, epoch, self.args)
                    past_now2 = self.net_copy.forward_features(norm_inputs[choice], inputs1[choice], task_id, epoch, self.args)

                now_now1 = self.ccasr_predictor_now(self.net.forward_features(inputs1[choice], norm_inputs[choice], task_id, epoch, self.args))
                now_now2 = self.ccasr_predictor_now(self.net.forward_features(norm_inputs[choice], inputs1[choice], task_id, epoch, self.args))

                loss += 0.1 * (1 / 2) * (inputs1.shape[0] / buf_inputs1_task.shape[0]) * (
                        1 + (F.normalize(now_now1, dim=1) * F.normalize(past_now2.detach(), dim=1)).sum(dim=1).mean() +
                        1 + (F.normalize(now_now2, dim=1) * F.normalize(past_now1.detach(), dim=1)).sum(dim=1).mean()
                )

        return loss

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