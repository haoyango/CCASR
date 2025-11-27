from torchvision.datasets import CIFAR100
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from dataset.utils.continual_dataset import ContinualDataset, store_masked_loaders
from dataset.utils.continual_dataset import get_previous_train_loader
from typing import Tuple
import torch
from dataset.augmentations import get_aug
from PIL import Image


class SequentialCIFAR100(ContinualDataset):

    NAME = 'seq-cifar100'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 5 # 5
    N_TASKS = 20 # 20
   
    def get_data_loaders(self, args):
        transform = get_aug(args, train=True)
        test_transform = get_aug(args, train=False, train_classifier=False)

        train_dataset = CIFAR100(args.data_dir + 'CIFAR100', train=True, download=True, transform=transform)

        train_dataset_ns = CIFAR100(args.data_dir + 'CIFAR100', train=True, download=True, transform=transform)

        memory_dataset = CIFAR100(args.data_dir + 'CIFAR100', train=True, download=True, transform=test_transform)

        test_dataset = CIFAR100(args.data_dir + 'CIFAR100', train=False, download=True, transform=test_transform)

        train, train_ns, memory, test = store_masked_loaders(train_dataset, test_dataset, memory_dataset,
                                                             train_dataset_ns, self)
        return train, train_ns, memory, test
    
    def get_transform(self, args):
        cifar_norm = [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2615]]
        # cifar_norm = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
        if args.cl_default:
            transform = transforms.Compose(
                [transforms.ToPILImage(),
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*cifar_norm)
                ])
        else:
            transform = transforms.Compose(
                [transforms.ToPILImage(),
                transforms.RandomResizedCrop(32, scale=(0.08, 1.0), ratio=(3.0/4.0,4.0/3.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*cifar_norm)
                ])
        return transform

    def not_aug_dataloader(self, batch_size):
        cifar_norm = [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2615]]
        transform = transforms.Compose([transforms.ToTensor(), 
                transforms.Normalize(*cifar_norm)])

        train_dataset = CIFAR100(base_path() + 'CIFAR100', train=True,
                                  download=True, transform=transform)
        train_loader = get_previous_train_loader(train_dataset, batch_size, self)

        return train_loader
