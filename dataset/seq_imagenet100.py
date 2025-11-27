import numpy as np
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import Dataset
import torch.nn.functional as F
from PIL import Image
import os
from dataset.utils.continual_dataset import ContinualDataset, store_masked_loaders, store_masked_loaders_imagenet
from dataset.utils.continual_dataset import get_previous_train_loader
from dataset.augmentations import get_aug

class SequentialImagenet100(ContinualDataset):

    NAME = 'seq-imagenet100'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 5
    N_TASKS = 20

    def get_data_loaders(self, args):
        transform = get_aug(args, train=True)
        test_transform = get_aug(args, train=False, train_classifier=False)

        train_dataset = datasets.ImageFolder(args.data_dir + 'ImageNet100/train', transform=transform)

        train_dataset_ns = datasets.ImageFolder(args.data_dir + 'ImageNet100/train', transform=transform)

        memory_dataset = datasets.ImageFolder(args.data_dir + 'ImageNet100/train', transform=test_transform)

        test_dataset = datasets.ImageFolder(args.data_dir + 'ImageNet100/val', transform=test_transform)

        train, train_ns, memory, test = store_masked_loaders_imagenet(train_dataset, test_dataset, memory_dataset, train_dataset_ns, self)

        return train, train_ns, memory, test

