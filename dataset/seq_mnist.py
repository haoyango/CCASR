from torchvision.datasets import MNIST
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from dataset.utils.continual_dataset import ContinualDataset, store_masked_loaders
from dataset.utils.continual_dataset import get_previous_train_loader
from typing import Tuple
import torch
from dataset.augmentations import get_aug
from PIL import Image


class SequentialMNIST(ContinualDataset):

    NAME = 'seq-mnist'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 10
    N_TASKS = 1
   
    def get_data_loaders(self, args):
        mean = (0.1,)
        std = (0.2752,)
        base_path = '/data1/chy/code/UCL/data/'
        train_dataset = MNIST(base_path + 'MNIST', train=True,
                                  download=True, transform=transforms.Compose([
                    transforms.Pad(padding=2,fill=0),transforms.ToTensor(),
                    transforms.Lambda(lambda x: x.repeat(3,1,1)),
                    transforms.Normalize(mean,std)]))

        train_dataset_ns = MNIST(base_path + 'MNIST', train=True,
                              download=True, transform=transforms.Compose([
                transforms.Pad(padding=2, fill=0), transforms.ToTensor(),
                transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                transforms.Normalize(mean, std)]))
        
        memory_dataset = MNIST(base_path + 'MNIST', train=True,
                                  download=True, transform=transforms.Compose([
                    transforms.Pad(padding=2,fill=0),transforms.ToTensor(),
                    transforms.Lambda(lambda x: x.repeat(3,1,1)),
                    transforms.Normalize(mean,std)]))

        test_dataset = MNIST(base_path + 'MNIST', train=False,
                             download=True, transform=transforms.Compose([
                transforms.Pad(padding=2, fill=0), transforms.ToTensor(),
                transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                transforms.Normalize(mean, std)]))

        train, train_ns, memory, test = store_masked_loaders(train_dataset, test_dataset, memory_dataset, train_dataset_ns, self)
        return train, train_ns, memory, test
    
    def get_transform(self, ags):
        transform = transforms.Compose(
                [transforms.Pad(padding=2,fill=0),
                transforms.ToTensor(),
                transforms.Lambda(lambda x: x.repeat(3,1,1)),
                transforms.Normalize(mean, std)
                ])
        return transform
