from torchvision.datasets import FashionMNIST
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from dataset.utils.continual_dataset import ContinualDataset, store_masked_loaders
from dataset.utils.continual_dataset import get_previous_train_loader
from typing import Tuple
import torch
from dataset.augmentations import get_aug
from PIL import Image


class SequentialFMNIST(ContinualDataset):

    NAME = 'seq-fmnist'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 10
    N_TASKS = 1
   
    def get_data_loaders(self, args):
        mean=(0.2190,) # Mean and std including the padding
        std=(0.3318,)
        base_path = '/data1/chy/code/UCL/data/'
        train_dataset = FashionMNIST(base_path + 'FMNIST', train=True,
                                  download=True, transform=transforms.Compose([
                    transforms.Pad(padding=2,fill=0),transforms.ToTensor(),
                    transforms.Lambda(lambda x: x.repeat(3,1,1)),
                    transforms.Normalize(mean,std)]))

        train_dataset_ns = FashionMNIST(base_path + 'FMNIST', train=True,
                                     download=True, transform=transforms.Compose([
                transforms.Pad(padding=2, fill=0), transforms.ToTensor(),
                transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                transforms.Normalize(mean, std)]))
        
        memory_dataset = FashionMNIST(base_path + 'FMNIST', train=True,
                                  download=True, transform=transforms.Compose([
                    transforms.Pad(padding=2,fill=0),transforms.ToTensor(),
                    transforms.Lambda(lambda x: x.repeat(3,1,1)),
                    transforms.Normalize(mean,std)]))

        test_dataset = FashionMNIST(base_path + 'FMNIST', train=False,
                                    download=True, transform=transforms.Compose([
                transforms.Pad(padding=2, fill=0), transforms.ToTensor(),
                transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
                transforms.Normalize(mean, std)]))

        train, train_ns, memory, test = store_masked_loaders(train_dataset, test_dataset, memory_dataset, train_dataset_ns, self)
        return train, train_ns, memory, test
    
