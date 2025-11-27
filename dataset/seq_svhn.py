from torchvision.datasets import SVHN
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from dataset.utils.continual_dataset import ContinualDataset, store_masked_label_loaders, store_masked_loaders, store_masked_loaders_svhn
from dataset.utils.continual_dataset import get_previous_train_loader
from typing import Tuple
import torch
from dataset.augmentations import get_aug
from PIL import Image


class SequentialSVHN(ContinualDataset):

    NAME = 'seq-svhn'
    SETTING = 'class-il'
    N_CLASSES_PER_TASK = 10
    N_TASKS = 1
   
    def get_data_loaders(self, args):
        base_path = '/data1/chy/code/UCL/data/'
        transform = get_aug(args, train=True)
        test_transform = get_aug(args, train=False, train_classifier=False)

        train_dataset = SVHN(base_path + 'SVHN', split='train',
                                  download=True, transform=transform)

        train_dataset_ns = SVHN(base_path + 'SVHN', split='train',
                             download=True, transform=transform)
        
        memory_dataset = SVHN(base_path + 'SVHN', split='train',
                                  download=True, transform=test_transform)

        test_dataset = SVHN(base_path + 'SVHN', split='test',
                            download=True, transform=test_transform)

        train, train_ns, memory, test = store_masked_loaders_svhn(train_dataset, test_dataset, memory_dataset, train_dataset_ns, self)
        return train, train_ns, memory, test
    
    def get_transform(self, args):
        svhn_norm = [[0.4377,0.4438,0.4728], [0.198,0.201,0.197]]
        transform = transforms.Compose(
                [transforms.ToPILImage(),
                transforms.RandomResizedCrop(32, scale=(0.08, 1.0), ratio=(3.0/4.0,4.0/3.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*svhn_norm)
                ])
        return transform
