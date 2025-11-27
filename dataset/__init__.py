from dataset.seq_mnist import SequentialMNIST
from dataset.seq_fmnist import SequentialFMNIST
from dataset.seq_cifar10 import SequentialCIFAR10
from dataset.seq_cifar100 import SequentialCIFAR100
from dataset.seq_tinyimagenet import SequentialTinyImagenet
from dataset.seq_imagenet100 import SequentialImagenet100
from dataset.seq_svhn import SequentialSVHN
from dataset.utils.continual_dataset import ContinualDataset
from argparse import Namespace
import torchvision

NAMES = {
    SequentialMNIST.NAME: SequentialMNIST,
    SequentialFMNIST.NAME: SequentialFMNIST,
    SequentialSVHN.NAME: SequentialSVHN,
    SequentialCIFAR10.NAME: SequentialCIFAR10,
    SequentialCIFAR100.NAME: SequentialCIFAR100,
    SequentialTinyImagenet.NAME: SequentialTinyImagenet,
    SequentialImagenet100.NAME: SequentialImagenet100,
}


def get_dataset(args: Namespace) -> ContinualDataset:
    """
    Creates and returns a continual dataset.
    :param args: the arguments which contains the hyperparameters
    :return: the continual dataset
    """
    assert args.data_name in NAMES.keys()
    return NAMES[args.data_name](args)


def get_gcl_dataset(args: Namespace):
    """
    Creates and returns a GCL dataset.
    :param args: the arguments which contains the hyperparameters
    :return: the continual dataset
    """
    assert args.dataset in GCL_NAMES.keys()
    return GCL_NAMES[args.data_name](args)
