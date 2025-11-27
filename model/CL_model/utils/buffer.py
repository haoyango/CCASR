import torch
import torch.nn as nn
import numpy as np
from typing import Tuple
from torchvision import transforms
from PIL import Image

def reservoir(num_seen_examples: int, buffer_size: int) -> int:
    """
    Reservoir sampling algorithm.
    :param num_seen_examples: the number of seen examples
    :param buffer_size: the maximum buffer size
    :return: the target index if the current image is sampled, else -1
    """
    if num_seen_examples < buffer_size:
        return num_seen_examples

    rand = np.random.randint(0, num_seen_examples + 1)
    if rand < buffer_size:
        return rand
    else:
        return -1


def ring(num_seen_examples: int, buffer_portion_size: int, task: int) -> int:
    return num_seen_examples % buffer_portion_size + task * buffer_portion_size


class Buffer_ASR():
    """
    The memory buffer of rehearsal method.
    """
    def __init__(self, args, buffer_size, n_tasks=None, mode='reservoir'):
        super(Buffer_ASR, self).__init__()

        self.args = args
        self.n_tasks = args.n_tasks
        assert mode in ['ring', 'reservoir']
        self.buffer_size = buffer_size
        self.num_seen_examples = 0
        self.functional_index = eval(mode)
        if mode == 'ring':
            assert n_tasks is not None
            self.task_number = n_tasks
            self.buffer_portion_size = args.buffer_size // n_tasks
        self.attributes = ['examples', 'labels', 'logits', 'task_labels']
        self.score_sort = []

    def init_tensors(self, examples: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor, task_labels: torch.Tensor) -> None:
        """
        Initializes just the required tensors.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        """
        for attr_str in self.attributes:
            attr = eval(attr_str)
            if attr is not None and not hasattr(self, attr_str):
                typ = torch.int64 if attr_str.endswith('els') else torch.float32
                setattr(self, attr_str, torch.zeros((self.n_tasks, self.buffer_size, *attr.shape[1:]), dtype=typ).to(attr.device))

    def add_data(self, examples, labels=None, logits=None, task_labels=None, task=None):
        """
        Adds the data to the memory buffer according to the reservoir strategy.
        :param examples: tensor containing the images
        :param labels: tensor containing the labels
        :param logits: tensor containing the outputs of the network
        :param task_labels: tensor containing the task labels
        :return:
        """
        if not hasattr(self, 'examples'):
            self.init_tensors(examples, labels, logits, task_labels)

        self.examples[task] = examples
        self.logits[task] = logits

    def get_SSL_data(self, mode, task_id: int, t: int, t_node: int, device, transform: transforms=None) -> Tuple:
        """
        Random samples a batch of size items.
        :param size: the number of requested items
        :param transform: the transformation to be applied (data augmentation)
        :return:
        """

        if mode == 'whole':
            n_task = task_id - t_node
            sam_t = self.buffer_size // n_task

            for i in range(n_task):
                choice_f = np.arange(sam_t // 2)
                choice_b = np.arange(self.buffer_size - (sam_t - sam_t // 2), self.buffer_size)

                if i == n_task - 1 and i != 0:
                    choice_f = np.arange((self.buffer_size - sam_t * (n_task - 1)) // 2)
                    choice_b = np.arange(self.buffer_size - ((self.buffer_size - sam_t * (n_task - 1)) - (self.buffer_size - sam_t * (n_task - 1)) // 2), self.buffer_size)

                if (i + t_node) < t:
                    if i == 0:
                        notaug = torch.cat((self.examples[i + t_node][choice_f], self.examples[i + t_node][choice_b]), dim=0)
                        aug = torch.cat((self.logits[i + t_node][choice_f], self.logits[i + t_node][choice_b]), dim=0)
                    else:
                        notaug = torch.cat((notaug, torch.cat((self.examples[i + t_node][choice_f], self.examples[i + t_node][choice_b]), dim=0)), dim=0)
                        aug = torch.cat((aug, torch.cat((self.logits[i + t_node][choice_f], self.logits[i + t_node][choice_b]), dim=0)), dim=0)

        elif mode == 'single':
            n_task = task_id - t_node
            sam_t = self.buffer_size // n_task
            for i in range(n_task):
                choice_f = np.arange(sam_t // 2)
                choice_b = np.arange(self.buffer_size - (sam_t - sam_t // 2), self.buffer_size)

                if i == n_task - 1 and i != 0:
                    choice_f = np.arange((self.buffer_size - sam_t * (n_task - 1)) // 2)
                    choice_b = np.arange(self.buffer_size - ((self.buffer_size - sam_t * (n_task - 1)) - (self.buffer_size - sam_t * (n_task - 1)) // 2), self.buffer_size)

                if (i + t_node) == t:
                    notaug = torch.cat((self.examples[i + t_node][choice_f], self.examples[i + t_node][choice_b]), dim=0)
                    aug = torch.cat((self.logits[i + t_node][choice_f], self.logits[i + t_node][choice_b]), dim=0)

        if self.args.data_name == 'seq-tinyimg':
            img = 64
            imagenet_mean_std = [[0.4802, 0.4480, 0.3975], [0.2770, 0.2691, 0.2821]]
        elif self.args.data_name == 'seq-cifar10' or self.args.data_name == 'seq-cifar100':
            img = 32
            imagenet_mean_std = [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2615]]

        transform = transforms.Compose([
            transforms.RandomResizedCrop(img, scale=(0.08, 1.0), ratio=(3.0 / 4.0, 4.0 / 3.0), interpolation=Image.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.Normalize(*imagenet_mean_std)
        ])

        transform_norm = transforms.Compose([
            transforms.Resize((img, img)),
            transforms.Normalize(*imagenet_mean_std)
        ])

        aug1 = torch.stack([transform(ee) for ee in notaug])

        norm = torch.stack([transform_norm(ee) for ee in notaug])

        return aug1, aug, norm

    def is_empty(self) -> bool:
        """
        Returns true if the buffer is empty, false otherwise.
        """
        if self.num_seen_examples == 0:
            return True
        else:
            return False

    def get_all_data(self, transform: transforms=None) -> Tuple:
        """
        Return all the items in the memory buffer.
        :param transform: the transformation to be applied (data augmentation)
        :return: a tuple with all the items in the memory buffer
        """
        if transform is None: transform = lambda x: x
        ret_tuple = (torch.stack([transform(ee.cpu())
                            for ee in self.examples]).to(self.device),)
        for attr_str in self.attributes[1:]:
            if hasattr(self, attr_str):
                attr = getattr(self, attr_str)
                ret_tuple += (attr,)
        return ret_tuple

    def empty(self) -> None:
        """
        Set all the tensors to None.
        """
        for attr_str in self.attributes:
            if hasattr(self, attr_str):
                delattr(self, attr_str)
        self.num_seen_examples = 0