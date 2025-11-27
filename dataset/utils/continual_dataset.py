# Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from abc import abstractmethod
from argparse import Namespace
from torch import nn as nn
from torchvision.transforms import transforms
from torch.utils.data import DataLoader
from typing import Tuple
from torchvision import datasets
import numpy as np


class ContinualDataset:
    """
    Continual learning evaluation setting.
    """
    NAME = None
    SETTING = None
    N_CLASSES_PER_TASK = None
    N_TASKS = None
    TRANSFORM = None

    def __init__(self, args: Namespace) -> None:
        """
        Initializes the train and test lists of dataloaders.
        :param args: the arguments which contains the hyperparameters
        """
        self.train_loader = None
        self.test_loaders = []
        self.memory_loaders = []
        self.train_loaders = []
        self.train_loaders_ns = []
        self.i = 0
        self.args = args

    @abstractmethod
    def get_data_loaders(self) -> Tuple[DataLoader, DataLoader]:
        """
        Creates and returns the training and test loaders for the current task.
        The current training loader and all test loaders are stored in self.
        :return: the current training and test loaders
        """
        pass

    @abstractmethod
    def not_aug_dataloader(self, batch_size: int) -> DataLoader:
        """
        Returns the dataloader of the current task,
        not applying data augmentation.
        :param batch_size: the batch size of the loader
        :return: the current training loader
        """
        pass

    @staticmethod
    @abstractmethod
    def get_backbone() -> nn.Module:
        """
        Returns the backbone to be used for to the current dataset.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_transform() -> transforms:
        """
        Returns the transform to be used for to the current dataset.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_loss() -> nn.functional:
        """
        Returns the loss to be used for to the current dataset.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_normalization_transform() -> transforms:
        """
        Returns the transform used for normalizing the current dataset.
        """
        pass

    @staticmethod
    @abstractmethod
    def get_denormalization_transform() -> transforms:
        """
        Returns the transform used for denormalizing the current dataset.
        """
        pass

# exce
def store_masked_loaders_exce(train_dataset: datasets, test_dataset: datasets, memory_dataset: datasets, train_dataset_ns: datasets, setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """

    whole_train_data = train_dataset.data
    whole_train_targets = train_dataset.targets
    whole_test_data = test_dataset.data
    whole_test_targets = test_dataset.targets

    for i in range(4):
        train_mask = np.logical_and(np.array(whole_train_targets) >= i, np.array(whole_train_targets) < i + 1)
        test_mask = np.logical_and(np.array(whole_test_targets) >= i, np.array(whole_test_targets) < i + 1)

        if i == 0:
            train_dataset.data = whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]
            train_dataset_ns.data = whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]
            memory_dataset.data = whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]

            train_dataset.targets = np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]
            train_dataset_ns.targets = np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]
            memory_dataset.targets = np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]

            test_dataset.data = whole_test_data[test_mask][setting.i * 2500:(setting.i + 1) * 2500]
            test_dataset.targets = np.array(whole_test_targets)[test_mask][setting.i * 2500:(setting.i + 1) * 2500]
        else:
            train_dataset.data = np.concatenate((train_dataset.data, whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)
            train_dataset_ns.data = np.concatenate((train_dataset_ns.data, whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)
            memory_dataset.data = np.concatenate((memory_dataset.data, whole_train_data[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)

            train_dataset.targets = np.concatenate((train_dataset.targets, np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)
            train_dataset_ns.targets = np.concatenate((train_dataset_ns.targets, np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)
            memory_dataset.targets = np.concatenate((memory_dataset.targets, np.array(whole_train_targets)[train_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)

            test_dataset.data = np.concatenate((test_dataset.data, whole_test_data[test_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)
            test_dataset.targets = np.concatenate((test_dataset.targets, np.array(whole_test_targets)[test_mask][setting.i * 2500:(setting.i + 1) * 2500]), axis=0)

    ################ for img visualization #################
    # from matplotlib import pyplot as plt
    # from PIL import Image
    # img = train_dataset_ns.data[199]
    # img = Image.fromarray(img)
    # img.show()
    ########################################################

    # sample_num_train = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # sample_num_test = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    sample_num_train = []
    sample_num_test = []
    for i in range(setting.N_CLASSES_PER_TASK * setting.N_TASKS):
        sample_num_train.append(0)
        sample_num_test.append(0)

    for target in train_dataset.targets:
        sample_num_train[target] += 1
    for target in test_dataset.targets:
        sample_num_test[target] += 1
    print('sample_num_train:' + str(sample_num_train))
    print('sample_num_test:' + str(sample_num_test))

    # weights = np.array([0.] * len(train_dataset.targets))
    # for i in range(setting.i + setting.N_CLASSES_PER_TASK):
    #     weights[train_dataset.targets == i] = 1. / sample_num_train[i]
    # from torch.utils.data import WeightedRandomSampler
    # import torch
    # train_sampler = WeightedRandomSampler(torch.Tensor(weights), len(weights))

    train_sampler = None
    ##########################################################################

    import sys
    if sys.gettrace():
        num_workers = 4
    else:
        num_workers = 4

    train_loader = DataLoader(train_dataset, batch_size=setting.args.train.batch_size, shuffle=(train_sampler is None), num_workers=num_workers, sampler=train_sampler)
    train_loader_ns = DataLoader(train_dataset_ns, batch_size=setting.args.train.batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=setting.args.train.batch_size, shuffle=False, num_workers=num_workers)
    memory_loader = DataLoader(memory_dataset, batch_size=setting.args.train.batch_size, shuffle=False, num_workers=num_workers)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    setting.train_loaders_ns.append(train_loader_ns)
    setting.memory_loaders.append(memory_loader)
    # setting.train_loader = train_loader
    # setting.train_loader_ns = train_loader_ns

    setting.i += 1

    return train_loader, train_loader_ns, memory_loader, test_loader

def store_masked_loaders(train_dataset: datasets, test_dataset: datasets, memory_dataset: datasets, train_dataset_ns: datasets,
                         setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """
    train_mask = np.logical_and(np.array(train_dataset.targets) >= setting.i, np.array(train_dataset.targets) < setting.i + setting.N_CLASSES_PER_TASK)
    test_mask  = np.logical_and(np.array(test_dataset.targets ) >= setting.i, np.array(test_dataset.targets ) < setting.i + setting.N_CLASSES_PER_TASK)

    # train_mask0 = np.logical_and(np.array(train_dataset.targets) >= 0, np.array(train_dataset.targets) < 1)
    # train_mask1 = np.logical_and(np.array(train_dataset.targets) >= 1, np.array(train_dataset.targets) < 2)




    train_dataset.data = train_dataset.data[train_mask]
    # train_dataset.data = np.concatenate((train_dataset.data[train_mask0], train_dataset.data[train_mask1]), axis=0)
    train_dataset_ns.data = train_dataset_ns.data[train_mask]
    test_dataset.data = test_dataset.data[test_mask]



    ################for img visualization#################
    # from matplotlib import pyplot as plt
    # from PIL import Image
    # img = train_dataset_ns.data[199]
    # img = Image.fromarray(img)
    # img.show()
    ######################################################

    train_dataset.targets = np.array(train_dataset.targets)[train_mask]
    train_dataset_ns.targets = np.array(train_dataset_ns.targets)[train_mask]
    test_dataset.targets = np.array(test_dataset.targets)[test_mask]

    memory_dataset.data = memory_dataset.data[train_mask]
    memory_dataset.targets = np.array(memory_dataset.targets)[train_mask]


    # if setting.i != 0 and (setting.args.model.cl_model == 'ourx' or setting.args.model.cl_model == 'ccasrx'):
    #
    #     task_id = setting.i // setting.N_CLASSES_PER_TASK
    #     if task_id > 5:
    #         task_id = 5
    #     buffer_size = len(setting.args.train_subset_indice[0])
    #     sam_t = buffer_size // task_id
    #
    #     for t in range(task_id):
    #         list = setting.args.train_subset_indice[t]
    #
    #         choice_f = np.arange(sam_t // 2)
    #         choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #         if t == len(setting.args.train_subset_indice) - 1 and t != 0:
    #             choice_f = np.arange((buffer_size - sam_t * (task_id - 1)) // 2)
    #             choice_b = np.arange(buffer_size - (buffer_size - sam_t * (task_id - 1)) // 2, buffer_size)
    #
    #         list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #         for reap in range(task_id):
    #             if reap == 0:
    #                 concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #                 concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #             else:
    #                 concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #                 concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #         train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #         train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)


    # if setting.args.dataset.name == 'seq-cifar100':
    #
    #     if setting.i != 0 and (setting.args.model.cl_model == 'our' or setting.args.model.cl_model == 'ccasr'):
    #
    #         # setting.N_TASKS
    #         # task_id = setting.N_TASKS
    #         task_id = setting.i // setting.N_CLASSES_PER_TASK
    #
    #         if task_id >= 10:
    #             if 10 <= task_id <= 14:
    #                 t_node = 9
    #             elif 15 <= task_id <= 19:
    #                 t_node = 14
    #             else:
    #                 t_node = 20
    #
    #             # t_node = task_id - 1
    #
    #             if task_id > t_node:
    #                 n_task = task_id - t_node
    #                 buffer_size = len(setting.args.train_subset_indice[0])
    #                 sam_t = buffer_size // n_task
    #
    #                 subset_indice = setting.args.train_subset_indice[t_node:]
    #
    #                 for t, list in enumerate(subset_indice):
    #                     choice_f = np.arange(sam_t // 2)
    #                     choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #                     if t == len(subset_indice) - 1 and t != 0:
    #                         choice_f = np.arange((buffer_size - sam_t * (n_task - 1)) // 2)
    #                         choice_b = np.arange(buffer_size - (buffer_size - sam_t * (n_task - 1)) // 2, buffer_size)
    #
    #                     list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #                     # for reap in range(n_task):
    #                     #     if reap == 0:
    #                     #         concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #                     #         concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #                     #     else:
    #                     #         concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #                     #         concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #                     # train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #                     # train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)
    #
    #                     # print('Add sample ' + str(list_t) + ' for task ' + str(t))
    #                     # train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t + t_node].dataset.data[list_t]), axis=0)
    #                     # train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t + t_node].dataset.targets[list_t]), axis=0)
    #
    # elif setting.args.dataset.name == 'seq-cifar10':
    #     if setting.i != 0 and (setting.args.model.cl_model == 'our' or setting.args.model.cl_model == 'ccasr'):
    #
    #         # setting.N_TASKS
    #         # task_id = setting.N_TASKS
    #         task_id = setting.i // setting.N_CLASSES_PER_TASK
    #
    #         buffer_size = len(setting.args.train_subset_indice[0])
    #         sam_t = buffer_size // task_id
    #
    #         for t, list in enumerate(setting.args.train_subset_indice):
    #             choice_f = np.arange(sam_t // 2)
    #             choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #             if t == len(setting.args.train_subset_indice) - 1 and t != 0:
    #                 choice_f = np.arange((buffer_size - sam_t * (task_id - 1)) // 2)
    #                 choice_b = np.arange(buffer_size - (buffer_size - sam_t * (task_id - 1)) // 2, buffer_size)
    #
    #             list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #             # for reap in range(task_id):
    #             #     if reap == 0:
    #             #         concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #             #         concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #             #     else:
    #             #         concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #             #         concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #             # train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #             # train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)
    #
    #             # print('Add sample ' + str(list_t) + ' for task ' + str(t))
    #             # train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #             # train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)



    # if setting.i != 0:
    #     for t, list in enumerate(setting.args.train_subset_indice):
    #         print('Add sample ' + str(list) + ' for task ' + str(t))
    #         train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t].dataset.data[list]), axis=0)
    #         train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t].dataset.targets[list]), axis=0)

    # print the sample info of every task
    #####################################
    # cls_train = []
    # sample_num_train = []
    # cls_test = []
    # sample_num_test = []
    # for c in range(setting.i, setting.i + setting.N_CLASSES_PER_TASK):
    #     cls_train.append(c)
    #     train_mask_cls = np.logical_and(np.array(train_dataset.targets) >= c, np.array(train_dataset.targets) < c + 1)
    #     sample_num_train.append(np.sum(train_mask_cls != 0))
    # for c in range(setting.i, setting.i + setting.N_CLASSES_PER_TASK):
    #     cls_test.append(c)
    #     test_mask_cls = np.logical_and(np.array(train_dataset.targets) >= c, np.array(train_dataset.targets) < c + 1)
    #     sample_num_test.append(np.sum(test_mask_cls != 0))
    # print('cls_train:' + str(cls_train))
    # print('sample_num_train:' + str(sample_num_train))
    # print('cls_test:' + str(cls_test))
    # print('sample_num_test:' + str(sample_num_test))

    # sample_num_train = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # sample_num_test = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    sample_num_train = []
    sample_num_test = []
    for i in range(setting.N_CLASSES_PER_TASK * setting.N_TASKS):
        sample_num_train.append(0)
        sample_num_test.append(0)

    for target in train_dataset.targets:
        sample_num_train[target] += 1
    for target in test_dataset.targets:
        sample_num_test[target] += 1
    print('sample_num_train:' + str(sample_num_train))
    print('sample_num_test:' + str(sample_num_test))

    # weights = np.array([0.] * len(train_dataset.targets))
    # for i in range(setting.i + setting.N_CLASSES_PER_TASK):
    #     weights[train_dataset.targets == i] = 1. / sample_num_train[i]
    # from torch.utils.data import WeightedRandomSampler
    # import torch
    # train_sampler = WeightedRandomSampler(torch.Tensor(weights), len(weights))

    ##########################################################################
    import torch
    if setting.args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    import sys
    if sys.gettrace():
        num_workers = 4
    else:
        num_workers = 4

    train_loader = DataLoader(train_dataset, batch_size=setting.args.batch_size, shuffle=(train_sampler is None), num_workers=setting.args.workers, sampler=train_sampler)
    train_loader_ns = DataLoader(train_dataset_ns, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    test_loader = DataLoader(test_dataset, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    memory_loader = DataLoader(memory_dataset, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)

    # torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
    #                             num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    setting.train_loaders_ns.append(train_loader_ns)
    setting.memory_loaders.append(memory_loader)
    # setting.train_loader = train_loader
    # setting.train_loader_ns = train_loader_ns

    setting.i += setting.N_CLASSES_PER_TASK

    return train_loader, train_loader_ns, memory_loader, test_loader

def store_masked_loaders_imagenet(train_dataset: datasets, test_dataset: datasets, memory_dataset: datasets, train_dataset_ns: datasets,
                         setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """
    train_mask = np.logical_and(np.array(train_dataset.targets) >= setting.i, np.array(train_dataset.targets) < setting.i + setting.N_CLASSES_PER_TASK)
    test_mask  = np.logical_and(np.array(test_dataset.targets ) >= setting.i, np.array(test_dataset.targets ) < setting.i + setting.N_CLASSES_PER_TASK)

    # train_mask0 = np.logical_and(np.array(train_dataset.targets) >= 0, np.array(train_dataset.targets) < 1)
    # train_mask1 = np.logical_and(np.array(train_dataset.targets) >= 1, np.array(train_dataset.targets) < 2)

    train_dataset.imgs    = list(np.array(train_dataset.imgs)[train_mask])
    train_dataset_ns.imgs = list(np.array(train_dataset_ns.imgs)[train_mask])
    memory_dataset.imgs   = list(np.array(memory_dataset.imgs)[train_mask])
    test_dataset.imgs     = list(np.array(test_dataset.imgs)[test_mask])

    train_dataset.samples    = list(np.array(train_dataset.samples)[train_mask])
    train_dataset_ns.samples = list(np.array(train_dataset_ns.samples)[train_mask])
    memory_dataset.samples   = list(np.array(memory_dataset.samples)[train_mask])
    test_dataset.samples     = list(np.array(test_dataset.samples)[test_mask])

    train_dataset.targets    = list(np.array(train_dataset.targets)[train_mask])
    train_dataset_ns.targets = list(np.array(train_dataset_ns.targets)[train_mask])
    memory_dataset.targets   = list(np.array(memory_dataset.targets)[train_mask])
    test_dataset.targets     = list(np.array(test_dataset.targets)[test_mask])

    ################for img visualization#################
    # from matplotlib import pyplot as plt
    # from PIL import Image
    # img = train_dataset_ns.data[199]
    # img = Image.fromarray(img)
    # img.show()
    ######################################################

    sample_num_train = []
    sample_num_test = []
    for i in range(setting.N_CLASSES_PER_TASK * setting.N_TASKS):
        sample_num_train.append(0)
        sample_num_test.append(0)

    for target in train_dataset.targets:
        sample_num_train[target] += 1
    for target in test_dataset.targets:
        sample_num_test[target] += 1
    print('sample_num_train:' + str(sample_num_train))
    print('sample_num_test:' + str(sample_num_test))

    # weights = np.array([0.] * len(train_dataset.targets))
    # for i in range(setting.i + setting.N_CLASSES_PER_TASK):
    #     weights[train_dataset.targets == i] = 1. / sample_num_train[i]
    # from torch.utils.data import WeightedRandomSampler
    # import torch
    # train_sampler = WeightedRandomSampler(torch.Tensor(weights), len(weights))

    ##########################################################################
    import torch
    if setting.args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    import sys
    if sys.gettrace():
        num_workers = 4
    else:
        num_workers = 4

    train_loader    = DataLoader(train_dataset,    batch_size=setting.args.batch_size, shuffle=(train_sampler is None), num_workers=setting.args.workers, sampler=train_sampler)
    train_loader_ns = DataLoader(train_dataset_ns, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    test_loader     = DataLoader(test_dataset,     batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    memory_loader   = DataLoader(memory_dataset,   batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)

    # torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
    #                             num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    setting.train_loaders_ns.append(train_loader_ns)
    setting.memory_loaders.append(memory_loader)
    # setting.train_loader = train_loader
    # setting.train_loader_ns = train_loader_ns

    setting.i += setting.N_CLASSES_PER_TASK

    return train_loader, train_loader_ns, memory_loader, test_loader

def store_masked_loaders_svhn(train_dataset: datasets, test_dataset: datasets, memory_dataset: datasets, train_dataset_ns: datasets,
                         setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """
    train_mask = np.logical_and(np.array(train_dataset.labels) >= setting.i, np.array(train_dataset.labels) < setting.i + setting.N_CLASSES_PER_TASK)
    test_mask  = np.logical_and(np.array(test_dataset.labels ) >= setting.i, np.array(test_dataset.labels ) < setting.i + setting.N_CLASSES_PER_TASK)

    # train_mask0 = np.logical_and(np.array(train_dataset.targets) >= 0, np.array(train_dataset.targets) < 1)
    # train_mask1 = np.logical_and(np.array(train_dataset.targets) >= 1, np.array(train_dataset.targets) < 2)




    train_dataset.data = train_dataset.data[train_mask]
    # train_dataset.data = np.concatenate((train_dataset.data[train_mask0], train_dataset.data[train_mask1]), axis=0)
    train_dataset_ns.data = train_dataset_ns.data[train_mask]
    test_dataset.data = test_dataset.data[test_mask]



    ################for img visualization#################
    # from matplotlib import pyplot as plt
    # from PIL import Image
    # img = train_dataset_ns.data[199]
    # img = Image.fromarray(img)
    # img.show()
    ######################################################

    train_dataset.labels = np.array(train_dataset.labels)[train_mask]
    train_dataset_ns.labels = np.array(train_dataset_ns.labels)[train_mask]
    test_dataset.labels = np.array(test_dataset.labels)[test_mask]

    memory_dataset.data = memory_dataset.data[train_mask]
    memory_dataset.labels = np.array(memory_dataset.labels)[train_mask]


    # if setting.i != 0 and (setting.args.model.cl_model == 'ourx' or setting.args.model.cl_model == 'ccasrx'):
    #
    #     task_id = setting.i // setting.N_CLASSES_PER_TASK
    #     if task_id > 5:
    #         task_id = 5
    #     buffer_size = len(setting.args.train_subset_indice[0])
    #     sam_t = buffer_size // task_id
    #
    #     for t in range(task_id):
    #         list = setting.args.train_subset_indice[t]
    #
    #         choice_f = np.arange(sam_t // 2)
    #         choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #         if t == len(setting.args.train_subset_indice) - 1 and t != 0:
    #             choice_f = np.arange((buffer_size - sam_t * (task_id - 1)) // 2)
    #             choice_b = np.arange(buffer_size - (buffer_size - sam_t * (task_id - 1)) // 2, buffer_size)
    #
    #         list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #         for reap in range(task_id):
    #             if reap == 0:
    #                 concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #                 concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #             else:
    #                 concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #                 concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #         train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #         train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)


    # if setting.args.dataset.name == 'seq-cifar100':
    #
    #     if setting.i != 0 and (setting.args.model.cl_model == 'our' or setting.args.model.cl_model == 'ccasr'):
    #
    #         # setting.N_TASKS
    #         # task_id = setting.N_TASKS
    #         task_id = setting.i // setting.N_CLASSES_PER_TASK
    #
    #         if task_id >= 10:
    #             if 10 <= task_id <= 14:
    #                 t_node = 9
    #             elif 15 <= task_id <= 19:
    #                 t_node = 14
    #             else:
    #                 t_node = 20
    #
    #             # t_node = task_id - 1
    #
    #             if task_id > t_node:
    #                 n_task = task_id - t_node
    #                 buffer_size = len(setting.args.train_subset_indice[0])
    #                 sam_t = buffer_size // n_task
    #
    #                 subset_indice = setting.args.train_subset_indice[t_node:]
    #
    #                 for t, list in enumerate(subset_indice):
    #                     choice_f = np.arange(sam_t // 2)
    #                     choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #                     if t == len(subset_indice) - 1 and t != 0:
    #                         choice_f = np.arange((buffer_size - sam_t * (n_task - 1)) // 2)
    #                         choice_b = np.arange(buffer_size - (buffer_size - sam_t * (n_task - 1)) // 2, buffer_size)
    #
    #                     list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #                     # for reap in range(n_task):
    #                     #     if reap == 0:
    #                     #         concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #                     #         concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #                     #     else:
    #                     #         concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #                     #         concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #                     # train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #                     # train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)
    #
    #                     # print('Add sample ' + str(list_t) + ' for task ' + str(t))
    #                     # train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t + t_node].dataset.data[list_t]), axis=0)
    #                     # train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t + t_node].dataset.targets[list_t]), axis=0)
    #
    # elif setting.args.dataset.name == 'seq-cifar10':
    #     if setting.i != 0 and (setting.args.model.cl_model == 'our' or setting.args.model.cl_model == 'ccasr'):
    #
    #         # setting.N_TASKS
    #         # task_id = setting.N_TASKS
    #         task_id = setting.i // setting.N_CLASSES_PER_TASK
    #
    #         buffer_size = len(setting.args.train_subset_indice[0])
    #         sam_t = buffer_size // task_id
    #
    #         for t, list in enumerate(setting.args.train_subset_indice):
    #             choice_f = np.arange(sam_t // 2)
    #             choice_b = np.arange(buffer_size - sam_t // 2, buffer_size)
    #
    #             if t == len(setting.args.train_subset_indice) - 1 and t != 0:
    #                 choice_f = np.arange((buffer_size - sam_t * (task_id - 1)) // 2)
    #                 choice_b = np.arange(buffer_size - (buffer_size - sam_t * (task_id - 1)) // 2, buffer_size)
    #
    #             list_t = np.array(list)[choice_f].tolist() + np.array(list)[choice_b].tolist()
    #
    #             # for reap in range(task_id):
    #             #     if reap == 0:
    #             #         concat_data   = setting.train_loaders_ns[t].dataset.data[list_t]
    #             #         concat_target = setting.train_loaders_ns[t].dataset.targets[list_t]
    #             #     else:
    #             #         concat_data   = np.concatenate((concat_data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #             #         concat_target = np.concatenate((concat_target, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)
    #             # train_dataset.data    = np.concatenate((train_dataset.data, concat_data), axis=0)
    #             # train_dataset.targets = np.concatenate((train_dataset.targets, concat_target), axis=0)
    #
    #             # print('Add sample ' + str(list_t) + ' for task ' + str(t))
    #             # train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t].dataset.data[list_t]), axis=0)
    #             # train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t].dataset.targets[list_t]), axis=0)



    # if setting.i != 0:
    #     for t, list in enumerate(setting.args.train_subset_indice):
    #         print('Add sample ' + str(list) + ' for task ' + str(t))
    #         train_dataset.data = np.concatenate((train_dataset.data, setting.train_loaders_ns[t].dataset.data[list]), axis=0)
    #         train_dataset.targets = np.concatenate((train_dataset.targets, setting.train_loaders_ns[t].dataset.targets[list]), axis=0)

    # print the sample info of every task
    #####################################
    # cls_train = []
    # sample_num_train = []
    # cls_test = []
    # sample_num_test = []
    # for c in range(setting.i, setting.i + setting.N_CLASSES_PER_TASK):
    #     cls_train.append(c)
    #     train_mask_cls = np.logical_and(np.array(train_dataset.targets) >= c, np.array(train_dataset.targets) < c + 1)
    #     sample_num_train.append(np.sum(train_mask_cls != 0))
    # for c in range(setting.i, setting.i + setting.N_CLASSES_PER_TASK):
    #     cls_test.append(c)
    #     test_mask_cls = np.logical_and(np.array(train_dataset.targets) >= c, np.array(train_dataset.targets) < c + 1)
    #     sample_num_test.append(np.sum(test_mask_cls != 0))
    # print('cls_train:' + str(cls_train))
    # print('sample_num_train:' + str(sample_num_train))
    # print('cls_test:' + str(cls_test))
    # print('sample_num_test:' + str(sample_num_test))

    # sample_num_train = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # sample_num_test = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    sample_num_train = []
    sample_num_test = []
    for i in range(setting.N_CLASSES_PER_TASK * setting.N_TASKS):
        sample_num_train.append(0)
        sample_num_test.append(0)

    for target in train_dataset.labels:
        sample_num_train[target] += 1
    for target in test_dataset.labels:
        sample_num_test[target] += 1
    print('sample_num_train:' + str(sample_num_train))
    print('sample_num_test:' + str(sample_num_test))

    # weights = np.array([0.] * len(train_dataset.targets))
    # for i in range(setting.i + setting.N_CLASSES_PER_TASK):
    #     weights[train_dataset.targets == i] = 1. / sample_num_train[i]
    # from torch.utils.data import WeightedRandomSampler
    # import torch
    # train_sampler = WeightedRandomSampler(torch.Tensor(weights), len(weights))

    ##########################################################################
    import torch
    if setting.args.distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
    else:
        train_sampler = None

    import sys
    if sys.gettrace():
        num_workers = 4
    else:
        num_workers = 4

    train_loader = DataLoader(train_dataset, batch_size=setting.args.batch_size, shuffle=(train_sampler is None), num_workers=setting.args.workers, sampler=train_sampler)
    train_loader_ns = DataLoader(train_dataset_ns, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    test_loader = DataLoader(test_dataset, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)
    memory_loader = DataLoader(memory_dataset, batch_size=setting.args.batch_size, shuffle=False, num_workers=setting.args.workers)

    # torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
    #                             num_workers=args.workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    setting.train_loaders_ns.append(train_loader_ns)
    setting.memory_loaders.append(memory_loader)
    # setting.train_loader = train_loader
    # setting.train_loader_ns = train_loader_ns

    setting.i += setting.N_CLASSES_PER_TASK

    return train_loader, train_loader_ns, memory_loader, test_loader

def store_masked_label_loaders(train_dataset: datasets, test_dataset: datasets, memory_dataset: datasets, setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """
    train_mask = np.logical_and(np.array(train_dataset.labels) >= setting.i, np.array(train_dataset.labels) < setting.i + setting.N_CLASSES_PER_TASK)
    test_mask = np.logical_and(np.array(test_dataset.labels) >= setting.i, np.array(test_dataset.labels) < setting.i + setting.N_CLASSES_PER_TASK)
    
    train_dataset.data = train_dataset.data[train_mask]
    test_dataset.data = test_dataset.data[test_mask]

    train_dataset.targets = np.array(train_dataset.labels)[train_mask]
    test_dataset.targets = np.array(test_dataset.labels)[test_mask]

    memory_dataset.data = memory_dataset.data[train_mask]
    memory_dataset.targets = np.array(memory_dataset.labels)[train_mask]

    train_loader = DataLoader(train_dataset,
                              batch_size=setting.args.train.batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset,
                             batch_size=setting.args.train.batch_size, shuffle=False, num_workers=4)
    memory_loader = DataLoader(memory_dataset,
                              batch_size=setting.args.train.batch_size, shuffle=False, num_workers=4)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    setting.memory_loaders.append(memory_loader)
    setting.train_loader = train_loader

    setting.i += setting.N_CLASSES_PER_TASK
    return train_loader, memory_loader, test_loader

def get_previous_train_loader(train_dataset: datasets, batch_size: int, setting: ContinualDataset) -> DataLoader:
    """
    Creates a dataloader for the previous task.
    :param train_dataset: the entire training set
    :param batch_size: the desired batch size
    :param setting: the continual dataset at hand
    :return: a dataloader
    """
    train_mask = np.logical_and(np.array(train_dataset.targets) >=
        setting.i - setting.N_CLASSES_PER_TASK, np.array(train_dataset.targets)
        < setting.i - setting.N_CLASSES_PER_TASK + setting.N_CLASSES_PER_TASK)

    train_dataset.data = train_dataset.data[train_mask]
    train_dataset.targets = np.array(train_dataset.targets)[train_mask]

    return DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

def get_eval_loaders(train_dataset: datasets, test_dataset: datasets, mode: str, setting: ContinualDataset) -> Tuple[DataLoader, DataLoader]:
    """
    Divides the dataset into tasks.
    :param train_dataset: train dataset
    :param test_dataset: test dataset
    :param setting: continual learning setting
    :return: train and test loaders
    """
    if mode == 'TI':
        train_mask = np.logical_and(np.array(train_dataset.targets) >= setting.i, np.array(train_dataset.targets) < setting.i + setting.N_CLASSES_PER_TASK)
        test_mask  = np.logical_and(np.array(test_dataset.targets ) >= setting.i, np.array(test_dataset.targets ) < setting.i + setting.N_CLASSES_PER_TASK)
    elif mode == 'CI':
        train_mask = np.logical_and(np.array(train_dataset.targets) >= 0,         np.array(train_dataset.targets) < setting.i + setting.N_CLASSES_PER_TASK)
        test_mask  = np.logical_and(np.array(test_dataset.targets ) >= 0,         np.array(test_dataset.targets ) < setting.i + setting.N_CLASSES_PER_TASK)

    train_dataset.data = train_dataset.data[train_mask]
    # train_dataset.data = np.concatenate((train_dataset.data[train_mask0], train_dataset.data[train_mask1]), axis=0)
    test_dataset.data = test_dataset.data[test_mask]

    ################for img visualization#################
    # from matplotlib import pyplot as plt
    # from PIL import Image
    # img = train_dataset_ns.data[199]
    # img = Image.fromarray(img)
    # img.show()
    ######################################################

    train_dataset.targets = np.array(train_dataset.targets)[train_mask]
    test_dataset.targets  = np.array(test_dataset.targets )[test_mask]

    ##########################################################################
    sample_num_train = []
    sample_num_test = []
    for i in range(setting.N_CLASSES_PER_TASK * setting.N_TASKS):
        sample_num_train.append(0)
        sample_num_test.append(0)
    for target in train_dataset.targets:
        sample_num_train[target] += 1
    for target in test_dataset.targets:
        sample_num_test[target] += 1
    print('sample_num_train:' + str(sample_num_train))
    print('sample_num_test:' + str(sample_num_test))
    ##########################################################################

    import sys
    if sys.gettrace():
        num_workers = 4
    else:
        num_workers = 4

    train_loader = DataLoader(train_dataset, batch_size=setting.args.train.batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=setting.args.train.batch_size, shuffle=False, num_workers=num_workers)

    setting.test_loaders.append(test_loader)
    setting.train_loaders.append(train_loader)
    # setting.train_loader = train_loader
    # setting.train_loader_ns = train_loader_ns

    setting.i += setting.N_CLASSES_PER_TASK

    return train_loader, test_loader

def collate_fn(batch):
   batch = list(filter(lambda x: x is not None, batch))
   return torch.utils.data.dataloader.default_collate(batch)