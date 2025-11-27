from .utils.buffer import Buffer_ASR
from torch.nn import functional as F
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

class Finetune(ContinualModel):

    def __init__(self, backbone, args):
        super(Finetune, self).__init__(backbone, args)
        self.args = args

    def forward(self, inputs1, labels, inputs2, norm_inputs, notaug_inputs, task_id, epoch):

        mixed_1 = inputs1
        mixed_2 = inputs2
        loss = self.net.forward(mixed_1, mixed_2, task_id, epoch, self.args)

        return loss
