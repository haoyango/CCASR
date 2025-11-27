import os
import importlib
import torch
from functools import partial
from .backbone import resnets


from .SSL_model import simsiam
from .SSL_model import barlowtwins
from .CL_model.finetune import Finetune
from .CL_model.ccasr import CCASR

def get_model(args):

    backbone = eval(f"resnets.{args.arch}()")
    if args.data_name == 'seq-cifar100' or args.data_name == 'seq-tinyimg':
        backbone.n_classes = 100
    elif args.data_name == 'seq-cifar10':
        backbone.n_classes = 10
    backbone.output_dim = backbone.fc.in_features
    backbone.fc = torch.nn.Identity()

    if args.cl_model == 'CCASR':
        ssl_model = simsiam.SimSiam_CCASR(backbone)
    else:
        ssl_model = simsiam.SimSiam(backbone)

    return eval(args.cl_model)(ssl_model, args)

