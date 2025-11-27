from .simsiam_aug import SimSiamTransform
from .eval_aug import Transform_single


def get_aug(args, train=True, train_classifier=None):
    if train==True:
        augmentation = SimSiamTransform(args)
    else:
        augmentation = Transform_single(args, train=train_classifier)

    return augmentation








