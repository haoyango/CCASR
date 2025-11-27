from torchvision import transforms
from PIL import Image

imagenet_norm = [[0.4914, 0.4822, 0.4465],[0.2470, 0.2435, 0.2615]]

class Transform_single():
    def __init__(self, args, train, normalize=imagenet_norm):
        if args.data_name == 'seq-cifar10' or args.data_name == 'seq-cifar100' or args.data_name == 'seq-svhn':
            image_size = 32
            imagenet_mean_std = [[0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2615]]
        elif args.data_name == 'seq-tinyimg':
            image_size = 64
            imagenet_mean_std = [[0.485, 0.456, 0.406],[0.229, 0.224, 0.225]]
        elif args.data_name == 'seq-imagenet100':
            image_size = 224
            imagenet_mean_std = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]

        if train == True:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0), ratio=(3.0/4.0,4.0/3.0), interpolation=Image.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(*imagenet_mean_std)
            ])
        else:
            if args.data_name == 'seq-imagenet100':
                self.transform = transforms.Compose([
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(*imagenet_mean_std)
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(*imagenet_mean_std)
                ])

    def __call__(self, x):
        return self.transform(x)
