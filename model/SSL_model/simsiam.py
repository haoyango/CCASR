import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50
import copy
from math import pi, cos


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


class projection_MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=2048, out_dim=2048):
        super().__init__()
        ''' page 3 baseline setting
        Projection MLP. The projection MLP (in f) has BN ap-
        plied to each fully-connected (fc) layer, including its out- 
        put fc. Its output fc has no ReLU. The hidden fc is 2048-d. 
        This MLP has 3 layers.
        '''
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(hidden_dim)
        )
        self.num_layers = 3

    def set_layers(self, num_layers):
        self.num_layers = num_layers

    def forward(self, x):
        if self.num_layers == 3:
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
        elif self.num_layers == 2:
            x = self.layer1(x)
            x = self.layer3(x)
        else:
            raise Exception
        return x


class prediction_MLP(nn.Module):
    def __init__(self, in_dim=2048, hidden_dim=512, out_dim=2048):  # bottleneck structure
        super().__init__()
        ''' page 3 baseline setting
        Prediction MLP. The prediction MLP (h) has BN applied 
        to its hidden fc layers. Its output fc does not have BN
        (ablation in Sec. 4.4) or ReLU. This MLP has 2 layers. 
        The dimension of h?s input and output (z and p) is d = 2048, 
        and h?s hidden layer?s dimension is 512, making h a 
        bottleneck structure (ablation in supplement). 
        '''
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Linear(hidden_dim, out_dim)
        """
        Adding BN to the output of the prediction MLP h does not work
        well (Table 3d). We find that this is not about collapsing. 
        The training is unstable and the loss oscillates.
        """

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 2048),
        )

    def forward(self, x):
        return self.layer(x)


class SimSiam(nn.Module):
    def __init__(self, backbone=resnet50()):
        super().__init__()

        self.base_encoder = backbone
        self.projector = projection_MLP(backbone.output_dim)

        self.encoder = nn.Sequential(  # f encoder
            self.base_encoder,
            self.projector
        )
        self.predictor = Discriminator()
        self.feature_dim = 2048

    def forward(self, x1, x2, task_id, epoch, args):
        f, h = self.encoder, self.predictor

        z1, z2 = f(x1), f(x2)
        p1, p2 = h(z1), h(z2)
        L = D(p1, z2) / 2 + D(p2, z1) / 2

        return L

    def forward_features(self, x1, x2, task_id, epoch, args):
        z1 = self.predictor(self.encoder(x1))
        return z1

    def forward_base_features(self, images):
        embeddings = (self.base_encoder(images))
        return embeddings


class SimSiam_CCASR(nn.Module):
    def __init__(self, backbone=resnet50()):
        super().__init__()

        self.base_encoder = backbone
        self.projector = projection_MLP(backbone.output_dim)

        self.encoder = nn.Sequential(  # f encoder
            self.base_encoder,
            self.projector
        )
        self.predictor = Discriminator()

        self.ASR_Discriminator = nn.Sequential(
            nn.Linear(4096, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, 2),
        )
        self.ASR_criterion = nn.CrossEntropyLoss().cuda()

        self.feature_dim = 2048

    def forward(self, x1, x2, task_id, epoch, args):
        f, h = self.encoder, self.predictor

        z1, z2 = f(x1), f(x2)
        p1, p2 = h(z1), h(z2)
        L = D(p1, z2) / 2 + D(p2, z1) / 2

        pos = self.ASR_Discriminator(torch.cat((F.normalize(p1.detach(), dim=1), F.normalize(z2.detach(), dim=1)), dim=1))
        pos_labels = torch.zeros(pos.shape[0], dtype=torch.long).cuda()
        neg = self.ASR_Discriminator(torch.cat((F.normalize(p1.detach(), dim=1), torch.cat((F.normalize(z2.detach(), dim=1)[1:], F.normalize(z2.detach(), dim=1)[0:1]), dim=0).detach()), dim=1))
        neg_labels = torch.ones(neg.shape[0], dtype=torch.long).cuda()
        L += 0.05 * (self.ASR_criterion(pos, pos_labels) + self.ASR_criterion(neg, neg_labels))

        pos = self.ASR_Discriminator(torch.cat((F.normalize(p2.detach(), dim=1), F.normalize(z1.detach(), dim=1)), dim=1))
        pos_labels = torch.zeros(pos.shape[0], dtype=torch.long).cuda()
        neg = self.ASR_Discriminator(torch.cat((F.normalize(p2.detach(), dim=1), torch.cat((F.normalize(z1.detach(), dim=1)[1:], F.normalize(z1.detach(), dim=1)[0:1]), dim=0).detach()), dim=1))
        neg_labels = torch.ones(neg.shape[0], dtype=torch.long).cuda()
        L += 0.05 * (self.ASR_criterion(pos, pos_labels) + self.ASR_criterion(neg, neg_labels))

        return L

    def forward_features(self, x1, x2, task_id, epoch, args):
        z1 = self.predictor(self.encoder(x1))
        return z1

    def forward_base_features(self, images):
        embeddings = (self.base_encoder(images))
        return embeddings

    def forward_ASR(self, x1, x2):
        with torch.no_grad():
            f, h = self.encoder, self.predictor

            z1, z2 = f(x1), f(x2)
            p1, p2 = h(z1), h(z2)

            aug_sim = 0.5 * (
                    F.softmax(self.ASR_Discriminator(torch.cat((F.normalize(p1, dim=1), F.normalize(z2, dim=1)), dim=1)), dim=1)[:, 0] +
                    F.softmax(self.ASR_Discriminator(torch.cat((F.normalize(p2, dim=1), F.normalize(z1, dim=1)), dim=1)), dim=1)[:, 0]
            )
        return aug_sim


def shuffle(x):
    import numpy as np
    choice = np.random.choice(x.shape[0], size=x.shape[0], replace=False)
    return x[choice]

if __name__ == "__main__":
    model = SimSiam()
    model = torch.nn.DataParallel(model).cuda()
    x1 = torch.randn((128, 3, 32, 32))
    x2 = torch.randn_like(x1)

    for i in range(50):
        model.forward(x1, x2).backward()
    print("forward backwork check")

    z1 = torch.randn((200, 2560))
    z2 = torch.randn_like(z1)
    import time

    tic = time.time()
    print(D(z1, z2, version='original'))
    toc = time.time()
    print(toc - tic)
    tic = time.time()
    print(D(z1, z2, version='simplified'))
    toc = time.time()
    print(toc - tic)












