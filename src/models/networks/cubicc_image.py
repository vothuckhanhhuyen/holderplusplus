"""ResNet encoder/decoder for CUBICC images (3 x 64 x 64)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from utils import ETA

S0 = 2  # spatial size of the innermost feature map
NF = 64  # number of filters
NF_MAX = 256  # maximum number of filters
IMG_SIZE = 64


def actvn(x):
    return F.leaky_relu(x, 2e-1)


class ResnetBlock(nn.Module):
    def __init__(self, fin, fout, fhidden=None, is_bias=True):
        super().__init__()
        self.learned_shortcut = fin != fout
        fhidden = min(fin, fout) if fhidden is None else fhidden
        self.conv_0 = nn.Conv2d(fin, fhidden, 3, stride=1, padding=1)
        self.conv_1 = nn.Conv2d(fhidden, fout, 3, stride=1, padding=1, bias=is_bias)
        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(fin, fout, 1, stride=1, padding=0, bias=False)

    def forward(self, x):
        x_s = self.conv_s(x) if self.learned_shortcut else x
        dx = self.conv_0(actvn(x))
        dx = self.conv_1(actvn(dx))
        return x_s + 0.1 * dx


class ImageEncoder(nn.Module):
    """q(w, z | x) with separate ResNets for the private latent w and the shared latent z.

    With `hierarchical=True` it also provides q(w | x, z) (hierarchical inference, Hölder++).
    """

    def __init__(self, latent_dim_w, latent_dim_z, hierarchical=False):
        super().__init__()
        nlayers = int(np.log2(IMG_SIZE / S0))
        self.nf0 = min(NF_MAX, NF * 2 ** nlayers)
        self.feat_dim = self.nf0 * S0 * S0

        blocks_w = [ResnetBlock(NF, NF)]
        blocks_z = [ResnetBlock(NF, NF)]
        for i in range(nlayers):
            nf0 = min(NF * 2 ** i, NF_MAX)
            nf1 = min(NF * 2 ** (i + 1), NF_MAX)
            blocks_w += [nn.AvgPool2d(3, stride=2, padding=1), ResnetBlock(nf0, nf1)]
            blocks_z += [nn.AvgPool2d(3, stride=2, padding=1), ResnetBlock(nf0, nf1)]

        self.conv_img_w = nn.Conv2d(3, NF, 3, padding=1)
        self.resnet_w = nn.Sequential(*blocks_w)
        self.fc_mu_w = nn.Linear(self.feat_dim, latent_dim_w)
        self.fc_lv_w = nn.Linear(self.feat_dim, latent_dim_w)

        if hierarchical:
            self.hier_enc = nn.Sequential(nn.Linear(self.feat_dim + latent_dim_z, self.feat_dim), nn.ReLU(True))
            self.hier_fc_mu = nn.Linear(self.feat_dim, latent_dim_w)
            self.hier_fc_lv = nn.Linear(self.feat_dim, latent_dim_w)

        self.conv_img_z = nn.Conv2d(3, NF, 3, padding=1)
        self.resnet_z = nn.Sequential(*blocks_z)
        self.fc_mu_z = nn.Linear(self.feat_dim, latent_dim_z)
        self.fc_lv_z = nn.Linear(self.feat_dim, latent_dim_z)

    def _features_w(self, x):
        return self.resnet_w(self.conv_img_w(x)).view(x.size(0), self.feat_dim)

    def forward(self, x):
        """Returns the mean and scale of q(u | x), u = [w, z]."""
        h_w, h_z = self.conv_img_w(x), self.conv_img_z(x)
        h_w = self.resnet_w(h_w).view(x.size(0), self.feat_dim)
        h_z = self.resnet_z(h_z).view(x.size(0), self.feat_dim)
        lv_w, mu_w = self.fc_lv_w(h_w), self.fc_mu_w(h_w)
        lv_z, mu_z = self.fc_lv_z(h_z), self.fc_mu_z(h_z)
        return torch.cat((mu_w, mu_z), dim=-1), torch.cat((F.softplus(lv_w) + ETA, F.softplus(lv_z) + ETA), dim=-1)

    def forward_hierarchical(self, x, z):
        """Mean and scale of q(w | x, z) for z of shape (K, B, latent_dim_z)."""
        h_w = self._features_w(x)
        k, b, dim_z = z.size()
        h_w = h_w.unsqueeze(0).expand(k, b, self.feat_dim).reshape(k * b, self.feat_dim)
        h = self.hier_enc(torch.cat((h_w, z.reshape(k * b, dim_z)), dim=-1))
        mu = self.hier_fc_mu(h).view(k, b, -1)
        lv = self.hier_fc_lv(h).view(k, b, -1)
        return mu, F.softplus(lv) + ETA


class ImageDecoder(nn.Module):
    """p(x | u): mean of the image likelihood (fixed scale 0.01)."""

    def __init__(self, latent_dim):
        super().__init__()
        nlayers = int(np.log2(IMG_SIZE / S0))
        self.nf0 = min(NF_MAX, NF * 2 ** nlayers)
        self.fc = nn.Linear(latent_dim, self.nf0 * S0 * S0)
        blocks = []
        for i in range(nlayers):
            nf0 = min(NF * 2 ** (nlayers - i), NF_MAX)
            nf1 = min(NF * 2 ** (nlayers - i - 1), NF_MAX)
            blocks += [ResnetBlock(nf0, nf1), nn.Upsample(scale_factor=2)]
        blocks += [ResnetBlock(NF, NF)]
        self.resnet = nn.Sequential(*blocks)
        self.conv_img = nn.Conv2d(NF, 3, 3, padding=1)

    def forward(self, u):
        out = self.fc(u).view(-1, self.nf0, S0, S0)
        out = self.conv_img(actvn(self.resnet(out)))
        out = out.view(*u.size()[:2], *out.size()[1:])
        return out, torch.tensor(0.01).to(u.device)
