"""CNN encoder/decoder for CUBICC captions (one-hot, MAX_SENT_LEN x VOCAB_SIZE)."""
import torch
import torch.nn.functional as F
from torch import nn

from utils import ETA

MAX_SENT_LEN = 32
VOCAB_SIZE = 1590
EMBEDDING_DIM = 128
F_BASE = 32


class CaptionEncoder(nn.Module):
    """q(w, z | x) with separate CNNs for the private latent w and the shared latent z.

    With `hierarchical=True` it also provides q(w | x, z) (hierarchical inference, Hölder++).
    """

    def __init__(self, latent_dim_w, latent_dim_z, hierarchical=False):
        super().__init__()
        self.feat_dim = F_BASE * 16 * 16
        self.embedding = nn.Linear(VOCAB_SIZE, EMBEDDING_DIM)
        self.enc_w = nn.Sequential(
            # 1 x 32 x 128
            nn.Conv2d(1, F_BASE, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE),
            nn.ReLU(True),
            # F_BASE x 16 x 64
            nn.Conv2d(F_BASE, F_BASE * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 2),
            nn.ReLU(True),
            # (F_BASE * 2) x 8 x 32
            nn.Conv2d(F_BASE * 2, F_BASE * 4, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 4),
            nn.ReLU(True),
        )
        self.enc_z = nn.Sequential(
            # 1 x 32 x 128
            nn.Conv2d(1, F_BASE, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE),
            nn.ReLU(True),
            # F_BASE x 16 x 64
            nn.Conv2d(F_BASE, F_BASE * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 2),
            nn.ReLU(True),
            # (F_BASE * 2) x 8 x 32
            nn.Conv2d(F_BASE * 2, F_BASE * 4, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 4),
            nn.ReLU(True),
            # (F_BASE * 4) x 4 x 16
            nn.Conv2d(F_BASE * 4, F_BASE * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 8),
            nn.ReLU(True),
            # (F_BASE * 8) x 4 x 8
            nn.Conv2d(F_BASE * 8, F_BASE * 16, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 16),
            nn.ReLU(True),
            # (F_BASE * 16) x 4 x 4
        )
        self.fc_mu_w = nn.Linear(self.feat_dim, latent_dim_w)
        self.fc_lv_w = nn.Linear(self.feat_dim, latent_dim_w)

        if hierarchical:
            self.hier_enc = nn.Sequential(nn.Linear(self.feat_dim + latent_dim_z, self.feat_dim), nn.ReLU(True))
            self.hier_fc_mu = nn.Linear(self.feat_dim, latent_dim_w)
            self.hier_fc_lv = nn.Linear(self.feat_dim, latent_dim_w)

        self.conv_mu_z = nn.Conv2d(F_BASE * 16, latent_dim_z, 4, 1, 0, bias=True)
        self.conv_lv_z = nn.Conv2d(F_BASE * 16, latent_dim_z, 4, 1, 0, bias=True)

    def _features_w(self, x_emb):
        return self.enc_w(x_emb).view(-1, self.feat_dim)

    def forward(self, x):
        """Returns the mean and scale of q(u | x), u = [w, z]."""
        x_emb = self.embedding(x).unsqueeze(1)
        h_w = self._features_w(x_emb)
        mu_w, lv_w = self.fc_mu_w(h_w), self.fc_lv_w(h_w)
        h_z = self.enc_z(x_emb)
        mu_z, lv_z = self.conv_mu_z(h_z).flatten(1), self.conv_lv_z(h_z).flatten(1)
        return torch.cat((mu_w, mu_z), dim=-1), torch.cat((F.softplus(lv_w) + ETA, F.softplus(lv_z) + ETA), dim=-1)

    def forward_hierarchical(self, x, z):
        """Mean and scale of q(w | x, z) for z of shape (K, B, latent_dim_z)."""
        h_w = self._features_w(self.embedding(x).unsqueeze(1))
        k, b, dim_z = z.size()
        h_w = h_w.unsqueeze(0).expand(k, b, self.feat_dim).reshape(k * b, self.feat_dim)
        h = self.hier_enc(torch.cat((h_w, z.reshape(k * b, dim_z)), dim=-1))
        mu = self.hier_fc_mu(h).view(k, b, -1)
        lv = self.hier_fc_lv(h).view(k, b, -1)
        return mu, F.softplus(lv) + ETA


class CaptionDecoder(nn.Module):
    """p(x | u): per-token probabilities of the one-hot caption likelihood."""

    def __init__(self, latent_dim_w, latent_dim_z):
        super().__init__()
        self.latent_dim_w = latent_dim_w
        self.latent_dim_z = latent_dim_z
        self.dec_w = nn.Sequential(
            nn.ConvTranspose2d(latent_dim_w, F_BASE * 16, 4, 1, 0, bias=True),
            nn.BatchNorm2d(F_BASE * 16),
            nn.ReLU(True),
            # (F_BASE * 16) x 4 x 4
            nn.ConvTranspose2d(F_BASE * 16, F_BASE * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 8),
            nn.ReLU(True),
            # (F_BASE * 8) x 4 x 8
            nn.ConvTranspose2d(F_BASE * 8, F_BASE * 4, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 4),
            nn.ReLU(True),
        )
        self.dec_z = nn.Sequential(
            nn.ConvTranspose2d(latent_dim_z, F_BASE * 16, 4, 1, 0, bias=True),
            nn.BatchNorm2d(F_BASE * 16),
            nn.ReLU(True),
            # (F_BASE * 16) x 4 x 4
            nn.ConvTranspose2d(F_BASE * 16, F_BASE * 8, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 8),
            nn.ReLU(True),
            # (F_BASE * 8) x 4 x 8
            nn.ConvTranspose2d(F_BASE * 8, F_BASE * 8, 3, 1, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(F_BASE * 8, F_BASE * 4, (1, 4), (1, 2), (0, 1), bias=True),
            nn.BatchNorm2d(F_BASE * 4),
            nn.ReLU(True),
        )
        self.dec_h = nn.Sequential(
            nn.ConvTranspose2d(F_BASE * 8, F_BASE * 4, 3, 1, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 4),
            nn.ReLU(True),
            # (F_BASE * 4) x 8 x 32
            nn.ConvTranspose2d(F_BASE * 4, F_BASE * 2, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE * 2),
            nn.ReLU(True),
            # (F_BASE * 2) x 16 x 64
            nn.ConvTranspose2d(F_BASE * 2, F_BASE, 4, 2, 1, bias=True),
            nn.BatchNorm2d(F_BASE),
            nn.ReLU(True),
            # F_BASE x 32 x 128
            nn.ConvTranspose2d(F_BASE, 1, 4, 2, 1, bias=True),
            nn.ReLU(True),
        )
        self.to_vocab = nn.Linear(EMBEDDING_DIM, VOCAB_SIZE)  # inverts the embedding up to one-hotness

    def forward(self, u):
        w, z = torch.split(u, [self.latent_dim_w, self.latent_dim_z], dim=-1)
        z = z.unsqueeze(-1).unsqueeze(-1)
        w = w.unsqueeze(-1).unsqueeze(-1)
        h = torch.cat((self.dec_w(w.view(-1, *w.size()[-3:])), self.dec_z(z.view(-1, *z.size()[-3:]))), dim=1)
        out = self.dec_h(h).view(*z.size()[:-3], -1).view(-1, EMBEDDING_DIM)
        return [F.softmax(self.to_vocab(out).view(*z.size()[:-3], MAX_SENT_LEN, VOCAB_SIZE), dim=-1)]
