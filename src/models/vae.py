"""Unimodal VAE over u = [w, z]: a private (modality-specific) latent w and a shared latent z."""
import torch
import torch.distributions as dist
import torch.nn.functional as F
from torch import nn

from utils import ETA


class VAE(nn.Module):

    def __init__(self, enc, dec, likelihood, params):
        super().__init__()
        self.pw = dist.Normal  # prior p(w)
        self.qu_x = dist.Normal  # posterior q(u | x)
        self.px_u = likelihood  # likelihood p(x | u)
        self.enc = enc
        self.dec = dec
        self.params = params
        self.llik_scaling = 1.0
        self._qu_x_params = None  # set in forward
        # p(w) used to sample w for cross-modal reconstruction: with a learnable scale during
        # training ("aux"), with a fixed scale at test time ("std").
        dim_w = params.latent_dim_w
        self._pw_params_aux = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),  # mean
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=True),  # scale (pre-softplus)
        ])
        self._pw_params_std = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),
        ])

    @property
    def pw_params_aux(self):
        return self._pw_params_aux[0], F.softplus(self._pw_params_aux[1]) + ETA

    @property
    def pw_params_std(self):
        return self._pw_params_std[0], F.softplus(self._pw_params_std[1]) + ETA

    @property
    def qu_x_params(self):
        if self._qu_x_params is None:
            raise NameError("qu_x params not initialised yet!")
        return self._qu_x_params

    def forward(self, x, K=1):
        """Returns q(u | x), p(x | u) and K samples u ~ q(u | x)."""
        self._qu_x_params = self.enc(x)
        qu_x = self.qu_x(*self._qu_x_params)
        us = qu_x.rsample(torch.Size([K]))
        px_u = self.px_u(*self.dec(us))
        return qu_x, px_u, us
