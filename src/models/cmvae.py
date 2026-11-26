"""CMVAE (Palumbo et al., 2024): MMVAE+ with a Gaussian-mixture prior p(z | c) p(c) on the shared
latent z for clustering."""
import torch
import torch.distributions as dist
import torch.nn.functional as F
from torch import nn

from utils import ETA
from .mmvaeplus import MMVAEPlus


class CMVAE(MMVAEPlus):

    def _init_priors(self):
        num_clusters = self.params.num_clusters
        dim_z, dim_w = self.params.latent_dim_z, self.params.latent_dim_w
        self._pc_params = nn.ParameterList([nn.Parameter(torch.zeros(1, num_clusters), requires_grad=True)])
        self._pz_params_m = nn.ParameterList([
            nn.Parameter((2 * torch.rand(1, dim_z) - 1) / 2, requires_grad=True) for _ in range(num_clusters)
        ])
        self._pz_params_lv = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_z), requires_grad=False) for _ in range(num_clusters)
        ])
        self._pw_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),  # mean
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),  # scale (pre-softplus)
        ])

    def pz_params(self, idx):
        """Parameters of p(z | c = idx)."""
        return self._pz_params_m[idx], F.softplus(self._pz_params_lv[idx]) + ETA

    @property
    def pc_params(self):
        """Probabilities of p(c)."""
        return F.softmax(self._pc_params[0], dim=-1)

    def log_prior_z(self, zs):
        """E_{p(c | z)}[log p(z | c) + log p(c) - log p(c | z)] for z samples of shape (K, B, latent_dim_z)."""
        lpc = torch.log(self.pc_params).unsqueeze(1).repeat((1, zs.size(1), 1))
        lpz_c = torch.stack([self.pz(*self.pz_params(idx)).log_prob(zs).sum(-1)
                             for idx in range(self.params.num_clusters)], dim=-1)
        pc_z = F.softmax(lpc + lpz_c, dim=-1) + ETA
        return ((lpz_c + lpc - torch.log(pc_z)) * pc_z).sum(-1)

    def _cross_reconstruct_test(self, uss, px_us):
        """Test time: decode z from modality e with w ~ p_d(w) (fixed-scale prior of modality d)."""
        for e, us in enumerate(uss):
            for d, vae in enumerate(self.vaes):
                if e != d:
                    _, z_e = self.split_latents(us)
                    w = vae.pw(*vae.pw_params_std).rsample(torch.Size([us.size(0), us.size(1)])).squeeze(2)
                    px_us[e][d] = vae.px_u(*vae.dec(torch.cat((w, z_e), dim=-1)))

    def generate_unconditional(self, N):
        """N unconditional samples per modality: c ~ p(c), z ~ p(z | c), w ~ p(w)."""
        with torch.no_grad():
            idxs = dist.Categorical(probs=self.pc_params).sample([N])
            z = torch.cat([self.pz(*self.pz_params(idx)).rsample(torch.Size([1])) for idx in idxs], dim=0)
            data = []
            for vae in self.vaes:
                w = self.pw(*self.pw_params()).rsample([z.size(0)])
                px_u = vae.px_u(*vae.dec(torch.cat((w, z), dim=-1)))
                data.append(px_u.mean.view(-1, *px_u.mean.size()[2:]))
        return data

    def sample_prior_z(self, num_samples, batch_size):
        """z ~ sum_c p(c) p(z | c), shape (num_samples, batch_size, latent_dim_z)."""
        idxs = dist.Categorical(probs=self.pc_params.squeeze(0)).sample((num_samples, batch_size))
        return torch.stack([
            torch.stack([self.pz(*self.pz_params(int(idxs[k, b]))).rsample(torch.Size([1])).view(-1)
                         for b in range(batch_size)])
            for k in range(num_samples)
        ])
