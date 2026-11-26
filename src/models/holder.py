"""Hölder+ / Hölder++ and their clustering versions CHölder+ / CHölder++.

The joint posterior over the shared latent z is the Hölder pooling of the unimodal posteriors,
q_H(z | X) ∝ (sum_m sqrt(q(z | x_m)))^2, i.e. a mixture of the unimodal posteriors and of the
pairwise components sqrt(q(z | x_i) q(z | x_j)), weighted via Bhattacharyya coefficients.
Hölder+ builds on MMVAE+, CHölder+ on CMVAE (mixture prior on z); the ++ versions additionally use
hierarchical inference q(w | x, z) (params.hierarchical).
"""
from itertools import combinations

import torch
import torch.distributions as dist

from utils import get_mean
from .cmvae import CMVAE
from .mmvaeplus import MMVAEPlus


class HolderPooling:
    """Hölder pooling of the shared latent, mixed into MMVAE+ or CMVAE."""

    @staticmethod
    def bhattacharyya_coefficient(mu1, logvar1, mu2, logvar2, eps=1e-12):
        """Bhattacharyya coefficient BC(q1, q2) of two diagonal Gaussians."""
        v1 = torch.exp(logvar1) + eps
        v2 = torch.exp(logvar2) + eps
        vbar = 0.5 * (v1 + v2)
        term1 = -0.125 * (((mu1 - mu2) ** 2) / (vbar + eps)).sum(-1)
        term2 = -0.5 * torch.log(vbar + eps).sum(-1)
        term3 = 0.25 * (logvar1.sum(-1) + logvar2.sum(-1))
        return torch.exp(term1 + term2 + term3)

    def _qz_params(self, qu_x):
        """Mean and scale of q(z | x_m)."""
        if self.params.hierarchical:
            return qu_x["z"].loc, qu_x["z"].scale
        _, mu_z = self.split_latents(qu_x.loc)
        _, std_z = self.split_latents(qu_x.scale)
        return mu_z, std_z

    def _build_pairwise(self, qu_xs, uss, K):
        """For each pair (i, j): z_ij ~ sqrt(q(z | x_i) q(z | x_j)) (normalised), its Bhattacharyya
        coefficient and the reconstructions of all modalities from z_ij and the private latents."""
        pairwise = {}
        for mi, mj in combinations(range(len(self.vaes)), 2):
            mu_i_z, std_i_z = self._qz_params(qu_xs[mi])
            mu_j_z, std_j_z = self._qz_params(qu_xs[mj])
            vi = std_i_z.pow(2).clamp_min(1e-6)
            vj = std_j_z.pow(2).clamp_min(1e-6)

            inv_sum = 1.0 / vi + 1.0 / vj
            mu_ij = (mu_i_z / vi + mu_j_z / vj) / inv_sum
            std_ij = torch.sqrt(2.0 * (1.0 / inv_sum)).clamp_min(1e-6)
            qz_ij = dist.Normal(mu_ij, std_ij)
            z_ij = qz_ij.rsample(torch.Size([K]))
            bc_ij = self.bhattacharyya_coefficient(mu_i_z, vi.log(), mu_j_z, vj.log())

            recon = {}
            for d, vae in enumerate(self.vaes):
                if d in (mi, mj):
                    w, _ = self.split_latents(uss[d])
                else:
                    pw = vae.pw(*vae.pw_params_aux)
                    w = pw.rsample(torch.Size([z_ij.size(0), z_ij.size(1)])).squeeze(2)
                recon[d] = vae.px_u(*vae.dec(torch.cat((w, z_ij), dim=-1)))

            pairwise[(mi, mj)] = {"z_ij": z_ij, "q_ij": qz_ij, "bc_ij": bc_ij, "recon": recon}
        return pairwise

    def forward(self, x, K=1):
        qu_xs, px_us, uss = super().forward(x, K)
        return qu_xs, px_us, uss, self._build_pairwise(qu_xs, uss, K)

    def self_and_cross_modal_generation_forward(self, x, K=1):
        qu_xs, px_us, uss = super().self_and_cross_modal_generation_forward(x, K)
        return qu_xs, px_us, uss, self._build_pairwise(qu_xs, uss, K)

    def self_and_cross_modal_generation(self, data):
        with torch.no_grad():
            _, px_us, _, _ = self.self_and_cross_modal_generation_forward(data)
            return [[get_mean(px_u) for px_u in r] for r in px_us]


class HolderPlus(HolderPooling, MMVAEPlus):
    """Hölder+ (Hölder++ with params.hierarchical)."""


class CHolderPlus(HolderPooling, CMVAE):
    """CHölder+ (CHölder++ with params.hierarchical)."""
