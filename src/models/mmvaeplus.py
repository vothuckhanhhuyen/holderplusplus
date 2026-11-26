"""MMVAE+ (Palumbo et al., 2023): mixture-of-experts multimodal VAE with a shared latent z (Gaussian
prior) and private (modality-specific) latents w."""
import torch
import torch.distributions as dist
import torch.nn.functional as F
from torch import nn

from utils import ETA, get_mean


class MMVAEPlus(nn.Module):

    def __init__(self, params, *vaes):
        super().__init__()
        self.pz = dist.Normal  # prior p(z)
        self.pw = dist.Normal  # prior p(w)
        self.vaes = nn.ModuleList([vae(params) for vae in vaes])
        self.params = params
        self._init_priors()

    def _init_priors(self):
        dim_z, dim_w = self.params.latent_dim_z, self.params.latent_dim_w
        self._pz_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_z), requires_grad=False),  # mean
            nn.Parameter(torch.zeros(1, dim_z), requires_grad=False),  # scale (pre-softplus)
        ])
        self._pw_params = nn.ParameterList([
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),
            nn.Parameter(torch.zeros(1, dim_w), requires_grad=False),
        ])

    def pz_params(self):
        """Parameters of p(z)."""
        return self._pz_params[0], F.softplus(self._pz_params[1]) + ETA

    def pw_params(self):
        """Parameters of p(w)."""
        return self._pw_params[0], F.softplus(self._pw_params[1]) + ETA

    def log_prior_z(self, zs):
        """log p(z) for z samples of shape (K, B, latent_dim_z)."""
        return self.pz(*self.pz_params()).log_prob(zs).sum(-1)

    def split_latents(self, u):
        """u = [w, z] -> (w, z)."""
        return torch.split(u, [self.params.latent_dim_w, self.params.latent_dim_z], dim=-1)

    def _encode(self, x, K):
        """Encode each modality and reconstruct it from its own latents.

        Returns qu_xs (q(u | x_m), or {"z": q(z | x_m), "w": q(w | x_m, z)} with hierarchical
        inference), the reconstruction matrix px_us (only the diagonal filled) and the latents uss.
        """
        num_mods = len(self.vaes)
        qu_xs, uss = [], []
        px_us = [[None for _ in range(num_mods)] for _ in range(num_mods)]
        for m, vae in enumerate(self.vaes):
            if not self.params.hierarchical:
                qu_x, px_u, us = vae(x[m], K=K)
                qu_xs.append(qu_x)
            else:
                # Hierarchical inference: z ~ q(z | x_m), then w ~ q(w | x_m, z).
                vae._qu_x_params = vae.enc(x[m])
                mean, scale = vae._qu_x_params
                _, qz_mean = self.split_latents(mean)
                _, qz_scale = self.split_latents(scale)
                qz_x = vae.qu_x(qz_mean, qz_scale)
                z = qz_x.rsample(torch.Size([K]))
                qw_x = vae.qu_x(*vae.enc.forward_hierarchical(x[m], z))
                w = qw_x.rsample()
                us = torch.cat((w, z), dim=-1)
                px_u = vae.px_u(*vae.dec(us))
                qu_xs.append({"z": qz_x, "w": qw_x})
            uss.append(us)
            px_us[m][m] = px_u
        return qu_xs, px_us, uss

    def _cross_reconstruct(self, uss, px_us):
        """Training: decode z from modality e with w ~ r_d(w) (learnable-scale prior of modality d)."""
        for e, us in enumerate(uss):
            for d, vae in enumerate(self.vaes):
                if e != d:
                    _, z_e = self.split_latents(us)
                    w = vae.pw(*vae.pw_params_aux).rsample(torch.Size([us.size(0), us.size(1)])).squeeze(2)
                    px_us[e][d] = vae.px_u(*vae.dec(torch.cat((w, z_e), dim=-1)))

    def _cross_reconstruct_test(self, uss, px_us):
        """Test time: decode z from modality e with w ~ p(w)."""
        for e, us in enumerate(uss):
            _, z_e = self.split_latents(us)
            for d, vae in enumerate(self.vaes):
                w = self.pw(*self.pw_params()).rsample(torch.Size([us.size(0), us.size(1)])).squeeze(2)
                if e != d:
                    px_us[e][d] = vae.px_u(*vae.dec(torch.cat((w, z_e), dim=-1)))

    def forward(self, x, K=1):
        """Training forward pass.

        Returns qu_xs, px_us (px_us[m][n]: reconstruction of modality n from modality m) and
        uss (uss[m]: K latent samples [w, z] inferred from modality m).
        """
        qu_xs, px_us, uss = self._encode(x, K)
        self._cross_reconstruct(uss, px_us)
        return qu_xs, px_us, uss

    def self_and_cross_modal_generation_forward(self, x, K=1):
        """Test-time version of `forward`."""
        qu_xs, px_us, uss = self._encode(x, K)
        self._cross_reconstruct_test(uss, px_us)
        return qu_xs, px_us, uss

    def self_and_cross_modal_generation(self, data):
        """Means of the test-time self- and cross-modal reconstructions."""
        with torch.no_grad():
            px_us = self.self_and_cross_modal_generation_forward(data)[1]
            return [[get_mean(px_u) for px_u in r] for r in px_us]

    def generate_unconditional(self, N):
        """N unconditional samples per modality: z ~ p(z), w ~ p(w)."""
        with torch.no_grad():
            z = self.pz(*self.pz_params()).rsample(torch.Size([N]))
            data = []
            for vae in self.vaes:
                w = self.pw(*self.pw_params()).rsample([z.size(0)])
                px_u = vae.px_u(*vae.dec(torch.cat((w, z), dim=-1)))
                data.append(px_u.mean.view(-1, *px_u.mean.size()[2:]))
        return data

    def to_words(self, captions):
        return self.vaes[1].to_words(captions)

    # Evaluation interface (see evaluate.py)

    def infer_latents(self, data, mod=None):
        """Sampled (w, z) from modality `mod`, or a list over all modalities if mod is None
        (one forward pass in both cases)."""
        latents = [self.split_latents(us[0]) for us in self(data, K=1)[2]]
        return latents if mod is None else latents[mod]

    def sample_prior_w(self, num_samples, batch_size):
        w = self.pw(*self.pw_params()).rsample(torch.Size([num_samples, batch_size]))
        return w.reshape(num_samples, batch_size, self.params.latent_dim_w)

    def sample_prior_z(self, num_samples, batch_size):
        return self.pz(*self.pz_params()).rsample(torch.Size([num_samples, batch_size])).squeeze(2)

    def decode_image(self, w, z):
        vae = self.vaes[0]
        return get_mean(vae.px_u(*vae.dec(torch.cat((w, z), dim=-1))))
