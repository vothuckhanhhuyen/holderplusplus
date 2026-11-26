"""Unimodal VAEs for the two CUBICC modalities: images and captions."""
import json
import os

import numpy as np
import torch
import torch.distributions as dist

from .networks.cubicc_caption import MAX_SENT_LEN, CaptionDecoder, CaptionEncoder
from .networks.cubicc_image import ImageDecoder, ImageEncoder
from .vae import VAE

EOS = 2  # index of the <eos> token


def load_vocab(data_dir):
    with open(os.path.join(data_dir, "CUBICC", "cub.vocab")) as f:
        return json.load(f)["i2w"]


def to_words(captions, i2w):
    """One-hot captions (B, L, V) -> strings, truncated after <eos> and without <pad>."""
    sentences = []
    for tokens in captions.argmax(-1).cpu().numpy().astype(int):
        if EOS in tokens:
            tokens = tokens[:np.where(tokens == EOS)[0][0] + 1]
        words = [i2w[str(t)] for t in tokens]
        sentences.append(" ".join(w for w in words if w != "<pad>"))
    return sentences


class CUBICCCaptionVAE(VAE):
    """Unimodal VAE for CUBICC captions."""

    def __init__(self, params):
        super().__init__(
            CaptionEncoder(params.latent_dim_w, params.latent_dim_z, hierarchical=params.hierarchical),
            CaptionDecoder(params.latent_dim_w, params.latent_dim_z),
            dist.OneHotCategorical,
            params,
        )
        self.max_sent_len = MAX_SENT_LEN
        self.i2w = load_vocab(params.data_dir)

    def to_words(self, captions):
        return to_words(captions, self.i2w)


class CUBICCImageVAE(VAE):
    """Unimodal VAE for CUBICC images."""

    def __init__(self, params):
        super().__init__(
            ImageEncoder(params.latent_dim_w, params.latent_dim_z, hierarchical=params.hierarchical),
            ImageDecoder(params.latent_dim_w + params.latent_dim_z),
            dist.Laplace,
            params,
        )
        self.data_size = torch.Size([3, 64, 64])
