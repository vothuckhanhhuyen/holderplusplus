from numpy import prod

from .cmvae import CMVAE
from .cubicc import CUBICCCaptionVAE, CUBICCImageVAE
from .holder import CHolderPlus, HolderPlus, HolderPooling
from .mmvaeplus import MMVAEPlus

# name -> (class, hierarchical inference). The "++" models add hierarchical inference q(w | x, z).
MODELS = {
    "mmvae_plus": (MMVAEPlus, False),  # MMVAE+
    "mmvae_plusplus": (MMVAEPlus, True),  # MMVAE++
    "holder_plus": (HolderPlus, False),  # Hölder+
    "holder_plusplus": (HolderPlus, True),  # Hölder++
    "cmvae": (CMVAE, False),  # CMVAE
    "cmvae_plusplus": (CMVAE, True),  # CMVAE++
    "cholder_plus": (CHolderPlus, False),  # CHölder+
    "cholder_plusplus": (CHolderPlus, True),  # CHölder++
}
TEXT_LLIK_SCALING = 5.0


def build_model(params):
    """Build the CUBICC (image, caption) model named by params.model."""
    model_cls, params.hierarchical = MODELS[params.model]
    model = model_cls(params, CUBICCImageVAE, CUBICCCaptionVAE)
    model.vaes[0].llik_scaling = model.vaes[1].max_sent_len / prod(model.vaes[0].data_size)
    model.vaes[1].llik_scaling = TEXT_LLIK_SCALING
    return model


def uses_holder_pooling(model_name):
    return issubclass(MODELS[model_name][0], HolderPooling)
