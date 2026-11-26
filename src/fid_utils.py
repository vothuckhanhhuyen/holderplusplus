"""FID of generated CUBICC images (image modality only)."""
import glob
import os
import shutil

import numpy as np
import torch
from torchvision.utils import save_image

from fid.fid_score import calculate_frechet_distance, get_activations
from fid.inception import InceptionV3
from utils import unpack_data

# Image folders: real test images, unconditional generations, and image generations from
# images (m0) and from captions (m1).
FOLDERS = {"real": "test/m0", "random": "random/m0", "m0": "m0/m0", "m1": "m1/m0"}


def save_fid_images(model, loader, fid_dir, num_samples, device):
    """Save real images and generated images (unconditional and conditional) as PNGs."""
    for folder in FOLDERS.values():
        path = os.path.join(fid_dir, folder)
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)
    with torch.no_grad():
        for tranche in range(num_samples // 100):
            images = model.generate_unconditional(100)[0].cpu()
            for j in range(images.size(0)):
                save_image(images[j], os.path.join(fid_dir, FOLDERS["random"], "{}_{}.png".format(tranche, j)))
        total = 0
        for i, batch in enumerate(loader):
            data, _ = unpack_data(batch, device)
            if total < num_samples:
                recons = model.self_and_cross_modal_generation(data)
                for source in range(len(recons)):
                    images = recons[source][0].squeeze(0).cpu()
                    for j in range(images.size(0)):
                        save_image(images[j], os.path.join(fid_dir, FOLDERS["m{}".format(source)],
                                                           "{}_{}.png".format(j, i)))
                real = data[0].cpu()
                for j in range(real.size(0)):
                    save_image(real[j], os.path.join(fid_dir, FOLDERS["real"], "{}_{}.png".format(j, i)))
                total += data[0].size(0)


def _activations(model, folder, device, batch_size=128, dims=2048):
    files = glob.glob(os.path.join(folder, "*.png"))
    return get_activations(files, model, device, batch_size, dims, verbose=False)


def calculate_fid(feats_real, feats_gen):
    mu_real, sigma_real = np.mean(feats_real, axis=0), np.cov(feats_real, rowvar=False)
    mu_gen, sigma_gen = np.mean(feats_gen, axis=0), np.cov(feats_gen, rowvar=False)
    return calculate_frechet_distance(mu_real, sigma_real, mu_gen, sigma_gen)


def compute_fids(model, loader, fid_dir, inception_path, device, num_samples=10000):
    """FID of unconditional ('random') and conditional ('m0': from images, 'm1': from captions)
    image generations against the real images of `loader`."""
    save_fid_images(model, loader, fid_dir, num_samples, device)
    with torch.no_grad():
        inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]], path_state_dict=inception_path).to(device)
        feats_real = _activations(inception, os.path.join(fid_dir, FOLDERS["real"]), device)
        fids = {key: calculate_fid(feats_real, _activations(inception, os.path.join(fid_dir, FOLDERS[key]), device))
                for key in ("random", "m0", "m1")}
    shutil.rmtree(fid_dir)
    return fids
