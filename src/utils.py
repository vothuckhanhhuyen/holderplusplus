"""Shared helpers: logging, tensor utilities and the image grids logged to W&B."""
import math
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import make_grid

ETA = 1e-20  # numerical stability constant


class Logger:
    """Write stdout to both the console and a log file."""

    def __init__(self, filename, mode="a"):
        self.terminal = sys.stdout
        self.log = open(filename, mode)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.begin = time.time()
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.begin
        print("====> [{}] Time: {:7.3f}s or {}".format(
            self.name, elapsed, time.strftime("%H:%M:%S", time.gmtime(elapsed))))


def unpack_data(batch, device):
    """((image, caption), label) batch -> ([image, caption] on device, label on device)."""
    data, labels = batch
    return [d.to(device) for d in data], labels.to(device)


def get_mean(d, K=100):
    """Mean of a distribution, estimated from K samples if not available in closed form."""
    try:
        return d.mean
    except NotImplementedError:
        return d.rsample(torch.Size([K])).mean(0)


def log_mean_exp(value, dim=0, keepdim=False):
    return torch.logsumexp(value, dim, keepdim=keepdim) - math.log(value.size(dim))


def plot_text_as_image_tensor(sentences, pixel_width=64, pixel_height=384, font_size=7):
    """Render each sentence (one word per line) as an image tensor of shape (3, pixel_height, pixel_width)."""
    imgs = []
    px = 1 / plt.rcParams["figure.dpi"]  # pixel in inches
    for sentence in sentences:
        fig = plt.figure(figsize=(pixel_width * px, pixel_height * px))
        words = [word for word in sentence.split() if word != "<eos>"]
        plt.text(x=1, y=0.5, s="\n".join(words), fontsize=font_size,
                 verticalalignment="center_baseline", horizontalalignment="right")
        plt.axis("off")
        fig.canvas.draw()
        image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        imgs.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255)
        plt.close(fig)
    return torch.stack(imgs, dim=0)


def captions_to_image(model, captions):
    """One-hot captions (B, L, V) -> rendered caption images (B, 3, 384, 64)."""
    return plot_text_as_image_tensor(model.to_words(captions))


def cross_generation_grid(model, data, num=10, repeats=10):
    """Self- and cross-modal generations for the first `num` inputs.

    Returns grids[source][target]: the inputs on top, followed by `repeats` generations
    (only the first 3 for caption targets).
    """
    num_mods = len(data)
    generations = [[[] for _ in range(num_mods)] for _ in range(num_mods)]
    for i in range(repeats):
        recons = model.self_and_cross_modal_generation([d[:num] for d in data])
        for r in range(num_mods):
            for o in range(num_mods):
                if o == 0:
                    generations[r][o].append(recons[r][o].squeeze(0).cpu())
                elif i < 3:
                    generations[r][o].append(captions_to_image(model, recons[r][o].squeeze(0).cpu()))
    grids = [[None] * num_mods for _ in range(num_mods)]
    for r in range(num_mods):
        inputs = captions_to_image(model, data[r][:num]).cpu() if r == 1 else data[r][:num].cpu()
        for o in range(num_mods):
            grids[r][o] = make_grid(torch.cat([inputs] + generations[r][o], dim=2), nrow=num)
    return grids


def unconditional_grid(model, N=100):
    """Unconditional generations, one grid per modality."""
    samples = model.generate_unconditional(N)
    nrow = int(math.sqrt(N))
    return [make_grid(samples[0].cpu(), nrow=nrow),
            make_grid(captions_to_image(model, samples[1].cpu()), nrow=nrow)]
