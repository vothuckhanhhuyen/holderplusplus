"""CUBICC dataset: (image, caption) pairs labelled with one of eight bird species."""
import os

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class CUBICCDataset(Dataset):

    def __init__(self, data_dir):
        root = os.path.join(data_dir, "CUBICC")
        self.images = torch.load(os.path.join(root, "images.pt"))
        self.captions = torch.load(os.path.join(root, "captions.pt"))
        self.labels = torch.load(os.path.join(root, "labels.pt"))
        self.splits = {
            "train": np.load(os.path.join(root, "train_split.npy")),
            "val": np.load(os.path.join(root, "validation_split.npy")),
            "test": np.load(os.path.join(root, "test_split.npy")),
        }

    def split(self, name):
        """Subset for `name` in {'train', 'val', 'test'}."""
        return Subset(self, self.splits[name])

    def __getitem__(self, idx):
        return (self.images[idx], self.captions[idx]), self.labels[idx]

    def __len__(self):
        return len(self.labels)
