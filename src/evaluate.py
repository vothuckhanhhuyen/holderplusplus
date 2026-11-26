"""Evaluation of a trained CUBICC run on the test split.

Clustering (paper Table 3, Fig. 5): K-means with one cluster per species on the shared latents z
inferred from each modality and on their concatenation ("joint"); reports ACC, NMI and ARI.

Disentanglement (paper Tables 5, 6): for each modality m, latents (w, z) are inferred from x_m and
images are decoded after swapping one of them with a prior sample; a species classifier then labels
the decoded images:
  - z_content_stability: agreement of the predicted species across w ~ p(w) for a fixed z;
  - z_content_accuracy:  accuracy of the predicted species for z from x_m and w ~ p(w);
  - w_content_accuracy:  accuracy of the predicted species for w from x_m and z ~ p(z).
High z-content and low w-content scores mean the species is captured by the shared latent z.
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

import models
from dataset import CUBICCDataset
from utils import unpack_data

CLASSIFIER_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "pretrained", "cubicc_image_classifier.pt")
CLASSIFIER_EPOCHS = 10
CLASSIFIER_LR = 1e-3
CLASSIFIER_BATCH_SIZE = 64


class SpeciesClassifier(nn.Module):
    """Small CNN predicting the bird species of a CUBICC image (log-probabilities)."""

    def __init__(self, num_classes=8):
        super().__init__()
        self.encoder = nn.Sequential(  # input: 3 x 64 x 64
            nn.Conv2d(3, 10, kernel_size=4, stride=2, padding=1),  # -> 10 x 32 x 32
            nn.Dropout2d(0.5),
            nn.ReLU(),
            nn.Conv2d(10, 20, kernel_size=4, stride=2, padding=1),  # -> 20 x 16 x 16
            nn.Dropout2d(0.5),
            nn.ReLU(),
            nn.Conv2d(20, 20, kernel_size=4, stride=2, padding=1),  # -> 20 x 8 x 8
            nn.Dropout2d(0.5),
            nn.ReLU(),
            nn.Flatten(),  # -> 1280
            nn.Linear(1280, 128),
            nn.Dropout(0.5),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return F.log_softmax(self.encoder(x), dim=-1)


def build_parser():
    parser = argparse.ArgumentParser(description="Disentanglement metrics of a trained CUBICC run.")
    parser.add_argument("--run-dir", required=True, help="run directory written by train.py")
    parser.add_argument("--epoch", type=int, default=None, help="checkpoint epoch (default: last epoch)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--num-w-samples", type=int, default=10, help="w samples per datapoint")
    parser.add_argument("--num-z-samples", type=int, default=10, help="z samples per datapoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


# ----------------------------------------------------------------------------------------------
# Species classifier
# ----------------------------------------------------------------------------------------------

def classifier_accuracy(classifier, loader, device):
    classifier.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            data, labels = unpack_data(batch, device)
            correct += (classifier(data[0]).argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def train_classifier(classifier, loader, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(classifier.parameters(), lr=CLASSIFIER_LR)
    classifier.train()
    for _ in range(CLASSIFIER_EPOCHS):
        for batch in loader:
            data, labels = unpack_data(batch, device)
            optimizer.zero_grad()
            criterion(classifier(data[0]), labels.long()).backward()
            optimizer.step()


# ----------------------------------------------------------------------------------------------
# Clustering
# ----------------------------------------------------------------------------------------------

def cluster_acc(y_true, y_pred):
    """Clustering accuracy under the best one-to-one matching of clusters to labels."""
    y_true = y_true.astype(np.int64)
    num = max(y_pred.astype(int).max(), y_true.astype(int).max()) + 1
    counts = np.zeros((num, num), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        counts[int(p), int(t)] += 1
    rows, cols = linear_sum_assignment(counts.max() - counts)
    return sum(counts[r, c] for r, c in zip(rows, cols)) * 1.0 / y_pred.size


def clustering_metrics(model, loader, device):
    """ACC, NMI and ARI of K-means on sampled shared latents z, per modality ("m0", "m1") and "joint"."""
    model.eval()
    zs, labels = [[], []], []
    with torch.no_grad():
        for batch in loader:
            data, y = unpack_data(batch, device)
            labels.append(y.view(-1).cpu())
            for m, (_, z) in enumerate(model.infer_latents(data)):
                zs[m].append(z.cpu())
    labels = torch.cat(labels).numpy()
    num_clusters = len(np.unique(labels))
    representations = {"m{}".format(m): torch.cat(z).numpy() for m, z in enumerate(zs)}
    representations["joint"] = np.concatenate(list(representations.values()), axis=1)
    results = {}
    for name, z in representations.items():
        pred = KMeans(n_clusters=num_clusters, random_state=0, n_init=10).fit(z).labels_
        results[name] = {"acc": cluster_acc(labels, pred),
                         "nmi": normalized_mutual_info_score(labels, pred),
                         "ari": adjusted_rand_score(labels, pred)}
    return results


# ----------------------------------------------------------------------------------------------
# Disentanglement
# ----------------------------------------------------------------------------------------------
# Models provide infer_latents, sample_prior_w, sample_prior_z and decode_image (see src/models).

def _classify_decoded(model, classifier, w, z):
    """Species predictions (num_samples, B) for images decoded from (w, z), and the number of classes."""
    imgs = model.decode_image(w, z)
    logits = classifier(imgs.view(-1, *imgs.size()[2:]))
    return logits.argmax(dim=1).view(w.size(0), w.size(1)), logits.size(1)


def _pairwise_agreement(preds, num_classes):
    """Fraction of agreeing pairs among the num_samples predictions of each datapoint."""
    k, batch_size = preds.size()
    if k <= 1:
        return torch.ones(batch_size, device=preds.device)
    preds_t = preds.transpose(0, 1)
    counts = torch.zeros((batch_size, num_classes), device=preds.device, dtype=torch.long)
    counts.scatter_add_(1, preds_t, torch.ones_like(preds_t, dtype=torch.long))
    return (counts * (counts - 1)).sum(dim=1).float() / float(k * (k - 1))


def z_content_stability(model, classifier, loader, device, num_w_samples, mod_idx):
    model.eval()
    classifier.eval()
    agreement, total = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            data, _ = unpack_data(batch, device)
            _, z = model.infer_latents(data, mod_idx)
            w = model.sample_prior_w(num_w_samples, z.size(0))
            preds, num_classes = _classify_decoded(model, classifier, w, z.unsqueeze(0).expand(num_w_samples, -1, -1))
            agreement += _pairwise_agreement(preds, num_classes).sum().item()
            total += z.size(0)
    return agreement / max(total, 1)


def w_content_accuracy(model, classifier, loader, device, num_z_samples, mod_idx):
    model.eval()
    classifier.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            data, labels = unpack_data(batch, device)
            w, _ = model.infer_latents(data, mod_idx)
            z = model.sample_prior_z(num_z_samples, w.size(0))
            preds, _ = _classify_decoded(model, classifier, w.unsqueeze(0).expand(num_z_samples, -1, -1), z)
            correct += (preds == labels.long().unsqueeze(0)).sum().item()
            total += preds.numel()
    return correct / max(total, 1)


def z_content_accuracy(model, classifier, loader, device, num_w_samples, mod_idx):
    model.eval()
    classifier.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in loader:
            data, labels = unpack_data(batch, device)
            _, z = model.infer_latents(data, mod_idx)
            w = model.sample_prior_w(num_w_samples, z.size(0))
            preds, _ = _classify_decoded(model, classifier, w, z.unsqueeze(0).expand(num_w_samples, -1, -1))
            correct += (preds == labels.long().unsqueeze(0)).sum().item()
            total += preds.numel()
    return correct / max(total, 1)


def main():
    cmds = build_parser().parse_args()
    device = torch.device(cmds.device)
    with open(os.path.join(cmds.run_dir, "args.json")) as f:
        args = argparse.Namespace(**json.load(f))
    args.data_dir = cmds.data_dir
    torch.manual_seed(args.seed)

    model = models.build_model(args).to(device)
    epoch = cmds.epoch or args.epochs
    model.load_state_dict(torch.load(os.path.join(cmds.run_dir, "checkpoint_epoch{}.pt".format(epoch)),
                                     map_location=device))

    dataset = CUBICCDataset(args.data_dir)
    loader_kwargs = {"num_workers": 2, "pin_memory": True} if device.type == "cuda" else {}
    test_loader = DataLoader(dataset.split("test"), batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    val_loader = DataLoader(dataset.split("val"), batch_size=CLASSIFIER_BATCH_SIZE, shuffle=False, **loader_kwargs)

    # The species classifier is trained once on the training images and shared across runs.
    classifier = SpeciesClassifier(num_classes=len(torch.unique(torch.as_tensor(dataset.labels)))).to(device)
    if os.path.exists(CLASSIFIER_PATH):
        classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=device))
    else:
        print("Training the species classifier ->", CLASSIFIER_PATH)
        train_loader = DataLoader(dataset.split("train"), batch_size=CLASSIFIER_BATCH_SIZE, shuffle=True,
                                  **loader_kwargs)
        train_classifier(classifier, train_loader, device)
        os.makedirs(os.path.dirname(CLASSIFIER_PATH), exist_ok=True)
        torch.save(classifier.state_dict(), CLASSIFIER_PATH)

    clustering = clustering_metrics(model, test_loader, device)

    by_modality = {}
    for m in range(2):
        by_modality["m{}".format(m)] = {
            "z_content_stability": z_content_stability(model, classifier, test_loader, device, cmds.num_w_samples, m),
            "w_content_accuracy": w_content_accuracy(model, classifier, test_loader, device, cmds.num_z_samples, m),
            "z_content_accuracy": z_content_accuracy(model, classifier, test_loader, device, cmds.num_w_samples, m),
        }
    results = {
        "model": args.model,
        "epoch": epoch,
        "num_w_samples": cmds.num_w_samples,
        "num_z_samples": cmds.num_z_samples,
        "clustering": clustering,
        "disentanglement": {"by_modality": by_modality},
        "classifier_val_accuracy": classifier_accuracy(classifier, val_loader, device),
    }
    for name in ("z_content_stability", "w_content_accuracy", "z_content_accuracy"):
        results["disentanglement"]["mean_" + name] = float(np.mean([m[name] for m in by_modality.values()]))

    out_path = os.path.join(cmds.run_dir, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("Saved metrics to", out_path)


if __name__ == "__main__":
    main()
