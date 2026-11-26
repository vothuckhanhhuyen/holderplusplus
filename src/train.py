"""Train a model on CUBICC (see models.MODELS)."""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch
import wandb
from torch.utils.data import DataLoader

import models
import objectives
from dataset import CUBICCDataset
from fid_utils import compute_fids
from utils import Logger, Timer, cross_generation_grid, unconditional_grid, unpack_data

NUM_FID_SAMPLES = 10000
PRINT_EVERY = 50  # iterations between loss prints

# Every VAL_EVERY / FID_EVERY epochs: validation loss and generations / FID (in eval mode, on the
# validation split); a checkpoint every SAVE_EVERY epochs and at the end.
VAL_EVERY = 10
FID_EVERY = 10
SAVE_EVERY = 20


def build_parser():
    parser = argparse.ArgumentParser(description="Train a model on CUBICC.")
    parser.add_argument("--model", required=True, choices=list(models.MODELS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0, help="weight of the KL terms")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-samples", type=int, default=10, help="importance samples K per datapoint")
    parser.add_argument("--latent-dim-w", type=int, default=32, help="size of the private latents w")
    parser.add_argument("--latent-dim-z", type=int, default=64, help="size of the shared latent z")
    parser.add_argument("--num-clusters", type=int, default=35, help="components of the mixture prior on z")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--inception-path", default="data/pt_inception-2015-12-05-6726825d.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def run_name(args):
    return "beta{}_seed{}".format(args.beta, args.seed)


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    dataset = CUBICCDataset(args.data_dir)
    train_loader = DataLoader(dataset.split("train"), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(dataset.split("val"), batch_size=args.batch_size, shuffle=True)
    model = models.build_model(args).to(device)

    run_dir = os.path.join(args.output_dir, args.model, run_name(args))
    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)
    sys.stdout = Logger(os.path.join(run_dir, "run.log"))
    print("Run:", run_dir)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    wandb.init(project="holderplusplus-cubicc", name="{}_{}".format(args.model, run_name(args)), config=args)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, amsgrad=True)
    objective = objectives.holder_dreg if models.uses_holder_pooling(args.model) else objectives.moe_dreg

    def train(epoch):
        model.train()
        total_loss = 0
        for i, batch in enumerate(train_loader):
            data, _ = unpack_data(batch, device)
            optimizer.zero_grad()
            loss = -objective(model, data, K=args.num_samples)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            if i % PRINT_EVERY == 0:
                print("iteration {:04d}: loss: {:6.3f}".format(i, loss.item() / args.batch_size))
        epoch_loss = total_loss / len(train_loader.dataset)
        wandb.log({"Loss/train": epoch_loss}, step=epoch)
        print("====> Epoch: {:03d} Train loss: {:.4f}".format(epoch, epoch_loss))

    def validate(epoch):
        model.eval()
        total_loss = 0
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                data, _ = unpack_data(batch, device)
                total_loss += -objective(model, data, K=args.num_samples).item()
                if i == 0:
                    grids = cross_generation_grid(model, data)
                    for r in range(len(grids)):
                        for o in range(len(grids)):
                            wandb.log({"Cross_Generation/m{}/m{}".format(r, o): wandb.Image(grids[r][o])}, step=epoch)
        epoch_loss = total_loss / len(val_loader.dataset)
        wandb.log({"Loss/val": epoch_loss}, step=epoch)
        print("====>   Validation loss: {:.4f}".format(epoch_loss))

    with Timer(args.model):
        for epoch in range(1, args.epochs + 1):
            train(epoch)
            if epoch % VAL_EVERY == 0:
                validate(epoch)
                for m, grid in enumerate(unconditional_grid(model)):
                    wandb.log({"Generations/m{}".format(m): wandb.Image(grid)}, step=epoch)
            if epoch % FID_EVERY == 0:
                model.eval()
                fids = compute_fids(model, val_loader, os.path.join(run_dir, "fid_tmp"), args.inception_path,
                                    device, NUM_FID_SAMPLES)
                wandb.log({{"random": "FID/Random/m0", "m0": "FID/m0/m0", "m1": "FID/m1/m0"}[k]: v
                           for k, v in fids.items()}, step=epoch)
            if epoch % SAVE_EVERY == 0 or epoch == args.epochs:
                torch.save(model.state_dict(), os.path.join(run_dir, "checkpoint_epoch{}.pt".format(epoch)))


if __name__ == "__main__":
    main()
