#!/bin/bash
# Clustering and disentanglement metrics of the runs trained by scripts/train.sh.
# Run from the repo root. Usage: bash scripts/evaluate.sh <model>
set -e
MODEL=$1
SEEDS="0 1 2 3 4 5 6 7 8 9"

for seed in $SEEDS; do
  python src/evaluate.py --run-dir "outputs/$MODEL/beta1.0_seed$seed"
done
