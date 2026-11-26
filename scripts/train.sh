#!/bin/bash
# Train a model on CUBICC for seeds 0-9; the defaults of src/train.py are the paper's settings.
# Run from the repo root. Usage: bash scripts/train.sh <model>
set -e
MODEL=$1
SEEDS="0 1 2 3 4 5 6 7 8 9"

for seed in $SEEDS; do
  python src/train.py --model "$MODEL" --seed "$seed"
done
