#!/usr/bin/env bash
set -euo pipefail

# Run this file from ~/GNN-DigiTwin-Wireless after copying htnet_adapted/ there.
PROJECT_DIR="${PROJECT_DIR:-$HOME/GNN-DigiTwin-Wireless}"
DATASET_DIR="${DATASET_DIR:-$HOME/omnet/GNN-DigiTwin-Wireless-merge}"
cd "$PROJECT_DIR"
source .venv/bin/activate

python -m htnet_adapted.sanity_check --device cuda

python -m htnet_adapted.preprocessing \
  --dataset-root "$DATASET_DIR" \
  --cache-root htnet_cache \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --sample-period 0.5 --min-time 0.6 --max-time 119.1

python -m htnet_adapted.run \
  --cache-root htnet_cache --scenario SC01 \
  --output runs_htnet_full/pilot/SC01/H00_original_anchor \
  --protocol snapshot --sequence-length 1 \
  --hidden 128 --layers 2 --heads 1 --lstm-layers 2 \
  --dropout 0 --lr 0.001 --loss rmse \
  --epochs 20 --patience 7 --batch-size 32 --device cuda

mkdir -p runs_htnet_full/grid_all
python -m htnet_adapted.grid \
  --cache-root htnet_cache \
  --output-root runs_htnet_full/grid_all \
  --protocol snapshot --sequence-length 1 \
  --scenarios SC01 SC02 SC03 SC04 SC05 SC06 SC07 \
  --epochs 150 --patience 25 --batch-size 32 --num-workers 4 \
  2>&1 | tee runs_htnet_full/grid_all/grid.log

python -m htnet_adapted.summarize --root runs_htnet_full/grid_all
