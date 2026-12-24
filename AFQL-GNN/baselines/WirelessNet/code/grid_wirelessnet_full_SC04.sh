#!/bin/bash

set -euo pipefail

cd ~/GNN-DigiTwin-Wireless
source .venv/bin/activate

DATASET="$HOME/omnet/GNN-DigiTwin-Wireless-merge"
OUTPUT="runs_wirelessnet_full/grid_SC04"

mkdir -p "$OUTPUT/logs"

run_experiment() {
    local ID=$1
    local HIDDEN=$2
    local LOSS=$3
    local LR=$4

    echo "=========================================="
    echo "Experiment: $ID"
    echo "Hidden dimension: $HIDDEN"
    echo "Loss: $LOSS"
    echo "Learning rate: $LR"
    echo "=========================================="

    python -u -m wirelessnet_full.run \
        --dataset-root "$DATASET" \
        --scenario SC04 \
        --subsample 1.0 \
        --device cuda \
        --hidden-dim "$HIDDEN" \
        --epochs 120 \
        --loss "$LOSS" \
        --lr "$LR" \
        --patience 15 \
        --output "$OUTPUT/$ID" \
        2>&1 | tee "$OUTPUT/logs/$ID.log"
}

run_experiment F02 64  mae  0.001
run_experiment F03 128 mape 0.001
run_experiment F04 128 mae  0.001
run_experiment F05 256 mae  0.0007

echo "=========================================="
echo "GRID SEARCH COMPLETED"
echo "=========================================="
