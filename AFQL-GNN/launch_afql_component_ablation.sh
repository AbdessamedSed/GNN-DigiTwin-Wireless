#!/usr/bin/env bash

set -euo pipefail

cd "$HOME/GNN-DigiTwin-Wireless"
source .venv/bin/activate

DATASET="$HOME/omnet/GNN-DigiTwin-Wireless-merge"
OUTPUT="runs_afql_components"

mkdir -p "$OUTPUT/logs"

for VARIANT in A01 A02 A03 A04
do

    echo "=========================================="
    echo "STARTING $VARIANT"
    echo "=========================================="

    python -u -m afql_component_ablation.run \
        --architecture AFQL-Lite-no-delay \
        --variant "$VARIANT" \
        --dataset-root "$DATASET" \
        --reference-grid AFQL_LITE_FINAL/selected \
        --scenario all \
        --subsample 1.0 \
        --device cuda \
        --seed 42 \
        --hidden-dim 52 \
        --loss mae \
        --lr .001 \
        --epochs 120 \
        --patience 15 \
        --output "$OUTPUT/$VARIANT" \
        --skip-completed \
        2>&1 | tee "$OUTPUT/logs/$VARIANT.log"

done

echo "ALL COMPONENT ABLATIONS COMPLETED"
