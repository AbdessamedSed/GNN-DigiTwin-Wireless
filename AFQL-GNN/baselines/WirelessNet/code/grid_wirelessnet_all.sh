#!/bin/bash

set -euo pipefail

cd ~/GNN-DigiTwin-Wireless
source .venv/bin/activate

DATASET="$HOME/omnet/GNN-DigiTwin-Wireless-merge"
OUTPUT="runs_wirelessnet_full/grid_all"

mkdir -p "$OUTPUT/logs"

run_experiment() {
    local SC=$1
    local ID=$2
    local HIDDEN=$3
    local LOSS=$4
    local LR=$5

    local DEST="$OUTPUT/$ID/$SC/throughput"

    if [[ -s "$DEST/test_metrics.json" && \
          -s "$DEST/validation_metrics.json" && \
          -s "$DEST/best.pt" ]]; then
        echo "SKIP: $SC $ID already completed"
        return
    fi

    # Reuse completed SC04 experiments
    if [[ "$SC" == "SC04" ]]; then
        local OLD=""

        case "$ID" in
            F01)
                OLD="runs_wirelessnet_full/full_seed42"
                ;;
            F02|F03|F04|F05)
                OLD="runs_wirelessnet_full/grid_SC04/$ID"
                ;;
        esac

        if [[ -n "$OLD" && \
              -s "$OLD/$SC/throughput/test_metrics.json" && \
              -s "$OLD/$SC/throughput/validation_metrics.json" && \
              -s "$OLD/$SC/throughput/best.pt" ]]; then

            mkdir -p "$OUTPUT/$ID/$SC"

            cp -a "$OLD/$SC/throughput" \
                "$OUTPUT/$ID/$SC/"

            echo "REUSED: $SC $ID"
            return
        fi
    fi

    echo "========================================"
    echo "Scenario: $SC"
    echo "Experiment: $ID"
    echo "Hidden: $HIDDEN"
    echo "Loss: $LOSS"
    echo "Learning rate: $LR"
    echo "========================================"

    python -u -m wirelessnet_full.run \
        --dataset-root "$DATASET" \
        --scenario "$SC" \
        --subsample 1.0 \
        --device cuda \
        --hidden-dim "$HIDDEN" \
        --epochs 120 \
        --loss "$LOSS" \
        --lr "$LR" \
        --patience 15 \
        --output "$OUTPUT/$ID" \
        2>&1 | tee "$OUTPUT/logs/${SC}_${ID}.log"
}

for SC in SC01 SC02 SC03 SC04 SC05 SC06 SC07
do
    run_experiment "$SC" F01 64  mape 0.001
    run_experiment "$SC" F02 64  mae  0.001
    run_experiment "$SC" F03 128 mape 0.001
    run_experiment "$SC" F04 128 mae  0.001
    run_experiment "$SC" F05 256 mae  0.0007
    run_experiment "$SC" F06 256 mae  0.001
    run_experiment "$SC" F07 512 mae  0.0007
    run_experiment "$SC" F08 512 mae  0.001
done

echo "========================================"
echo "ALL GRID SEARCH EXPERIMENTS COMPLETED"
echo "========================================"
