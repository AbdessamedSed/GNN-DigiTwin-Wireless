#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/GNN-DigiTwin-Wireless"
source .venv/bin/activate

DATA="$HOME/omnet/GNN-DigiTwin-Wireless-merge"
ROOT="runs_afql_throughput_grid"

mkdir -p "$ROOT/logs"

# Reuse completed reference configuration.
if [[ ! -e "$ROOT/L05" ]]; then
    ln -s "$(realpath runs_ablation_k4/afql_lite_K4)" \
        "$ROOT/L05"
fi

# Prioritize the most challenging scenarios.
for sc in SC05 SC06 SC04 SC01 SC07 SC02 SC03; do

    while read -r tag h lr; do

        echo "========================================"
        echo "SCENARIO=$sc CONFIG=$tag HIDDEN=$h LR=$lr"
        echo "========================================"

        python -u -m ablation_k4.run \
            --architecture AFQL-Lite-no-delay \
            --dataset-root "$DATA" \
            --scenario "$sc" \
            --subsample 1.0 \
            --device cuda \
            --seed 42 \
            --hidden-dim "$h" \
            --loss mae \
            --lr "$lr" \
            --epochs 120 \
            --patience 15 \
            --output "$ROOT/$tag" \
            --skip-completed \
            2>&1 | tee -a "$ROOT/logs/${tag}_${sc}.log"

    done <<'GRID'
L01 32 .0007
L02 32 .001
L03 40 .0007
L04 40 .001
L06 48 .001
L07 52 .0007
L08 52 .001
GRID

done

echo "AFQL THROUGHPUT GRID COMPLETED"
