#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

DATASET="$(realpath "${1:?Provide dataset directory}")"
MODE="${2:-A00}"
SCENARIO="${3:-all}"

cd "$ROOT/code"

run_one() {
    local ID="$1"
    local HIDDEN="$2"
    local LR="$3"

    MODULE="ablation_k4.run"
    REF="$ROOT/code/reference_grid"

    EXTRA=()

    case "$ID" in
        A01|A02|A03|A04)
            MODULE="afql_component_ablation.run"
            REF="$ROOT/AFQL_FINAL/selected"
            EXTRA=(--variant "$ID")
            ;;
    esac

    python -u -m "$MODULE" \
        --architecture AFQL-Lite-no-delay \
        "${EXTRA[@]}" \
        --dataset-root "$DATASET" \
        --reference-grid "$REF" \
        --scenario "$SCENARIO" \
        --subsample 1.0 \
        --device cuda \
        --seed 42 \
        --hidden-dim "$HIDDEN" \
        --loss mae \
        --lr "$LR" \
        --epochs 120 \
        --patience 15 \
        --output "$ROOT/new_runs/$ID" \
        --skip-completed
}

case "$MODE" in
    A00|A01|A02|A03|A04)
        run_one "$MODE" 52 0.001
        ;;
    grid)
        I=0

        for H in 32 40 48 52
        do
            for LR in 0.0007 0.001
            do
                I=$((I+1))
                printf -v ID 'L%02d' "$I"

                run_one "$ID" "$H" "$LR"
            done
        done
        ;;
    *)
        echo "Available modes: A00 A01 A02 A03 A04 grid"
        exit 1
        ;;
esac
