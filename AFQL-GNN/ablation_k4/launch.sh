#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/GNN-DigiTwin-Wireless"
source .venv/bin/activate
DATA="$HOME/omnet/GNN-DigiTwin-Wireless-merge"
ROOT="runs_ablation_k4"
mkdir -p "$ROOT/logs"
run_one() {
  local arch=$1 sc=$2 h=$3 loss=$4 lr=$5 tag=$6
  local dest="$ROOT/$tag"
  python -u -m ablation_k4.run --architecture "$arch" --dataset-root "$DATA" --scenario "$sc" --subsample 1.0 --device cuda --seed 42 --hidden-dim "$h" --loss "$loss" --lr "$lr" --epochs 120 --patience 15 --output "$dest" --skip-completed 2>&1 | tee -a "$ROOT/logs/${tag}_${sc}.log"
}
case "${1:-}" in
wirelessnet)
  run_one WirelessNet-no-delay SC01 512 mae .0007 wirelessnet_F07
  run_one WirelessNet-no-delay SC02 128 mape .001 wirelessnet_F03
  run_one WirelessNet-no-delay SC03 512 mae .001 wirelessnet_F08
  run_one WirelessNet-no-delay SC04 512 mae .0007 wirelessnet_F07
  run_one WirelessNet-no-delay SC05 512 mae .001 wirelessnet_F08
  run_one WirelessNet-no-delay SC06 512 mae .0007 wirelessnet_F07
  run_one WirelessNet-no-delay SC07 128 mape .001 wirelessnet_F03
  ;;
lite)
  for sc in SC01 SC02 SC03 SC04 SC05 SC06 SC07; do
    run_one AFQL-Lite-no-delay "$sc" 48 mae .0007 afql_lite_K4
  done
  ;;
*) echo 'Usage: bash ablation_k4/launch.sh wirelessnet|lite'; exit 2;;
esac
