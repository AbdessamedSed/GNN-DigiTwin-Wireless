# WirelessNet B.1 — controlled comparison with AFQL-GNN

## Purpose

Adapt the radio-access reconstruction model of Perdomo et al., *WirelessNet: An Efficient Radio Access Network Model Based on Heterogeneous Graph Neural Networks*, IEEE Access (2025), DOI [10.1109/ACCESS.2025.3545120](https://doi.org/10.1109/ACCESS.2025.3545120). The implementation follows equations (4)–(9), Algorithm 1 and Setup B.1 (no interference edges). It is an independent adaptation, not the authors' official source code.

The archived server code is the experimental authority. The model predicts `flows[].throughput` of eligible downlink flows in the **same snapshot**, just like the supplied AFQL pipeline. No future target shift is introduced. One eligible DL flow per UE is required; any duplicate causes an explicit error. UL flows are not prediction targets because the existing AFQL graph builder excludes them. Their original indirect cell-level influence remains through the existing input features.

## Architecture

- One directed communication edge from the serving gNB to each eligible DL UE; no invented interference links. Associations come from the actual `serving_gnb` field. Several gNBs are supported. Cells with no eligible DL UE need not contribute a message.
- 5 normalized BS features: transmission power, number of active DL UEs on the gNB, scheduling encoding, cell DL throughput, cell UL throughput.
- 13 normalized UE features: packet size, packet interval, **delay + RLC delay** (AFQL throughput loader replaces offered-load column 2), delay, RLC delay, packet loss, HARQ error rate, queue size, number of flows on UE, DL SINR, UL SINR, UE–gNB distance, UE speed.
- Communication message `W ReLU(W_pool x_BS + b_pool)`; unit edge weight because RSRP is absent. Elementwise max over the one serving neighbor equals direct indexing. UE projection `W_UE x_UE`, addition, ReLU, BatchNorm, linear scalar output. One HMPGNN layer, 64 hidden units by default (5,505 trainable parameters). No attention, reverse edges, temporal history or extra F/Q/L message passing. The linear readout follows Eq. (9). AFQL interface arguments `num_heads`, `iterations` and `dropout` are accepted but intentionally not used in this architecture.
- BatchNorm uses running stats on singleton training graphs to avoid dropping samples. This is a practical adaptation to AFQL's graph-by-graph training loop; the original paper used disconnected graph minibatches.

## What is identical

`graph_builder.py` calls the actual `wireless_gnn.graph_builder.build_graph` and appends only cell-index metadata. `run.py` invokes the actual `wireless_gnn.dataset.build_scenario_datasets` (including column replacement, filtering, exact index split, and train-only z-score). No original file is edited. The original `train_scenarios.train_scenario`, including its optimizer, scheduler, AMP, early stopping, per-graph updates and physical-scale loss, is reused. The runner prevents silent split regeneration, fails if a serving-cell mapping is missing or ambiguous, checks graph count and file order, compares the full normalizer state with the historical AFQL checkpoint, and treats skipped graphs as a failed run. The same test dataset and order are used for both models. It loads the best checkpoint selected on validation and calls the existing prediction function and `evaluate_models_seedaware.compute_metrics` for MAE, RMSE, MAPE and R².

The original paper's quantile normalization, MAE definition, batch size and optimizer settings are not reproduced here: use the **AFQL experimental settings** for a controlled comparison. Match historical loss, epoch budget, learning rate, weight decay and patience, not the original paper's hyperparameters. The split seed is also applied to Python, NumPy and PyTorch for the new model; historical initialization determinism cannot be established from the supplied checkpoint metadata.

## Prerequisites

Run from the root of the exact server project used for the journal experiments. The supplied hashes in `reference_manifest.json` cover key AFQL source files and known reference splits. If they mismatch, stop and inspect differences, do not overwrite existing code. The reference checkpoint root must contain per-scenario `throughput/split.json` and `throughput/best.pt` (trusted local checkpoints). The archive `reference_splits.zip` preserves the 10 split files supplied by the user; it is provenance, **not** to be extracted over existing checkpoints. The actual data are the saved ordered `data_paths` in `Data_paper_raw/`. The public dataset is documented at [DOI 10.57745/EVOHRQ](https://doi.org/10.57745/EVOHRQ), but do not assume public files are byte-identical to the historical prepared server data. No dataset or checkpoint weights are duplicated in this package. Audit records hashes of current raw data and reference checkpoints; earlier raw file hashes were not supplied, so identical historical bytes cannot be proved solely from matching split counts and normalization.

Use the existing `.venv` (PyTorch CUDA, NumPy, matplotlib, tqdm and seaborn already used by the original evaluator). No package installation is requested.

## Execution

```bash
cd ~/GNN-DigiTwin-Wireless
source .venv/bin/activate
python -m wirelessnet_adapted.sanity_check --sample ~/sample_data.json --device cuda
python -m wirelessnet_adapted.inspect_protocol afql_v3_seed42.log afql_v3_full_seed42.log
```

The log inspector reports observed values only. Empty arrays are unknown, not defaults; check the original command, shell history or run configuration. It may report several values if a log contains multiple runs. Set the exact matching hyperparameters before a final run. The 20% protocol has six archived scenario splits (SC01–SC06); the full-data archive has four (SC01–SC04). `all` enumerates available actual reference splits on the server. Do not mix 20% and 100% runs in a common summary. If any reference checkpoint is missing, training refuses to claim a paired comparison.

Audit first (does not train or modify the reference checkpoint):

```bash
python -m wirelessnet_adapted.run \
  --reference checkpoints_journal_afql_v3_seed42 \
  --scenario SC01 --device cuda --audit-only \
  --output runs_wirelessnet/audit_20
```

Example training commands **only if** the original settings are confirmed to be 50 epochs, MAE, LR 0.001, weight decay 0.0001, patience 10 (otherwise substitute the confirmed values):

```bash
python -u -m wirelessnet_adapted.run \
  --reference checkpoints_journal_afql_v3_seed42 \
  --scenario SC01 --device cuda --epochs 50 --loss mae \
  --lr 0.001 --weight-decay 0.0001 --patience 10 \
  --output runs_wirelessnet/journal20_seed42

python -u -m wirelessnet_adapted.run \
  --reference checkpoints_journal_afql_v3_seed42 \
  --scenario all --device cuda --epochs 50 --loss mae \
  --lr 0.001 --weight-decay 0.0001 --patience 10 \
  --output runs_wirelessnet/journal20_seed42 --skip-completed
```

`--skip-completed` skips a scenario only after validating the exact settings, split, source checkpoint and current data hashes. It is not a mid-epoch resume feature. An incomplete scenario directory is preserved; use a fresh output directory or move the incomplete directory aside after inspecting its logs. `--device cuda` refuses a silent fallback to CPU. The full-data run uses a separate output root and the full reference checkpoint root, only for available matching AFQL checkpoints.

## Outputs

- `comparison.csv`: paired per-scenario metrics, MAE/RMSE in bps and kbps, MAPE in percent, R², number of graphs/flows, parameter count.
- `comparison_by_config.csv`: results per scenario grouped by scheduler, power, and queue size from actual simulation-folder names. `UNKNOWN` means a nonmatching folder format, not a guessed value.
- `pooled_metrics.json`: metrics calculated from concatenated paired test-flow predictions across completed scenarios, not arithmetic means of scenario metrics.
- `<SC>/throughput/`: exact copied `split.json`, `audit.json`, `best.pt`, epoch checkpoints, training history, paired prediction NPZs, `comparison.json`, `protocol.json`.
- Rebuild summary without training: `python -m wirelessnet_adapted.summarize --output runs_wirelessnet/journal20_seed42`.

## Scientific limitations

Both models retain contemporaneous aggregate cell throughput and the historical rule `delay > 0 OR throughput > 0`, to preserve the controlled comparison. The aggregate may indirectly reveal information about the target and the filter may exclude unserved flows. This is same-time throughput reconstruction on eligible flows; do not claim a causal forecast or use this comparison as evidence of future generalization. A separate leakage-resistant experiment with lagged or excluded features and a simulation-level split could be run on both models. Exact normalizer equality and matching split files are checked, but do not substitute for historical raw-data fingerprints. B.1 adaptation is not the full original WirelessNet with interference edges and RSRP.

## Verification performed locally

- All 1,200 supplied raw snapshots inspected: 1,199 valid graphs, all existing AFQL builder keys exactly equal; original throughput-column replacement applied.
- CPU forward/backward/Adam test, 5,505 parameters. Synthetic multicell, serving-cell isolation in evaluation mode, flow-order invariance, UL exclusion, singleton BatchNorm.
- End-to-end CPU smoke test: 30 valid graphs (21/4/5), one training epoch, checkpoint selection, paired metrics and summary. The AFQL reference for this smoke test was an initialized dummy checkpoint, NOT the published model. No smoke metrics are provided as scientific findings.
- Actual CRAN GPU, historical checkpoint/data match, and full training remain to be tested on the server. No trained WirelessNet results are included.

## Git publication

Create a branch from the **actual server code version**, not blindly from the public dataset `main`. Recommended name: `wirelessnet-comparison`. Inspect `git status`, `git remote -v`, `git log -1` first. Stage only `wirelessnet_adapted/` and any required AFQL source files that are not already tracked in the intended code revision; never blindly `git add .`. Check staged changes before committing. Push to an authorized remote without force. Existing tracked data are inherited from the base branch; keep large untracked datasets/checkpoints on the server. The published branch can include the compact reference split archive and later result summaries for reproducibility.
