# AFQL-GNN: Throughput Estimation and Component Ablation

Dataset: https://doi.org/10.57745/EVOHRQ

## Experimental configuration

- Scenarios: SC01-SC07
- Sampling interval: 0.1 s
- Snapshot-level split: 70/15/15
- Seed: 42
- Selected configuration: L08
- Hidden dimension: 52
- Message-passing iterations: 4
- Spatial attention heads: 4
- Attention dropout: 0.1
- Loss: MAE
- Learning rate: 0.001
- Batch size: 32
- Maximum epochs: 120
- Early-stopping patience: 15
- Weight decay: 0.0001

## Component ablation

| Variant | Description | Parameters |
|---|---|---:|
| A00 | Complete AFQL-GNN (L08) | 46697 |
| A01 | Without spatial attention | 35673 |
| A02 | Without queue GRU | 30161 |
| A03 | Without flow gating | 41237 |
| A04 | Without all three components | 13677 |

## Results

The repository includes 56 hyperparameter-search experiments
and 28 new ablation experiments. A00 reuses the seven L08 runs.

All ablation test cohorts were verified against the L08 reference.

The full model achieves a macro MAE of 1.228239 kbps and
a macro Acc@10 of 93.011397%.

Checkpoints, protocols, histories, splits and metrics are included.
L08 prediction arrays are included as reproducibility references.
Other prediction arrays remain archived on the experiment server.

## Reproduction

Run the Python modules from this directory.

The original dataset is required locally. It is not duplicated here.
The supplied protocols preserve the original dataset paths and
source hashes. Path adaptation may be required on another machine.

The experiments estimate contemporaneous per-flow throughput.
The snapshot-level split is not an unseen-simulation or
chronological evaluation.

All reported experiments use a single seed.
