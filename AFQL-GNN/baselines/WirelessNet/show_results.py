import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
GRID = ROOT / "grid_search"

SCENARIOS = [f"SC{i:02d}" for i in range(1, 8)]
CONFIGS = [f"F{i:02d}" for i in range(1, 9)]

def load(path):
    return json.loads(path.read_text())

def section(title, width=120):
    print("\n" + "=" * width)
    print(title)
    print("=" * width)

data = {}

for cfg in CONFIGS:
    data[cfg] = {}

    for sc in SCENARIOS:
        d = GRID / cfg / sc / "throughput"

        data[cfg][sc] = {
            "protocol": load(d / "protocol.json"),
            "val": load(d / "validation_metrics.json"),
            "test": load(d / "test_metrics.json"),
            "history": load(d / "history.json")
        }

# =====================================================
# HYPERPARAMETER CONFIGURATIONS
# =====================================================

section("WIRELESSNET — HYPERPARAMETER CONFIGURATIONS EXPLORED")

print(
    f"{'Config':<10}"
    f"{'Hidden':>10}"
    f"{'Batch':>10}"
    f"{'LR':>14}"
    f"{'Loss':>12}"
    f"{'Weight decay':>16}"
    f"{'Parameters':>16}"
)

print("-" * 100)

for cfg in CONFIGS:
    p = data[cfg]["SC01"]["protocol"]
    t = data[cfg]["SC01"]["test"]

    print(
        f"{cfg:<10}"
        f"{p['hidden_dim']:>10}"
        f"{p['batch_size']:>10}"
        f"{p['lr']:>14g}"
        f"{p['loss']:>12}"
        f"{p['weight_decay']:>16g}"
        f"{t['parameters']:>16,}"
    )

# =====================================================
# GLOBAL VALIDATION RANKING
# =====================================================

ranking = []

for cfg in CONFIGS:
    row = {
        "config": cfg,
        "val_acc": mean(
            data[cfg][sc]["val"]["Acc10_percent"]
            for sc in SCENARIOS
        ),
        "val_mae": mean(
            data[cfg][sc]["val"]["MAE_kbps"]
            for sc in SCENARIOS
        ),
        "test_acc": mean(
            data[cfg][sc]["test"]["Acc10_percent"]
            for sc in SCENARIOS
        ),
        "test_mae": mean(
            data[cfg][sc]["test"]["MAE_kbps"]
            for sc in SCENARIOS
        )
    }

    ranking.append(row)

ranking.sort(
    key=lambda r: (-r["val_acc"], r["val_mae"])
)

winner = ranking[0]["config"]

# Confirm the stored selection.
saved = load(ROOT / "selected_configuration.json")
assert winner == saved["Config"]

section("GLOBAL VALIDATION RANKING", 100)

print(
    "Selection criterion: maximum validation Acc@10; "
    "validation MAE as tie-breaker"
)

print("-" * 100)

print(
    f"{'Rank':<7}"
    f"{'Config':<12}"
    f"{'Val Acc@10':>17}"
    f"{'Val MAE':>15}"
    f"{'Test Acc@10':>17}"
    f"{'Test MAE':>15}"
)

for rank, row in enumerate(ranking, 1):

    print(
        f"{rank:<7}"
        f"{row['config']:<12}"
        f"{row['val_acc']:>16.2f}%"
        f"{row['val_mae']:>15.4f}"
        f"{row['test_acc']:>16.2f}%"
        f"{row['test_mae']:>15.4f}"
    )

# =====================================================
# SELECTED CONFIGURATION
# =====================================================

section("GLOBALLY SELECTED CONFIGURATION", 100)

p = data[winner]["SC01"]["protocol"]
t = data[winner]["SC01"]["test"]

settings = {
    "Configuration": winner,
    "Selection used test data": "NO",
    "Architecture": "WirelessNet-full-geometry-adapted",
    "Hidden dimension": p["hidden_dim"],
    "Edge types": "Serving + interference",
    "RSRP available": "NO",
    "Edge weights": "Normalized geometry-based proxy",
    "Delay inputs": "YES",
    "Optimizer": "Adam",
    "Learning rate": p["lr"],
    "Weight decay": p["weight_decay"],
    "Loss": p["loss"],
    "Trainable parameters": f"{t['parameters']:,}",
    "Maximum epochs": p["epochs"],
    "Early-stopping patience": p["patience"],
    "Batch size": p["batch_size"],
    "Seed": p["seed"],
    "Split protocol": "snapshot",
    "Train/Val/Test": "70% / 15% / 15%",
    "Dataset fraction": f"{100 * p['subsample']:.0f}%",
    "Outlier filtering": p["filter_outliers"],
    "P90 throughput clipping": "NO in audited test targets"
}

for key, value in settings.items():
    print(f"{key:<30}: {value}")

# =====================================================
# FINAL TEST RESULTS
# =====================================================

section(
    f"FINAL TEST RESULTS — SINGLE CONFIGURATION {winner}"
)

print(
    f"{'Scenario':<12}"
    f"{'MAE (kbps)':>14}"
    f"{'RMSE (kbps)':>14}"
    f"{'MAPE (%)':>14}"
    f"{'R2':>13}"
    f"{'Acc@10 (%)':>14}"
    f"{'Flows':>14}"
    f"{'Best ep.':>10}"
)

print("-" * 120)

rows = []

for sc in SCENARIOS:
    t = data[winner][sc]["test"]
    history = data[winner][sc]["history"]

    best_epoch = min(
        history,
        key=lambda r: r["val_loss"]
    )["epoch"]

    rows.append(t)

    print(
        f"{sc:<12}"
        f"{t['MAE_kbps']:>14.4f}"
        f"{t['RMSE_kbps']:>14.4f}"
        f"{t['MAPE_percent']:>14.2f}"
        f"{t['R2']:>13.6f}"
        f"{t['Acc10_percent']:>13.2f}%"
        f"{t['n_flows']:>14,}"
        f"{best_epoch:>10}"
    )

print("-" * 120)

print(
    f"{'Macro avg.':<12}"
    f"{mean(r['MAE_kbps'] for r in rows):>14.4f}"
    f"{mean(r['RMSE_kbps'] for r in rows):>14.4f}"
    f"{mean(r['MAPE_percent'] for r in rows):>14.2f}"
    f"{mean(r['R2'] for r in rows):>13.6f}"
    f"{mean(r['Acc10_percent'] for r in rows):>13.2f}%"
    f"{'—':>14}"
    f"{'—':>10}"
)

print(f"\nFINAL DECISION: {winner} selected for every scenario.")
print("Test data were not used for hyperparameter ranking.")
print("All 56 grid-search experiments are preserved.")

