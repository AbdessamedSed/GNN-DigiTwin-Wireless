import json
import csv
import math
from pathlib import Path
from statistics import mean

ROOT = Path("runs_wirelessnet_full/grid_all")

SCENARIOS = [f"SC{i:02d}" for i in range(1, 8)]

CONFIGS = [
    ("F01", 64,  "MAPE", 0.001),
    ("F02", 64,  "MAE",  0.001),
    ("F03", 128, "MAPE", 0.001),
    ("F04", 128, "MAE",  0.001),
    ("F05", 256, "MAE",  0.0007),
    ("F06", 256, "MAE",  0.001),
    ("F07", 512, "MAE",  0.0007),
    ("F08", 512, "MAE",  0.001),
]

METRICS = [
    "MAE_kbps",
    "RMSE_kbps",
    "MAPE_percent",
    "R2",
    "Acc10_percent",
]

rows = []

for sc in SCENARIOS:
    for cid, hidden, loss, lr in CONFIGS:

        folder = ROOT / cid / sc / "throughput"

        try:
            val = json.loads(
                (folder / "validation_metrics.json").read_text()
            )
            test = json.loads(
                (folder / "test_metrics.json").read_text()
            )

            row = {
                "Scenario": sc,
                "Config": cid,
                "Hidden_dim": hidden,
                "Loss": loss,
                "LR": lr,
                "Batch_size": 32,
                "Parameters": test["parameters"],
            }

            for metric in METRICS:
                row["Val_" + metric] = float(val[metric])
                row["Test_" + metric] = float(test[metric])

                if not math.isfinite(row["Val_" + metric]):
                    raise ValueError(f"Nonfinite validation {metric}")

                if not math.isfinite(row["Test_" + metric]):
                    raise ValueError(f"Nonfinite test {metric}")

            rows.append(row)

        except (OSError, ValueError, KeyError) as e:
            print(f"ERROR: {sc} {cid}: {e}")


def save_csv(name, records):
    if not records:
        return

    path = ROOT / name

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("Saved:", path)


print(f"\nVALID EXPERIMENTS: {len(rows)}/56")

save_csv("all_grid_results.csv", rows)

if len(rows) != 56:
    raise SystemExit("ERROR: Incomplete or invalid results")


def ranking_key(r):
    return (
        -r["Val_Acc10_percent"],
        r["Val_MAE_kbps"],
    )


# Best configuration for each scenario
best_per_scenario = []

for sc in SCENARIOS:
    candidates = [
        r for r in rows if r["Scenario"] == sc
    ]

    best = sorted(candidates, key=ranking_key)[0]
    best_per_scenario.append(best)

save_csv("best_per_scenario.csv", best_per_scenario)


# Global ranking across all seven scenarios
global_results = []

for cid, hidden, loss, lr in CONFIGS:

    subset = [
        r for r in rows if r["Config"] == cid
    ]

    summary = {
        "Config": cid,
        "Hidden_dim": hidden,
        "Loss": loss,
        "LR": lr,
        "Batch_size": 32,
        "Parameters": subset[0]["Parameters"],
    }

    for metric in METRICS:
        summary["Val_" + metric] = mean(
            r["Val_" + metric] for r in subset
        )

    global_results.append(summary)

global_results.sort(key=ranking_key)

save_csv("global_ranking.csv", global_results)

winner = global_results[0]

(ROOT / "global_winner.json").write_text(
    json.dumps(winner, indent=2)
)

final_test = [
    r for r in rows
    if r["Config"] == winner["Config"]
]

save_csv("global_winner_test_results.csv", final_test)


def print_results(title, records, prefix):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)

    for r in records:
        print(
            f"{r.get('Scenario', 'ALL'):5s} | "
            f"{r['Config']} | "
            f"H={r['Hidden_dim']:3d} | "
            f"{r['Loss']:4s} | "
            f"LR={r['LR']:.4f} | "
            f"MAE={r[prefix+'MAE_kbps']:.4f} | "
            f"RMSE={r[prefix+'RMSE_kbps']:.4f} | "
            f"MAPE={r[prefix+'MAPE_percent']:.4f}% | "
            f"R2={r[prefix+'R2']:.4f} | "
            f"Acc@10={r[prefix+'Acc10_percent']:.4f}%"
        )

    print("\nMACRO AVERAGE:")
    for m in METRICS:
        print(
            f"{m}: "
            f"{mean(r[prefix+m] for r in records):.6f}"
        )


print_results(
    "GLOBAL HYPERPARAMETER RANKING - VALIDATION",
    global_results,
    "Val_"
)

print_results(
    "BEST CONFIGURATION PER SCENARIO - VALIDATION",
    best_per_scenario,
    "Val_"
)

print_results(
    "BEST CONFIGURATION PER SCENARIO - TEST",
    best_per_scenario,
    "Test_"
)

print_results(
    "GLOBAL WINNER - TEST RESULTS",
    final_test,
    "Test_"
)

print("\n========== GLOBAL WINNER ==========")
print(json.dumps(winner, indent=2))

print("\nALL RESULTS PROCESSED SUCCESSFULLY")
