"""Build article-ready CSV summaries from completed grid runs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def flat_result(path: Path) -> dict:
    r = json.loads(path.read_text(encoding="utf-8"))
    cfg = r["config"]
    return {
        "scenario": r["scenario"], "config_id": path.parent.name,
        "hidden": cfg["hidden"], "layers": cfg["layers"], "heads": cfg["heads"],
        "lstm_layers": cfg["lstm_layers"], "dropout": cfg["dropout"], "lr": cfg["lr"], "loss": cfg["loss"],
        "parameters": r["parameters"], "best_epoch": r["best_epoch"],
        **{f"val_{k}": v for k, v in r["validation"].items()},
        **{f"test_{k}": v for k, v in r["test"].items()},
        "train_seconds": r["train_seconds"], "gpu_peak_memory_mb": r["gpu_peak_memory_mb"],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs_htnet_full/grid_all"))
    args = p.parse_args()
    rows = [flat_result(x) for x in sorted(args.root.glob("SC*/H*/result.json"))]
    write_csv(args.root / "all_grid_results.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario"]].append(row)
    best = [sorted(v, key=lambda x: (-float(x["val_Acc10_percent"]), float(x["val_MAE_kbps"])))[0] for v in grouped.values()]
    best.sort(key=lambda x: x["scenario"])
    write_csv(args.root / "best_per_scenario.csv", best)
    by_cfg = defaultdict(list)
    for row in rows:
        by_cfg[row["config_id"]].append(row)
    ranking = []
    for cfg, values in by_cfg.items():
        ranking.append({
            "config_id": cfg, "scenarios": len(values),
            "mean_val_Acc10_percent": sum(float(x["val_Acc10_percent"]) for x in values) / len(values),
            "mean_val_MAE_kbps": sum(float(x["val_MAE_kbps"]) for x in values) / len(values),
            "mean_test_Acc10_percent": sum(float(x["test_Acc10_percent"]) for x in values) / len(values),
            "mean_test_MAE_kbps": sum(float(x["test_MAE_kbps"]) for x in values) / len(values),
        })
    ranking.sort(key=lambda x: (-x["mean_val_Acc10_percent"], x["mean_val_MAE_kbps"]))
    write_csv(args.root / "global_ranking.csv", ranking)
    if ranking:
        winner = ranking[0]["config_id"]
        write_csv(args.root / "global_winner_test_results.csv", [x for x in rows if x["config_id"] == winner])
    print(f"Wrote summaries for {len(rows)} completed runs")


if __name__ == "__main__":
    main()

