"""Resumable grid launcher: configurations x scenarios."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, default=Path("htnet_cache"))
    p.add_argument("--output-root", type=Path, default=Path("runs_htnet_full/grid_all"))
    p.add_argument("--configs", type=Path, default=Path(__file__).with_name("grid_configs.json"))
    p.add_argument("--scenarios", nargs="+", default=[f"SC{i:02d}" for i in range(1, 8)])
    p.add_argument("--only", nargs="*")
    p.add_argument("--protocol", choices=["snapshot", "simulation"], default="snapshot")
    p.add_argument("--split-template", help="Optional exact WirelessNet split, e.g. runs_wirelessnet_full/splits/{scenario}.json")
    p.add_argument("--sequence-length", type=int, default=1)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    configs = json.loads(args.configs.read_text(encoding="utf-8"))
    if args.only:
        configs = [c for c in configs if c["id"] in set(args.only)]
    for scenario in args.scenarios:
        for cfg in configs:
            output = args.output_root / scenario / cfg["id"]
            cmd = [
                sys.executable, "-m", "htnet_adapted.run",
                "--cache-root", str(args.cache_root), "--scenario", scenario,
                "--output", str(output), "--protocol", args.protocol,
                "--sequence-length", str(args.sequence_length), "--epochs", str(args.epochs),
                "--patience", str(args.patience), "--batch-size", str(args.batch_size),
                "--num-workers", str(args.num_workers), "--seed", str(args.seed),
                "--device", args.device, "--resume",
            ]
            if args.split_template:
                split_file = Path(args.split_template.format(scenario=scenario))
                if not split_file.exists():
                    raise FileNotFoundError(f"Missing split for {scenario}: {split_file}")
                cmd += ["--split-file", str(split_file)]
            for key in ["hidden", "layers", "heads", "lstm_layers", "dropout", "lr", "weight_decay", "loss"]:
                if key in cfg:
                    cmd += ["--" + key.replace("_", "-"), str(cfg[key])]
            print("RUN", scenario, cfg["id"], flush=True)
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

