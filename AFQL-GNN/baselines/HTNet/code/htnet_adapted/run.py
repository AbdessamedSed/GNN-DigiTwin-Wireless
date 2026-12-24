"""Train one HTNet configuration on one scenario."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .dataset import HTNetSequenceDataset, TrainScaler, collate_sequences, load_simulations, make_splits, save_splits
from .metrics import regression_metrics
from .model import HTNetAdapted, count_parameters


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def training_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, name: str, relative_eps: float) -> torch.Tensor:
    pred, target = pred[mask], target[mask]
    if name == "mae":
        return F.l1_loss(pred, target)
    if name == "huber":
        return F.smooth_l1_loss(pred, target, beta=0.05)
    if name == "rmse":
        return torch.sqrt(F.mse_loss(pred, target) + 1e-12)
    if name == "mape":
        keep = target.abs() > relative_eps
        return ((pred[keep] - target[keep]).abs() / target[keep].abs()).mean() if keep.any() else F.l1_loss(pred, target)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model: HTNetAdapted, loader: DataLoader, device: torch.device, target_scale: float, relative_eps_bps: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
    model.eval()
    ys, ps = [], []
    elapsed, count = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        pred = model(batch) * target_scale
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        mask = batch["target_mask"]
        ys.append(batch["y"][mask].cpu().numpy())
        ps.append(pred[mask].cpu().numpy())
        count += int(mask.sum())
    y = np.concatenate(ys) if ys else np.array([])
    p = np.concatenate(ps) if ps else np.array([])
    metrics = regression_metrics(y, p, relative_eps_bps)
    metrics["inference_ms_per_flow"] = 1000.0 * elapsed / max(count, 1)
    return metrics, y, p, elapsed


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, default=Path("htnet_cache"))
    p.add_argument("--scenario", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--protocol", choices=["snapshot", "simulation"], default="snapshot")
    p.add_argument("--split-file", type=Path)
    p.add_argument("--sequence-length", type=int, default=1)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--lstm-layers", type=int, default=2)
    p.add_argument("--no-lstm", action="store_true")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--loss", choices=["mae", "huber", "rmse", "mape"], default="mae")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--relative-eps-bps", type=float, default=1.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "result.json"
    if args.resume and result_path.exists():
        old = json.loads(result_path.read_text(encoding="utf-8"))
        if old.get("status") == "complete":
            print("SKIP complete:", args.output)
            return
    seed_everything(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    simulations = load_simulations(args.cache_root, args.scenario)
    generated_split = args.output.parent.parent / "splits" / f"{args.scenario}_{args.protocol}_seed{args.seed}.json"
    split_file = args.split_file or (generated_split if generated_split.exists() else None)
    splits = make_splits(simulations, args.sequence_length, args.protocol, args.seed, split_file)
    if split_file is None:
        save_splits(splits, generated_split)
    scaler = TrainScaler().fit(simulations, splits["train"], args.sequence_length)
    (args.output / "scaler.json").write_text(json.dumps(scaler.state_dict(), indent=2), encoding="utf-8")
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    datasets = {k: HTNetSequenceDataset(simulations, v, args.sequence_length, scaler) for k, v in splits.items()}
    loaders = {
        k: DataLoader(
            v,
            batch_size=args.batch_size,
            shuffle=(k == "train"),
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=collate_sequences,
            persistent_workers=args.num_workers > 0,
        )
        for k, v in datasets.items()
    }
    model = HTNetAdapted(args.hidden, args.layers, args.heads, args.dropout, args.lstm_layers, not args.no_lstm).to(device)
    params = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best_key, best_epoch, patience = [], (-float("inf"), float("inf")), -1, 0
    best_path = args.output / "best.pt"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start, weighted_loss, n = time.perf_counter(), 0.0, 0
        for batch in loaders["train"]:
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            mask = batch["target_mask"]
            if not bool(mask.any()):
                continue
            loss = training_loss(pred, batch["y_norm"], mask, args.loss, args.relative_eps_bps / scaler.target_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count = int(mask.sum())
            weighted_loss += float(loss.detach()) * count
            n += count
        val, _, _, _ = evaluate(model, loaders["val"], device, scaler.target_scale, args.relative_eps_bps)
        epoch_s = time.perf_counter() - epoch_start
        row = {"epoch": epoch, "train_loss": weighted_loss / max(n, 1), "epoch_seconds": epoch_s, **{f"val_{k}": v for k, v in val.items()}}
        history.append(row)
        key = (float(val["Acc10_percent"]), float(val["MAE_kbps"]))
        improved = key[0] > best_key[0] + 1e-9 or (abs(key[0] - best_key[0]) <= 1e-9 and key[1] < best_key[1])
        if improved:
            best_key, best_epoch, patience = key, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "scaler": scaler.state_dict()}, best_path)
        else:
            patience += 1
        print(f"{args.scenario} epoch={epoch:03d} loss={row['train_loss']:.6f} val_MAE={val['MAE_kbps']:.4f}kbps val_Acc10={val['Acc10_percent']:.2f}% patience={patience}", flush=True)
        if patience >= args.patience:
            break
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    val, yv, pv, _ = evaluate(model, loaders["val"], device, scaler.target_scale, args.relative_eps_bps)
    test, yt, pt, _ = evaluate(model, loaders["test"], device, scaler.target_scale, args.relative_eps_bps)
    np.savez_compressed(args.output / "predictions.npz", val_true=yv, val_pred=pv, test_true=yt, test_pred=pt)
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys())
        w.writeheader(); w.writerows(history)
    result = {
        "status": "complete",
        "scenario": args.scenario,
        "protocol": args.protocol,
        "seed": args.seed,
        "parameters": params,
        "best_epoch": best_epoch,
        "n_graph_windows": {k: len(v) for k, v in datasets.items()},
        "validation": val,
        "test": test,
        "train_seconds": time.perf_counter() - total_start,
        "gpu_peak_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0,
        "config": vars(args),
    }
    result_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

