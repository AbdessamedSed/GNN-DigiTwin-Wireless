"""Sequence construction, reproducible splits, train-only scaling and padding."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WindowRef:
    sim: int
    end: int
    uid: str


class TrainScaler:
    def __init__(self) -> None:
        self.stats: dict[str, dict[str, list[float]]] = {}
        self.target_scale = 1.0

    def fit(self, simulations: list[dict[str, Any]], refs: list[WindowRef], sequence_length: int) -> "TrainScaler":
        values: dict[str, list[torch.Tensor]] = {"ap_x": [], "sta_x": [], "link_x": []}
        ys = []
        seen = set()
        for ref in refs:
            sim = simulations[ref.sim]
            for idx in range(max(0, ref.end - sequence_length + 1), ref.end + 1):
                key = (ref.sim, idx)
                if key in seen:
                    continue
                seen.add(key)
                snap = sim["snapshots"][idx]
                values["ap_x"].append(snap["ap_x"])
                mask = snap["sta_mask"]
                if mask.any():
                    values["sta_x"].append(snap["sta_x"][mask])
                    values["link_x"].append(snap["link_x"][mask])
                tmask = snap["target_mask"]
                if tmask.any():
                    ys.append(snap["y"][tmask])
        for name, chunks in values.items():
            x = torch.cat(chunks, 0).float() if chunks else torch.zeros(1, 1)
            self.stats[name] = {
                "mean": x.mean(0).tolist(),
                "std": x.std(0, unbiased=False).clamp_min(1e-8).tolist(),
            }
        y = torch.cat(ys) if ys else torch.ones(1)
        self.target_scale = max(float(y.max()), 1.0)
        return self

    def transform(self, name: str, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.stats[name]["mean"], dtype=x.dtype)
        std = torch.tensor(self.stats[name]["std"], dtype=x.dtype)
        return (x - mean) / std

    def state_dict(self) -> dict[str, Any]:
        return {"stats": self.stats, "target_scale": self.target_scale}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "TrainScaler":
        obj = cls()
        obj.stats = state["stats"]
        obj.target_scale = float(state["target_scale"])
        return obj


def load_simulations(cache_root: Path, scenario: str) -> list[dict[str, Any]]:
    files = sorted((cache_root / scenario).glob("sim_*.pt"))
    if not files:
        raise FileNotFoundError(f"No caches under {cache_root / scenario}; run preprocessing first")
    return [torch.load(x, map_location="cpu", weights_only=False) for x in files]


def all_window_refs(simulations: list[dict[str, Any]], sequence_length: int) -> list[WindowRef]:
    refs = []
    for si, sim in enumerate(simulations):
        for end in range(sequence_length - 1, len(sim["snapshots"])):
            refs.append(WindowRef(si, end, f"{sim['simulation_id']}::{end}"))
    return refs


def _partition(items: list[Any], seed: int) -> tuple[list[Any], list[Any], list[Any]]:
    rng = random.Random(seed)
    items = list(items)
    rng.shuffle(items)
    n = len(items)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def make_splits(
    simulations: list[dict[str, Any]],
    sequence_length: int,
    protocol: str,
    seed: int,
    split_file: Path | None = None,
) -> dict[str, list[WindowRef]]:
    refs = all_window_refs(simulations, sequence_length)
    by_uid = {x.uid: x for x in refs}
    if split_file and split_file.exists():
        if split_file.suffix == ".npz":
            loaded = np.load(split_file, allow_pickle=True)
            saved = {k: loaded[k].tolist() for k in loaded.files}
        elif split_file.suffix in {".pt", ".pth"}:
            saved = torch.load(split_file, map_location="cpu", weights_only=False)
        else:
            saved = json.loads(split_file.read_text(encoding="utf-8"))

        def values_for(part: str) -> list[Any]:
            aliases = {
                "train": ["train", "train_idx", "train_indices", "train_ids"],
                "val": ["val", "valid", "validation", "val_idx", "valid_idx", "val_indices"],
                "test": ["test", "test_idx", "test_indices", "test_ids"],
            }[part]
            for key in aliases:
                if key in saved:
                    value = saved[key]
                    return value.tolist() if torch.is_tensor(value) else list(value)
            return []

        def resolve(value: Any) -> WindowRef | None:
            if isinstance(value, dict):
                value = value.get("uid", value.get("id", value.get("index")))
            if isinstance(value, (int, np.integer)):
                return refs[int(value)] if 0 <= int(value) < len(refs) else None
            return by_uid.get(str(value))

        out = {k: [r for x in values_for(k) if (r := resolve(x)) is not None] for k in ("train", "val", "test")}
        if not all(out.values()):
            raise ValueError(f"Split file {split_file} does not match the current caches")
        return out
    if protocol == "snapshot":
        train, val, test = _partition(refs, seed)
    elif protocol == "simulation":
        sim_ids = list(range(len(simulations)))
        tr_sim, va_sim, te_sim = _partition(sim_ids, seed)
        train = [x for x in refs if x.sim in set(tr_sim)]
        val = [x for x in refs if x.sim in set(va_sim)]
        test = [x for x in refs if x.sim in set(te_sim)]
    else:
        raise ValueError("protocol must be snapshot or simulation")
    return {"train": train, "val": val, "test": test}


def save_splits(splits: dict[str, list[WindowRef]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: [x.uid for x in v] for k, v in splits.items()}, indent=2), encoding="utf-8")


class HTNetSequenceDataset(Dataset):
    def __init__(self, simulations: list[dict[str, Any]], refs: list[WindowRef], sequence_length: int, scaler: TrainScaler):
        self.simulations = simulations
        self.refs = refs
        self.sequence_length = sequence_length
        self.scaler = scaler

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, item: int) -> dict[str, Any]:
        ref = self.refs[item]
        sim = self.simulations[ref.sim]
        snaps = sim["snapshots"][ref.end - self.sequence_length + 1:ref.end + 1]
        return {
            "ap_x": torch.stack([self.scaler.transform("ap_x", s["ap_x"].float()) for s in snaps]),
            "sta_x": torch.stack([self.scaler.transform("sta_x", s["sta_x"].float()) for s in snaps]),
            "link_x": torch.stack([self.scaler.transform("link_x", s["link_x"].float()) for s in snaps]),
            "serving": torch.stack([s["serving"].long() for s in snaps]),
            "sta_mask": torch.stack([s["sta_mask"].bool() for s in snaps]),
            "ap_mask": torch.ones((self.sequence_length, len(sim["ap_ids"])), dtype=torch.bool),
            "y": snaps[-1]["y"].float(),
            "y_norm": snaps[-1]["y"].float() / self.scaler.target_scale,
            "target_mask": snaps[-1]["legacy_mask"].bool(),
            "uid": ref.uid,
        }


def collate_sequences(items: list[dict[str, Any]]) -> dict[str, Any]:
    b, t = len(items), items[0]["ap_x"].shape[0]
    a = max(x["ap_x"].shape[1] for x in items)
    s = max(x["sta_x"].shape[1] for x in items)
    out = {
        "ap_x": torch.zeros((b, t, a, items[0]["ap_x"].shape[-1])),
        "sta_x": torch.zeros((b, t, s, items[0]["sta_x"].shape[-1])),
        "link_x": torch.zeros((b, t, s, items[0]["link_x"].shape[-1])),
        "serving": torch.zeros((b, t, s), dtype=torch.long),
        "sta_mask": torch.zeros((b, t, s), dtype=torch.bool),
        "ap_mask": torch.zeros((b, t, a), dtype=torch.bool),
        "y": torch.zeros((b, s)),
        "y_norm": torch.zeros((b, s)),
        "target_mask": torch.zeros((b, s), dtype=torch.bool),
        "uid": [x["uid"] for x in items],
    }
    for i, x in enumerate(items):
        ai, si = x["ap_x"].shape[1], x["sta_x"].shape[1]
        out["ap_x"][i, :, :ai] = x["ap_x"]
        out["sta_x"][i, :, :si] = x["sta_x"]
        out["link_x"][i, :, :si] = x["link_x"]
        out["serving"][i, :, :si] = x["serving"]
        out["sta_mask"][i, :, :si] = x["sta_mask"]
        out["ap_mask"][i, :, :ai] = x["ap_mask"]
        out["y"][i, :si] = x["y"]
        out["y_norm"][i, :si] = x["y_norm"]
        out["target_mask"][i, :si] = x["target_mask"]
    return out

