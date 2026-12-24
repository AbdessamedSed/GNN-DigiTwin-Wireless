"""Raw Simu5G JSON -> compact HTNet simulation caches.

The preprocessing deliberately uses no delay field and never filters examples
using the target throughput. Each DL flow is represented as an HTNet STA node,
its serving gNB as an AP node, and the UE--gNB radio measurements as edge data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .features import SCHEDULER_TO_CODE


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _clean_id(value: Any) -> str:
    return str(value or "").replace("[", "").replace("]", "").strip()


def _first(d: dict[str, Any], names: Iterable[str], default: Any = 0.0) -> Any:
    for name in names:
        if name in d and d[name] is not None:
            return d[name]
    return default


def _read_json_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            return list(obj.get("snapshots", [obj]))
    except json.JSONDecodeError:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line or line in {"[", "]"}:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _parse_size_bytes(text: str) -> float:
    match = re.search(r"Q=([0-9.]+)\s*(KiB|MiB|KB|MB|B)", text, re.I)
    if not match:
        return 0.0
    value, unit = float(match.group(1)), match.group(2).lower()
    factor = {"b": 1, "kib": 1024, "mib": 1024**2, "kb": 1000, "mb": 1000**2}[unit]
    return value * factor


def _folder_metadata(path: Path) -> dict[str, float | str]:
    name = path.parent.name
    p = re.search(r"P=([0-9.]+)W", name, re.I)
    s = re.search(r"S=(.+?)-Q=", name, re.I)
    scheduler = (s.group(1).upper() if s else "UNKNOWN").replace("-", "_")
    return {
        "tx_power_w": float(p.group(1)) if p else 0.0,
        "queue_size_bytes": _parse_size_bytes(name),
        "scheduler": scheduler,
        "scheduler_code": SCHEDULER_TO_CODE.get(scheduler, float(len(SCHEDULER_TO_CODE))),
    }


def _sample_time(t: float, start: float, period: float, tolerance: float = 1e-5) -> bool:
    if period <= 0:
        return True
    k = round((t - start) / period)
    return k >= 0 and abs(t - (start + k * period)) <= tolerance


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _flow_key(flow: dict[str, Any], occurrence: int = 0) -> str:
    return "|".join(
        [
            str(flow.get("type", "DL")).upper(),
            _clean_id(flow.get("src")),
            _clean_id(flow.get("dst")),
            str(flow.get("app", "DL")),
            str(occurrence),
        ]
    )


@dataclass
class PreprocessOptions:
    min_time: float = 0.6
    max_time: float = 119.1
    sample_period: float = 0.5
    max_valid_sinr: float = 200.0
    keep_empty_snapshots: bool = True
    without_cell_throughput: bool = False


def convert_simulation(path: Path, options: PreprocessOptions) -> dict[str, Any]:
    raw = _read_json_records(path)
    meta = _folder_metadata(path)
    selected: list[dict[str, Any]] = []
    all_flow_ids: set[str] = set()
    all_ap_ids: set[str] = set()

    for snap in raw:
        t = _finite(snap.get("timestamp"), -1.0)
        if t < options.min_time - 1e-8 or t > options.max_time + 1e-8:
            continue
        if not _sample_time(t, options.min_time, options.sample_period):
            continue
        nodes = [x for x in snap.get("nodes", []) if isinstance(x, dict)]
        aps = {_clean_id(n.get("id")): n for n in nodes if str(n.get("type", "")).lower() in {"gnb", "ap", "bs"}}
        ues = {_clean_id(n.get("id")): n for n in nodes if str(n.get("type", "")).lower() in {"ue", "sta"}}
        all_ap_ids.update(aps)

        occurrence: dict[tuple[str, str, str], int] = {}
        flows = []
        for flow in snap.get("flows", []):
            if not isinstance(flow, dict):
                continue
            # Exact WirelessNet/AFQL compatibility:
            # retain eligible flows terminating at a UE (DL and D2D).
            if not _clean_id(flow.get("dst")).startswith("ue"):
                continue
            base = (_clean_id(flow.get("src")), _clean_id(flow.get("dst")), str(flow.get("app", "DL")))
            idx = occurrence.get(base, 0)
            occurrence[base] = idx + 1
            key = _flow_key(flow, idx)
            ue_id = _clean_id(flow.get("dst"))
            ue = ues.get(ue_id)
            if ue is None:
                continue
            sinr_dl = _finite(_first(ue, ["sinr_dl", "sinrDl"], 999.0), 999.0)
            # Sentinel 999 means no valid radio observation; this is an input-side filter.
            valid_radio = abs(sinr_dl) <= options.max_valid_sinr
            serving = _clean_id(_first(ue, ["serving_gnb", "servingGnb", "servingCell"], ""))
            if serving not in aps and aps:
                ux, uy = _finite(ue.get("x")), _finite(ue.get("y"))
                serving = min(
                    aps,
                    key=lambda a: (_finite(aps[a].get("x")) - ux) ** 2 + (_finite(aps[a].get("y")) - uy) ** 2,
                )
            if serving not in aps:
                continue
            ap = aps[serving]
            dx = _finite(ue.get("x")) - _finite(ap.get("x"))
            dy = _finite(ue.get("y")) - _finite(ap.get("y"))
            target_bps = _finite(
                _first(flow, ["throughput", "macThroughputDl"])
            )
            legacy_eligible = (
                target_bps > 0.0
                or _finite(
                    _first(flow, ["delay", "macDelay", "mac_delay"])
                ) > 0.0
            )
            # Exact AFQL-Lite/WirelessNet active-flow cohort.
            if not legacy_eligible:
                continue
            flows.append(
                {
                    "id": key,
                    "ue_id": ue_id,
                    "serving_ap": serving,
                    "flow_x": [
                        _finite(_first(flow, ["packet_size", "packetSize"])),
                        _finite(_first(flow, ["interval", "packet_interval", "sendInterval"])),
                        _finite(_first(flow, ["packet_loss", "packetLoss"])),
                        _finite(_first(flow, ["harqErrorRate", "harq_error_rate"])),
                    ],
                    "link_x": [
                        sinr_dl,
                        _finite(_first(ue, ["sinr_ul", "sinrUl"])),
                        math.sqrt(dx * dx + dy * dy),
                        _finite(ue.get("speed")),
                    ],
                    "target_bps": target_bps,
                    "legacy_eligible": bool(legacy_eligible),
                    "valid": bool(valid_radio),
                }
            )
            all_flow_ids.add(key)
        if flows or options.keep_empty_snapshots:
            selected.append({"timestamp": t, "aps": aps, "flows": flows})

    ap_ids = sorted(all_ap_ids)
    flow_ids = sorted(all_flow_ids)
    ap_index = {x: i for i, x in enumerate(ap_ids)}
    flow_index = {x: i for i, x in enumerate(flow_ids)}
    snapshots = []
    for snap in selected:
        a, s = len(ap_ids), len(flow_ids)
        ap_x = np.zeros((a, 7), np.float32)
        sta_x = np.zeros((s, 4), np.float32)
        link_x = np.zeros((s, 4), np.float32)
        serving = np.zeros((s,), np.int64)
        sta_mask = np.zeros((s,), np.bool_)
        y = np.zeros((s,), np.float32)
        target_mask = np.zeros((s,), np.bool_)
        legacy_mask = np.zeros((s,), np.bool_)
        active_by_ap: dict[str, list[dict[str, Any]]] = {x: [] for x in ap_ids}
        for flow in snap["flows"]:
            active_by_ap.setdefault(flow["serving_ap"], []).append(flow)
        for ap_id, i in ap_index.items():
            node = snap["aps"].get(ap_id, {})
            attached = active_by_ap.get(ap_id, [])
            cell_dl = 0.0 if options.without_cell_throughput else _finite(_first(node, ["cell_thr_dl", "cellThroughputDl"]))
            cell_ul = 0.0 if options.without_cell_throughput else _finite(_first(node, ["cell_thr_ul", "cellThroughputUl"]))
            ap_x[i] = [
                float(meta["queue_size_bytes"]),
                float(len(attached)),
                float(meta["tx_power_w"]),
                float(len({f["ue_id"] for f in attached})),
                float(meta["scheduler_code"]),
                cell_dl,
                cell_ul,
            ]
        for flow in snap["flows"]:
            j = flow_index[flow["id"]]
            sta_x[j] = flow["flow_x"]
            link_x[j] = flow["link_x"]
            serving[j] = ap_index[flow["serving_ap"]]
            sta_mask[j] = True
            y[j] = flow["target_bps"]
            target_mask[j] = bool(flow["valid"])
            legacy_mask[j] = bool(flow["legacy_eligible"])
        snapshots.append(
            {
                "timestamp": float(snap["timestamp"]),
                "ap_x": torch.from_numpy(ap_x),
                "sta_x": torch.from_numpy(sta_x),
                "link_x": torch.from_numpy(link_x),
                "serving": torch.from_numpy(serving),
                "sta_mask": torch.from_numpy(sta_mask),
                "y": torch.from_numpy(y),
                "target_mask": torch.from_numpy(target_mask),
                "legacy_mask": torch.from_numpy(legacy_mask),
            }
        )
    return {
        "source": str(path),
        "source_sha256": _sha256(path),
        "simulation_id": path.parent.name,
        "metadata": meta,
        "ap_ids": ap_ids,
        "flow_ids": flow_ids,
        "snapshots": snapshots,
        "feature_version": "HTNet-15-no-delay-v3-active-cohort",
    }


def discover_files(dataset_root: Path, scenario: str) -> list[Path]:
    root = dataset_root / scenario
    files = sorted(root.glob("**/data.json"))
    if not files:
        files = sorted(root.glob("**/network_state.json"))
    return files


def preprocess_scenario(dataset_root: Path, cache_root: Path, scenario: str, options: PreprocessOptions, overwrite: bool = False) -> dict[str, Any]:
    files = discover_files(dataset_root, scenario)
    if not files:
        raise FileNotFoundError(f"No data.json/network_state.json found under {dataset_root / scenario}")
    out_dir = cache_root / scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"scenario": scenario, "options": vars(options), "simulations": []}
    for number, path in enumerate(files):
        output = out_dir / f"sim_{number:03d}.pt"
        if overwrite or not output.exists():
            torch.save(convert_simulation(path, options), output)
        cached = torch.load(output, map_location="cpu", weights_only=False)
        manifest["simulations"].append(
            {
                "cache": str(output),
                "simulation_id": cached["simulation_id"],
                "source": cached["source"],
                "sha256": cached["source_sha256"],
                "snapshots": len(cached["snapshots"]),
                "flows": len(cached["flow_ids"]),
            }
        )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("htnet_cache"))
    p.add_argument("--scenarios", nargs="+", default=[f"SC{i:02d}" for i in range(1, 8)])
    p.add_argument("--min-time", type=float, default=0.6)
    p.add_argument("--max-time", type=float, default=119.1)
    p.add_argument("--sample-period", type=float, default=0.5)
    p.add_argument("--max-valid-sinr", type=float, default=200.0)
    p.add_argument("--without-cell-throughput", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    options = PreprocessOptions(
        min_time=args.min_time,
        max_time=args.max_time,
        sample_period=args.sample_period,
        max_valid_sinr=args.max_valid_sinr,
        without_cell_throughput=args.without_cell_throughput,
    )
    for scenario in args.scenarios:
        m = preprocess_scenario(args.dataset_root, args.cache_root, scenario, options, args.overwrite)
        print(scenario, len(m["simulations"]), "simulations", sum(x["snapshots"] for x in m["simulations"]), "snapshots")


if __name__ == "__main__":
    main()
