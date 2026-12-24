"""No-data smoke test: shapes, forward, backward, NaN and parameter count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .model import HTNetAdapted, count_parameters


def synthetic_batch(device: torch.device) -> dict[str, torch.Tensor]:
    b, t, a, s = 2, 5, 2, 8
    return {
        "ap_x": torch.randn(b, t, a, 7, device=device),
        "sta_x": torch.randn(b, t, s, 4, device=device),
        "link_x": torch.randn(b, t, s, 4, device=device),
        "serving": torch.randint(0, a, (b, t, s), device=device),
        "ap_mask": torch.ones(b, t, a, dtype=torch.bool, device=device),
        "sta_mask": torch.ones(b, t, s, dtype=torch.bool, device=device),
        "target_mask": torch.ones(b, s, dtype=torch.bool, device=device),
        "y_norm": torch.rand(b, s, device=device),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--configs", type=Path, default=Path(__file__).with_name("grid_configs.json"))
    args = p.parse_args()
    device = torch.device(args.device)
    for cfg in json.loads(args.configs.read_text(encoding="utf-8")):
        model = HTNetAdapted(cfg["hidden"], cfg["layers"], cfg["heads"], cfg["dropout"], cfg["lstm_layers"]).to(device)
        batch = synthetic_batch(device)
        pred = model(batch)
        loss = torch.nn.functional.l1_loss(pred, batch["y_norm"])
        loss.backward()
        assert pred.shape == batch["y_norm"].shape
        assert torch.isfinite(pred).all() and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        print(cfg["id"], "parameters=", count_parameters(model), "prediction_shape=", tuple(pred.shape), "OK")


if __name__ == "__main__":
    main()

