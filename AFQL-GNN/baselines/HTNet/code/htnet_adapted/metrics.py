"""Evaluation metrics shared by validation and test."""

from __future__ import annotations

import math
import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, relative_eps_bps: float = 1.0) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y.size == 0:
        return {k: float("nan") for k in ["MAE_kbps", "RMSE_kbps", "MAPE_percent", "R2", "Acc10_percent"]} | {"n_flows": 0, "n_relative": 0}
    err = p - y
    mae = np.mean(np.abs(err)) / 1000.0
    rmse = math.sqrt(np.mean(err**2)) / 1000.0
    denom = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum(err**2) / denom if denom > 0 else float("nan")
    relative = np.abs(y) > relative_eps_bps
    relerr = np.abs(err[relative]) / np.abs(y[relative]) if relative.any() else np.array([])
    return {
        "MAE_kbps": float(mae),
        "RMSE_kbps": float(rmse),
        "MAPE_percent": float(100.0 * relerr.mean()) if relerr.size else float("nan"),
        "R2": float(r2),
        "Acc10_percent": float(100.0 * np.mean(relerr <= 0.10)) if relerr.size else float("nan"),
        "n_flows": int(y.size),
        "n_relative": int(relative.sum()),
        "n_zero_or_near_zero": int((~relative).sum()),
    }

