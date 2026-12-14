"""Paired bootstrap confidence intervals for ZS-1 and ZS-2.

Descriptive robustness only: the Unseen labels are never used to select a
configuration. Both variants are evaluated on the same 2,933 images.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import PREDICTIONS_DIR, PROJECT_ROOT, utc_now, write_json

PREDICTIONS_CSV = PROJECT_ROOT / "data/reports/07_zero_shot/zero_shot_predictions.csv"
OUT_JSON = PREDICTIONS_DIR / "zero_shot_bootstrap_ci.json"
N_BOOT = 1000
SEED = 20261208


def macro_f1_from_confusion(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return float(f1.mean())


def metrics_for_indices(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    true_sample = y_true[idx]
    pred_sample = y_pred[idx]
    cm = np.bincount(true_sample * 50 + pred_sample, minlength=2500).reshape(50, 50)
    return float(np.trace(cm) / len(idx)), macro_f1_from_confusion(cm)


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "low_95": float(np.quantile(values, 0.025)),
        "high_95": float(np.quantile(values, 0.975)),
    }


def main() -> int:
    frame = pd.read_csv(PREDICTIONS_CSV)
    data = {}
    for config in ("zs1", "zs2"):
        sub = frame[frame["config"] == config].reset_index(drop=True)
        data[config] = (sub["true_target"].to_numpy(dtype=np.int64), sub["predicted_target"].to_numpy(dtype=np.int64))
    if not np.array_equal(data["zs1"][0], data["zs2"][0]):
        raise RuntimeError("ZS-1 and ZS-2 must use the same images in the same order")
    n = len(data["zs1"][0])
    rng = np.random.default_rng(SEED)
    records = {"zs1": {"accuracy": [], "f1_macro": []}, "zs2": {"accuracy": [], "f1_macro": []}, "delta_zs2_minus_zs1": {"accuracy": [], "f1_macro": []}}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        a1, f1_1 = metrics_for_indices(data["zs1"][0], data["zs1"][1], idx)
        a2, f1_2 = metrics_for_indices(data["zs2"][0], data["zs2"][1], idx)
        records["zs1"]["accuracy"].append(a1)
        records["zs1"]["f1_macro"].append(f1_1)
        records["zs2"]["accuracy"].append(a2)
        records["zs2"]["f1_macro"].append(f1_2)
        records["delta_zs2_minus_zs1"]["accuracy"].append(a2 - a1)
        records["delta_zs2_minus_zs1"]["f1_macro"].append(f1_2 - f1_1)

    payload = {
        "step": "paired_bootstrap_ci",
        "created_at_utc": utc_now(),
        "n_bootstrap": N_BOOT,
        "seed": SEED,
        "n_images": n,
        "note": "Descriptive robustness only; no configuration is selected using Unseen labels.",
        "results": {key: {metric: summarize(np.asarray(values)) for metric, values in metrics.items()} for key, metrics in records.items()},
    }
    write_json(OUT_JSON, payload)
    print(json.dumps(payload["results"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
