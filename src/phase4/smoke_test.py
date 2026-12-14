"""Smoke test Phase 4 : verifications courtes avant tout entrainement complet.

Le smoke test utilise des sous-ensembles Train/Validation, deux epoques et
deux batches. Il ecrit uniquement dans models/phase4/fusion/smoke et dans le
rapport smoke_test.json. Aucun modele final ni aucune selection ne sont crees.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.phase3_text.data import load_class_names

from . import config
from .data import strict_val_mask
from .fusion import (
    build_fusion_model,
    evaluate_fusion,
    expected_parameter_count,
    late_fusion_grid,
    load_training_tensors,
    train_fusion,
)
from .utils import (
    configure_threads,
    count_parameters,
    ensure_directories,
    now_string,
    write_json,
)


def _check(name: str, ok: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "status": "ok" if ok else "failed", "details": details}


def _stratified_indices(labels: np.ndarray, count: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    count = min(int(count), len(labels))
    rng = np.random.default_rng(int(seed))
    selected: list[int] = []
    for label in np.unique(labels):
        if len(selected) >= count:
            break
        candidates = np.flatnonzero(labels == label)
        selected.append(int(rng.choice(candidates)))
    selected_set = np.asarray(selected, dtype=np.int64)
    remaining = np.setdiff1d(np.arange(len(labels), dtype=np.int64), selected_set)
    rng.shuffle(remaining)
    selected.extend(int(value) for value in remaining[: count - len(selected)])
    return np.sort(np.asarray(selected[:count], dtype=np.int64))


def _subset(tensors: dict[str, torch.Tensor], indices: np.ndarray) -> dict[str, torch.Tensor]:
    return {key: value[torch.as_tensor(indices, dtype=torch.long)] for key, value in tensors.items()}


def _predictions_equal(left: np.ndarray, right: np.ndarray) -> tuple[bool, float]:
    if left.shape != right.shape:
        return False, float("inf")
    difference = float(np.max(np.abs(left - right))) if left.size else 0.0
    return difference <= 1e-12, difference


def run_smoke_test() -> dict[str, Any]:
    started_at = time.time()
    ensure_directories(config.SMOKE_DIR, config.REPORT_DIR)
    train_tensors = load_training_tensors("train")
    val_tensors = load_training_tensors("val")
    class_names = load_class_names()
    train_indices = _stratified_indices(
        train_tensors["labels"].numpy(),
        config.SMOKE_TRAIN_IMAGES,
        config.SEED,
    )
    val_indices = _stratified_indices(
        val_tensors["labels"].numpy(),
        config.SMOKE_VAL_IMAGES,
        config.SEED + 1,
    )
    train_small = _subset(train_tensors, train_indices)
    val_small = _subset(val_tensors, val_indices)

    checks: list[dict[str, Any]] = []

    for key in ("F2", "F3"):
        model = build_fusion_model(key, seed=config.SEED)
        counts = count_parameters(model)
        image = torch.randn(8, config.IMAGE_V512_DIM)
        text = torch.randn(8, config.TEXT_HIDDEN_DIM)
        with torch.no_grad():
            if key == "F3":
                logits, gate = model(image, text, return_gate=True)
                gate_ok = bool(
                    torch.isfinite(gate).all()
                    and float(gate.min()) >= 0.0
                    and float(gate.max()) <= 1.0
                    and tuple(gate.shape) == (8, 1)
                )
            else:
                logits = model(image, text)
                gate_ok = True
        checks.append(
            _check(
                f"parametres_et_forward_{key}",
                counts["total"] == expected_parameter_count(key)
                and tuple(logits.shape) == (8, config.NUM_CLASSES)
                and gate_ok,
                {
                    "parameters": counts,
                    "expected": expected_parameter_count(key),
                    "logits_shape": list(logits.shape),
                    "gate_ok": gate_ok,
                },
            )
        )

    strict_mask, strict_details = strict_val_mask()
    grid = late_fusion_grid(val_tensors, strict_mask)
    grid_finite = all(
        np.isfinite(float(row["metrics"]["f1_macro"])) for row in grid["grid"]
    )
    checks.append(
        _check(
            "fusion_tardive",
            grid_finite and len(grid["grid"]) == len(config.ALPHA_GRID),
            {
                "n_alphas": len(grid["grid"]),
                "best_alpha": float(grid["best"]["alpha_image"]),
                "best_f1_macro": float(grid["best"]["metrics"]["f1_macro"]),
                "strict_n": int(strict_details["n_images"]),
                "strict_classes": int(strict_details["n_classes"]),
            },
        )
    )

    trained: dict[str, dict[str, Any]] = {}
    for key in ("F2", "F3"):
        checkpoint = config.SMOKE_DIR / f"{key.lower()}_seed{config.SEED}.pt"
        history = config.SMOKE_DIR / f"{key.lower()}_history.csv"
        result = train_fusion(
            key,
            config.SEED,
            train_small,
            val_small,
            class_names,
            max_epochs=config.SMOKE_EPOCHS,
            max_batches=config.SMOKE_BATCHES,
            patience=config.SMOKE_EPOCHS,
            checkpoint_path=checkpoint,
            history_path=history,
            verbose=True,
        )
        trained[key] = result
        before = evaluate_fusion(result["model"], key, val_small)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        reloaded = build_fusion_model(key)
        reloaded.load_state_dict(payload["model_state"])
        reloaded.eval()
        after = evaluate_fusion(reloaded, key, val_small)
        equal, difference = _predictions_equal(before["scores"], after["scores"])
        checks.append(
            _check(
                f"entrainement_et_rechargement_{key}",
                bool(np.isfinite(result["best_val_f1_macro"]))
                and len(result["history"]) >= 1
                and equal,
                {
                    "best_epoch": result["best_epoch"],
                    "best_val_f1_macro": result["best_val_f1_macro"],
                    "n_epochs_done": len(result["history"]),
                    "checkpoint": str(checkpoint),
                    "reload_max_abs_diff": difference,
                },
            )
        )
        if key == "F3":
            gate = evaluate_fusion(result["model"], "F3", val_small)["gate"]
            checks.append(
                _check(
                    "porte_F3",
                    bool(
                        np.isfinite(gate["mean"])
                        and np.isfinite(gate["std"])
                        and 0.0 <= gate["mean"] <= 1.0
                    ),
                    gate,
                )
            )

    repeat = train_fusion(
        "F2",
        config.SEED,
        train_small,
        val_small,
        class_names,
        max_epochs=config.SMOKE_EPOCHS,
        max_batches=config.SMOKE_BATCHES,
        patience=config.SMOKE_EPOCHS,
        checkpoint_path=None,
        history_path=None,
        verbose=False,
    )
    determinism_diff = abs(
        float(repeat["best_val_f1_macro"]) - float(trained["F2"]["best_val_f1_macro"])
    )
    checks.append(
        _check(
            "determinisme_F2",
            determinism_diff <= 1e-12,
            {
                "first_f1_macro": float(trained["F2"]["best_val_f1_macro"]),
                "repeat_f1_macro": float(repeat["best_val_f1_macro"]),
                "absolute_diff": determinism_diff,
            },
        )
    )

    final_paths = [
        config.experiment_dir("F2"),
        config.experiment_dir("F3"),
        config.SELECTION_JSON,
    ]
    existing_final = [str(path) for path in final_paths if Path(path).exists()]
    checks.append(
        _check(
            "aucune_sortie_finale",
            not existing_final,
            {"existing": existing_final, "smoke_dir": str(config.SMOKE_DIR)},
        )
    )

    failed = [item for item in checks if item["status"] != "ok"]
    payload = {
        "phase": 4,
        "model": "multimodal_fusion",
        "timestamp": now_string(),
        "status": "ok" if not failed else "failed",
        "duration_s": round(time.time() - started_at, 2),
        "policy": {
            "train_only_learning": True,
            "validation_only_selection": True,
            "test_sealed": True,
            "smoke_only": True,
        },
        "subsets": {
            "train": int(len(train_indices)),
            "val": int(len(val_indices)),
            "train_classes": int(len(np.unique(train_small["labels"].numpy()))),
            "val_classes": int(len(np.unique(val_small["labels"].numpy()))),
        },
        "checks": checks,
        "trained": {
            key: {
                "best_epoch": value["best_epoch"],
                "best_val_f1_macro": value["best_val_f1_macro"],
                "parameters": value["parameters"],
            }
            for key, value in trained.items()
        },
        "artifacts": {
            "smoke_dir": str(config.SMOKE_DIR),
            "report": str(config.SMOKE_TEST_JSON),
        },
    }
    write_json(config.SMOKE_TEST_JSON, payload)
    print(f"Smoke test : {payload['status']} ({payload['duration_s']:.1f} s)")
    for item in checks:
        print(f"  [{item['status']:6s}] {item['name']}")
    if failed:
        raise RuntimeError(f"Smoke test echoue : {[item['name'] for item in failed]}")
    return payload


def main() -> int:
    configure_threads(config.NUM_THREADS)
    run_smoke_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
