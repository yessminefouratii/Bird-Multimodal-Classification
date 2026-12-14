"""Sélection du modèle Text-only sur Validation uniquement.

Le script lit exclusivement les `metrics_val.json` produits par les
expériences E1–E4. Il ne lit ni n'écrit aucune métrique de Test.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from . import config
from .utils import ensure_directories, now_string, read_json, write_json


def _load_experiments() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in config.EXPERIMENT_ORDER:
        exp_dir = config.experiment_dir(key)
        metrics_path = exp_dir / "metrics_val.json"
        if not metrics_path.exists():
            print(f"[sélection] {key} ignoré : {metrics_path} absent.")
            continue
        payload = read_json(metrics_path)
        if bool(payload.get("test_used_for_selection", False)):
            raise RuntimeError(
                f"{key} déclare avoir utilisé le Test pour la sélection. "
                "La sélection est interdite."
            )
        if "test" in {str(k).lower() for k in payload.keys()}:
            # Un fichier de validation ne doit contenir aucune métrique de Test.
            raise RuntimeError(f"{key} contient une clé Test dans metrics_val.json.")
        cfg = config.EXPERIMENTS[key]
        val_metrics = payload.get("val_metrics", {})
        parameters = payload.get("parameters", {})
        row = {
            "experiment": key,
            "display_name": cfg["display_name"],
            "kind": cfg["kind"],
            "complexity_rank": int(cfg["complexity_rank"]),
            "val_f1_macro": float(payload["best_val_f1_macro"]),
            "val_accuracy": float(val_metrics.get("accuracy", float("nan"))),
            "val_f1_weighted": float(val_metrics.get("f1_weighted", float("nan"))),
            "val_top3_accuracy": float(val_metrics.get("top3_accuracy", float("nan"))),
            "val_top5_accuracy": float(val_metrics.get("top5_accuracy", float("nan"))),
            "val_precision_macro": float(val_metrics.get("precision_macro", float("nan"))),
            "val_recall_macro": float(val_metrics.get("recall_macro", float("nan"))),
            "n_parameters": int(parameters.get("total", 0)),
            "trainable_parameters": int(
                parameters.get("trainable", parameters.get("total", 0))
            ),
            "training_seconds": float(payload.get("training_seconds", 0.0)),
            "best_epoch": payload.get("best_epoch"),
            "best_C": (payload.get("best_hyperparameters") or {}).get("C"),
            "metrics_val_path": str(metrics_path),
            "experiment_dir": str(exp_dir),
            "val_metrics": val_metrics,
        }
        rows.append(row)
    if not rows:
        raise FileNotFoundError(
            "Aucun metrics_val.json trouvé. Lancez les expériences E1–E4 "
            "avant la sélection."
        )
    return rows


def _select(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    top_f1 = max(float(row["val_f1_macro"]) for row in rows)
    threshold = top_f1 - float(config.SELECTION_TIE_MARGIN)
    candidates = [row for row in rows if float(row["val_f1_macro"]) >= threshold]
    candidates.sort(
        key=lambda row: (
            int(row["complexity_rank"]),
            -float(row["val_f1_macro"]),
        )
    )
    selected = candidates[0]
    ranked = sorted(
        rows,
        key=lambda row: (-float(row["val_f1_macro"]), int(row["complexity_rank"])),
    )
    return selected, ranked


def _copy_best_artifact(selected: dict[str, Any]) -> Path:
    exp_dir = Path(selected["experiment_dir"])
    ensure_directories(config.MODEL_DIR)
    # Nettoyage des copies Text-only précédentes, jamais des artefacts Image-only.
    for stale in (config.BEST_TORCH_CHECKPOINT, config.BEST_LINEAR_MODEL):
        if stale.exists():
            stale.unlink()

    if selected["kind"] == "linear_svm":
        source = exp_dir / "model.joblib"
        destination = config.BEST_LINEAR_MODEL
        artifact_type = "joblib_linear_svm"
    else:
        source = exp_dir / "best.pt"
        destination = config.BEST_TORCH_CHECKPOINT
        artifact_type = "torch_checkpoint"
    if not source.exists():
        raise FileNotFoundError(f"Artefact sélectionné introuvable : {source}")
    shutil.copy2(source, destination)
    selected["artifact_type"] = artifact_type
    selected["checkpoint_path"] = str(destination)
    return destination


def main() -> int:
    ensure_directories(config.REPORT_DIR)
    rows = _load_experiments()
    selected, ranked = _select(rows)

    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
        row["selected"] = bool(row["experiment"] == selected["experiment"])

    _copy_best_artifact(selected)

    table = pd.DataFrame(
        [
            {
                "rank": row["rank"],
                "experiment": row["experiment"],
                "display_name": row["display_name"],
                "val_f1_macro": row["val_f1_macro"],
                "val_accuracy": row["val_accuracy"],
                "val_f1_weighted": row["val_f1_weighted"],
                "val_top3_accuracy": row["val_top3_accuracy"],
                "val_top5_accuracy": row["val_top5_accuracy"],
                "n_parameters": row["n_parameters"],
                "training_seconds": row["training_seconds"],
                "best_epoch": row["best_epoch"],
                "best_C": row["best_C"],
                "selected": row["selected"],
            }
            for row in ranked
        ]
    )
    table.to_csv(config.EXPERIMENTS_CSV, index=False, encoding="utf-8", float_format="%.6f")

    payload = {
        "timestamp": now_string(),
        "phase": 3,
        "model": "text_only",
        "selection_metric": "val_f1_macro",
        "selection_tie_margin": float(config.SELECTION_TIE_MARGIN),
        "selection_rule": (
            "Meilleur F1 macro de Validation ; à moins de 1 point, préférence "
            "au modèle le plus simple (E1 < E2 < E3 < E4)."
        ),
        "selected_experiment": selected["experiment"],
        "display_name": selected["display_name"],
        "kind": selected["kind"],
        "selected_val_f1_macro": float(selected["val_f1_macro"]),
        "selected_val_metrics": selected["val_metrics"],
        "selected_best_epoch": selected["best_epoch"],
        "selected_best_C": selected["best_C"],
        "checkpoint_path": selected["checkpoint_path"],
        "artifact_type": selected["artifact_type"],
        "parameters": {
            "total": selected["n_parameters"],
            "trainable": selected["trainable_parameters"],
        },
        "all_experiments": [
            {
                "rank": row["rank"],
                "experiment": row["experiment"],
                "display_name": row["display_name"],
                "val_f1_macro": row["val_f1_macro"],
                "val_accuracy": row["val_accuracy"],
                "val_f1_weighted": row["val_f1_weighted"],
                "val_top3_accuracy": row["val_top3_accuracy"],
                "val_top5_accuracy": row["val_top5_accuracy"],
                "n_parameters": row["n_parameters"],
                "training_seconds": row["training_seconds"],
                "best_epoch": row["best_epoch"],
                "best_C": row["best_C"],
                "selected": row["selected"],
            }
            for row in ranked
        ],
        "test_used_for_selection": False,
        "test_evaluated": False,
        "note": "Sélection réalisée exclusivement sur le split Validation.",
    }
    write_json(config.SELECTION_JSON, payload)
    write_json(config.SELECTION_REPORT_JSON, payload)

    print("=" * 78)
    print("PHASE 3 TEXT-ONLY — SÉLECTION SUR VALIDATION")
    print("=" * 78)
    for row in ranked:
        marker = "← sélectionné" if row["selected"] else ""
        print(
            f"  {row['rank']}. {row['experiment']} {row['display_name']} | "
            f"F1 macro {row['val_f1_macro']:.4f} | {marker}"
        )
    print(f"Sélection : {selected['experiment']} — {selected['display_name']}")
    print(f"Artefact : {selected['checkpoint_path']}")
    print("Le Test interne n'a pas été utilisé pour la sélection.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
