"""Évaluation finale, unique, du modèle Text-only sur le Test interne.

Le script exige `--confirm-test` et refuse une seconde évaluation sans
`--overwrite`. Il évalue le modèle choisi sur Validation, puis produit aussi
l'analyse secondaire sur les 373 images sans correspondance textuelle exacte
de même espèce dans Train.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config
from .data import (
    CaptionSequenceDataset,
    DenseFeatureDataset,
    IndexDataset,
    compute_duplicate_audit,
    load_split_tables,
    load_text_data,
    make_loader,
)
from .metrics import (
    classification_report_frame,
    compute_metrics,
    confusion_matrix_array,
    pseudo_probabilities_from_decision,
    top_confused_pairs,
)
from .model import build_model
from .train_text_only import _evaluate_torch
from .utils import (
    configure_threads,
    ensure_directories,
    environment_info,
    load_checkpoint,
    now_string,
    read_json,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation finale Text-only")
    parser.add_argument("--confirm-test", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def _load_selection() -> dict[str, Any]:
    if not config.SELECTION_JSON.exists():
        raise FileNotFoundError(
            f"Sélection introuvable : {config.SELECTION_JSON}. "
            "Lancez select_text_model.py avant l'évaluation."
        )
    selection = read_json(config.SELECTION_JSON)
    if bool(selection.get("test_used_for_selection", False)):
        raise RuntimeError("La sélection déclare avoir utilisé le Test : évaluation refusée.")
    return selection


def _test_dataset(experiment_key: str, data):
    n_images = data.test.n_images
    indices = np.arange(n_images, dtype=np.int64)
    if experiment_key == "E2":
        return IndexDataset(data.test.labels, indices)
    if experiment_key == "E3":
        return DenseFeatureDataset(data.test.glove_mean, data.test.labels, indices)
    if experiment_key == "E4":
        return CaptionSequenceDataset(
            data.token_ids,
            data.test.caption_rows,
            data.test.labels,
            indices,
        )
    raise ValueError(f"Pas de dataset PyTorch pour {experiment_key}.")


def _evaluate_linear_svm(selection: dict[str, Any], data):
    model_path = Path(selection["checkpoint_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle LinearSVC introuvable : {model_path}")
    model = joblib.load(model_path)
    decision = model.decision_function(data.test.tfidf)
    scores = pseudo_probabilities_from_decision(decision)
    predictions = model.predict(data.test.tfidf).astype(np.int64)
    if not np.array_equal(predictions, scores.argmax(axis=1)):
        raise RuntimeError(
            "Les prédictions LinearSVC ne correspondent pas à l'argmax des scores."
        )
    metrics = compute_metrics(
        data.test.labels,
        predictions,
        y_score=scores,
        loss=None,
    )
    metrics["loss_ce"] = None
    rows = np.arange(data.test.n_images, dtype=np.int64)
    return metrics, data.test.labels.copy(), predictions, scores, rows, None, model


def _evaluate_torch_model(selection: dict[str, Any], data, batch_size: int):
    key = str(selection["selected_experiment"])
    model = build_model(
        key,
        glove_embeddings=data.embeddings if key == "E4" else None,
    )
    checkpoint = load_checkpoint(Path(selection["checkpoint_path"]), model=model)
    checkpoint_classes = list(checkpoint.get("class_names", []))
    if checkpoint_classes and checkpoint_classes != data.class_names:
        raise RuntimeError("Les classes du checkpoint ne correspondent pas au mapping actuel.")
    model.eval()
    dataset = _test_dataset(key, data)
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False)
    metrics, y_true, y_pred, scores, rows, loss = _evaluate_torch(
        model,
        key,
        loader,
        data.test,
        max_batches=None,
        desc="Test interne",
    )
    return metrics, y_true, y_pred, scores, rows, loss, model, checkpoint


def _predictions_frame(
    data,
    rows: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    strict_mask: np.ndarray,
) -> pd.DataFrame:
    class_names = data.class_names
    image_ids = data.test.image_ids[rows]
    true_species = [class_names[int(label)] for label in y_true]
    predicted_species = [class_names[int(label)] for label in y_pred]
    confidence = scores.max(axis=1)
    true_probability = scores[np.arange(len(y_true)), y_true]
    true_rank = (scores > true_probability[:, None]).sum(axis=1) + 1
    top3 = np.argsort(-scores, axis=1)[:, :3]
    top5 = np.argsort(-scores, axis=1)[:, :5]
    top3_correct = (top3 == y_true[:, None]).any(axis=1)
    top5_correct = (top5 == y_true[:, None]).any(axis=1)
    return pd.DataFrame(
        {
            "image_id": image_ids,
            "true_label": y_true.astype(int),
            "true_species": true_species,
            "predicted_label": y_pred.astype(int),
            "predicted_species": predicted_species,
            "confidence": confidence.astype(float),
            "correct": (y_pred == y_true).astype(bool),
            "top3_correct": top3_correct.astype(bool),
            "top5_correct": top5_correct.astype(bool),
            "true_class_probability": true_probability.astype(float),
            "true_class_rank": true_rank.astype(int),
            "strict_subset": strict_mask.astype(bool),
        }
    )


def _metrics_table_row(
    split: str,
    metrics: dict[str, Any],
    loss: float | None,
) -> dict[str, Any]:
    return {
        "split": split,
        "n": int(metrics["n"]),
        "loss": loss if loss is not None else np.nan,
        "accuracy": float(metrics["accuracy"]),
        "precision_macro": float(metrics["precision_macro"]),
        "recall_macro": float(metrics["recall_macro"]),
        "f1_macro": float(metrics["f1_macro"]),
        "f1_weighted": float(metrics["f1_weighted"]),
        "top3_accuracy": float(metrics["top3_accuracy"]),
        "top5_accuracy": float(metrics["top5_accuracy"]),
    }


def main() -> int:
    args = parse_args()
    if not args.confirm_test:
        print(
            "Évaluation du Test interne bloquée : ajoutez explicitement "
            "--confirm-test.\nLe Test ne doit être évalué qu'une seule fois, "
            "après sélection sur Validation."
        )
        return 2
    if config.TEST_EVALUATED_JSON.exists() and not args.overwrite:
        print(
            f"Une évaluation du Test existe déjà : {config.TEST_EVALUATED_JSON}\n"
            "Utilisez --overwrite uniquement si vous assumez une réévaluation explicite."
        )
        return 2

    configure_threads(args.num_threads)
    set_seed(args.seed)
    ensure_directories(config.REPORT_DIR)
    selection = _load_selection()
    key = str(selection["selected_experiment"])
    cfg = config.EXPERIMENTS[key]

    print("=" * 78)
    print("PHASE 3 TEXT-ONLY — ÉVALUATION FINALE SUR LE TEST INTERNE")
    print("=" * 78)
    print(f"Modèle sélectionné : {key} — {cfg['display_name']}")
    print(f"Validation F1 macro : {float(selection['selected_val_f1_macro']):.4f}")

    data = load_text_data(
        load_tfidf=cfg["kind"] in {"linear_svm", "tfidf_mlp"},
        load_glove_mean=cfg["kind"] == "glove_mean_mlp",
        load_token_ids=cfg["kind"] == "textcnn_attention",
        load_embeddings=cfg["kind"] == "textcnn_attention",
        verbose=True,
    )

    if cfg["kind"] == "linear_svm":
        metrics, y_true, y_pred, scores, rows, loss, _ = _evaluate_linear_svm(
            selection, data
        )
        checkpoint_info = {
            "path": selection["checkpoint_path"],
            "kind": "linear_svm",
            "C": selection.get("selected_best_C"),
            "selection_metric": "val_f1_macro",
            "selected_val_f1_macro": float(selection["selected_val_f1_macro"]),
        }
    else:
        metrics, y_true, y_pred, scores, rows, loss, _model, checkpoint = _evaluate_torch_model(
            selection, data, args.batch_size
        )
        checkpoint_info = {
            "path": selection["checkpoint_path"],
            "kind": cfg["kind"],
            "epoch": checkpoint.get("epoch"),
            "best_val_macro_f1": float(checkpoint.get("best_val_macro_f1", 0.0)),
            "selection_metric": "val_f1_macro",
            "selected_val_f1_macro": float(selection["selected_val_f1_macro"]),
        }

    # Analyse secondaire : images du Test sans correspondance exacte de même
    # espèce dans Train. Elle ne sert jamais à sélectionner le modèle.
    _, train_captions, _ = load_split_tables("train")
    _, test_captions, _ = load_split_tables("test")
    audit = compute_duplicate_audit(train_captions, test_captions)
    strict_ids = np.asarray(audit["strict_image_ids"], dtype=np.int64)
    image_ids = data.test.image_ids[rows]
    strict_mask = np.isin(image_ids, strict_ids)
    strict_y_true = y_true[strict_mask]
    strict_y_pred = y_pred[strict_mask]
    strict_scores = scores[strict_mask]
    strict_loss = None
    if loss is not None:
        true_probs = strict_scores[np.arange(len(strict_y_true)), strict_y_true]
        strict_loss = float(-np.log(np.clip(true_probs, 1e-12, 1.0)).mean())
    strict_metrics = compute_metrics(
        strict_y_true,
        strict_y_pred,
        y_score=strict_scores,
        loss=strict_loss,
    )
    strict_metrics["loss_ce"] = strict_loss
    strict_predictions = _predictions_frame(
        data, rows[strict_mask], strict_y_true, strict_y_pred, strict_scores, strict_mask[strict_mask]
    )

    report_frame = classification_report_frame(y_true, y_pred, data.class_names)
    matrix = confusion_matrix_array(y_true, y_pred, normalize=False)
    matrix_normalized = confusion_matrix_array(y_true, y_pred, normalize=True)
    confused_pairs = top_confused_pairs(matrix, data.class_names, top_n=30)

    # Prédictions détaillées, au niveau image.
    predictions = _predictions_frame(data, rows, y_true, y_pred, scores, strict_mask)
    predictions.to_csv(
        config.PREDICTIONS_TEST_CSV, index=False, encoding="utf-8", float_format="%.6f"
    )
    strict_predictions.to_csv(
        config.STRICT_SUBSET_PREDICTIONS_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    np.save(config.TEST_PROBABILITIES_NPY, scores)
    np.save(config.TEST_TRUE_LABELS_NPY, y_true.astype(np.int64))
    report_frame.to_csv(
        config.CLASSIFICATION_REPORT_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    matrix_frame = pd.DataFrame(matrix.astype(int))
    matrix_frame.insert(0, "true_species", data.class_names)
    matrix_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    matrix_frame.to_csv(config.CONFUSION_MATRIX_CSV, index=False, encoding="utf-8")

    normalized_frame = pd.DataFrame(matrix_normalized.astype(float))
    normalized_frame.insert(0, "true_species", data.class_names)
    normalized_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    normalized_frame.to_csv(
        config.CONFUSION_MATRIX_NORMALIZED_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    pd.DataFrame(
        confused_pairs,
        columns=[
            "true_label",
            "true_species",
            "predicted_label",
            "predicted_species",
            "count",
            "true_support",
            "rate_within_species",
        ],
    ).to_csv(config.TOP_CONFUSED_CSV, index=False, encoding="utf-8", float_format="%.6f")

    strict_report = classification_report_frame(
        strict_y_true, strict_y_pred, data.class_names
    )
    strict_matrix = confusion_matrix_array(strict_y_true, strict_y_pred, normalize=False)
    strict_report.to_csv(
        config.STRICT_SUBSET_CLASSIFICATION_REPORT_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    strict_matrix_frame = pd.DataFrame(strict_matrix.astype(int))
    strict_matrix_frame.insert(0, "true_species", data.class_names)
    strict_matrix_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    strict_matrix_frame.to_csv(
        config.STRICT_SUBSET_CONFUSION_MATRIX_CSV,
        index=False,
        encoding="utf-8",
    )

    val_metrics = selection["selected_val_metrics"]
    table_rows = [
        _metrics_table_row(
            "validation_best", val_metrics, val_metrics.get("loss_ce")
        ),
        _metrics_table_row("test_internal", metrics, loss),
        _metrics_table_row("strict_subset", strict_metrics, strict_loss),
    ]
    pd.DataFrame(table_rows).to_csv(
        config.METRICS_TABLE_CSV, index=False, encoding="utf-8", float_format="%.6f"
    )

    strict_payload = {
        "definition": (
            "Images du Test sans aucune description dont le texte original exact "
            "existe dans Train avec le même label."
        ),
        "audit": {k: v for k, v in audit.items() if k not in ("strict_image_ids", "strict_labels")},
        "n_images": int(strict_metrics["n"]),
        "n_classes": int(len(np.unique(strict_y_true))),
        "metrics": strict_metrics,
        "test_used_for_selection": False,
        "note": (
            "Analyse secondaire de robustesse ; elle n'a jamais servi à choisir "
            "le modèle ni les hyperparamètres."
        ),
    }
    write_json(config.STRICT_SUBSET_METRICS_JSON, strict_payload)

    metrics_payload = {
        "phase": 3,
        "model": "text_only",
        "selected_experiment": key,
        "display_name": cfg["display_name"],
        "kind": cfg["kind"],
        "evaluated_at": now_string(),
        "split": "test_internal",
        "n": int(metrics["n"]),
        "metrics": metrics,
        "strict_subset": strict_payload,
        "checkpoint": checkpoint_info,
        "selection": {
            "metric": "val_f1_macro",
            "selected_val_f1_macro": float(selection["selected_val_f1_macro"]),
            "selected_val_metrics": val_metrics,
            "test_used_for_selection": False,
            "test_evaluated_once": True,
            "tie_margin": float(config.SELECTION_TIE_MARGIN),
        },
        "environment": environment_info(),
        "test_used_for_selection": False,
        "test_evaluated_once": True,
    }
    write_json(config.METRICS_JSON, metrics_payload)
    write_json(
        config.TEST_EVALUATED_JSON,
        {
            "evaluated_at": metrics_payload["evaluated_at"],
            "selected_experiment": key,
            "checkpoint": checkpoint_info,
            "metrics": metrics,
            "strict_subset_metrics": {
                "n": int(strict_metrics["n"]),
                "n_classes": int(len(np.unique(strict_y_true))),
                "metrics": strict_metrics,
            },
            "note": (
                "Évaluation unique du Test interne. Aucune sélection de modèle "
                "sur ce split. Analyse secondaire sur 373 images."
            ),
        },
    )

    print("-" * 78)
    print(
        f"Test interne : F1 macro {float(metrics['f1_macro']):.4f} | "
        f"accuracy {float(metrics['accuracy']):.4f} | "
        f"Top-5 {float(metrics['top5_accuracy']):.4f}"
    )
    print(
        f"Sous-ensemble strict : n={int(strict_metrics['n'])} | "
        f"F1 macro {float(strict_metrics['f1_macro']):.4f} | "
        f"accuracy {float(strict_metrics['accuracy']):.4f}"
    )
    print("Évaluation unique terminée. Le Test ne doit plus être utilisé pour sélectionner.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
