"""Métriques de classification pour la Phase 3 Text-only."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from . import config


def _top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Top-k accuracy calculée manuellement (robuste aux petits sous-ensembles)."""
    if scores.ndim != 2 or scores.shape[0] != len(y_true):
        raise ValueError("scores doit avoir la forme (n, n_classes).")
    k = min(int(k), scores.shape[1])
    if k <= 0:
        return float("nan")
    top_k = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean((top_k == y_true[:, None]).any(axis=1)))


def compute_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_score: np.ndarray | None = None,
    num_classes: int = config.NUM_CLASSES,
    loss: float | None = None,
) -> dict[str, float | int | None]:
    """Accuracy, precision/recall/F1 macro, F1 weighted et top-k."""
    y_true_array = np.asarray(list(y_true), dtype=np.int64)
    y_pred_array = np.asarray(list(y_pred), dtype=np.int64)
    if len(y_true_array) != len(y_pred_array):
        raise ValueError("y_true et y_pred n'ont pas la même longueur.")
    if len(y_true_array) == 0:
        raise ValueError("Impossible de calculer des métriques sur un ensemble vide.")

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_array,
        y_pred_array,
        labels=list(range(num_classes)),
        average="macro",
        zero_division=0,
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true_array,
        y_pred_array,
        labels=list(range(num_classes)),
        average="weighted",
        zero_division=0,
    )
    result: dict[str, float | int | None] = {
        "n": int(len(y_true_array)),
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "f1_weighted": float(f1_weighted),
    }
    if y_score is not None:
        scores = np.asarray(y_score, dtype=np.float64)
        if scores.shape != (len(y_true_array), num_classes):
            raise ValueError(
                f"y_score doit avoir la forme ({len(y_true_array)}, {num_classes})."
            )
        result["top3_accuracy"] = _top_k_accuracy(y_true_array, scores, 3)
        result["top5_accuracy"] = _top_k_accuracy(y_true_array, scores, 5)
    if loss is not None:
        result["loss_ce"] = float(loss)
    return result


def confusion_matrix_array(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    num_classes: int = config.NUM_CLASSES,
    normalize: bool = False,
) -> np.ndarray:
    matrix = confusion_matrix(
        np.asarray(list(y_true), dtype=np.int64),
        np.asarray(list(y_pred), dtype=np.int64),
        labels=list(range(num_classes)),
    )
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=row_sums > 0,
        )
    return matrix


def classification_report_frame(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    class_names: list[str],
    num_classes: int = config.NUM_CLASSES,
) -> pd.DataFrame:
    """Rapport par espèce au format tabulaire."""
    from sklearn.metrics import classification_report

    report = classification_report(
        np.asarray(list(y_true), dtype=np.int64),
        np.asarray(list(y_pred), dtype=np.int64),
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    frame = pd.DataFrame(report).transpose()
    frame.index.name = "class"
    return frame.reset_index()


def top_confused_pairs(
    matrix: np.ndarray,
    class_names: list[str],
    top_n: int = 20,
) -> list[dict[str, object]]:
    """Paires (vraie classe → classe prédite) les plus fréquentes hors diagonale."""
    supports = matrix.sum(axis=1)
    pairs: list[dict[str, object]] = []
    for true_label in range(matrix.shape[0]):
        for predicted_label in range(matrix.shape[1]):
            if true_label == predicted_label:
                continue
            count = int(matrix[true_label, predicted_label])
            if count <= 0:
                continue
            support = int(supports[true_label])
            pairs.append(
                {
                    "true_label": int(true_label),
                    "true_species": class_names[true_label],
                    "predicted_label": int(predicted_label),
                    "predicted_species": class_names[predicted_label],
                    "count": count,
                    "true_support": support,
                    "rate_within_species": float(count / support) if support else 0.0,
                }
            )
    pairs.sort(key=lambda item: (-int(item["count"]), str(item["true_species"])))
    return pairs[:top_n]


def per_class_extremes(
    report_frame: pd.DataFrame,
    class_names: list[str],
    top_n: int = 10,
) -> dict[str, list[dict[str, object]]]:
    """Espèces les mieux et les moins bien classées selon le F1 par espèce."""
    species_rows = report_frame[report_frame["class"].isin(class_names)].copy()
    species_rows["f1-score"] = species_rows["f1-score"].astype(float)
    species_rows["precision"] = species_rows["precision"].astype(float)
    species_rows["recall"] = species_rows["recall"].astype(float)
    species_rows["support"] = species_rows["support"].astype(int)
    species_rows = species_rows.sort_values(
        ["f1-score", "support"], ascending=[False, False]
    )
    best = species_rows.head(top_n).to_dict(orient="records")
    worst = species_rows.sort_values(
        ["f1-score", "support"], ascending=[True, False]
    ).head(top_n).to_dict(orient="records")
    return {"best": best, "worst": worst}


def pseudo_probabilities_from_decision(decision: np.ndarray) -> np.ndarray:
    """Softmax stable des scores de decision_function de LinearSVC.

    LinearSVC ne fournit pas de probabilités calibrées. Cette transformation
    sert uniquement au Top-3/Top-5 et à la confiance affichée ; elle est
    documentée comme non calibrée dans le rapport.
    """
    scores = np.asarray(decision, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("decision_function doit renvoyer une matrice 2D.")
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return (exp_scores / exp_scores.sum(axis=1, keepdims=True)).astype(np.float32)
