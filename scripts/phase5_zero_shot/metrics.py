"""Metric computation for Phase 5 zero-shot predictions (labels already unsealed)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    class_table: pd.DataFrame,
) -> dict[str, Any]:
    labels = np.arange(len(class_table), dtype=np.int64)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    f1_weighted = float(
        precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)[2]
    )
    per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    top3_hits = 0
    top5_hits = 0
    top3_order = np.argsort(-scores, axis=1)[:, :3]
    top5_order = np.argsort(-scores, axis=1)[:, :5]
    top3_hits = int(sum(int(y_true[i]) in top3_order[i].tolist() for i in range(len(y_true))))
    top5_hits = int(sum(int(y_true[i]) in top5_order[i].tolist() for i in range(len(y_true))))

    top1_scores = scores[np.arange(len(y_true)), y_pred]
    sorted_scores = np.sort(scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    correct = y_true == y_pred

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_species = pd.DataFrame(
        {
            "target": labels,
            "species_id": class_table["species_id"].to_numpy(dtype=np.int64),
            "species_name": class_table["species_name"].to_numpy(),
            "support": support.astype(int),
            "correct": [int(cm[i, i]) for i in labels],
            "accuracy": np.divide(np.diag(cm), np.maximum(support, 1)),
            "precision": per_precision,
            "recall": per_recall,
            "f1": per_f1,
        }
    )

    # Best/worst ranked by F1 then accuracy then support.
    ranked = per_species.sort_values(["f1", "accuracy", "support"], ascending=[False, False, False]).reset_index(drop=True)
    best = ranked.head(10).to_dict(orient="records")
    worst = ranked.tail(10).sort_values(["f1", "accuracy"], ascending=[True, True]).to_dict(orient="records")

    # Most frequent off-diagonal confusions.
    confusions = []
    for true_idx in labels:
        for pred_idx in labels:
            if true_idx == pred_idx:
                continue
            count = int(cm[true_idx, pred_idx])
            if count > 0:
                confusions.append(
                    {
                        "true_target": int(true_idx),
                        "true_species_id": int(class_table.iloc[true_idx]["species_id"]),
                        "true_species": class_table.iloc[true_idx]["species_name"],
                        "pred_target": int(pred_idx),
                        "pred_species_id": int(class_table.iloc[pred_idx]["species_id"]),
                        "pred_species": class_table.iloc[pred_idx]["species_name"],
                        "count": count,
                        "pct_of_true_class": round(count / max(int(support[true_idx]), 1) * 100, 2),
                    }
                )
    confusions.sort(key=lambda row: (-row["count"], row["true_species"], row["pred_species"]))

    def dist(values: np.ndarray) -> dict[str, float]:
        values = np.asarray(values, dtype=np.float64)
        return {
            "n": int(values.size),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "median": float(np.median(values)),
            "min": float(values.min()),
            "max": float(values.max()),
            "p05": float(np.quantile(values, 0.05)),
            "p95": float(np.quantile(values, 0.95)),
        }

    similarity = {
        "top1_cosine_all": dist(top1_scores),
        "top1_cosine_correct": dist(top1_scores[correct]),
        "top1_cosine_incorrect": dist(top1_scores[~correct]),
        "margin_top1_minus_top2_all": dist(margins),
        "margin_top1_minus_top2_correct": dist(margins[correct]),
        "margin_top1_minus_top2_incorrect": dist(margins[~correct]),
    }

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_table["species_name"].tolist(),
        zero_division=0,
        digits=4,
    )

    return {
        "n_images": int(len(y_true)),
        "n_classes": int(len(labels)),
        "accuracy_top1": accuracy,
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": f1_weighted,
        "top3_accuracy": top3_hits / len(y_true),
        "top5_accuracy": top5_hits / len(y_true),
        "top3_hits": top3_hits,
        "top5_hits": top5_hits,
        "top1_hits": int(correct.sum()),
        "per_species": per_species,
        "best_species": best,
        "worst_species": worst,
        "confusions": confusions,
        "confusion_matrix": cm,
        "similarity": similarity,
        "classification_report": report,
    }
