"""Evaluate frozen zero-shot predictions against sealed Unseen labels.

Produces the required CSV deliverables, classification reports and an
evaluation JSON used by the report and figures. No model is loaded here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CACHE_DIR,
    PREDICTIONS_DIR,
    SEALED_DIR,
    ZERO_SHOT_IMAGES_CSV,
    ensure_dirs,
    file_record,
    sha256_file,
    utc_now,
    write_json,
)
from metrics import compute_metrics

CLASSES_CSV = CACHE_DIR / "unseen_classes.csv"
LABELS_CSV = SEALED_DIR / "unseen_labels.csv"
SEALED_MANIFEST = SEALED_DIR / "sealed_labels_manifest.json"
FREEZE_JSON = PREDICTIONS_DIR / "predictions_freeze.json"
EVAL_JSON = PREDICTIONS_DIR / "zero_shot_evaluation.json"
METRICS_CSV = Path("data/reports/07_zero_shot/zero_shot_metrics.csv")
PER_SPECIES_CSV = Path("data/reports/07_zero_shot/zero_shot_per_species.csv")
PREDICTIONS_CSV = Path("data/reports/07_zero_shot/zero_shot_predictions.csv")
CONFUSION_PRIMARY_CSV = Path("data/reports/07_zero_shot/zero_shot_confusion_matrix.csv")
CONFUSION_LONG_CSV = Path("data/reports/07_zero_shot/zero_shot_confusion_matrix_long.csv")
TOP_CONFUSIONS_CSV = Path("data/reports/07_zero_shot/zero_shot_top_confusions.csv")


def project_path(path: Path) -> Path:
    from common import PROJECT_ROOT

    return PROJECT_ROOT / path


def verify_frozen_inputs() -> dict:
    freeze = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    sealed = json.loads(SEALED_MANIFEST.read_text(encoding="utf-8"))
    if sealed["predictions_freeze_sha256"] != sha256_file(FREEZE_JSON):
        raise RuntimeError("Prediction freeze manifest hash does not match sealed-label manifest")
    for variant in ("zs1", "zs2"):
        record = freeze["variants"][variant]
        predictions_path = project_path(Path(record["predictions"]["path"]))
        scores_path = project_path(Path(record["scores"]["path"]))
        if sha256_file(predictions_path) != record["predictions"]["sha256"]:
            raise RuntimeError(f"Frozen predictions changed for {variant}")
        if sha256_file(scores_path) != record["scores"]["sha256"]:
            raise RuntimeError(f"Frozen scores changed for {variant}")
    return freeze


def build_prediction_table(config: str, scores: np.ndarray, labels: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    image_ids = labels["image_id"].to_numpy(dtype=np.int64)
    if image_ids.tolist() != pd.read_csv(ZERO_SHOT_IMAGES_CSV, usecols=["image_id"])["image_id"].tolist():
        raise RuntimeError("Label order does not match image table")
    order = np.argsort(-scores, axis=1)
    predicted = order[:, 0]
    y_true = labels["target"].to_numpy(dtype=np.int64)
    ranks = np.empty(len(y_true), dtype=np.int64)
    for i in range(len(y_true)):
        ranks[i] = int(np.where(order[i] == y_true[i])[0][0]) + 1
    table = pd.DataFrame(
        {
            "config": config,
            "image_id": image_ids,
            "true_target": y_true,
            "true_species_id": labels["species_id"].to_numpy(dtype=np.int64),
            "true_species": labels["species_name"].to_numpy(),
            "predicted_target": predicted.astype(np.int64),
            "predicted_species": classes["species_name"].to_numpy()[predicted],
            "correct": (predicted == y_true).astype(int),
            "true_class_rank": ranks,
            "top1_cosine": scores[np.arange(len(y_true)), predicted],
            "top1_minus_top2": np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2],
        }
    )
    for rank in range(5):
        targets = order[:, rank]
        table[f"top{rank + 1}_target"] = targets.astype(np.int64)
        table[f"top{rank + 1}_species"] = classes["species_name"].to_numpy()[targets]
        table[f"top{rank + 1}_cosine"] = scores[np.arange(len(y_true)), targets].astype(np.float64)
    return table


def select_examples(config: str, predictions: pd.DataFrame, classes: pd.DataFrame) -> dict:
    correct = predictions[predictions["correct"] == 1].copy()
    incorrect = predictions[predictions["correct"] == 0].copy()
    # Deterministic, diverse correct examples: one per species, first species.
    correct["species_order"] = correct["true_target"]
    correct = correct.sort_values(["species_order", "image_id"]).drop_duplicates("true_target").head(4)
    # Confident errors: highest top-1 cosine, distinct true species.
    incorrect = incorrect.sort_values(["top1_cosine", "image_id"], ascending=[False, True]).drop_duplicates("true_target").head(4)
    def rows(frame: pd.DataFrame) -> list[dict]:
        payload = []
        for row in frame.itertuples(index=False):
            payload.append(
                {
                    "config": config,
                    "image_id": int(row.image_id),
                    "true_species": row.true_species,
                    "predicted_species": row.predicted_species,
                    "correct": int(row.correct),
                    "top1_cosine": float(row.top1_cosine),
                    "top5": [
                        {"rank": rank + 1, "species": getattr(row, f"top{rank + 1}_species"), "cosine": float(getattr(row, f"top{rank + 1}_cosine"))}
                        for rank in range(5)
                    ],
                }
            )
        return payload
    return {"correct": rows(correct), "incorrect": rows(incorrect)}


def main() -> int:
    ensure_dirs()
    freeze = verify_frozen_inputs()
    classes = pd.read_csv(CLASSES_CSV)
    labels = pd.read_csv(LABELS_CSV)
    if len(labels) != 2933 or labels["target"].nunique() != 50:
        raise ValueError("Unexpected sealed label table")

    all_predictions = []
    metrics_rows = []
    per_species_rows = []
    confusion_long = []
    top_confusions_rows = []
    evaluation = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "protocol": "Frozen label-free predictions evaluated once against sealed Unseen labels.",
        "predictions_freeze_sha256": sha256_file(FREEZE_JSON),
        "labels_sha256": file_record(LABELS_CSV)["sha256"],
        "variants": {},
    }

    for config in ("zs1", "zs2"):
        scores = np.load(project_path(Path(freeze["variants"][config]["scores"]["path"])))
        predictions = build_prediction_table(config, scores, labels, classes)
        # Check frozen label-free predictions are exactly reproduced.
        frozen = pd.read_csv(project_path(Path(freeze["variants"][config]["predictions"]["path"])))
        if frozen["image_id"].tolist() != predictions["image_id"].tolist():
            raise RuntimeError("Image order differs from frozen predictions")
        if frozen["top1_target"].tolist() != predictions["predicted_target"].tolist():
            raise RuntimeError("Top-1 predictions differ from frozen predictions")
        all_predictions.append(predictions)

        result = compute_metrics(
            predictions["true_target"].to_numpy(),
            predictions["predicted_target"].to_numpy(),
            scores,
            classes,
        )
        metrics_rows.append(
            {
                "config": config,
                "n_images": result["n_images"],
                "n_classes": result["n_classes"],
                "accuracy_top1": round(result["accuracy_top1"], 6),
                "accuracy_top1_pct": round(result["accuracy_top1"] * 100, 4),
                "precision_macro": round(result["precision_macro"], 6),
                "precision_macro_pct": round(result["precision_macro"] * 100, 4),
                "recall_macro": round(result["recall_macro"], 6),
                "recall_macro_pct": round(result["recall_macro"] * 100, 4),
                "f1_macro": round(result["f1_macro"], 6),
                "f1_macro_pct": round(result["f1_macro"] * 100, 4),
                "f1_weighted": round(result["f1_weighted"], 6),
                "f1_weighted_pct": round(result["f1_weighted"] * 100, 4),
                "top3_accuracy": round(result["top3_accuracy"], 6),
                "top3_accuracy_pct": round(result["top3_accuracy"] * 100, 4),
                "top5_accuracy": round(result["top5_accuracy"], 6),
                "top5_accuracy_pct": round(result["top5_accuracy"] * 100, 4),
            }
        )

        per_species = result["per_species"].copy()
        per_species.insert(0, "config", config)
        per_species_rows.append(per_species)

        cm = result["confusion_matrix"]
        for true_idx in range(50):
            for pred_idx in range(50):
                if cm[true_idx, pred_idx] == 0:
                    continue
                confusion_long.append(
                    {
                        "config": config,
                        "true_target": true_idx,
                        "true_species_id": int(classes.iloc[true_idx]["species_id"]),
                        "true_species": classes.iloc[true_idx]["species_name"],
                        "pred_target": pred_idx,
                        "pred_species_id": int(classes.iloc[pred_idx]["species_id"]),
                        "pred_species": classes.iloc[pred_idx]["species_name"],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
        matrix = pd.DataFrame(
            cm,
            index=[f"{int(row.target)}_{row.species_name}" for row in classes.itertuples(index=False)],
            columns=[f"{int(row.target)}_{row.species_name}" for row in classes.itertuples(index=False)],
        )
        matrix.index.name = "true_class"
        matrix.to_csv(project_path(Path(f"data/reports/07_zero_shot/zero_shot_confusion_matrix_{config}.csv")), encoding="utf-8")
        if config == "zs2":
            # Canonical required deliverable: the primary variant as a 50x50 table.
            matrix.to_csv(project_path(CONFUSION_PRIMARY_CSV), encoding="utf-8")

        for row in result["confusions"][:30]:
            top_confusions_rows.append({"config": config, **row})

        report_path = project_path(Path(f"data/reports/07_zero_shot/zero_shot_classification_report_{config}.txt"))
        report_path.write_text(result["classification_report"], encoding="utf-8")

        evaluation["variants"][config] = {
            "metrics": {key: result[key] for key in (
                "n_images", "n_classes", "accuracy_top1", "precision_macro", "recall_macro",
                "f1_macro", "f1_weighted", "top3_accuracy", "top5_accuracy", "top1_hits",
                "top3_hits", "top5_hits",
            )},
            "best_species": result["best_species"],
            "worst_species": result["worst_species"],
            "top_confusions": result["confusions"][:15],
            "similarity": result["similarity"],
            "examples": select_examples(config, predictions, classes),
        }
        print(f"{config.upper()}: acc={result['accuracy_top1']*100:.2f}% macroF1={result['f1_macro']*100:.2f}% top3={result['top3_accuracy']*100:.2f}% top5={result['top5_accuracy']*100:.2f}%")

    # Paired descriptive comparison (not a model-selection rule).
    zs1 = all_predictions[0]
    zs2 = all_predictions[1]
    both_correct = int(((zs1["correct"] == 1) & (zs2["correct"] == 1)).sum())
    zs1_only = int(((zs1["correct"] == 1) & (zs2["correct"] == 0)).sum())
    zs2_only = int(((zs1["correct"] == 0) & (zs2["correct"] == 1)).sum())
    both_wrong = int(((zs1["correct"] == 0) & (zs2["correct"] == 0)).sum())
    agreement = float((zs1["predicted_target"] == zs2["predicted_target"]).mean())
    evaluation["paired_comparison"] = {
        "both_correct": both_correct,
        "zs1_only_correct": zs1_only,
        "zs2_only_correct": zs2_only,
        "both_wrong": both_wrong,
        "top1_prediction_agreement": agreement,
        "note": "Descriptive only. No variant is selected using Unseen labels.",
    }

    predictions_all = pd.concat(all_predictions, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)
    per_species_df = pd.concat(per_species_rows, ignore_index=True)
    confusion_df = pd.DataFrame(confusion_long)
    top_confusions_df = pd.DataFrame(top_confusions_rows)

    project_path(PREDICTIONS_CSV).parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(project_path(METRICS_CSV), index=False, encoding="utf-8")
    per_species_df.to_csv(project_path(PER_SPECIES_CSV), index=False, encoding="utf-8")
    predictions_all.to_csv(project_path(PREDICTIONS_CSV), index=False, encoding="utf-8")
    confusion_df.to_csv(project_path(CONFUSION_LONG_CSV), index=False, encoding="utf-8")
    top_confusions_df.to_csv(project_path(TOP_CONFUSIONS_CSV), index=False, encoding="utf-8")

    evaluation["outputs"] = {
        "metrics_csv": file_record(project_path(METRICS_CSV)),
        "per_species_csv": file_record(project_path(PER_SPECIES_CSV)),
        "predictions_csv": file_record(project_path(PREDICTIONS_CSV)),
        "confusion_csv": file_record(project_path(CONFUSION_PRIMARY_CSV)),
        "confusion_long_csv": file_record(project_path(CONFUSION_LONG_CSV)),
        "top_confusions_csv": file_record(project_path(TOP_CONFUSIONS_CSV)),
    }
    write_json(EVAL_JSON, evaluation)
    print(f"EVALUATION_OK -> {EVAL_JSON}")
    print(metrics_df[["config", "accuracy_top1_pct", "f1_macro_pct", "top3_accuracy_pct", "top5_accuracy_pct"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
