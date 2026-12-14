#!/usr/bin/env python
"""Analyse descriptive des erreurs du modele F2 seed 44 sur le Test interne.

Le script ne charge aucun modele et ne relance aucune inference. Il lit
uniquement les predictions, probabilites et matrices deja produites par les
Phases 3 et par l'evaluation finale du Test, puis ecrit ses resultats dans
``data/reports/06_error_analysis``.

Usage :
  python -B scripts/analyze_phase4_test_errors.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "data" / "reports" / "05_final_test_evaluation"
IMAGE_DIR = PROJECT_ROOT / "data" / "reports" / "03_model_training" / "image_only"
TEXT_DIR = PROJECT_ROOT / "data" / "reports" / "03_model_training" / "text_only"
CLASS_MAPPING = PROJECT_ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
OUT_DIR = PROJECT_ROOT / "data" / "reports" / "06_error_analysis"
FIG_DIR = OUT_DIR / "figures"

CLASS_COUNT = 150
LOW_CONFIDENCE = 0.4
HIGH_CONFIDENCE_ERROR = 0.8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def pct(value: float) -> str:
    return f"{100.0 * float(value):.2f} %"


def add_check(checks: list[dict[str, Any]], name: str, condition: bool, details: Any) -> None:
    if not condition:
        raise RuntimeError(f"CONTROLE ECHOUE [{name}] : {details}")
    checks.append({"name": name, "status": "ok", "details": details})


def top_k_accuracy(probabilities: np.ndarray, labels: np.ndarray, k: int) -> float:
    top_k = np.argsort(-probabilities, axis=1)[:, : min(k, probabilities.shape[1])]
    return float((top_k == labels[:, None]).any(axis=1).mean())


def model_metrics(frame: pd.DataFrame, probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    predictions = frame["predicted_label"].to_numpy(dtype=np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(CLASS_COUNT)),
        average="macro",
        zero_division=0,
    )
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(CLASS_COUNT)),
        average="weighted",
        zero_division=0,
    )
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "top3_accuracy": top_k_accuracy(probabilities, labels, 3),
        "top5_accuracy": top_k_accuracy(probabilities, labels, 5),
    }


def strict_metrics(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    y_true = labels[mask]
    predictions = frame["predicted_label"].to_numpy(dtype=np.int64)[mask]
    scores = probabilities[mask]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=None,
        average="macro",
        zero_division=0,
    )
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=None,
        average="weighted",
        zero_division=0,
    )
    return {
        "n": int(mask.sum()),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "precision_weighted": float(precision_w),
        "recall_weighted": float(recall_w),
        "f1_weighted": float(f1_w),
        "top3_accuracy": top_k_accuracy(scores, y_true, 3),
        "top5_accuracy": top_k_accuracy(scores, y_true, 5),
    }


def species_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(range(CLASS_COUNT)),
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "label": list(range(CLASS_COUNT)),
            "species": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )


def classify_outcome(image_ok: bool, text_ok: bool, fusion_ok: bool) -> str:
    if fusion_ok:
        if image_ok and text_ok:
            return "Tous corrects (F2, Image, Texte)"
        if image_ok:
            return "F2 + Image corrects, Texte faux"
        if text_ok:
            return "F2 + Texte corrects, Image faux"
        return "F2 seule correcte (les deux branches fausses)"
    if image_ok and text_ok:
        return "F2 seule fausse (les deux branches correctes)"
    if image_ok:
        return "F2 + Image faux, Texte correct"
    if text_ok:
        return "F2 + Texte faux, Image correct"
    return "Tous faux (F2, Image, Texte)"


def pairwise_mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    a_only = int((a & ~b).sum())
    b_only = int((~a & b).sum())
    discordant = a_only + b_only
    p_value = (
        float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue)
        if discordant
        else 1.0
    )
    return a_only, b_only, p_value


def load_inputs(checks: list[dict[str, Any]]) -> dict[str, Any]:
    for path in (
        FINAL_DIR / "predictions_test.csv",
        FINAL_DIR / "probabilities_test.npy",
        FINAL_DIR / "metrics.json",
        FINAL_DIR / "metrics_summary.csv",
        FINAL_DIR / "per_species_report_test.csv",
        FINAL_DIR / "confusion_matrix_test.csv",
        IMAGE_DIR / "predictions_test.csv",
        IMAGE_DIR / "test_probabilities.npy",
        IMAGE_DIR / "test_evaluated.json",
        TEXT_DIR / "predictions_test.csv",
        TEXT_DIR / "test_probabilities.npy",
        TEXT_DIR / "test_evaluated.json",
        CLASS_MAPPING,
    ):
        add_check(checks, f"fichier_present_{path.name}", path.is_file(), str(path))

    mapping = pd.read_csv(CLASS_MAPPING)
    mapping = mapping[mapping["pool"] == "train_val"].sort_values("label")
    class_names = mapping["species_name"].astype(str).tolist()
    add_check(
        checks,
        "classes_150",
        len(class_names) == CLASS_COUNT and len(set(class_names)) == CLASS_COUNT,
        {"n": len(class_names)},
    )

    f2 = pd.read_csv(FINAL_DIR / "predictions_test.csv")
    image = pd.read_csv(IMAGE_DIR / "predictions_test.csv")
    text = pd.read_csv(TEXT_DIR / "predictions_test.csv")
    p_f2 = np.load(FINAL_DIR / "probabilities_test.npy")
    p_image = np.load(IMAGE_DIR / "test_probabilities.npy")
    p_text = np.load(TEXT_DIR / "test_probabilities.npy")

    for name, frame, probabilities in (
        ("f2", f2, p_f2),
        ("image_only", image, p_image),
        ("text_only", text, p_text),
    ):
        add_check(
            checks,
            f"{name}_forme",
            probabilities.shape == (len(frame), CLASS_COUNT),
            {"n": len(frame), "shape": list(probabilities.shape)},
        )
        add_check(
            checks,
            f"{name}_probabilites",
            bool(np.isfinite(probabilities).all())
            and bool(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)),
            {
                "finite": bool(np.isfinite(probabilities).all()),
                "row_sum_min": float(probabilities.sum(axis=1).min()),
                "row_sum_max": float(probabilities.sum(axis=1).max()),
            },
        )
        add_check(
            checks,
            f"{name}_argmax",
            np.array_equal(
                probabilities.argmax(axis=1),
                frame["predicted_label"].to_numpy(dtype=np.int64),
            ),
            {"n": len(frame)},
        )

    base_ids = f2["image_id"].to_numpy(dtype=np.int64)
    base_labels = f2["true_label"].to_numpy(dtype=np.int64)
    for name, frame in (("image_only", image), ("text_only", text)):
        add_check(
            checks,
            f"{name}_meme_ordre",
            np.array_equal(frame["image_id"].to_numpy(dtype=np.int64), base_ids)
            and np.array_equal(frame["true_label"].to_numpy(dtype=np.int64), base_labels),
            {"n": len(frame)},
        )

    add_check(
        checks,
        "test_1329_150",
        len(f2) == 1329 and len(np.unique(base_labels)) == CLASS_COUNT,
        {"n": len(f2), "classes": int(len(np.unique(base_labels)))},
    )

    return {
        "f2": f2,
        "image": image,
        "text": text,
        "p_f2": p_f2.astype(np.float64),
        "p_image": p_image.astype(np.float64),
        "p_text": p_text.astype(np.float64),
        "class_names": class_names,
        "labels": base_labels,
    }


def prepare_analysis(checks: list[dict[str, Any]]) -> dict[str, Any]:
    data = load_inputs(checks)
    f2 = data["f2"]
    image = data["image"]
    text = data["text"]
    p_f2 = data["p_f2"]
    p_image = data["p_image"]
    p_text = data["p_text"]
    labels = data["labels"]
    class_names = data["class_names"]

    metrics = {
        "Image-only": model_metrics(image, p_image, labels),
        "Text-only E2": model_metrics(text, p_text, labels),
        "Fusion F2": model_metrics(f2, p_f2, labels),
    }
    for name, frame in (("Image-only", image), ("Text-only E2", text), ("Fusion F2", f2)):
        add_check(
            checks,
            f"{name}_topk_coherent",
            abs(metrics[name]["top3_accuracy"] - float(frame["top3_correct"].mean())) <= 1e-12
            and abs(metrics[name]["top5_accuracy"] - float(frame["top5_correct"].mean())) <= 1e-12,
            {
                "top3_metric": metrics[name]["top3_accuracy"],
                "top3_csv": float(frame["top3_correct"].mean()),
                "top5_metric": metrics[name]["top5_accuracy"],
                "top5_csv": float(frame["top5_correct"].mean()),
            },
        )

    existing = {
        "Image-only": json.loads((IMAGE_DIR / "test_evaluated.json").read_text(encoding="utf-8"))["metrics"],
        "Text-only E2": json.loads((TEXT_DIR / "test_evaluated.json").read_text(encoding="utf-8"))["metrics"],
        "Fusion F2": json.loads((FINAL_DIR / "metrics.json").read_text(encoding="utf-8"))["test"]["metrics"],
    }
    for name in metrics:
        for key in (
            "n",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_weighted",
            "top3_accuracy",
            "top5_accuracy",
        ):
            add_check(
                checks,
                f"metrics_{name}_{key}",
                abs(float(metrics[name][key]) - float(existing[name][key])) <= 1e-12,
                {"observed": float(metrics[name][key]), "existing": float(existing[name][key])},
            )

    strict_mask = f2["strict_subset"].astype(bool).to_numpy()
    add_check(
        checks,
        "strict_373",
        int(strict_mask.sum()) == 373,
        {"n": int(strict_mask.sum())},
    )
    strict = {
        "Image-only": strict_metrics(image, p_image, labels, strict_mask),
        "Text-only E2": strict_metrics(text, p_text, labels, strict_mask),
        "Fusion F2": strict_metrics(f2, p_f2, labels, strict_mask),
    }

    image_species = species_metrics(
        labels, image["predicted_label"].to_numpy(dtype=np.int64), class_names
    )
    text_species = species_metrics(
        labels, text["predicted_label"].to_numpy(dtype=np.int64), class_names
    )
    f2_species = species_metrics(
        labels, f2["predicted_label"].to_numpy(dtype=np.int64), class_names
    )
    saved_species = pd.read_csv(FINAL_DIR / "per_species_report_test.csv")
    saved_f2 = saved_species.sort_values("label")["f1"].to_numpy(dtype=np.float64)
    add_check(
        checks,
        "per_species_f2_coherent",
        np.allclose(f2_species["f1"].to_numpy(), saved_f2, atol=1e-6, rtol=0),
        {"max_abs_diff": float(np.max(np.abs(f2_species["f1"].to_numpy() - saved_f2)))},
    )

    species = f2_species.rename(
        columns={"precision": "precision_f2", "recall": "recall_f2", "f1": "f1_f2"}
    )
    species = species.merge(
        image_species[["label", "precision", "recall", "f1"]].rename(
            columns={
                "precision": "precision_image",
                "recall": "recall_image",
                "f1": "f1_image",
            }
        ),
        on="label",
        how="left",
    )
    species = species.merge(
        text_species[["label", "precision", "recall", "f1"]].rename(
            columns={
                "precision": "precision_text",
                "recall": "recall_text",
                "f1": "f1_text",
            }
        ),
        on="label",
        how="left",
    )
    species["delta_f2_text"] = species["f1_f2"] - species["f1_text"]
    species["delta_f2_image"] = species["f1_f2"] - species["f1_image"]
    species = species.sort_values(["f1_f2", "support"], ascending=[False, False]).reset_index(drop=True)
    species["rank_f2"] = np.arange(1, len(species) + 1)

    predictions = confusion_matrix(labels, f2["predicted_label"].to_numpy(dtype=np.int64), labels=list(range(CLASS_COUNT)))
    saved_cm = pd.read_csv(FINAL_DIR / "confusion_matrix_test.csv").iloc[:, 2:].to_numpy(dtype=np.int64)
    add_check(
        checks,
        "confusion_matrix_coherente",
        int(predictions.sum()) == len(labels) and np.array_equal(predictions, saved_cm),
        {"sum": int(predictions.sum()), "shape": list(predictions.shape)},
    )
    row_sums = predictions.sum(axis=1, keepdims=True)
    predictions_normalized = np.divide(
        predictions,
        row_sums,
        out=np.zeros_like(predictions, dtype=np.float64),
        where=row_sums > 0,
    )

    pairs: list[dict[str, Any]] = []
    supports = predictions.sum(axis=1)
    for true_label in range(CLASS_COUNT):
        for predicted_label in range(CLASS_COUNT):
            if true_label == predicted_label:
                continue
            count = int(predictions[true_label, predicted_label])
            if count <= 0:
                continue
            pairs.append(
                {
                    "true_label": true_label,
                    "true_species": class_names[true_label],
                    "predicted_label": predicted_label,
                    "predicted_species": class_names[predicted_label],
                    "count": count,
                    "true_support": int(supports[true_label]),
                    "rate_within_species": float(count / supports[true_label]) if supports[true_label] else 0.0,
                    "share_of_errors": float(count / int((~f2["correct"].astype(bool)).sum())),
                }
            )
    pairs.sort(key=lambda item: (-int(item["count"]), str(item["true_species"])))
    pair_frame = pd.DataFrame(pairs)

    sorted_probabilities = np.sort(p_f2, axis=1)
    entropy = -(
        p_f2 * np.log(np.clip(p_f2, 1e-12, 1.0))
    ).sum(axis=1) / np.log(CLASS_COUNT)
    enriched = f2.copy()
    enriched["margin"] = sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
    enriched["entropy"] = entropy
    enriched["image_pred_label"] = image["predicted_label"].to_numpy(dtype=np.int64)
    enriched["image_pred_species"] = image["predicted_species"].astype(str).to_numpy()
    enriched["image_confidence"] = image["confidence"].to_numpy(dtype=np.float64)
    enriched["image_correct"] = image["correct"].astype(bool).to_numpy()
    enriched["text_pred_label"] = text["predicted_label"].to_numpy(dtype=np.int64)
    enriched["text_pred_species"] = text["predicted_species"].astype(str).to_numpy()
    enriched["text_confidence"] = text["confidence"].to_numpy(dtype=np.float64)
    enriched["text_correct"] = text["correct"].astype(bool).to_numpy()
    enriched["fusion_correct"] = enriched["correct"].astype(bool)
    enriched["fusion_outcome"] = [
        classify_outcome(bool(i), bool(t), bool(f))
        for i, t, f in zip(
            enriched["image_correct"],
            enriched["text_correct"],
            enriched["fusion_correct"],
        )
    ]

    outcomes = (
        enriched.groupby("fusion_outcome", dropna=False)
        .agg(
            n=("image_id", "size"),
            mean_confidence=("confidence", "mean"),
            f2_correct=("fusion_correct", "mean"),
        )
        .reset_index()
    )
    outcomes["share"] = outcomes["n"] / len(enriched)
    outcome_order = [
        "Tous corrects (F2, Image, Texte)",
        "F2 + Image corrects, Texte faux",
        "F2 + Texte corrects, Image faux",
        "F2 seule correcte (les deux branches fausses)",
        "F2 seule fausse (les deux branches correctes)",
        "F2 + Image faux, Texte correct",
        "F2 + Texte faux, Image correct",
        "Tous faux (F2, Image, Texte)",
    ]
    outcomes["order"] = outcomes["fusion_outcome"].map(
        {value: index for index, value in enumerate(outcome_order)}
    )
    outcomes = outcomes.sort_values("order").drop(columns="order").reset_index(drop=True)

    errors = enriched[~enriched["fusion_correct"]].copy()
    error_by_species = (
        errors.groupby(["true_label", "true_species"], as_index=False)
        .size()
        .rename(columns={"size": "errors"})
    )
    error_by_species = error_by_species.merge(
        f2_species[["label", "support", "f1"]].rename(columns={"label": "true_label"}),
        on="true_label",
        how="left",
    )
    error_by_species["error_rate"] = error_by_species["errors"] / error_by_species["support"]
    error_by_species = error_by_species.sort_values(
        ["errors", "error_rate"], ascending=[False, False]
    ).reset_index(drop=True)

    confidence_rows = []
    for name, mask in (
        ("correct", enriched["fusion_correct"].to_numpy(bool)),
        ("incorrect", ~enriched["fusion_correct"].to_numpy(bool)),
        ("all", np.ones(len(enriched), dtype=bool)),
    ):
        subset = enriched.loc[mask]
        confidence_rows.append(
            {
                "group": name,
                "n": int(len(subset)),
                "confidence_mean": float(subset["confidence"].mean()),
                "confidence_median": float(subset["confidence"].median()),
                "confidence_std": float(subset["confidence"].std(ddof=1)),
                "true_probability_mean": float(subset["true_class_probability"].mean()),
                "true_probability_median": float(subset["true_class_probability"].median()),
                "entropy_mean": float(subset["entropy"].mean()),
                "margin_mean": float(subset["margin"].mean()),
            }
        )
    confidence_summary = pd.DataFrame(confidence_rows)

    bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    bin_labels = ["[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
    enriched["confidence_bin"] = pd.cut(
        enriched["confidence"], bins=bins, labels=bin_labels, right=False, include_lowest=True
    )
    confidence_bins = (
        enriched.groupby("confidence_bin", observed=False)
        .agg(
            n=("image_id", "size"),
            accuracy=("fusion_correct", "mean"),
            errors=("fusion_correct", lambda values: int((~values.astype(bool)).sum())),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )
    confidence_bins["share"] = confidence_bins["n"] / len(enriched)
    confidence_bins["share_of_errors"] = confidence_bins["errors"] / int((~enriched["fusion_correct"]).sum())

    low_confidence = enriched[enriched["confidence"] < LOW_CONFIDENCE].sort_values(
        ["confidence", "true_species"]
    )
    high_confidence_errors = errors[errors["confidence"] >= HIGH_CONFIDENCE_ERROR].sort_values(
        "confidence", ascending=False
    )

    rank_bins = [0, 1, 2, 3, 5, 10, CLASS_COUNT]
    rank_labels = ["1", "2", "3", "4-5", "6-10", ">10"]
    enriched["rank_bin"] = pd.cut(
        enriched["true_class_rank"], bins=rank_bins, labels=rank_labels, right=True, include_lowest=True
    )
    rank_distribution = (
        enriched.groupby("rank_bin", observed=False)
        .size()
        .rename("n")
        .reset_index()
    )
    rank_distribution["share"] = rank_distribution["n"] / len(enriched)
    topk_rows = []
    for k in (1, 2, 3, 4, 5, 10, 20, 50, CLASS_COUNT):
        count = int((enriched["true_class_rank"] <= k).sum())
        topk_rows.append({"k": k, "n": count, "share": count / len(enriched)})
    topk_cumulative = pd.DataFrame(topk_rows)

    order = np.argsort(-enriched["confidence"].to_numpy())
    correctness = enriched["fusion_correct"].to_numpy(bool)
    coverage_rows = []
    for coverage in np.arange(0.05, 1.0001, 0.05):
        count = int(round(float(coverage) * len(enriched)))
        count = max(1, min(count, len(enriched)))
        selected = correctness[order[:count]]
        coverage_rows.append(
            {
                "coverage": float(count / len(enriched)),
                "n": count,
                "accuracy": float(selected.mean()),
                "error_rate": float(1.0 - selected.mean()),
            }
        )
    risk_coverage = pd.DataFrame(coverage_rows)

    model_comparison = pd.DataFrame(
        [{"model": name, **values} for name, values in metrics.items()]
    )
    strict_comparison = pd.DataFrame(
        [{"model": name, **values} for name, values in strict.items()]
    )

    mcnemar_rows = []
    correctness_map = {
        "Image-only": enriched["image_correct"].to_numpy(bool),
        "Text-only E2": enriched["text_correct"].to_numpy(bool),
        "Fusion F2": enriched["fusion_correct"].to_numpy(bool),
    }
    for model_a, model_b in (
        ("Image-only", "Text-only E2"),
        ("Fusion F2", "Image-only"),
        ("Fusion F2", "Text-only E2"),
    ):
        a = correctness_map[model_a]
        b = correctness_map[model_b]
        a_only, b_only, p_value = pairwise_mcnemar(a, b)
        mcnemar_rows.append(
            {
                "model_a": model_a,
                "model_b": model_b,
                "both_correct": int((a & b).sum()),
                "a_only_correct": a_only,
                "b_only_correct": b_only,
                "discordant": a_only + b_only,
                "p_value": p_value,
            }
        )
    mcnemar = pd.DataFrame(mcnemar_rows)

    conditional_rows = []
    for name, mask in (
        ("Image faux, Texte correct", ~enriched["image_correct"] & enriched["text_correct"]),
        ("Image correct, Texte faux", enriched["image_correct"] & ~enriched["text_correct"]),
        ("Les deux faux", ~enriched["image_correct"] & ~enriched["text_correct"]),
        ("Les deux corrects", enriched["image_correct"] & enriched["text_correct"]),
        ("Image faux", ~enriched["image_correct"]),
        ("Texte faux", ~enriched["text_correct"]),
        ("Image correct", enriched["image_correct"]),
        ("Texte correct", enriched["text_correct"]),
    ):
        subset = enriched.loc[mask]
        conditional_rows.append(
            {
                "condition": name,
                "n": int(len(subset)),
                "share": float(len(subset) / len(enriched)),
                "f2_correct": int(subset["fusion_correct"].sum()),
                "f2_accuracy": float(subset["fusion_correct"].mean()) if len(subset) else float("nan"),
            }
        )
    conditional = pd.DataFrame(conditional_rows)

    def save_cases(mask: np.ndarray, path: Path, kind: str) -> pd.DataFrame:
        columns = [
            "image_id",
            "true_label",
            "true_species",
            "image_pred_label",
            "image_pred_species",
            "image_correct",
            "image_confidence",
            "text_pred_label",
            "text_pred_species",
            "text_correct",
            "text_confidence",
            "predicted_label",
            "predicted_species",
            "confidence",
            "true_class_probability",
            "true_class_rank",
            "strict_subset",
        ]
        frame = enriched.loc[mask, columns].copy().rename(
            columns={
                "predicted_label": "fusion_pred_label",
                "predicted_species": "fusion_pred_species",
                "confidence": "fusion_confidence",
            }
        )
        if kind == "vs_text":
            frame["case"] = np.where(
                frame["image_correct"], "Image correcte", "Les deux branches fausses"
            )
        elif kind == "vs_image":
            frame["case"] = np.where(
                frame["text_correct"], "Texte correct", "Les deux branches fausses"
            )
        else:
            frame["case"] = ""
        frame = frame.sort_values(
            ["case", "fusion_confidence"], ascending=[True, False]
        ).reset_index(drop=True)
        frame.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")
        return frame

    corrections_text = save_cases(
        enriched["fusion_correct"] & ~enriched["text_correct"],
        OUT_DIR / "fusion_corrections_vs_text.csv",
        "vs_text",
    )
    regressions_text = save_cases(
        ~enriched["fusion_correct"] & enriched["text_correct"],
        OUT_DIR / "fusion_regressions_vs_text.csv",
        "vs_text",
    )
    corrections_image = save_cases(
        enriched["fusion_correct"] & ~enriched["image_correct"],
        OUT_DIR / "fusion_corrections_vs_image.csv",
        "vs_image",
    )
    regressions_image = save_cases(
        ~enriched["fusion_correct"] & enriched["image_correct"],
        OUT_DIR / "fusion_regressions_vs_image.csv",
        "vs_image",
    )

    fusion_summary = pd.DataFrame(
        [
            {
                "comparison": "F2 vs Text-only E2",
                "corrections": int(len(corrections_text)),
                "corrections_other_branch_correct": int(corrections_text["image_correct"].sum()),
                "corrections_both_branches_wrong": int((~corrections_text["image_correct"]).sum()),
                "regressions": int(len(regressions_text)),
                "regressions_other_branch_correct": int(regressions_text["image_correct"].sum()),
                "regressions_both_branches_wrong": int((~regressions_text["image_correct"]).sum()),
                "net_corrections": int(len(corrections_text) - len(regressions_text)),
            },
            {
                "comparison": "F2 vs Image-only",
                "corrections": int(len(corrections_image)),
                "corrections_other_branch_correct": int(corrections_image["text_correct"].sum()),
                "corrections_both_branches_wrong": int((~corrections_image["text_correct"]).sum()),
                "regressions": int(len(regressions_image)),
                "regressions_other_branch_correct": int(regressions_image["text_correct"].sum()),
                "regressions_both_branches_wrong": int((~regressions_image["text_correct"]).sum()),
                "net_corrections": int(len(corrections_image) - len(regressions_image)),
            },
        ]
    )

    misclassified = errors[
        [
            "image_id",
            "true_label",
            "true_species",
            "predicted_label",
            "predicted_species",
            "confidence",
            "true_class_probability",
            "true_class_rank",
            "margin",
            "entropy",
            "strict_subset",
            "image_pred_species",
            "image_correct",
            "text_pred_species",
            "text_correct",
        ]
    ].sort_values(["confidence", "true_species"], ascending=[False, True])

    comparison = enriched[
        [
            "image_id",
            "true_label",
            "true_species",
            "image_pred_species",
            "image_correct",
            "image_confidence",
            "text_pred_species",
            "text_correct",
            "text_confidence",
            "predicted_species",
            "fusion_correct",
            "confidence",
            "true_class_probability",
            "true_class_rank",
            "fusion_outcome",
            "strict_subset",
        ]
    ].rename(
        columns={
            "predicted_species": "fusion_pred_species",
            "confidence": "fusion_confidence",
        }
    )

    improved = int((species["delta_f2_text"] > 1e-12).sum())
    degraded = int((species["delta_f2_text"] < -1e-12).sum())
    equal = int(np.isclose(species["delta_f2_text"], 0.0, atol=1e-12).sum())
    add_check(
        checks,
        "species_delta_counts",
        improved + degraded + equal == CLASS_COUNT,
        {"improved": improved, "degraded": degraded, "equal": equal},
    )

    return {
        "data": data,
        "metrics": metrics,
        "model_comparison": model_comparison,
        "strict": strict,
        "strict_comparison": strict_comparison,
        "strict_mask": strict_mask,
        "species": species,
        "species_image": image_species,
        "species_text": text_species,
        "species_f2": f2_species,
        "confusion": predictions,
        "confusion_normalized": predictions_normalized,
        "pairs": pair_frame,
        "enriched": enriched,
        "errors": errors,
        "error_by_species": error_by_species,
        "confidence_summary": confidence_summary,
        "confidence_bins": confidence_bins,
        "low_confidence": low_confidence,
        "high_confidence_errors": high_confidence_errors,
        "rank_distribution": rank_distribution,
        "topk_cumulative": topk_cumulative,
        "risk_coverage": risk_coverage,
        "mcnemar": mcnemar,
        "conditional": conditional,
        "outcomes": outcomes,
        "corrections_text": corrections_text,
        "regressions_text": regressions_text,
        "corrections_image": corrections_image,
        "regressions_image": regressions_image,
        "fusion_summary": fusion_summary,
        "misclassified": misclassified,
        "comparison": comparison,
        "improved_species": improved,
        "degraded_species": degraded,
        "equal_species": equal,
    }


def save_tables(analysis: dict[str, Any]) -> list[tuple[str, str]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    analysis["model_comparison"].to_csv(
        OUT_DIR / "model_comparison_test.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["species"].to_csv(
        OUT_DIR / "species_f1_comparison.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    ranking = analysis["species"][
        [
            "rank_f2",
            "label",
            "species",
            "support",
            "precision_f2",
            "recall_f2",
            "f1_f2",
            "delta_f2_text",
            "delta_f2_image",
        ]
    ].rename(
        columns={
            "precision_f2": "precision",
            "recall_f2": "recall",
            "f1_f2": "f1",
        }
    )
    ranking.to_csv(
        OUT_DIR / "species_f1_ranking_f2.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    ranking.head(10).to_csv(
        OUT_DIR / "top10_species_f1_f2.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    ranking.tail(10).sort_values(["f1", "support"], ascending=[True, False]).to_csv(
        OUT_DIR / "bottom10_species_f1_f2.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["pairs"].head(50).to_csv(
        OUT_DIR / "top_confused_pairs_analysis.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["pairs"].to_csv(
        OUT_DIR / "confused_pairs_all.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["misclassified"].to_csv(
        OUT_DIR / "misclassified_images.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["comparison"].to_csv(
        OUT_DIR / "all_predictions_comparison.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["error_by_species"].to_csv(
        OUT_DIR / "error_by_species.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["confidence_summary"].to_csv(
        OUT_DIR / "confidence_summary.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["confidence_bins"].to_csv(
        OUT_DIR / "confidence_bins.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["low_confidence"].to_csv(
        OUT_DIR / "low_confidence_cases.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["high_confidence_errors"].to_csv(
        OUT_DIR / "high_confidence_errors.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["rank_distribution"].to_csv(
        OUT_DIR / "true_class_rank_distribution.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["topk_cumulative"].to_csv(
        OUT_DIR / "topk_cumulative.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["risk_coverage"].to_csv(
        OUT_DIR / "risk_coverage.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["mcnemar"].to_csv(
        OUT_DIR / "pairwise_mcnemar.csv", index=False, encoding="utf-8", float_format="%.6g"
    )
    analysis["conditional"].to_csv(
        OUT_DIR / "conditional_analysis.csv", index=False, encoding="utf-8", float_format="%.6f"
    )
    analysis["outcomes"].to_csv(
        OUT_DIR / "fusion_outcome_patterns.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["fusion_summary"].to_csv(
        OUT_DIR / "fusion_correction_summary.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    analysis["species"][
        [
            "label",
            "species",
            "support",
            "f1_image",
            "f1_text",
            "f1_f2",
            "delta_f2_text",
            "delta_f2_image",
        ]
    ].sort_values("delta_f2_text", ascending=False).to_csv(
        OUT_DIR / "species_delta_f2_vs_text.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    files = [
        ("model_comparison_test.csv", "Metriques Test des trois modeles"),
        ("species_f1_comparison.csv", "F1 par espece pour Image-only, Text-only et F2"),
        ("species_f1_ranking_f2.csv", "Classement F2 des 150 especes"),
        ("top10_species_f1_f2.csv", "Dix meilleures especes F2"),
        ("bottom10_species_f1_f2.csv", "Dix especes F2 au F1 le plus faible"),
        ("top_confused_pairs_analysis.csv", "Principales paires confondues F2"),
        ("confused_pairs_all.csv", "Toutes les paires confondues non nulles"),
        ("misclassified_images.csv", "Images mal classees par F2"),
        ("all_predictions_comparison.csv", "Predictions Image, Texte et F2 pour chaque image"),
        ("error_by_species.csv", "Nombre et taux d erreurs par espece"),
        ("confidence_summary.csv", "Confiance, probabilite vraie, entropie et marge"),
        ("confidence_bins.csv", "Accuracy et erreurs par tranche de confiance"),
        ("low_confidence_cases.csv", "Cas de confiance inferieure a 0.4"),
        ("high_confidence_errors.csv", "Erreurs de confiance superieure ou egale a 0.8"),
        ("true_class_rank_distribution.csv", "Rang de la vraie classe"),
        ("topk_cumulative.csv", "Top-k cumule"),
        ("risk_coverage.csv", "Courbe risque-couverture"),
        ("pairwise_mcnemar.csv", "Tests de McNemar apparies"),
        ("conditional_analysis.csv", "Accuracy F2 selon les branches"),
        ("fusion_outcome_patterns.csv", "Huit motifs de correction Image/Texte/F2"),
        ("fusion_correction_summary.csv", "Corrections et regressions de la fusion"),
        ("fusion_corrections_vs_text.csv", "Cas ou F2 corrige Text-only"),
        ("fusion_regressions_vs_text.csv", "Cas ou F2 introduit une erreur face a Text-only"),
        ("fusion_corrections_vs_image.csv", "Cas ou F2 corrige Image-only"),
        ("fusion_regressions_vs_image.csv", "Cas ou F2 introduit une erreur face a Image-only"),
        ("species_delta_f2_vs_text.csv", "Delta F1 F2 - Text-only par espece"),
    ]
    return files


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 250,
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.bbox": "tight",
        }
    )


MODEL_COLORS = {
    "Image-only": "#8c8c8c",
    "Text-only E2": "#3b6ea5",
    "Fusion F2": "#b23a48",
}


def plot_confusion_matrix(analysis: dict[str, Any]) -> None:
    matrix = analysis["confusion_normalized"]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest", aspect="auto")
    ticks = list(range(0, CLASS_COUNT, 10))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(value) for value in ticks], fontsize=7)
    ax.set_yticklabels([str(value) for value in ticks], fontsize=7)
    ax.set_xlabel("Espece predite (label)")
    ax.set_ylabel("Vraie espece (label)")
    ax.set_title("Matrice de confusion F2 — Test interne (normalisee par vraie classe)")
    ax.grid(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion dans la vraie classe")
    fig.savefig(FIG_DIR / "confusion_matrix_f2.png")
    plt.close(fig)


def plot_confusion_zoom(analysis: dict[str, Any], top_n: int = 15) -> None:
    pairs = analysis["pairs"].head(top_n)
    labels = sorted(set(pairs["true_label"]).union(set(pairs["predicted_label"])))
    matrix = analysis["confusion_normalized"][np.ix_(labels, labels)]
    counts = analysis["confusion"][np.ix_(labels, labels)]
    names = analysis["data"]["class_names"]
    fig, ax = plt.subplots(figsize=(12, 10))
    image = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=1.0, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([names[label] for label in labels], rotation=60, ha="right", fontsize=6)
    ax.set_yticklabels([names[label] for label in labels], fontsize=6)
    ax.set_xlabel("Espece predite")
    ax.set_ylabel("Vraie espece")
    ax.set_title(f"Zoom sur les classes des {top_n} principales confusions F2")
    ax.grid(False)
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = int(counts[row, col])
            if value > 0:
                ax.text(
                    col,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=5,
                    color="white" if matrix[row, col] > 0.55 else "black",
                )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion dans la vraie classe")
    fig.savefig(FIG_DIR / "confusion_matrix_f2_top_confusions.png")
    plt.close(fig)


def plot_model_comparison(analysis: dict[str, Any]) -> None:
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "F1 macro"),
        ("f1_weighted", "F1 pondere"),
        ("top3_accuracy", "Top-3"),
        ("top5_accuracy", "Top-5"),
    ]
    models = ["Image-only", "Text-only E2", "Fusion F2"]
    x = np.arange(len(metrics))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, model in enumerate(models):
        row = analysis["metrics"][model]
        values = [100.0 * float(row[key]) for key, _ in metrics]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            label=model,
            color=MODEL_COLORS[model],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Comparaison Image-only / Text-only E2 / Fusion F2 sur le Test")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.savefig(FIG_DIR / "model_comparison_test.png")
    plt.close(fig)


def plot_validation_vs_test(analysis: dict[str, Any]) -> None:
    summary = pd.read_csv(FINAL_DIR / "metrics_summary.csv")
    validation = summary[summary["scope"] == "validation_overall_150"].iloc[0]
    test = summary[summary["scope"] == "test_overall_150"].iloc[0]
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_macro", "F1 macro"),
        ("f1_weighted", "F1 pondere"),
        ("top3_accuracy", "Top-3"),
        ("top5_accuracy", "Top-5"),
    ]
    x = np.arange(len(metrics))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, (name, row, color) in enumerate(
        (
            ("Validation", validation, "#6b8e23"),
            ("Test", test, "#b23a48"),
        )
    ):
        values = [100.0 * float(row[key]) for key, _ in metrics]
        bars = ax.bar(x + (index - 0.5) * width, values, width=width, label=name, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.0,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("F2 seed 44 — Validation vs Test interne")
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "validation_vs_test_f2.png")
    plt.close(fig)


def plot_f1_per_species(analysis: dict[str, Any]) -> None:
    species = analysis["species"].sort_values(["f1_f2", "support"], ascending=[True, True]).reset_index(drop=True)
    values = 100.0 * species["f1_f2"].to_numpy()
    colors = plt.cm.viridis(species["f1_f2"].to_numpy())
    fig, ax = plt.subplots(figsize=(12, 17))
    ax.barh(np.arange(len(species)), values, color=colors, height=0.85)
    ax.set_yticks(np.arange(len(species)))
    ax.set_yticklabels(species["species"].tolist(), fontsize=5.2)
    ax.set_xlim(0, 105)
    ax.set_xlabel("F1-score (%)")
    ax.set_title("F1-score par espece — F2 seed 44 sur le Test (150 especes)")
    mean_value = 100.0 * float(species["f1_f2"].mean())
    ax.axvline(mean_value, color="#b23a48", linestyle="--", linewidth=1.2)
    ax.text(mean_value + 1.0, len(species) - 2, f"Moyenne {mean_value:.1f} %", color="#b23a48", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", alpha=0.08)
    fig.savefig(FIG_DIR / "f1_per_species_f2.png")
    plt.close(fig)


def plot_top_bottom_species(analysis: dict[str, Any]) -> None:
    ranking = analysis["species"].sort_values(["f1_f2", "support"], ascending=[False, False]).reset_index(drop=True)
    top = ranking.head(10).iloc[::-1]
    bottom = ranking.tail(10).sort_values(["f1_f2", "support"], ascending=[True, False]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    for ax, frame, title, color in (
        (axes[0], top, "10 meilleurs F1", "#2f7d4f"),
        (axes[1], bottom, "10 F1 les plus faibles", "#b23a48"),
    ):
        values = 100.0 * frame["f1_f2"].to_numpy()
        ax.barh(np.arange(len(frame)), values, color=color, alpha=0.85)
        ax.set_yticks(np.arange(len(frame)))
        ax.set_yticklabels(frame["species"].tolist(), fontsize=8)
        ax.set_xlim(0, 105)
        ax.set_xlabel("F1-score (%)")
        ax.set_title(title)
        for index, (value, support) in enumerate(zip(values, frame["support"])):
            ax.text(value + 1.0, index, f"{value:.0f} % (n={int(support)})", va="center", fontsize=7)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", alpha=0.08)
    fig.suptitle("F2 seed 44 — Especes les mieux et les moins bien classees", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "f1_top_bottom_species_f2.png")
    plt.close(fig)


def plot_top_confused_pairs(analysis: dict[str, Any], top_n: int = 15) -> None:
    pairs = analysis["pairs"].head(top_n).iloc[::-1]
    labels = [
        f"{row.true_species} → {row.predicted_species}"
        for row in pairs.itertuples()
    ]
    values = pairs["count"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(np.arange(len(pairs)), values, color="#b23a48", alpha=0.85)
    ax.set_yticks(np.arange(len(pairs)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Nombre d'images confondues")
    ax.set_title(f"Top {top_n} des paires d'especes confondues — F2")
    for bar, count, rate in zip(bars, values, pairs["rate_within_species"]):
        ax.text(
            bar.get_width() + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count)} ({100.0 * float(rate):.0f} % de la classe)",
            va="center",
            fontsize=7,
        )
    ax.set_xlim(0, max(values) + 3)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", alpha=0.08)
    fig.savefig(FIG_DIR / "top_confused_pairs_f2.png")
    plt.close(fig)


def plot_correct_incorrect(analysis: dict[str, Any]) -> None:
    enriched = analysis["enriched"]
    correct = int(enriched["fusion_correct"].sum())
    incorrect = int((~enriched["fusion_correct"]).sum())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    bars = ax.bar(["Correctes", "Incorrectes"], [correct, incorrect], color=["#2f7d4f", "#b23a48"])
    for bar, value in zip(bars, [correct, incorrect]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 10,
            f"{value}\n({100.0 * value / len(enriched):.2f} %)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Repartition des predictions F2")
    ax.set_ylim(0, max(correct, incorrect) * 1.18)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    bins = np.linspace(0, 1, 21)
    ax.hist(
        enriched.loc[enriched["fusion_correct"], "confidence"],
        bins=bins,
        alpha=0.6,
        label=f"Correctes (n={correct})",
        color="#2f7d4f",
    )
    ax.hist(
        enriched.loc[~enriched["fusion_correct"], "confidence"],
        bins=bins,
        alpha=0.6,
        label=f"Incorrectes (n={incorrect})",
        color="#b23a48",
    )
    ax.set_xlabel("Confiance softmax (classe predite)")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Distribution de la confiance selon l'issue")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "correct_incorrect_distribution.png")
    plt.close(fig)


def plot_confidence_bins(analysis: dict[str, Any]) -> None:
    frame = analysis["confidence_bins"]
    x = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(x, 100.0 * frame["accuracy"], color="#3b6ea5", alpha=0.85)
    for bar, accuracy, count in zip(bars, frame["accuracy"], frame["n"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            100.0 * float(accuracy) + 1.5,
            f"{100.0 * float(accuracy):.1f} %\n(n={int(count)})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    overall = 100.0 * float(analysis["metrics"]["Fusion F2"]["accuracy"])
    ax.axhline(overall, color="#b23a48", linestyle="--", linewidth=1.2, label=f"Accuracy globale {overall:.1f} %")
    ax.set_xticks(x)
    ax.set_xticklabels(frame["confidence_bin"].astype(str).tolist(), fontsize=8)
    ax.set_xlabel("Tranche de confiance")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Accuracy par tranche de confiance — F2")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIG_DIR / "confidence_bins_accuracy.png")
    plt.close(fig)


def plot_risk_coverage(analysis: dict[str, Any]) -> None:
    frame = analysis["risk_coverage"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(100.0 * frame["coverage"], 100.0 * frame["accuracy"], marker="o", color="#3b6ea5", label="F2")
    baseline = 100.0 * float(analysis["metrics"]["Fusion F2"]["accuracy"])
    ax.axhline(baseline, color="#b23a48", linestyle="--", linewidth=1.2, label=f"Toutes les images {baseline:.1f} %")
    for coverage in (0.50, 0.80, 0.90, 1.00):
        row = frame.iloc[(frame["coverage"] - coverage).abs().argmin()]
        ax.annotate(
            f"{100.0 * float(row['coverage']):.0f} % → {100.0 * float(row['accuracy']):.1f} %",
            xy=(100.0 * float(row["coverage"]), 100.0 * float(row["accuracy"])),
            xytext=(-7, 8),
            textcoords="offset points",
            fontsize=7,
            ha="right",
        )
    ax.set_xlabel("Couverture (proportion d'images conservees, les plus confiantes)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(65, 102)
    ax.set_title("Courbe risque-couverture descriptive — F2")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.3)
    fig.savefig(FIG_DIR / "risk_coverage_f2.png")
    plt.close(fig)


def plot_rank_distribution(analysis: dict[str, Any]) -> None:
    frame = analysis["rank_distribution"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(frame["rank_bin"].astype(str), frame["n"], color="#6b8e23", alpha=0.85)
    for bar, count, share in zip(bars, frame["n"], frame["share"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            int(count) + 8,
            f"{int(count)}\n({100.0 * float(share):.1f} %)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("Rang de la vraie classe dans le softmax")
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Rang de la vraie classe — F2")
    ax.set_ylim(0, int(frame["n"].max()) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIG_DIR / "true_class_rank_distribution.png")
    plt.close(fig)


def plot_fusion_outcomes(analysis: dict[str, Any]) -> None:
    frame = analysis["outcomes"]
    short = {
        "Tous corrects (F2, Image, Texte)": "Tous corrects",
        "F2 + Image corrects, Texte faux": "F2 + Image corrects,\nTexte faux",
        "F2 + Texte corrects, Image faux": "F2 + Texte corrects,\nImage faux",
        "F2 seule correcte (les deux branches fausses)": "F2 seule correcte\n(les deux branches fausses)",
        "F2 seule fausse (les deux branches correctes)": "F2 seule fausse\n(les deux branches correctes)",
        "F2 + Image faux, Texte correct": "F2 + Image faux,\nTexte correct",
        "F2 + Texte faux, Image correct": "F2 + Texte faux,\nImage correct",
        "Tous faux (F2, Image, Texte)": "Tous faux",
    }
    labels = [short.get(value, value) for value in frame["fusion_outcome"]]
    values = frame["n"].to_numpy(dtype=int)
    colors = ["#2f7d4f" if value > 0.5 else "#b23a48" for value in frame["f2_correct"]]
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(np.arange(len(frame)), values, color=colors, alpha=0.85)
    ax.set_yticks(np.arange(len(frame)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Nombre d'images")
    ax.set_title("Motifs de reussite et d'echec : F2 vs branches Image et Texte")
    for bar, count, share in zip(bars, values, frame["share"]):
        ax.text(
            bar.get_width() + 3,
            bar.get_y() + bar.get_height() / 2,
            f"{int(count)} ({100.0 * float(share):.1f} %)",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", alpha=0.08)
    fig.savefig(FIG_DIR / "fusion_outcome_patterns.png")
    plt.close(fig)


def plot_species_delta(analysis: dict[str, Any], top_n: int = 10) -> None:
    species = analysis["species"].sort_values("delta_f2_text", ascending=False).reset_index(drop=True)
    improvements = species.head(top_n).iloc[::-1]
    regressions = species.tail(top_n).sort_values("delta_f2_text", ascending=True).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    for ax, frame, title, color in (
        (axes[0], improvements, "Principales ameliorations F2 vs Text-only", "#2f7d4f"),
        (axes[1], regressions, "Principales degradations F2 vs Text-only", "#b23a48"),
    ):
        values = 100.0 * frame["delta_f2_text"].to_numpy()
        ax.barh(np.arange(len(frame)), values, color=color, alpha=0.85)
        ax.set_yticks(np.arange(len(frame)))
        ax.set_yticklabels(frame["species"].tolist(), fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Delta F1 (points de pourcentage)")
        ax.set_title(title)
        for index, (value, support) in enumerate(zip(values, frame["support"])):
            offset = 0.8 if value >= 0 else -0.8
            ax.text(
                value + offset,
                index,
                f"{value:+.1f} pt (n={int(support)})",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=7,
            )
        ax.margins(x=0.22)
        ax.grid(axis="x", alpha=0.3)
        ax.grid(axis="y", alpha=0.08)
    fig.suptitle("Especes ou la fusion F2 se distingue de Text-only E2", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "species_delta_f2_vs_text.png")
    plt.close(fig)


def make_figures(analysis: dict[str, Any]) -> list[tuple[str, str]]:
    setup_style()
    plot_confusion_matrix(analysis)
    plot_confusion_zoom(analysis)
    plot_model_comparison(analysis)
    plot_validation_vs_test(analysis)
    plot_f1_per_species(analysis)
    plot_top_bottom_species(analysis)
    plot_top_confused_pairs(analysis)
    plot_correct_incorrect(analysis)
    plot_confidence_bins(analysis)
    plot_risk_coverage(analysis)
    plot_rank_distribution(analysis)
    plot_fusion_outcomes(analysis)
    plot_species_delta(analysis)
    return [
        ("confusion_matrix_f2.png", "Matrice de confusion F2 normalisee par vraie classe"),
        ("confusion_matrix_f2_top_confusions.png", "Zoom sur les classes des principales confusions"),
        ("model_comparison_test.png", "Comparaison Image-only / Text-only E2 / Fusion F2"),
        ("validation_vs_test_f2.png", "Comparaison Validation / Test pour F2"),
        ("f1_per_species_f2.png", "F1 par espece pour les 150 classes"),
        ("f1_top_bottom_species_f2.png", "Dix meilleurs et dix plus faibles F1"),
        ("top_confused_pairs_f2.png", "Top 15 des paires d especes confondues"),
        ("correct_incorrect_distribution.png", "Repartition correct/incorrect et confiance"),
        ("confidence_bins_accuracy.png", "Accuracy par tranche de confiance"),
        ("risk_coverage_f2.png", "Courbe risque-couverture descriptive"),
        ("true_class_rank_distribution.png", "Rang de la vraie classe"),
        ("fusion_outcome_patterns.png", "Motifs de reussite et d echec des trois modeles"),
        ("species_delta_f2_vs_text.png", "Delta F1 F2 - Text-only par espece"),
    ]


def markdown_table(
    frame: pd.DataFrame,
    columns: list[str],
    headers: list[str],
    formatters: list[Any],
) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in frame[columns].itertuples(index=False):
        cells = []
        for value, formatter in zip(row, formatters):
            cells.append(str(formatter(value)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report_text(
    analysis: dict[str, Any],
    table_files: list[tuple[str, str]],
    figure_files: list[tuple[str, str]],
) -> str:
    metrics = analysis["metrics"]
    strict = analysis["strict"]
    species = analysis["species"]
    pairs = analysis["pairs"]
    enriched = analysis["enriched"]
    errors = analysis["errors"]
    confidence_summary = analysis["confidence_summary"].set_index("group")
    confidence_bins = analysis["confidence_bins"]
    risk_coverage = analysis["risk_coverage"]
    topk = analysis["topk_cumulative"].set_index("k")
    rank_distribution = analysis["rank_distribution"]
    mcnemar = analysis["mcnemar"]
    conditional = analysis["conditional"]
    outcomes = analysis["outcomes"]
    fusion_summary = analysis["fusion_summary"]
    error_by_species = analysis["error_by_species"]
    high_confidence_errors = analysis["high_confidence_errors"]
    low_confidence = analysis["low_confidence"]

    image_metrics = metrics["Image-only"]
    text_metrics = metrics["Text-only E2"]
    f2_metrics = metrics["Fusion F2"]
    n_total = int(len(enriched))
    n_correct = int(enriched["fusion_correct"].sum())
    n_errors = n_total - n_correct

    top10 = species.head(10).copy()
    bottom10 = species.sort_values(["f1_f2", "support", "rank_f2"], ascending=[True, False, False]).head(10).copy()
    bottom10 = bottom10.sort_values(["f1_f2", "support", "rank_f2"], ascending=[True, False, False])

    def pct_value(value: float) -> str:
        return f"{100.0 * float(value):.2f} %"

    def pt_value(value: float) -> str:
        return f"{100.0 * float(value):+.2f} pt"

    def int_value(value: Any) -> str:
        return str(int(value))

    summary = pd.read_csv(FINAL_DIR / "metrics_summary.csv")
    validation_row = summary[summary["scope"] == "validation_overall_150"].iloc[0]
    test_row = summary[summary["scope"] == "test_overall_150"].iloc[0]

    def risk_at(coverage: float) -> pd.Series:
        index = (risk_coverage["coverage"] - coverage).abs().argmin()
        return risk_coverage.iloc[int(index)]

    def mcnemar_row(model_a: str, model_b: str) -> pd.Series:
        subset = mcnemar[(mcnemar["model_a"] == model_a) & (mcnemar["model_b"] == model_b)]
        return subset.iloc[0]

    fusion_vs_text = mcnemar_row("Fusion F2", "Text-only E2")
    fusion_vs_image = mcnemar_row("Fusion F2", "Image-only")

    def p_text(value: float) -> str:
        value = float(value)
        if value < 1e-4:
            return f"{value:.2e}"
        return f"{value:.4f}"

    top_species_table = markdown_table(
        top10,
        ["rank_f2", "species", "support", "precision_f2", "recall_f2", "f1_f2"],
        ["Rang", "Espece", "Support", "Precision", "Rappel", "F1"],
        [int_value, str, int_value, pct_value, pct_value, pct_value],
    )
    bottom_species_table = markdown_table(
        bottom10,
        ["rank_f2", "species", "support", "precision_f2", "recall_f2", "f1_f2"],
        ["Rang", "Espece", "Support", "Precision", "Rappel", "F1"],
        [int_value, str, int_value, pct_value, pct_value, pct_value],
    )
    pairs_table = markdown_table(
        pairs.head(12),
        [
            "true_species",
            "predicted_species",
            "count",
            "true_support",
            "rate_within_species",
            "share_of_errors",
        ],
        ["Vraie espece", "Espece predite", "Images", "Support", "Taux intra-classe", "Part des erreurs"],
        [str, str, int_value, int_value, pct_value, pct_value],
    )
    error_species_table = markdown_table(
        error_by_species.head(10),
        ["true_species", "errors", "support", "error_rate", "f1"],
        ["Espece", "Erreurs", "Support", "Taux d erreur", "F1"],
        [str, int_value, int_value, pct_value, pct_value],
    )
    high_confidence_table = markdown_table(
        high_confidence_errors.head(10),
        [
            "image_id",
            "true_species",
            "predicted_species",
            "confidence",
            "true_class_probability",
            "true_class_rank",
        ],
        ["Image", "Vraie espece", "Prediction", "Confiance", "P vraie classe", "Rang vraie classe"],
        [int_value, str, str, pct_value, pct_value, int_value],
    )
    low_confidence_table = markdown_table(
        low_confidence.head(10),
        [
            "image_id",
            "true_species",
            "predicted_species",
            "confidence",
            "true_class_probability",
            "true_class_rank",
        ],
        ["Image", "Vraie espece", "Prediction", "Confiance", "P vraie classe", "Rang vraie classe"],
        [int_value, str, str, pct_value, pct_value, int_value],
    )
    model_table = markdown_table(
        analysis["model_comparison"],
        ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "top3_accuracy", "top5_accuracy"],
        ["Modele", "Accuracy", "Precision macro", "Rappel macro", "F1 macro", "F1 pondere", "Top-3", "Top-5"],
        [str, pct_value, pct_value, pct_value, pct_value, pct_value, pct_value, pct_value],
    )
    validation_table = markdown_table(
        pd.DataFrame(
            [
                {
                    "metric": "Accuracy",
                    "validation": validation_row["accuracy"],
                    "test": test_row["accuracy"],
                    "delta": 100.0 * (test_row["accuracy"] - validation_row["accuracy"]),
                },
                {
                    "metric": "F1 macro",
                    "validation": validation_row["f1_macro"],
                    "test": test_row["f1_macro"],
                    "delta": 100.0 * (test_row["f1_macro"] - validation_row["f1_macro"]),
                },
                {
                    "metric": "F1 pondere",
                    "validation": validation_row["f1_weighted"],
                    "test": test_row["f1_weighted"],
                    "delta": 100.0 * (test_row["f1_weighted"] - validation_row["f1_weighted"]),
                },
                {
                    "metric": "Top-3",
                    "validation": validation_row["top3_accuracy"],
                    "test": test_row["top3_accuracy"],
                    "delta": 100.0 * (test_row["top3_accuracy"] - validation_row["top3_accuracy"]),
                },
                {
                    "metric": "Top-5",
                    "validation": validation_row["top5_accuracy"],
                    "test": test_row["top5_accuracy"],
                    "delta": 100.0 * (test_row["top5_accuracy"] - validation_row["top5_accuracy"]),
                },
            ]
        ),
        ["metric", "validation", "test", "delta"],
        ["Metrique", "Validation", "Test", "Delta"],
        [str, pct_value, pct_value, lambda value: f"{float(value):+.2f} pt"],
    )
    outcomes_table = markdown_table(
        outcomes,
        ["fusion_outcome", "n", "share", "mean_confidence"],
        ["Motif", "Images", "Part", "Confiance moyenne"],
        [str, int_value, pct_value, pct_value],
    )
    conditional_table = markdown_table(
        conditional,
        ["condition", "n", "share", "f2_accuracy"],
        ["Condition sur les branches", "Images", "Part", "Accuracy F2"],
        [str, int_value, pct_value, pct_value],
    )
    mcnemar_table = markdown_table(
        mcnemar,
        ["model_a", "model_b", "both_correct", "a_only_correct", "b_only_correct", "p_value"],
        ["Modele A", "Modele B", "Deux corrects", "A seul correct", "B seul correct", "p McNemar"],
        [str, str, int_value, int_value, int_value, p_text],
    )
    fusion_table = markdown_table(
        fusion_summary,
        [
            "comparison",
            "corrections",
            "corrections_other_branch_correct",
            "corrections_both_branches_wrong",
            "regressions",
            "regressions_other_branch_correct",
            "regressions_both_branches_wrong",
            "net_corrections",
        ],
        [
            "Comparaison",
            "Corrections",
            "Corrections, autre branche correcte",
            "Corrections, deux branches fausses",
            "Regressions",
            "Regressions, autre branche correcte",
            "Regressions, deux branches fausses",
            "Solde net",
        ],
        [str, int_value, int_value, int_value, int_value, int_value, int_value, int_value],
    )
    confidence_table = markdown_table(
        confidence_summary.reset_index(),
        [
            "group",
            "n",
            "confidence_mean",
            "confidence_median",
            "true_probability_mean",
            "entropy_mean",
            "margin_mean",
        ],
        ["Groupe", "Images", "Confiance moyenne", "Confiance mediane", "P vraie classe moyenne", "Entropie normalisee", "Marge moyenne"],
        [str, int_value, lambda value: f"{float(value):.4f}", lambda value: f"{float(value):.4f}", lambda value: f"{float(value):.4f}", lambda value: f"{float(value):.4f}", lambda value: f"{float(value):.4f}"],
    )
    confidence_bins_table = markdown_table(
        confidence_bins,
        ["confidence_bin", "n", "share", "accuracy", "errors", "mean_confidence"],
        ["Tranche", "Images", "Part", "Accuracy", "Erreurs", "Confiance moyenne"],
        [str, int_value, pct_value, pct_value, int_value, pct_value],
    )
    rank_table = markdown_table(
        rank_distribution,
        ["rank_bin", "n", "share"],
        ["Rang de la vraie classe", "Images", "Part"],
        [str, int_value, pct_value],
    )
    coverage_table = markdown_table(
        pd.DataFrame([risk_at(value) for value in (0.50, 0.80, 0.90, 0.95, 1.00)]),
        ["coverage", "n", "accuracy", "error_rate"],
        ["Couverture", "Images", "Accuracy", "Taux d erreur"],
        [pct_value, int_value, pct_value, pct_value],
    )

    file_rows = []
    for name, description in table_files + figure_files:
        path = OUT_DIR / name if name in {item[0] for item in table_files} else FIG_DIR / name
        size = path.stat().st_size if path.is_file() else 0
        file_rows.append({"file": name, "description": description, "size_kb": size / 1024.0})
    files_table = markdown_table(
        pd.DataFrame(file_rows),
        ["file", "description", "size_kb"],
        ["Fichier", "Contenu", "Taille (Ko)"],
        [str, str, lambda value: f"{float(value):.1f}"],
    )

    strict_f2 = analysis["strict"]["Fusion F2"]
    best_delta = species.sort_values("delta_f2_text", ascending=False).iloc[0]
    worst_delta = species.sort_values("delta_f2_text", ascending=True).iloc[0]

    return f"""# Analyse des erreurs — Fusion F2 seed 44 sur le Test interne

**Date de generation :** {time.strftime("%Y-%m-%d %H:%M:%S")}
**Modele analyse :** F2 seed 44, epoque 2, checkpoint `models/phase4/fusion/f2/seed44.pt`
**Split :** Test interne officiel, {n_total} images, 150 classes
**Nature :** analyse descriptive et post hoc des predictions deja enregistrees
**Script :** `scripts/analyze_phase4_test_errors.py` (lecture seule, sans chargement de modele)

> Cette analyse ne charge aucun modele, ne relance aucune inference, ne modifie aucun checkpoint et ne modifie aucun resultat de Validation ou de Test. Elle ne sert ni a selectionner ni a ameliorer le modele. Le Test n'est pas reutilise pour l'entrainement, la selection ou le reglage.

## 1. Resume executif

- F2 classe correctement **{n_correct} images sur {n_total}**, soit **{pct_value(f2_metrics["accuracy"])}** d'accuracy, avec **{n_errors} erreurs**.
- Le F1 macro Test est de **{pct_value(f2_metrics["f1_macro"])}** et le F1 pondere de **{pct_value(f2_metrics["f1_weighted"])}**.
- Le Top-3 atteint **{pct_value(f2_metrics["top3_accuracy"])}** et le Top-5 **{pct_value(f2_metrics["top5_accuracy"])}**.
- F2 depasse Text-only E2 de **{pt_value(f2_metrics["accuracy"] - text_metrics["accuracy"])}** d'accuracy et de **{pt_value(f2_metrics["f1_macro"] - text_metrics["f1_macro"])}** de F1 macro ; le test de McNemar apparie donne **p = {p_text(fusion_vs_text["p_value"])}**.
- F2 depasse Image-only de **{pt_value(f2_metrics["accuracy"] - image_metrics["accuracy"])}** d'accuracy et de **{pt_value(f2_metrics["f1_macro"] - image_metrics["f1_macro"])}** de F1 macro ; le test de McNemar apparie donne **p = {p_text(fusion_vs_image["p_value"])}**.
- La fusion ne domine toutefois pas Text-only : elle corrige {int(fusion_vs_text["a_only_correct"])} images que Text-only rate, mais introduit {int(fusion_vs_text["b_only_correct"])} erreurs que Text-only n'avait pas.
- Les erreurs sont concentrees : les 10 especes les plus touchees totalisent **{int(error_by_species.head(10)["errors"].sum())} erreurs sur {n_errors}** ({pct_value(error_by_species.head(10)["errors"].sum() / n_errors)}).
- La vraie classe est au rang 1 pour {int(topk.loc[1, "n"])} images, mais reste hors du Top-5 pour {n_total - int(topk.loc[5, "n"])} images.
- **{len(high_confidence_errors)} erreurs** ont une confiance superieure ou egale a 0,80 ; elles sont detaillees ci-dessous.
- Le F1 macro Test est **{pt_value(test_row["f1_macro"] - validation_row["f1_macro"])}** sous celui de la Validation, sans que cela remette en cause la validite de l'evaluation : le Test reste un split distinct, jamais utilise pour la selection.

## 2. Donnees et alignement des branches

Les trois jeux de predictions portent sur **les memes {n_total} images**, dans le meme ordre, avec les memes labels vrais. Les probabilites softmax sont de forme `(1329, 150)`, finies, de somme 1 par ligne, et leur argmax coincide exactement avec la prediction enregistree.

| Source | Modele | Fichier de predictions | Probabilites |
|---|---|---|---|
| Phase 3 | Image-only, checkpoint `best.pt` (epoque 14) | `data/reports/03_model_training/image_only/predictions_test.csv` | `test_probabilities.npy` |
| Phase 3 | Text-only E2, checkpoint `best.pt` (epoque 14) | `data/reports/03_model_training/text_only/predictions_test.csv` | `test_probabilities.npy` |
| Phase 4 / Test final | Fusion F2 seed 44, epoque 2 | `data/reports/05_final_test_evaluation/predictions_test.csv` | `probabilities_test.npy` |

Les predictions des branches sont des artefacts deja produits par leurs pipelines respectifs. Elles sont utilisees ici uniquement pour comparer, image par image, les trois modeles sur le meme Test. Aucune prediction n'a ete recalculee.

## 3. Performance globale des trois modeles

{model_table}

![Comparaison des trois modeles](figures/model_comparison_test.png)

Le classement est net : Image-only est le plus faible, Text-only E2 intermediaire, F2 le meilleur. L'ecart F2 - Text-only est reel mais modeste ; l'ecart F2 - Image-only est important.

![Matrice de confusion F2](figures/confusion_matrix_f2.png)

### Sous-ensemble strict

Le sous-ensemble strict conserve les images pour lesquelles aucune caption Test n'a de correspondance exacte de meme label dans le Train. Il contient **{int(analysis["strict_mask"].sum())} images** et **{len(np.unique(analysis["data"]["labels"][analysis["strict_mask"]]))} classes presentes**. F2 y atteint **{pct_value(strict_f2["accuracy"])}** d'accuracy et **{pct_value(strict_f2["f1_macro"])}** de F1 macro (macro calculee sur l'union des classes vraies et predites, comme dans le rapport final). Cette baisse par rapport au Test global est coherente avec un sous-ensemble plus difficile et plus petit ; elle ne doit pas etre interpretee comme une seconde evaluation independante.

## 4. F1 par espece

### 4.1 Dix meilleures especes

{top_species_table}

Les dix meilleures especes ont toutes un F1 de 100 % avec un support de 9 images. Ce resultat doit etre lu avec prudence : un support de 9 rend le F1 tres instable, et plusieurs especes peuvent etre visuellement ou textuellement tres distinctes.

### 4.2 Dix especes au F1 le plus faible

{bottom_species_table}

Les difficultes les plus marquees concernent `Whip_poor_Will` (F1 0 %, 0/7), `Least_Flycatcher` (12,50 %, 1/8), `Vesper_Sparrow` (16,67 %), `Nelsons_Sparrow` (18,18 %) et `Philadelphia_Vireo` (22,22 %). Plusieurs de ces especes appartiennent a des groupes proches (parulines, bruants, gobes-mouches) ou ont un support faible.

![F1 par espece](figures/f1_per_species_f2.png)

![Dix meilleurs et dix plus faibles F1](figures/f1_top_bottom_species_f2.png)

## 5. Principales paires d'especes confondues

{pairs_table}

![Top des paires confondues](figures/top_confused_pairs_f2.png)

![Zoom sur les principales confusions](figures/confusion_matrix_f2_top_confusions.png)

La confusion la plus frequente est **`Common_Raven` predit `Fish_Crow`** : 7 images sur 9, soit 77,78 % de la classe. Vient ensuite **`Whip_poor_Will` predit `Chuck_wills_Widow`** : 6 images sur 7 (85,71 %). Les paires `Barn_Swallow` / `Cliff_Swallow` et `Common_Tern` / `Artic_Tern` sont symetriques ou quasi symetriques, ce qui suggere des difficultes de discrimination fine entre especes proches, possiblement accentuees par la resolution 128 x 128 et par des descriptions textuelles proches.

## 6. Analyse des erreurs de prediction

### 6.1 Repartition correct / incorrect

- Images correctes : **{n_correct}** ({pct_value(n_correct / n_total)}).
- Images incorrectes : **{n_errors}** ({pct_value(n_errors / n_total)}).

![Repartition correct / incorrect](figures/correct_incorrect_distribution.png)

### 6.2 Especes contribuant le plus aux erreurs

{error_species_table}

`Whip_poor_Will` cumule 7 erreurs pour 7 images, `Common_Raven` 7 erreurs pour 9 images, et plusieurs autres especes sont a 7 erreurs. Les erreurs ne sont donc pas uniformement reparties : une partie importante du taux d'erreur global provient d'un nombre limite d'especes difficiles.

### 6.3 Erreurs de forte confiance

{high_confidence_table}

Ces trois cas sont particulierement importants : le modele est tres confiant (plus de 80 %) et se trompe. Ils illustrent une limite de l'usage direct de la confiance softmax comme score de risque. Les probabilites ne sont pas calibrees, et une confiance elevee ne garantit pas une prediction correcte.

### 6.4 Cas de faible confiance

Le seuil descriptif de 0,40 retient **{len(low_confidence)} images** ({pct_value(len(low_confidence) / n_total)}). Leur accuracy est de **{pct_value(low_confidence["fusion_correct"].mean())}**, contre {pct_value(f2_metrics["accuracy"])} pour l'ensemble. Elles concentrent une part disproportionnee des erreurs.

{low_confidence_table}

![Accuracy par tranche de confiance](figures/confidence_bins_accuracy.png)

### 6.5 Rang de la vraie classe

{rank_table}

La vraie classe est au rang 1 pour **{int(topk.loc[1, "n"])} images** ({pct_value(topk.loc[1, "share"])}) et dans le Top-3 pour **{int(topk.loc[3, "n"])} images** ({pct_value(topk.loc[3, "share"])}). Elle sort du Top-5 pour **{n_total - int(topk.loc[5, "n"])} images**, ce qui indique que les erreurs ne sont pas seulement des hésitations entre deux classes : dans une centaine de cas, le bon candidat n'est meme pas dans les cinq meilleurs.

![Rang de la vraie classe](figures/true_class_rank_distribution.png)

## 7. Probabilites, confiance et risque

{confidence_table}

La confiance moyenne est de **{float(confidence_summary.loc["correct", "confidence_mean"]):.4f}** pour les predictions correctes et de **{float(confidence_summary.loc["incorrect", "confidence_mean"]):.4f}** pour les incorrectes. La probabilite moyenne affectee a la vraie classe chute de **{float(confidence_summary.loc["correct", "true_probability_mean"]):.4f}** a **{float(confidence_summary.loc["incorrect", "true_probability_mean"]):.4f}**, et l'entropie normalisee augmente de **{float(confidence_summary.loc["correct", "entropy_mean"]):.4f}** a **{float(confidence_summary.loc["incorrect", "entropy_mean"]):.4f}**. La confiance softmax est donc informative, mais imparfaite.

{confidence_bins_table}

![Courbe risque-couverture](figures/risk_coverage_f2.png)

{coverage_table}

La courbe risque-couverture est **descriptive** : elle trie les images par confiance decroissante et mesure l'accuracy sur les images conservees. Elle ne constitue pas une procedure de rejet validee, ni une garantie de couverture conditionnelle. A 50 % de couverture, l'accuracy monte a **{pct_value(risk_at(0.50)["accuracy"])}** ; a 80 %, elle est de **{pct_value(risk_at(0.80)["accuracy"])}**. Ces chiffres montrent le potentiel d'un tri par confiance, pas une performance deployable en l'etat.

## 8. Comparaison Image-only / Text-only E2 / Fusion F2

### 8.1 Corrections et regressions

{fusion_table}

- **F2 vs Text-only E2 :** {int(fusion_vs_text["a_only_correct"])} corrections, {int(fusion_vs_text["b_only_correct"])} regressions, solde **+{int(fusion_vs_text["a_only_correct"] - fusion_vs_text["b_only_correct"])}** images correctes.
- **F2 vs Image-only :** {int(fusion_vs_image["a_only_correct"])} corrections, {int(fusion_vs_image["b_only_correct"])} regressions, solde **+{int(fusion_vs_image["a_only_correct"] - fusion_vs_image["b_only_correct"])}** images correctes.

Parmi les {int(fusion_summary.iloc[0]["corrections"])} corrections face a Text-only, **{int(fusion_summary.iloc[0]["corrections_other_branch_correct"])}** correspondent a des images ou Image-only etait correct et Text-only faux, et **{int(fusion_summary.iloc[0]["corrections_both_branches_wrong"])}** a des images ou les deux branches etaient fausses. Parmi les {int(fusion_summary.iloc[0]["regressions"])} regressions face a Text-only, **{int(fusion_summary.iloc[0]["regressions_both_branches_wrong"])}** avaient aussi Image-only faux.

Parmi les {int(fusion_summary.iloc[1]["corrections"])} corrections face a Image-only, **{int(fusion_summary.iloc[1]["corrections_other_branch_correct"])}** correspondent a des images ou Text-only etait correct, et **{int(fusion_summary.iloc[1]["corrections_both_branches_wrong"])}** a des images ou les deux branches etaient fausses.

![Delta F1 F2 - Text-only par espece](figures/species_delta_f2_vs_text.png)

Par espece, F2 ameliore le F1 de **{analysis["improved_species"]}** especes, en degrade **{analysis["degraded_species"]}** et en laisse **{analysis["equal_species"]}** inchangees. Le gain le plus fort concerne `{best_delta["species"]}` ({100.0 * float(best_delta["delta_f2_text"]):+.1f} pt) ; la baisse la plus forte concerne `{worst_delta["species"]}` ({100.0 * float(worst_delta["delta_f2_text"]):+.1f} pt). Ces extremes portent sur des supports de 7 a 9 images et ne doivent pas etre generalises.

### 8.2 Accuracy conditionnelle

{conditional_table}

Quand Image-only est faux et Text-only correct, F2 atteint **{pct_value(float(conditional.loc[conditional["condition"] == "Image faux, Texte correct", "f2_accuracy"].iloc[0]))}** ; quand Image-only est correct et Text-only faux, F2 atteint **{pct_value(float(conditional.loc[conditional["condition"] == "Image correct, Texte faux", "f2_accuracy"].iloc[0]))}**. Quand les deux branches sont fausses, F2 ne corrige que **{pct_value(float(conditional.loc[conditional["condition"] == "Les deux faux", "f2_accuracy"].iloc[0]))}** des cas. La fusion exploite donc surtout l'accord ou la complémentarité des branches ; elle ne compense pas miraculeusement deux branches simultanement fausses.

### 8.3 Tests appariés de McNemar

{mcnemar_table}

Les tests de McNemar sont fournis a titre descriptif. Ils ne sont pas corriges pour comparaisons multiples et ne constituent pas une procedure de selection : le modele etait deja choisi avant l'evaluation Test.

### 8.4 Motifs conjoints des trois modeles

{outcomes_table}

![Motifs de reussite et d'echec](figures/fusion_outcome_patterns.png)

### 8.5 Attribution de l'amelioration

Les predictions comparables apportent des elements factuels :

- F2 est meilleur que Text-only E2 sur l'accuracy et le F1 macro, avec un test apparie significatif au seuil de 5 % (p = {p_text(fusion_vs_text["p_value"])}).
- Le solde reste positif : {int(fusion_vs_text["a_only_correct"])} corrections contre {int(fusion_vs_text["b_only_correct"])} regressions, soit +{int(fusion_vs_text["a_only_correct"] - fusion_vs_text["b_only_correct"])} images correctes.
- Dans {int(fusion_summary.iloc[0]["corrections_other_branch_correct"])} des {int(fusion_summary.iloc[0]["corrections"])} corrections face a Text-only, Image-only etait correct, ce qui est compatible avec un apport de l'information visuelle.
- Dans {int(fusion_summary.iloc[0]["corrections_both_branches_wrong"])} corrections, les deux branches etaient fausses : la fusion produit alors une prediction correcte qui n'est attribuable ni a l'une ni a l'autre branche prise isolement.
- Les {int(fusion_summary.iloc[0]["regressions"])} regressions face a Text-only rappellent que la fusion n'est pas une simple domination : elle peut degrader des cas que le texte seul traitait correctement.

**Conclusion d'attribution :** les artefacts sont compatibles avec l'utilisation d'une information complementaire par la fusion, et F2 est globalement superieur aux deux branches ; ils ne permettent toutefois pas d'isoler formellement la contribution causale du texte ni celle de l'image. Aucune conclusion du type « le texte apporte X points » n'est justifiee sans ablation ou sans modele d'attention interprete. Les comparaisons ci-dessus sont descriptives et conditionnelles aux predictions enregistrees.

## 9. Validation vs Test

{validation_table}

![Validation vs Test](figures/validation_vs_test_f2.png)

Le F1 macro passe de **{pct_value(validation_row["f1_macro"])}** en Validation a **{pct_value(test_row["f1_macro"])}** en Test, soit **{pt_value(test_row["f1_macro"] - validation_row["f1_macro"])}**. L'accuracy passe de **{pct_value(validation_row["accuracy"])}** a **{pct_value(test_row["accuracy"])}**, soit **{pt_value(test_row["accuracy"] - validation_row["accuracy"])}**. Le Top-3 et le Top-5 baissent moins, ce qui suggere que le bon candidat reste souvent present dans les premiers rangs meme lorsque le rang 1 change.

Cet ecart est une observation post hoc. Il ne doit pas conduire a un nouveau reglage, a une nouvelle selection ou a une modification du checkpoint : le Test a deja servi a l'evaluation finale unique.

## 10. Limites

1. **Analyse descriptive uniquement.** Aucune inference, aucun entrainement, aucune modification de checkpoint ou de prediction. Les tests statistiques sont post hoc et non corriges pour comparaisons multiples.
2. **Un seul modele et un seul split.** Les resultats decrivent F2 seed 44 et le Test interne officiel ; ils ne resument pas la distribution des performances sur d'autres seeds ou d'autres splits.
3. **Supports faibles.** Les 150 classes ont un support de 7 a 9 images dans le Test. Les F1 par espece sont donc tres instables ; les rangs extremaux ne doivent pas etre surinterpretes.
4. **Chevauchement Train/Test des captions.** Au total, 2 547 lignes de captions Test ont une correspondance exacte dans le Train (toutes classes confondues), dont 1 599 de meme label ; 956 images Test sont concernees. Le sous-ensemble strict ne contient que 373 images et 142 classes. Les performances y sont plus basses que sur le Test global ; les metriques globales ne sont donc pas exemptes de proximite textuelle avec le Train.
5. **Confiance non calibree.** Les probabilites softmax ne sont pas calibrees. Les tranches de confiance et la courbe risque-couverture sont descriptives et ne constituent pas une garantie de risque.
6. **Pas d'inspection visuelle des images.** L'analyse ne lit pas les images brutes et ne fournit ni Grad-CAM ni analyse de textures ou de fond. Les causes visuelles des confusions ne sont pas etudiees ici.
7. **Pas de causalite.** Les corrections et regressions sont des associations au niveau des predictions. Elles ne quantifient pas la contribution propre de chaque branche et ne permettent pas de conclure a un mecanisme.
8. **Zero-shot exclu.** Le modele zero-shot n'est ni ouvert ni utilise dans cette analyse.

## 11. Fichiers produits

Tous les fichiers sont dans `data/reports/06_error_analysis/`, sauf les figures, dans `data/reports/06_error_analysis/figures/`.

{files_table}

Fichiers de tracabilite supplementaires :

- `error_analysis_report.md` : ce rapport.
- `verification.json` : controles d'integrite et d'absence d'inference.
- `input_manifest.json` : empreintes SHA-256 des entrees.
- `preserved_artifacts_manifest.json` : preuve que les artefacts Phase 3, Phase 4 et Test final sont inchanges.
- `output_manifest.json` : empreintes SHA-256 des fichiers produits.

## 12. Conclusion

F2 seed 44 obtient sur le Test interne **{pct_value(f2_metrics["accuracy"])}** d'accuracy et **{pct_value(f2_metrics["f1_macro"])}** de F1 macro. Il surpasse nettement Image-only et modestement Text-only E2. La fusion corrige davantage d'images qu'elle n'en degrade par rapport aux deux branches, mais elle introduit tout de meme {int(fusion_vs_text["b_only_correct"])} regressions face au texte seul. Les erreurs sont concentrees sur quelques especes proches et sur des cas de faible confiance ; trois erreurs tres confiantes montrent que la confiance softmax ne doit pas etre utilisee comme unique critere de decision. L'analyse ne permet pas d'attribuer causalement l'amelioration au texte ou a l'image : elle documente les differences observees, sans reentrainement, sans nouvelle inference et sans reutilisation du Test pour selectionner un modele.

---

*Rapport genere automatiquement a partir des artefacts de `data/reports/03_model_training/` et `data/reports/05_final_test_evaluation/`. Aucun modele n'a ete charge pendant cette analyse.*
"""


def snapshot_files(roots: list[str]) -> dict[str, dict[str, Any]]:
    snapshot: dict[str, dict[str, Any]] = {}
    for root in roots:
        path = PROJECT_ROOT / root
        if not path.exists():
            continue
        for file_path in sorted(path.rglob("*")):
            if file_path.is_file():
                relative = file_path.relative_to(PROJECT_ROOT).as_posix()
                snapshot[relative] = {
                    "size_bytes": int(file_path.stat().st_size),
                    "sha256": sha256_file(file_path),
                }
    return snapshot


def main() -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerer si le dossier de sortie existe deja.")
    arguments = parser.parse_args()

    start_time = time.time()
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()) and not arguments.force:
        print(f"Le dossier {OUT_DIR} existe deja. Utiliser --force pour regenerer.")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    preserved_roots = [
        "models/phase3",
        "models/phase4",
        "data/processed/phase4",
        "data/reports/04_multimodal",
        "data/reports/03_model_training",
        "src/phase3",
        "src/phase3_text",
        "src/phase4",
        "data/reports/05_final_test_evaluation",
    ]
    preserved_before = snapshot_files(preserved_roots)

    inputs = {
        "f2_predictions": FINAL_DIR / "predictions_test.csv",
        "f2_probabilities": FINAL_DIR / "probabilities_test.npy",
        "f2_metrics": FINAL_DIR / "metrics.json",
        "f2_metrics_summary": FINAL_DIR / "metrics_summary.csv",
        "f2_per_species": FINAL_DIR / "per_species_report_test.csv",
        "f2_confusion_matrix": FINAL_DIR / "confusion_matrix_test.csv",
        "image_predictions": IMAGE_DIR / "predictions_test.csv",
        "image_probabilities": IMAGE_DIR / "test_probabilities.npy",
        "image_test_evaluated": IMAGE_DIR / "test_evaluated.json",
        "text_predictions": TEXT_DIR / "predictions_test.csv",
        "text_probabilities": TEXT_DIR / "test_probabilities.npy",
        "text_test_evaluated": TEXT_DIR / "test_evaluated.json",
        "class_mapping": CLASS_MAPPING,
        "f2_checkpoint": PROJECT_ROOT / "models" / "phase4" / "fusion" / "f2" / "seed44.pt",
        "selection": PROJECT_ROOT / "models" / "phase4" / "fusion" / "selection.json",
        "image_checkpoint": PROJECT_ROOT / "models" / "phase3" / "image_only" / "best.pt",
        "text_checkpoint": PROJECT_ROOT / "models" / "phase3" / "text_only" / "experiments" / "tfidf_mlp" / "best.pt",
        "test_images": PROJECT_ROOT / "data" / "processed" / "splits" / "test_images.csv",
        "test_captions": PROJECT_ROOT / "data" / "processed" / "splits" / "test_captions.csv",
        "image_tfidf_test": PROJECT_ROOT / "data" / "processed" / "text" / "image_tfidf_test.npz",
        "caption_tfidf_test": PROJECT_ROOT / "data" / "processed" / "text" / "caption_tfidf_test.npz",
        "caption_vectorizer": PROJECT_ROOT / "data" / "processed" / "text" / "caption_tfidf_vectorizer.joblib",
    }
    input_before = {}
    for name, path in inputs.items():
        add_check(checks, f"entree_presente_{name}", path.is_file(), str(path))
        input_before[name] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }

    selection = json.loads(inputs["selection"].read_text(encoding="utf-8"))
    add_check(
        checks,
        "selection_f2_seed44",
        selection.get("selected") == "F2"
        and int(selection.get("selected_seed", -1)) == 44
        and selection.get("test_used_for_selection") is False,
        {
            "selected": selection.get("selected"),
            "seed": selection.get("selected_seed"),
            "test_used_for_selection": selection.get("test_used_for_selection"),
        },
    )
    policy = json.loads(inputs["f2_metrics"].read_text(encoding="utf-8")).get("policy", {})
    add_check(
        checks,
        "politique_test_final",
        policy.get("test_evaluated_once") is True
        and policy.get("test_used_for_selection") is False
        and policy.get("retraining") is False
        and policy.get("hyperparameter_tuning") is False
        and policy.get("threshold_or_calibration_change") is False
        and policy.get("tfidf_mode") == "transform_only"
        and policy.get("zero_shot_opened") is False
        and policy.get("model_modified_after_test") is False,
        policy,
    )
    add_check(
        checks,
        "checkpoint_f2_sha256",
        input_before["f2_checkpoint"]["sha256"]
        == "0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57",
        input_before["f2_checkpoint"]["sha256"],
    )
    add_check(
        checks,
        "selection_sha256",
        input_before["selection"]["sha256"]
        == "b76b77882aa7362de1665871ca829389bcdcf687b4047d27a01a78389c1b7568",
        input_before["selection"]["sha256"],
    )
    add_check(
        checks,
        "zero_shot_non_ouvert",
        not any("zero_shot" in path.as_posix().lower() for path in inputs.values()),
        "aucune entree zero-shot",
    )

    analysis = prepare_analysis(checks)

    f2_saved = json.loads((FINAL_DIR / "metrics.json").read_text(encoding="utf-8"))["test"]["strict_present"]
    for key in ("n", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "top3_accuracy", "top5_accuracy"):
        add_check(
            checks,
            f"strict_f2_{key}",
            abs(float(analysis["strict"]["Fusion F2"][key]) - float(f2_saved[key])) <= 1e-12,
            {"observed": analysis["strict"]["Fusion F2"][key], "saved": f2_saved[key]},
        )

    table_files = save_tables(analysis)
    figure_files = make_figures(analysis)

    report_text = build_report_text(analysis, table_files, figure_files)
    (OUT_DIR / "error_analysis_report.md").write_text(report_text, encoding="utf-8")
    add_check(checks, "rapport_ecrit", (OUT_DIR / "error_analysis_report.md").stat().st_size > 5000, "error_analysis_report.md")

    for name, description in table_files:
        path = OUT_DIR / name
        add_check(checks, f"table_{name}", path.is_file() and path.stat().st_size > 0, description)
    for name, description in figure_files:
        path = FIG_DIR / name
        add_check(checks, f"figure_{name}", path.is_file() and path.stat().st_size > 10_000, description)

    input_after = {}
    for name, path in inputs.items():
        input_after[name] = {
            "path": path.relative_to(PROJECT_ROOT).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    add_check(checks, "entrees_inchangees", input_before == input_after, {"n": len(inputs)})

    preserved_after = snapshot_files(preserved_roots)
    add_check(
        checks,
        "artefacts_preserves_inchanges",
        preserved_before == preserved_after,
        {"n": len(preserved_before)},
    )

    model_suffixes = {".pt", ".pth", ".pkl", ".joblib"}
    touched_models = []
    for root in ("models", "data/processed/text"):
        for path in (PROJECT_ROOT / root).rglob("*"):
            if path.is_file() and path.suffix.lower() in model_suffixes and path.stat().st_mtime > start_time + 1e-6:
                touched_models.append(path.relative_to(PROJECT_ROOT).as_posix())
    add_check(checks, "aucun_modele_modifie", not touched_models, touched_models)

    add_check(checks, "torch_non_charge", "torch" not in sys.modules, "torch absent de sys.modules")

    verification = {
        "generated_at": generated_at,
        "status": "ok",
        "n_checks": len(checks),
        "checks": checks,
        "no_inference": True,
        "no_retraining": True,
        "no_checkpoint_change": True,
        "no_validation_or_test_result_change": True,
        "zero_shot_opened": False,
        "python": sys.version,
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    write_json(OUT_DIR / "verification.json", verification)
    write_json(
        OUT_DIR / "input_manifest.json",
        {
            "generated_at": generated_at,
            "inputs": input_before,
            "unchanged": input_before == input_after,
        },
    )
    write_json(
        OUT_DIR / "preserved_artifacts_manifest.json",
        {
            "generated_at": generated_at,
            "roots": preserved_roots,
            "before": preserved_before,
            "after": preserved_after,
            "unchanged": preserved_before == preserved_after,
            "n_files": len(preserved_before),
        },
    )

    produced = [
        OUT_DIR / "error_analysis_report.md",
        OUT_DIR / "verification.json",
        OUT_DIR / "input_manifest.json",
        OUT_DIR / "preserved_artifacts_manifest.json",
    ]
    produced.extend(OUT_DIR / name for name, _ in table_files)
    produced.extend(FIG_DIR / name for name, _ in figure_files)
    output_manifest = {
        "generated_at": generated_at,
        "n_files": len(produced),
        "files": {
            path.relative_to(OUT_DIR).as_posix(): {
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
            for path in sorted(produced)
        },
    }
    write_json(OUT_DIR / "output_manifest.json", output_manifest)

    print("Analyse des erreurs terminee.")
    print(f"Rapport : {OUT_DIR / 'error_analysis_report.md'}")
    print(f"Figures : {len(figure_files)} dans {FIG_DIR}")
    print(f"Tableaux : {len(table_files)} dans {OUT_DIR}")
    print(f"Verifications : {len(checks)} OK")
    print(f"Artefacts preserves : {len(preserved_before)} fichiers, inchanges = {preserved_before == preserved_after}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
