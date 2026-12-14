"""Rapport final, figures et analyses de la Phase 4 Multimodal.

Le module ne lit que Validation et les artefacts produits sur Train/Validation.
Il ne référence aucun fichier du split interne de test ni le tenseur zero-shot.
Les tests statistiques sont descriptifs : ils n'ont pas servi a la selection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import precision_recall_fscore_support

from src.phase3_text.data import load_class_names

from . import config
from .data import load_split_frame, softmax, strict_val_mask
from .fusion import build_fusion_model, evaluate_fusion, load_training_tensors
from .utils import (
    configure_threads,
    ensure_directories,
    now_string,
    read_json,
    write_json,
)

COLORS = {
    "image": "#4c72b0",
    "text": "#55a868",
    "late": "#c44e52",
    "early": "#dd8452",
    "gated": "#8172b3",
    "selected": "#e6a817",
    "neutral": "#333333",
}
SEED_COLORS = {42: "#4c72b0", 43: "#dd8452", 44: "#55a868"}


def _pct(value: Any) -> str:
    try:
        return f"{100.0 * float(value):.2f} %"
    except (TypeError, ValueError):
        return "—"


def _num(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _delta_points(value: Any, reference: Any) -> str:
    try:
        return f"{100.0 * (float(value) - float(reference)):+.2f}"
    except (TypeError, ValueError):
        return "—"


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    ensure_directories(path.parent)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    matrix = np.bincount(
        labels * config.NUM_CLASSES + predictions,
        minlength=config.NUM_CLASSES * config.NUM_CLASSES,
    ).reshape(config.NUM_CLASSES, config.NUM_CLASSES)
    matrix = matrix.astype(np.float64)
    true_positive = np.diag(matrix)
    false_positive = matrix.sum(axis=0) - true_positive
    false_negative = matrix.sum(axis=1) - true_positive
    denominator = 2.0 * true_positive + false_positive + false_negative
    f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator > 0,
    )
    return float(f1.mean())


def _mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    discordant = b + c
    p_value = float(binomtest(b, discordant, 0.5).pvalue) if discordant else 1.0
    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "discordant": discordant,
        "p_exact": p_value,
    }


def _stratified_bootstrap(
    labels: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    *,
    n_boot: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap stratifie par classe de la difference de F1 macro."""
    rng = np.random.default_rng(int(seed))
    labels = np.asarray(labels, dtype=np.int64)
    predictions_a = np.asarray(predictions_a, dtype=np.int64)
    predictions_b = np.asarray(predictions_b, dtype=np.int64)
    classes = np.unique(labels)
    class_indices = {int(value): np.flatnonzero(labels == value) for value in classes}
    differences = np.empty(int(n_boot), dtype=np.float64)
    for iteration in range(int(n_boot)):
        sampled = [
            rng.choice(class_indices[int(value)], size=len(class_indices[int(value)]), replace=True)
            for value in classes
        ]
        indices = np.concatenate(sampled)
        differences[iteration] = _macro_f1(
            labels[indices], predictions_a[indices]
        ) - _macro_f1(labels[indices], predictions_b[indices])
    low, high = np.percentile(differences, [2.5, 97.5])
    p_value = min(
        1.0,
        2.0
        * min(
            float((differences <= 0.0).mean()),
            float((differences >= 0.0).mean()),
        ),
    )
    return {
        "mean_difference": float(differences.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_bootstrap": float(p_value),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def _holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.zeros(count, dtype=np.float64)
    previous = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, float(count - rank) * float(p_values[int(index)]))
        value = max(value, previous)
        adjusted[int(index)] = value
        previous = value
    return [float(value) for value in adjusted]


def _format_p(value: float) -> str:
    if value < 0.001:
        return "< 0.001"
    return f"{value:.3f}"


def _evaluate_checkpoint(
    key: str,
    seed: int,
    tensors: dict[str, torch.Tensor],
) -> dict[str, Any]:
    path = config.experiment_dir(key) / f"seed{int(seed)}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {path}")
    model = build_fusion_model(key)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return evaluate_fusion(model, key, tensors)


def _collect_gates(
    key: str,
    seed: int,
    tensors: dict[str, torch.Tensor],
) -> np.ndarray:
    path = config.experiment_dir(key) / f"seed{int(seed)}.pt"
    model = build_fusion_model(key)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.eval()
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(tensors["labels"]), config.FUSION_EVAL_BATCH_SIZE):
            end = min(start + config.FUSION_EVAL_BATCH_SIZE, len(tensors["labels"]))
            _, gate = model(
                tensors["image"][start:end],
                tensors["text"][start:end],
                return_gate=True,
            )
            batches.append(gate.numpy().ravel())
    return np.concatenate(batches, axis=0)


def _per_class_frame(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    class_names: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, predicted in predictions.items():
        precision, recall, f1, support = precision_recall_fscore_support(
            labels,
            predicted,
            labels=list(range(config.NUM_CLASSES)),
            average=None,
            zero_division=0,
        )
        for index in range(config.NUM_CLASSES):
            rows.append(
                {
                    "class_id": index,
                    "species": class_names[index],
                    "model": model,
                    "support": int(support[index]),
                    "precision": float(precision[index]),
                    "recall": float(recall[index]),
                    "f1": float(f1[index]),
                }
            )
    long_frame = pd.DataFrame(rows)
    base = long_frame[long_frame["model"] == "image"][
        ["class_id", "species", "support"]
    ].copy()
    for model in predictions:
        subset = long_frame[long_frame["model"] == model].set_index("class_id")
        for metric in ("precision", "recall", "f1"):
            base[f"{metric}_{model}"] = base["class_id"].map(subset[metric])
    base["delta_early_late"] = base["f1_early"] - base["f1_late"]
    base["delta_early_text"] = base["f1_early"] - base["f1_text"]
    base["delta_gated_late"] = base["f1_gated"] - base["f1_late"]
    return base


def _calibration(
    confidence: np.ndarray,
    correct: np.ndarray,
    *,
    bins: int = 10,
) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    for index in range(int(bins)):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == bins - 1:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        count = int(mask.sum())
        if count == 0:
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        ece += (count / len(confidence)) * abs(accuracy - mean_confidence)
        rows.append(
            {
                "bin_low": low,
                "bin_high": high,
                "n": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {
        "ece": float(ece),
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "bins": rows,
    }


def _topk_from_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    max_k: int = 10,
) -> dict[int, float]:
    true_probability = scores[np.arange(len(labels)), labels]
    ranks = (scores > true_probability[:, None]).sum(axis=1) + 1
    return {
        int(k): float((ranks <= int(k)).mean())
        for k in range(1, int(max_k) + 1)
    }


def _plot_validation_comparison(
    baseline_image: dict[str, Any],
    baseline_text: dict[str, Any],
    late_best: dict[str, Any],
    f2_summary: dict[str, Any],
    f3_summary: dict[str, Any],
    selected_metrics: dict[str, Any],
    selected_seed: int,
    output: Path,
) -> None:
    labels = [
        "Image\nseul",
        "Texte\nE2",
        "F1\ntardive",
        "F2\nmoyenne",
        "F3\nmoyenne",
        f"F2\nseed {int(selected_seed)}",
    ]
    values = [
        100.0 * float(baseline_image["f1_macro"]),
        100.0 * float(baseline_text["f1_macro"]),
        100.0 * float(late_best["metrics"]["f1_macro"]),
        100.0 * float(f2_summary["val_f1_macro"]["mean"]),
        100.0 * float(f3_summary["val_f1_macro"]["mean"]),
        100.0 * float(selected_metrics["f1_macro"]),
    ]
    errors = [
        0.0,
        0.0,
        0.0,
        100.0 * float(f2_summary["val_f1_macro"]["std"]),
        100.0 * float(f3_summary["val_f1_macro"]["std"]),
        0.0,
    ]
    colors = [
        COLORS["image"],
        COLORS["text"],
        COLORS["late"],
        COLORS["early"],
        COLORS["gated"],
        COLORS["selected"],
    ]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    x = np.arange(len(labels))
    ax.bar(
        x,
        values,
        color=colors,
        yerr=errors,
        capsize=4,
        error_kw={"elinewidth": 1.2, "ecolor": COLORS["neutral"]},
    )
    reference = 100.0 * float(late_best["metrics"]["f1_macro"])
    ax.axhline(
        reference,
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=1.2,
        label=f"Référence F1 ({reference:.2f} %)",
    )
    for index, (value, error) in enumerate(zip(values, errors)):
        ax.text(
            index,
            value + error + 1.0,
            f"{value:.2f} %",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 86)
    ax.set_ylabel("F1 macro Validation (%)")
    ax.set_title("Comparaison des modèles sur Validation (1 328 images)")
    ax.legend(loc="upper left", framealpha=1.0)
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, output)


def _plot_late_grid(output: Path) -> None:
    frame = pd.read_csv(config.LATE_GRID_CSV)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.plot(
        100.0 * frame["alpha_image"],
        100.0 * frame["val_f1_macro"],
        marker="o",
        color=COLORS["late"],
        label="F1 macro",
    )
    ax.plot(
        100.0 * frame["alpha_image"],
        100.0 * frame["val_accuracy"],
        marker="s",
        color=COLORS["image"],
        label="Accuracy",
    )
    ax.plot(
        100.0 * frame["alpha_image"],
        100.0 * frame["strict_f1_macro_present"],
        marker="^",
        color=COLORS["text"],
        label="F1 strict 136 classes",
    )
    best = frame.loc[frame["val_f1_macro"].idxmax()]
    ax.axvline(
        100.0 * float(best["alpha_image"]),
        color=COLORS["neutral"],
        linestyle=":",
        linewidth=1.2,
    )
    ax.annotate(
        f"meilleur α = {float(best['alpha_image']):.2f}\nF1 = {100.0 * float(best['val_f1_macro']):.2f} %",
        xy=(100.0 * float(best["alpha_image"]), 100.0 * float(best["val_f1_macro"])),
        xytext=(100.0 * float(best["alpha_image"]) + 4.0, 100.0 * float(best["val_f1_macro"]) - 5.0),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": COLORS["neutral"], "linewidth": 0.8},
    )
    ax.set_xlabel("Poids image α (%)")
    ax.set_ylabel("Score Validation (%)")
    ax.set_title("Grille de fusion tardive F1")
    ax.set_xticks(range(0, 51, 5))
    ax.set_ylim(55, 80)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)
    _save_figure(fig, output)


def _plot_training_curves(output: Path) -> None:
    seeds = (42, 43, 44)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    for row, key in enumerate(("F2", "F3")):
        for seed in seeds:
            history = pd.read_csv(
                config.experiment_dir(key) / f"history_seed{int(seed)}.csv"
            )
            color = SEED_COLORS[int(seed)]
            axes[row, 0].plot(
                history["epoch"],
                history["train_loss"],
                linestyle="--",
                color=color,
                alpha=0.65,
                label=f"Train s{seed}",
            )
            axes[row, 0].plot(
                history["epoch"],
                history["val_loss"],
                linestyle="-",
                color=color,
                label=f"Val s{seed}",
            )
            axes[row, 1].plot(
                history["epoch"],
                100.0 * history["val_f1_macro"],
                linestyle="-",
                marker="o",
                markersize=3,
                color=color,
                label=f"seed {seed}",
            )
            best_index = history["val_f1_macro"].idxmax()
            axes[row, 1].scatter(
                history.loc[best_index, "epoch"],
                100.0 * history.loc[best_index, "val_f1_macro"],
                marker="*",
                s=90,
                color=color,
                zorder=5,
            )
        axes[row, 0].set_title(f"{key} — perte")
        axes[row, 0].set_xlabel("Époque")
        axes[row, 0].set_ylabel("CrossEntropy")
        axes[row, 0].legend(fontsize=7, ncol=2)
        axes[row, 0].grid(alpha=0.25)
        axes[row, 1].set_title(f"{key} — F1 macro Validation")
        axes[row, 1].set_xlabel("Époque")
        axes[row, 1].set_ylabel("F1 macro (%)")
        axes[row, 1].legend(fontsize=7)
        axes[row, 1].grid(alpha=0.25)
    _save_figure(fig, output)


def _plot_strict_sensitivity(
    baseline_image: dict[str, Any],
    baseline_text: dict[str, Any],
    late_best: dict[str, Any],
    f2_summary: dict[str, Any],
    f3_summary: dict[str, Any],
    verification: dict[str, Any],
    output: Path,
) -> None:
    groups = ["Image\nseul", "Texte\nE2", "F1\ntardive", "F2\nmoyenne", "F3\nmoyenne"]
    strict_verification = verification["strict_validation_metrics"]
    full = [
        100.0 * float(baseline_image["f1_macro"]),
        100.0 * float(baseline_text["f1_macro"]),
        100.0 * float(late_best["metrics"]["f1_macro"]),
        100.0 * float(f2_summary["val_f1_macro"]["mean"]),
        100.0 * float(f3_summary["val_f1_macro"]["mean"]),
    ]
    strict_present = [
        100.0 * float(strict_verification["image_only_macro_present"]["f1_macro"]),
        100.0 * float(strict_verification["text_only_e2_macro_present"]["f1_macro"]),
        100.0 * float(late_best["strict_metrics_macro_present"]["f1_macro"]),
        100.0 * float(f2_summary["strict_macro_present"]["mean"]),
        100.0 * float(f3_summary["strict_macro_present"]["mean"]),
    ]
    strict_all = [
        100.0 * float(strict_verification["image_only_macro_all_150"]["f1_macro"]),
        100.0 * float(strict_verification["text_only_e2_macro_all_150"]["f1_macro"]),
        100.0 * float(late_best["strict_metrics_macro_all_150"]["f1_macro"]),
        100.0 * float(f2_summary["strict_macro_all_150"]["mean"]),
        100.0 * float(f3_summary["strict_macro_all_150"]["mean"]),
    ]
    x = np.arange(len(groups))
    width = 0.26
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    bars_full = ax.bar(x - width, full, width, label="Validation complète", color=COLORS["image"])
    bars_present = ax.bar(
        x,
        strict_present,
        width,
        label="Stricte — 136 classes",
        color=COLORS["text"],
    )
    bars_all = ax.bar(
        x + width,
        strict_all,
        width,
        label="Stricte — 150 labels",
        color=COLORS["early"],
    )
    for bars in (bars_full, bars_present, bars_all):
        for bar in bars:
            height = float(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.8,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 86)
    ax.set_ylabel("F1 macro (%)")
    ax.set_title("Validation complète et sous-ensemble strict (369 images)")
    ax.legend(loc="upper right", fontsize=8, framealpha=1.0)
    ax.grid(axis="y", alpha=0.25)
    _save_figure(fig, output)


def _plot_confusion(output: Path) -> None:
    frame = pd.read_csv(config.CONFUSION_MATRIX_NORMALIZED_CSV)
    matrix = frame.drop(columns=["true_label", "true_species"]).to_numpy(dtype=float)
    positive = matrix[matrix > 0]
    vmax = float(np.percentile(positive, 99.0)) if positive.size else 0.35
    vmax = max(0.15, min(vmax, 0.50))
    fig, ax = plt.subplots(figsize=(8.4, 7.4))
    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_title("Matrice de confusion normalisée — F2 seed 44")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_xticks([])
    ax.set_yticks([])
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion dans la vraie classe")
    _save_figure(fig, output)


def _plot_top_confusions(output: Path) -> None:
    frame = pd.read_csv(config.TOP_CONFUSED_CSV).head(15).iloc[::-1]
    labels = [
        f"{row.true_species} → {row.predicted_species}"
        for row in frame.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    bars = ax.barh(labels, frame["count"], color=COLORS["late"])
    for bar, count in zip(bars, frame["count"]):
        ax.text(
            float(bar.get_width()) + 0.05,
            bar.get_y() + bar.get_height() / 2.0,
            str(int(count)),
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("Nombre de confusions")
    ax.set_title("Principales confusions — F2 seed 44 (Validation)")
    ax.set_xlim(0, float(frame["count"].max()) + 1.0)
    ax.grid(axis="x", alpha=0.25)
    _save_figure(fig, output)


def _plot_per_class(per_class: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))
    values = per_class["f1_early"].to_numpy(dtype=float)
    axes[0].hist(
        values,
        bins=np.linspace(0.0, 1.0, 21),
        color=COLORS["early"],
        edgecolor="white",
    )
    axes[0].axvline(
        values.mean(),
        color=COLORS["neutral"],
        linestyle="--",
        label=f"moyenne {values.mean():.3f}",
    )
    axes[0].set_xlabel("F1 par espèce")
    axes[0].set_ylabel("Nombre d'espèces")
    axes[0].set_title("Distribution du F1 par espèce — F2 seed 44")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    scatter = axes[1].scatter(
        per_class["f1_late"],
        per_class["f1_early"],
        c=per_class["delta_early_late"],
        cmap="coolwarm",
        vmin=-0.5,
        vmax=0.5,
        alpha=0.8,
        edgecolors="none",
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"], linewidth=1)
    axes[1].set_xlabel("F1 tardive F1")
    axes[1].set_ylabel("F1 précoce F2")
    axes[1].set_title("F2 vs F1 tardive, par espèce")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    colorbar = fig.colorbar(scatter, ax=axes[1], fraction=0.046, pad=0.04)
    colorbar.set_label("Δ F1 (F2 - F1)")
    _save_figure(fig, output)


def _plot_calibration(calibration: dict[str, Any], output: Path) -> None:
    bins = calibration["bins"]
    centers = [(row["bin_low"] + row["bin_high"]) / 2.0 for row in bins]
    accuracy = [row["accuracy"] for row in bins]
    confidence = [row["mean_confidence"] for row in bins]
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.bar(
        centers,
        accuracy,
        width=0.085,
        color=COLORS["image"],
        alpha=0.78,
        label="Accuracy observée",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["neutral"], label="Calibration parfaite")
    ax.plot(centers, confidence, marker="o", color=COLORS["early"], label="Confiance moyenne")
    ax.set_xlabel("Confiance prédite")
    ax.set_ylabel("Accuracy observée")
    ax.set_title("Calibration — F2 seed 44")
    ax.text(
        0.56,
        0.12,
        f"ECE = {100.0 * float(calibration['ece']):.1f} pts",
        transform=ax.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    _save_figure(fig, output)


def _plot_topk(topk: dict[str, dict[int, float]], output: Path) -> None:
    ks = list(range(1, 11))
    palette = [
        COLORS["image"],
        COLORS["text"],
        COLORS["late"],
        COLORS["early"],
        COLORS["gated"],
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for (name, values), color in zip(topk.items(), palette):
        ax.plot(
            ks,
            [100.0 * float(values[k]) for k in ks],
            marker="o",
            markersize=3,
            color=color,
            label=name,
        )
    ax.set_xlabel("k")
    ax.set_ylabel("Top-k accuracy (%)")
    ax.set_title("Top-k Validation")
    ax.set_xticks(ks)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save_figure(fig, output)


def _plot_gate_curves(output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    for seed in (42, 43, 44):
        history = pd.read_csv(
            config.experiment_dir("F3") / f"history_seed{int(seed)}.csv"
        )
        color = SEED_COLORS[int(seed)]
        axes[0].plot(
            history["epoch"],
            history["gate_mean"],
            marker="o",
            markersize=3,
            color=color,
            label=f"seed {seed}",
        )
        axes[1].plot(
            history["epoch"],
            history["gate_std"],
            marker="o",
            markersize=3,
            color=color,
            label=f"seed {seed}",
        )
    axes[0].axhline(
        0.05,
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=1.0,
        label="seuil 0.05",
    )
    axes[0].set_title("Porte moyenne par époque")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("σ moyen")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.25)
    axes[1].set_title("Écart-type de la porte par époque")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Écart-type de σ")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.25)
    _save_figure(fig, output)


def _plot_gate_distribution(
    gates_by_seed: dict[int, np.ndarray],
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    bins = np.linspace(0.0, 1.0, 61)
    for seed, gates in gates_by_seed.items():
        ax.hist(
            gates,
            bins=bins,
            histtype="step",
            linewidth=1.6,
            color=SEED_COLORS[int(seed)],
            label=f"seed {seed} — moyenne {gates.mean():.4f}",
        )
    ax.set_yscale("log")
    ax.set_xlabel("Porte σ (poids de l'image)")
    ax.set_ylabel("Nombre d'images (échelle log)")
    ax.set_title("Distribution des portes F3 sur Validation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    _save_figure(fig, output)


def _gate_rows(
    gates_by_seed: dict[int, np.ndarray],
) -> list[dict[str, Any]]:
    rows = []
    for seed, gates in sorted(gates_by_seed.items()):
        rows.append(
            {
                "seed": int(seed),
                "mean": float(gates.mean()),
                "std": float(gates.std()),
                "median": float(np.median(gates)),
                "min": float(gates.min()),
                "max": float(gates.max()),
                "fraction_gt_half": float((gates > 0.5).mean()),
                "fraction_lt_0_01": float((gates < 0.01).mean()),
            }
        )
    return rows


def _build_statistics(
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    per_class: pd.DataFrame,
    calibration: dict[str, Any],
    topk: dict[str, dict[int, float]],
    *,
    n_boot: int,
) -> dict[str, Any]:
    comparisons = [
        ("F2_vs_F1", "F2", "early", "F1", "late"),
        ("F2_vs_Text", "F2", "early", "Text", "text"),
        ("F1_vs_Text", "F1", "late", "Text", "text"),
    ]
    results: dict[str, Any] = {}
    raw_p_values: list[float] = []
    raw_mcnemar_p_values: list[float] = []
    for key, name_a, prediction_key_a, name_b, prediction_key_b in comparisons:
        predicted_a = predictions[prediction_key_a]
        predicted_b = predictions[prediction_key_b]
        bootstrap = _stratified_bootstrap(
            labels,
            predicted_a,
            predicted_b,
            n_boot=n_boot,
            seed=42,
        )
        mcnemar = _mcnemar(predicted_a == labels, predicted_b == labels)
        raw_p_values.append(max(bootstrap["p_bootstrap"], 1.0 / (n_boot + 1)))
        raw_mcnemar_p_values.append(max(mcnemar["p_exact"], 1e-300))
        results[key] = {
            "model_a": name_a,
            "model_b": name_b,
            "macro_f1": {
                "a": _macro_f1(labels, predicted_a),
                "b": _macro_f1(labels, predicted_b),
                "difference": _macro_f1(labels, predicted_a)
                - _macro_f1(labels, predicted_b),
                "bootstrap": bootstrap,
            },
            "accuracy": {
                "a": float((predicted_a == labels).mean()),
                "b": float((predicted_b == labels).mean()),
                "difference": float((predicted_a == labels).mean())
                - float((predicted_b == labels).mean()),
                "mcnemar": mcnemar,
            },
        }
    holm = _holm_adjust(raw_p_values)
    mcnemar_holm = _holm_adjust(raw_mcnemar_p_values)
    for (key, _, _, _, _), adjusted, adjusted_mcnemar in zip(
        comparisons, holm, mcnemar_holm
    ):
        results[key]["macro_f1"]["holm_adjusted_p"] = float(adjusted)
        results[key]["accuracy"]["mcnemar"]["holm_adjusted_p"] = float(
            adjusted_mcnemar
        )

    def _summary_rows(column: str, ascending: bool, count: int = 5) -> list[dict[str, Any]]:
        subset = per_class[per_class["support"] >= 5].sort_values(
            column, ascending=ascending
        ).head(count)
        return [
            {
                "species": str(row.species),
                "support": int(row.support),
                "f1_late": float(row.f1_late),
                "f1_early": float(row.f1_early),
                "f1_text": float(row.f1_text),
                "delta": float(getattr(row, column)),
            }
            for row in subset.itertuples(index=False)
        ]

    payload = {
        "phase": 4,
        "model": "multimodal_fusion",
        "created_at": now_string(),
        "policy": {
            "validation_only": True,
            "test_sealed": True,
            "descriptive_only": True,
            "used_for_selection": False,
        },
        "n_images": int(len(labels)),
        "n_boot": int(n_boot),
        "bootstrap": (
            f"stratifie par classe, {int(n_boot)} reechantillonnages, graine 42"
        ),
        "comparisons": results,
        "per_class": {
            "n_classes": int(len(per_class)),
            "support_min": int(per_class["support"].min()),
            "support_max": int(per_class["support"].max()),
            "correlation_late_early": float(
                np.corrcoef(per_class["f1_late"], per_class["f1_early"])[0, 1]
            ),
            "top_gains_vs_late": _summary_rows("delta_early_late", False),
            "top_losses_vs_late": _summary_rows("delta_early_late", True),
            "top_gains_vs_text": _summary_rows("delta_early_text", False),
            "top_losses_vs_text": _summary_rows("delta_early_text", True),
        },
        "calibration": calibration,
        "topk": {
            name: {str(k): float(value) for k, value in values.items()}
            for name, values in topk.items()
        },
    }
    return payload


def _write_tables(
    per_class: pd.DataFrame,
    gate_stats: list[dict[str, Any]],
    statistics: dict[str, Any],
) -> None:
    per_class.to_csv(
        config.PER_CLASS_F1_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    pd.DataFrame(gate_stats).to_csv(
        config.GATE_STATS_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.8f",
    )
    write_json(config.STATISTICAL_ANALYSIS_JSON, statistics)


def _build_report(
    metrics: dict[str, Any],
    selection: dict[str, Any],
    verification: dict[str, Any],
    manifest: dict[str, Any],
    per_class: pd.DataFrame,
    gate_stats: list[dict[str, Any]],
    statistics: dict[str, Any],
    calibration: dict[str, Any],
    pred_frame: pd.DataFrame,
    strict_details: dict[str, Any],
) -> str:
    image = metrics["baselines"]["image_only"]["metrics"]
    text = metrics["baselines"]["text_only_e2"]["metrics"]
    image_strict = verification["strict_validation_metrics"]["image_only_macro_present"]
    image_strict_all = verification["strict_validation_metrics"]["image_only_macro_all_150"]
    text_strict = verification["strict_validation_metrics"]["text_only_e2_macro_present"]
    text_strict_all = verification["strict_validation_metrics"]["text_only_e2_macro_all_150"]
    late_best = metrics["late_fusion"]["best"]
    late_metrics = late_best["metrics"]
    late_strict = late_best["strict_metrics_macro_present"]
    late_strict_all = late_best["strict_metrics_macro_all_150"]
    f2_summary = metrics["learned_fusion"]["F2"]["summary"]
    f3_summary = metrics["learned_fusion"]["F3"]["summary"]
    f2_records = metrics["learned_fusion"]["F2"]["records"]
    f3_records = metrics["learned_fusion"]["F3"]["records"]
    selected = str(selection["selected"])
    selected_seed = selection["selected_seed"]
    selected_metrics = selection["selected_metrics"]
    selected_strict = selection["selected_strict_metrics_macro_present"]
    selected_strict_all = selection["selected_strict_metrics_macro_all_150"]
    f3_best_record = max(
        f3_records, key=lambda record: float(record["best_val_f1_macro"])
    )

    image_f1 = float(image["f1_macro"])
    text_f1 = float(text["f1_macro"])
    late_f1 = float(late_metrics["f1_macro"])
    f2_mean_f1 = float(f2_summary["val_f1_macro"]["mean"])
    f2_std_f1 = float(f2_summary["val_f1_macro"]["std"])
    f3_mean_f1 = float(f3_summary["val_f1_macro"]["mean"])
    f3_std_f1 = float(f3_summary["val_f1_macro"]["std"])
    selected_f1 = float(selected_metrics["f1_macro"])

    f2_strict_mean = float(f2_summary["strict_macro_present"]["mean"])
    f2_strict_all_mean = float(f2_summary["strict_macro_all_150"]["mean"])
    f3_strict_mean = float(f3_summary["strict_macro_present"]["mean"])
    f3_strict_all_mean = float(f3_summary["strict_macro_all_150"]["mean"])
    f1_strict_value = float(late_strict["f1_macro"])
    f2_strict_by_seed = {
        int(record["seed"]): float(
            record["strict_metrics_macro_present"]["f1_macro"]
        )
        for record in f2_records
    }
    f2_strict_seed_deltas = {
        seed: 100.0 * (value - f1_strict_value)
        for seed, value in f2_strict_by_seed.items()
    }

    f2_strict_drop = 100.0 * (f1_strict_value - f2_strict_mean)
    f3_strict_drop = 100.0 * (f1_strict_value - f3_strict_mean)
    f2_gain = 100.0 * (f2_mean_f1 - late_f1)
    f3_gain = 100.0 * (f3_mean_f1 - late_f1)
    selected_gain = 100.0 * (selected_f1 - late_f1)
    selected_gain_text = 100.0 * (selected_f1 - text_f1)
    selected_gain_image = 100.0 * (selected_f1 - image_f1)

    f2_strict_accuracy_mean = float(
        np.mean(
            [
                float(record["strict_metrics_macro_present"]["accuracy"])
                for record in f2_records
            ]
        )
    )
    f3_strict_accuracy_mean = float(
        np.mean(
            [
                float(record["strict_metrics_macro_present"]["accuracy"])
                for record in f3_records
            ]
        )
    )

    split_table = _markdown_table(
        ["Split", "Images", "Descriptions", "Classes", "Usage"],
        [
            ["Train", f"{config.EXPECTED_SPLIT_COUNTS['train']:,}", f"{config.EXPECTED_CAPTION_COUNTS['train']:,}", "150", "Apprentissage des fusions"],
            ["Validation", f"{config.EXPECTED_SPLIT_COUNTS['val']:,}", f"{config.EXPECTED_CAPTION_COUNTS['val']:,}", "150", "Sélection, early stopping, analyses"],
            ["Test interne", "1 329", "13 290", "150", "Scellé, non évalué en Phase 4"],
            ["Zero-shot (exclu)", "2 933", "29 330", "50", "Jamais ouvert"],
        ],
    )

    frozen_table = _markdown_table(
        ["Branche", "Représentation", "Paramètres", "F1 Validation", "Accuracy Validation", "SHA-256 (12)"],
        [
            [
                "Image-only",
                "MobileNetV3-Small, features v512",
                "1 299 382",
                _pct(image["f1_macro"]),
                _pct(image["accuracy"]),
                config.EXPECTED_IMAGE_ONLY_SHA256[:12],
            ],
            [
                "Text-only E2",
                "TF-IDF 15 073 → 256 → 150, features h256",
                "3 897 494",
                _pct(text["f1_macro"]),
                _pct(text["accuracy"]),
                config.EXPECTED_TEXT_ONLY_SHA256[:12],
            ],
        ],
    )

    architecture_table = _markdown_table(
        ["ID", "Fusion", "Entrées", "Architecture", "Paramètres"],
        [
            ["F1", "Tardive", "logits image 150 + logits texte 150", "α · p_image + (1 − α) · p_texte, α ∈ [0, 0,50] par pas de 0,05", "1"],
            ["F2", "Précoce", "v512 + h256", "LayerNorm, concat 768 → 256, GELU, dropout 0,3 → 150", "236 950"],
            ["F3", "Portes", "v512 + h256", "projections 256, porte sigmoïde 512 → 1, fusion, dropout → 150", "237 719"],
        ],
    )

    validation_rows = [
        [
            "Image-only",
            _pct(image["f1_macro"]),
            _pct(image["accuracy"]),
            _pct(image.get("top3_accuracy")),
            _pct(image.get("top5_accuracy")),
            _pct(image_strict["f1_macro"]),
            "1 299 382",
            _delta_points(image["f1_macro"], late_f1),
        ],
        [
            "Text-only E2",
            _pct(text["f1_macro"]),
            _pct(text["accuracy"]),
            _pct(text.get("top3_accuracy")),
            _pct(text.get("top5_accuracy")),
            _pct(text_strict["f1_macro"]),
            "3 897 494",
            _delta_points(text["f1_macro"], late_f1),
        ],
        [
            f"F1 tardive (α={float(late_best['alpha_image']):.2f})",
            _pct(late_metrics["f1_macro"]),
            _pct(late_metrics["accuracy"]),
            _pct(late_metrics.get("top3_accuracy")),
            _pct(late_metrics.get("top5_accuracy")),
            _pct(late_strict["f1_macro"]),
            "1",
            "référence",
        ],
        [
            "F2 moyenne (3 seeds)",
            f"{100.0 * f2_mean_f1:.2f} ± {100.0 * f2_std_f1:.2f} %",
            f"{100.0 * float(f2_summary['val_accuracy']['mean']):.2f} ± {100.0 * float(f2_summary['val_accuracy']['std']):.2f} %",
            f"{100.0 * float(f2_summary['val_top3_accuracy']['mean']):.2f} %",
            f"{100.0 * float(f2_summary['val_top5_accuracy']['mean']):.2f} %",
            _pct(f2_strict_mean),
            "236 950",
            f"{f2_gain:+.2f}",
        ],
        [
            f"F2 seed {selected_seed} (sélectionné)",
            _pct(selected_metrics["f1_macro"]),
            _pct(selected_metrics["accuracy"]),
            _pct(selected_metrics.get("top3_accuracy")),
            _pct(selected_metrics.get("top5_accuracy")),
            _pct(selected_strict["f1_macro"]),
            "236 950",
            f"{selected_gain:+.2f}",
        ],
        [
            "F3 moyenne (3 seeds)",
            f"{100.0 * f3_mean_f1:.2f} ± {100.0 * f3_std_f1:.2f} %",
            f"{100.0 * float(f3_summary['val_accuracy']['mean']):.2f} ± {100.0 * float(f3_summary['val_accuracy']['std']):.2f} %",
            f"{100.0 * float(f3_summary['val_top3_accuracy']['mean']):.2f} %",
            f"{100.0 * float(f3_summary['val_top5_accuracy']['mean']):.2f} %",
            _pct(f3_strict_mean),
            "237 719",
            f"{f3_gain:+.2f}",
        ],
    ]
    validation_table = _markdown_table(
        ["Modèle", "F1 macro", "Accuracy", "Top-3", "Top-5", "F1 strict 136", "Paramètres", "Δ F1 vs F1"],
        validation_rows,
    )

    grid_frame = pd.read_csv(config.LATE_GRID_CSV)
    grid_rows = []
    for row in grid_frame.itertuples(index=False):
        best_marker = "oui" if abs(float(row.alpha_image) - float(late_best["alpha_image"])) < 1e-12 else ""
        grid_rows.append(
            [
                f"{float(row.alpha_image):.2f}",
                _pct(row.val_f1_macro),
                _pct(row.val_accuracy),
                _pct(row.strict_f1_macro_present),
                _pct(row.strict_f1_macro_all_150),
                best_marker,
            ]
        )
    grid_table = _markdown_table(
        ["α image", "F1 macro", "Accuracy", "F1 strict 136", "F1 strict 150", "Meilleur"],
        grid_rows,
    )

    seed_rows = []
    for key in ("F2", "F3"):
        for record in metrics["learned_fusion"][key]["records"]:
            gate = record.get("gate")
            seed_rows.append(
                [
                    key,
                    str(int(record["seed"])),
                    str(int(record["best_epoch"])),
                    _pct(record["best_val_f1_macro"]),
                    _pct(record["metrics"]["accuracy"]),
                    _pct(record["metrics"].get("top3_accuracy")),
                    _pct(record["metrics"].get("top5_accuracy")),
                    _pct(record["strict_metrics_macro_present"]["f1_macro"]),
                    _pct(record["strict_metrics_macro_all_150"]["f1_macro"]),
                    "—" if gate is None else _num(gate["mean"], 4),
                    "—" if gate is None else _num(gate["std"], 4),
                ]
            )
    seed_table = _markdown_table(
        ["Fusion", "Seed", "Époque", "F1 macro", "Accuracy", "Top-3", "Top-5", "F1 strict 136", "F1 strict 150", "Porte moy.", "Porte std"],
        seed_rows,
    )

    check_rows = []
    for key in ("F2", "F3"):
        check = selection["challengers"][key]
        gate = check.get("gate")
        check_rows.append(
            [
                key,
                _pct(check["mean_val_f1_macro"]),
                f"{float(check['gain_points']):+.2f}",
                f"{int(check['seeds_above_F1'])}/{int(check['n_seeds'])}",
                _pct(check["strict_macro_present_mean"]),
                f"{float(check['strict_drop_points']):.2f}",
                "—" if gate is None else _num(gate["mean_gate_mean"], 4),
                "—" if gate is None else _num(gate["mean_gate_std"], 4),
                "oui" if bool(check["passes"]) else "non",
            ]
        )
    selection_table = _markdown_table(
        ["Challenger", "F1 moyen", "Gain vs F1 (pts)", "Seeds > F1", "Strict 136 moyen", "Baisse stricte (pts)", "Porte moy.", "Porte std", "Admissible"],
        check_rows,
    )

    strict_rows = [
        [
            "Image-only",
            _pct(image["f1_macro"]),
            _pct(image_strict["f1_macro"]),
            _pct(image_strict_all["f1_macro"]),
            _pct(image["accuracy"]),
            _pct(image_strict["accuracy"]),
            _delta_points(image_strict["f1_macro"], image["f1_macro"]),
        ],
        [
            "Text-only E2",
            _pct(text["f1_macro"]),
            _pct(text_strict["f1_macro"]),
            _pct(text_strict_all["f1_macro"]),
            _pct(text["accuracy"]),
            _pct(text_strict["accuracy"]),
            _delta_points(text_strict["f1_macro"], text["f1_macro"]),
        ],
        [
            f"F1 tardive (α={float(late_best['alpha_image']):.2f})",
            _pct(late_metrics["f1_macro"]),
            _pct(late_strict["f1_macro"]),
            _pct(late_strict_all["f1_macro"]),
            _pct(late_metrics["accuracy"]),
            _pct(late_strict["accuracy"]),
            _delta_points(late_strict["f1_macro"], late_metrics["f1_macro"]),
        ],
        [
            "F2 moyenne",
            _pct(f2_mean_f1),
            _pct(f2_strict_mean),
            _pct(f2_strict_all_mean),
            _pct(float(f2_summary["val_accuracy"]["mean"])),
            _pct(f2_strict_accuracy_mean),
            _delta_points(f2_strict_mean, f2_mean_f1),
        ],
        [
            f"F2 seed {selected_seed}",
            _pct(selected_metrics["f1_macro"]),
            _pct(selected_strict["f1_macro"]),
            _pct(selected_strict_all["f1_macro"]),
            _pct(selected_metrics["accuracy"]),
            _pct(selected_strict["accuracy"]),
            _delta_points(selected_strict["f1_macro"], selected_metrics["f1_macro"]),
        ],
        [
            "F3 moyenne",
            _pct(f3_mean_f1),
            _pct(f3_strict_mean),
            _pct(f3_strict_all_mean),
            _pct(float(f3_summary["val_accuracy"]["mean"])),
            _pct(f3_strict_accuracy_mean),
            _delta_points(f3_strict_mean, f3_mean_f1),
        ],
    ]
    strict_table = _markdown_table(
        ["Modèle", "F1 complète", "F1 stricte 136", "F1 stricte 150", "Accuracy complète", "Accuracy stricte 136", "Δ F1 (pts)"],
        strict_rows,
    )

    per_class_vs_late = per_class[per_class["support"] >= 5].copy()
    gains = per_class_vs_late.nlargest(5, "delta_early_late")
    losses = per_class_vs_late.nsmallest(5, "delta_early_late")
    class_delta_rows = []
    for label, subset in (("Gain", gains), ("Perte", losses)):
        for row in subset.itertuples(index=False):
            class_delta_rows.append(
                [
                    label,
                    str(row.species),
                    str(int(row.support)),
                    _num(row.f1_late, 3),
                    _num(row.f1_early, 3),
                    f"{100.0 * float(row.delta_early_late):+.2f}",
                ]
            )
    class_delta_table = _markdown_table(
        ["Type", "Espèce", "Support", "F1 tardive", "F1 F2", "Δ F1 (pts)"],
        class_delta_rows,
    )

    gains_text = per_class_vs_late.nlargest(5, "delta_early_text")
    class_text_rows = [
        [
            str(row.species),
            str(int(row.support)),
            _num(row.f1_text, 3),
            _num(row.f1_early, 3),
            f"{100.0 * float(row.delta_early_text):+.2f}",
        ]
        for row in gains_text.itertuples(index=False)
    ]
    class_text_table = _markdown_table(
        ["Espèce", "Support", "F1 texte", "F1 F2", "Δ F1 (pts)"],
        class_text_rows,
    )

    worst = per_class[per_class["support"] >= 5].nsmallest(8, "f1_early")
    worst_rows = [
        [
            str(row.species),
            str(int(row.support)),
            _num(row.precision_early, 3),
            _num(row.recall_early, 3),
            _num(row.f1_early, 3),
        ]
        for row in worst.itertuples(index=False)
    ]
    worst_table = _markdown_table(
        ["Espèce", "Support", "Precision", "Recall", "F1"],
        worst_rows,
    )

    errors = pred_frame[~pred_frame["correct"]].sort_values("confidence", ascending=False).head(8)
    error_rows = [
        [
            str(int(row.image_id)),
            str(row.true_species),
            str(row.predicted_species),
            _pct(row.confidence),
            str(int(row.true_class_rank)),
            "oui" if bool(row.strict_subset) else "non",
        ]
        for row in errors.itertuples(index=False)
    ]
    error_table = _markdown_table(
        ["image_id", "Vraie espèce", "Espèce prédite", "Confiance", "Rang vrai", "Strict"],
        error_rows,
    )

    gate_rows = [
        [
            str(int(row["seed"])),
            _num(row["mean"], 4),
            _num(row["std"], 4),
            _num(row["median"], 6),
            f"{float(row['min']):.2e}",
            f"{float(row['max']):.2e}",
            _pct(row["fraction_gt_half"]),
            _pct(row["fraction_lt_0_01"]),
        ]
        for row in gate_stats
    ]
    gate_table = _markdown_table(
        ["Seed", "Moyenne", "Écart-type", "Médiane", "Min", "Max", "σ > 0,5", "σ < 0,01"],
        gate_rows,
    )

    mcnemar_rows = []
    bootstrap_rows = []
    for key in ("F2_vs_F1", "F2_vs_Text", "F1_vs_Text"):
        comparison = statistics["comparisons"][key]
        mcnemar = comparison["accuracy"]["mcnemar"]
        bootstrap = comparison["macro_f1"]["bootstrap"]
        mcnemar_rows.append(
            [
                key.replace("_vs_", " vs "),
                str(int(mcnemar["a_correct_b_wrong"])),
                str(int(mcnemar["a_wrong_b_correct"])),
                str(int(mcnemar["discordant"])),
                _format_p(float(mcnemar["p_exact"])),
                _format_p(float(mcnemar["holm_adjusted_p"])),
            ]
        )
        bootstrap_rows.append(
            [
                key.replace("_vs_", " vs "),
                f"{100.0 * float(comparison['macro_f1']['difference']):+.2f}",
                f"{100.0 * float(bootstrap['ci_low']):+.2f}",
                f"{100.0 * float(bootstrap['ci_high']):+.2f}",
                _format_p(float(bootstrap["p_bootstrap"])),
                _format_p(float(comparison["macro_f1"]["holm_adjusted_p"])),
            ]
        )
    mcnemar_table = _markdown_table(
        ["Comparaison", "A correct / B faux", "A faux / B correct", "Discordants", "p exact McNemar", "p Holm McNemar"],
        mcnemar_rows,
    )
    bootstrap_table = _markdown_table(
        ["Comparaison", "Δ F1 macro (pts)", "IC 95 % bas", "IC 95 % haut", "p bootstrap", "p Holm"],
        bootstrap_rows,
    )

    f3_gate_text = "—"
    if f3_best_record.get("gate"):
        gate = f3_best_record["gate"]
        f3_gate_text = (
            f"moyenne {float(gate['mean']):.4f}, écart-type {float(gate['std']):.4f}, "
            f"{100.0 * float(gate['fraction_image_gt_half']):.1f} % des images avec σ > 0,5"
        )

    report = f"""# Phase 4 — Fusion multimodale Image + Texte

**Date :** {now_string()}  
**Modèle sélectionné :** {selected} — seed {selected_seed}  
**Sélection :** F1 macro de Validation uniquement ; Test scellé.

---

## 1. Objectif et périmètre

La Phase 4 teste si la combinaison des branches **Image-only** et **Text-only E2**,
toutes deux gelées en Phase 3, apporte un gain mesurable par rapport à la
meilleure branche seule. Trois fusions sont comparées :

- **F1** : fusion tardive des probabilités, légère et sans apprentissage ;
- **F2** : fusion précoce des représentations image `v512` et texte `h256` ;
- **F3** : fusion à portes apprenant un poids image par image.

Le Test interne reste **scellé** : aucune métrique Phase 4 n'est calculée dessus.
Le zero-shot et son tenseur ne sont jamais ouverts. Aucun fichier Phase 3 n'a
été modifié ; les hashes des checkpoints gelés sont vérifiés par le préflight.

---

## 2. Données et branches gelées

{split_table}

Les branches Image-only et Text-only ont été reproduites à l'identique avant
l'entraînement des fusions :

{frozen_table}

L'écart entre les métriques reproduites et les métriques Phase 3 est exactement
nul (`0.00e+00`) sur les deux branches. Les features mises en cache ont les
formes suivantes : Train `(6197, 512)` pour `v512`, `(6197, 256)` pour `h256`,
`(6197, 150)` pour les logits ; Validation `(1328, 512)`, `(1328, 256)`,
`(1328, 150)`. L'extraction complète a duré {float(manifest.get('duration_s', 0.0)):.1f} s
avec un pic mesuré de {float(manifest.get('peak_rss_mb', 0.0)):.0f} Mo.

La branche image utilise les features `v512` (pénultième couche de
MobileNetV3-Small) et ses logits ; la branche texte utilise la couche cachée
`h256` du MLP TF-IDF E2 et ses logits. Les deux branches restent **gelées** :
seules les têtes de fusion apprennent.

---

## 3. Protocole et anti-fuite

- Splits Phase 2 figés : 6 197 images Train, 1 328 Validation, 1 329 Test.
- TF-IDF ajusté sur Train uniquement en Phase 2 ; aucune réestimation.
- Features extraites une seule fois depuis les checkpoints Phase 3 gelés.
- Apprentissage des fusions **sur Train uniquement**.
- Early stopping et sélection **sur Validation uniquement**.
- Test interne jamais lu, jamais évalué, aucun artefact Phase 4 ne le référence.
- Zero-shot et tenseur zero-shot jamais ouverts.
- Aucune écriture dans les rapports, checkpoints ou sélections Phase 3.
- Préflight, extraction et smoke test exécutés avant l'entraînement complet.

---

## 4. Architectures de fusion

{architecture_table}

**F1** ne possède aucun paramètre appris : pour chaque image, les probabilités
softmax des deux branches sont mélangées avec un poids image `α`. La grille
`α ∈ [0,00 ; 0,50]` par pas de 0,05 est évaluée sur Validation ; le meilleur
`α` est retenu.

**F2** normalise chaque modalité, concatène les deux vecteurs (768 dimensions),
puis applique une couche cachée de 256 unités, GELU, dropout 0,3 et une couche
de sortie 150. Elle apprend donc une interaction non linéaire entre image et
texte.

**F3** projette chaque modalité en 256 dimensions, calcule une porte scalaire
par image à partir des deux projections concaténées, fusionne
`σ · image + (1 − σ) · texte`, puis classifie. La porte est initialisée sans
biais particulier ; aucune supervision auxiliaire de la porte n'est utilisée.

Les hyperparamètres sont identiques pour F2 et F3 : AdamW, learning rate
`1e-3`, weight decay `1e-4`, batch 64, label smoothing 0,1, gradient clipping
5,0, 40 époques maximum, patience 8, seeds 42/43/44. Le smoke test a vérifié
les nombres de paramètres, le rechargement exact des checkpoints, la stabilité
de la porte et le déterminisme de F2.

---

## 5. Résultats de Validation

{validation_table}

![Comparaison Validation](figures/fig_val_comparison.png)

La fusion tardive F1 atteint **{_pct(late_metrics['f1_macro'])}** de F1 macro et
**{_pct(late_metrics['accuracy'])}** d'accuracy, soit
**{100.0 * (late_f1 - text_f1):+.2f} points** au-dessus de Text-only et
**{100.0 * (late_f1 - image_f1):+.2f} points** au-dessus d'Image-only. Le
meilleur poids est `α = {float(late_best['alpha_image']):.2f}` ; la grille est
peu plate entre 0,20 et 0,30, ce qui indique que le texte domine mais que
l'image apporte une correction utile.

{grid_table}

![Grille de fusion tardive](figures/fig_late_fusion_grid.png)

F2 fait mieux en moyenne : **{100.0 * f2_mean_f1:.2f} % ± {100.0 * f2_std_f1:.2f}**
sur les 3 seeds, avec un gain de **{f2_gain:+.2f} points** vs F1. La seed
{selected_seed} atteint **{_pct(selected_metrics['f1_macro'])}** et
**{_pct(selected_metrics['accuracy'])}** d'accuracy. F3 échoue : sa moyenne
tombe à **{100.0 * f3_mean_f1:.2f} % ± {100.0 * f3_std_f1:.2f}**, soit
**{f3_gain:+.2f} points** vs F1, en dessous de Text-only.

{seed_table}

![Courbes d'entraînement](figures/fig_training_curves.png)

Les meilleures époques de F2 sont très précoces (2, 4 et 2), alors que la loss
de Validation remonte ensuite : la sélection sur le F1 macro arrête donc le
modèle avant sur-ajustement, mais le modèle reste peu entraîné. F3 va plus
loin (jusqu'à l'époque 12 pour la seed 42) sans retrouver le niveau du texte.

---

## 6. Application de la règle de sélection

La règle approuvée est appliquée mécaniquement, sans intervention manuelle :

1. F1 tardive est la référence.
2. Un challenger doit gagner **au moins 1,00 point** de F1 macro moyen sur 3 seeds.
3. Au moins **2 seeds sur 3** doivent dépasser F1 ; F2 en a 3/3.
4. La baisse moyenne sur le sous-ensemble strict 136 classes doit rester
   **inférieure ou égale à 2,00 points**.
5. Pour F3, la porte doit être stable : moyenne entre 0,05 et 0,95 et
   écart-type moyen d'au moins 0,01.

{selection_table}

**Décision : {selected}**, seed **{selected_seed}**. F2 est le seul challenger
admissible : gain de **{f2_gain:+.2f} points**, 3 seeds sur 3 au-dessus de F1,
baisse stricte moyenne de **{f2_strict_drop:.2f} point** (donc sous le seuil
de 2 points) et aucune contrainte de porte. F3 est rejeté pour trois raisons
cumulatives : gain négatif ({f3_gain:+.2f} points), 0 seed sur 3 au-dessus de
F1, et porte effondrée vers le texte.

La seed {selected_seed} est choisie parmi les trois seeds F2 parce qu'elle
maximise le F1 macro de Validation. Cette étape de sélection de seed est
conforme au protocole, mais elle peut introduire un léger optimisme : la
moyenne F2 (**{100.0 * f2_mean_f1:.2f} % ± {100.0 * f2_std_f1:.2f}**) reste
l'estimation la plus robuste, et le score de la seed sélectionnée
(**{_pct(selected_metrics['f1_macro'])}**) doit être lu comme une estimation
légèrement optimiste.

Le gain F2 vs F1 est réel mais proche du seuil : **{f2_gain:+.2f} point**. La
section 10 montre que l'incertitude Validation est compatible avec un gain
faible, voire nul, même si la règle fixée a priori sélectionne F2. Cette
lecture ne change pas la décision ; elle en précise la portée.

---

## 7. Sensibilité au sous-ensemble strict

Le sous-ensemble strict contient **{int(strict_details['n_images'])} images** et
**{int(strict_details['n_classes'])} classes** de Validation. Il exclut toute
image ayant au moins une description dont le texte original exact existe dans
Train avec le même label. Il ne sert **jamais** à sélectionner le modèle ; il
quantifie la dépendance aux formulations déjà vues.

{strict_table}

![Validation complète vs stricte](figures/fig_strict_sensitivity.png)

Sur la convention `136 classes présentes`, F2 moyen baisse de
**{f2_strict_drop:.2f} point** par rapport à F1, sous le seuil de 2 points.
Mais la moyenne cache une forte variabilité : le Δ de la seed 42 est de
**{f2_strict_seed_deltas[42]:+.2f} point**, celui de la seed 43 de
**{f2_strict_seed_deltas[43]:+.2f} point**, et celui de la seed 44 de
**{f2_strict_seed_deltas[44]:+.2f} point**.
La règle n'avait pas fixé le niveau d'agrégation ; le rapport documente donc à
la fois la moyenne (qui passe) et la variabilité par seed. La seed {selected_seed},
finalement retenue, est celle qui résiste le mieux au sous-ensemble strict.

La convention `150 labels` donne des valeurs plus basses, car les 14 classes
absentes du sous-ensemble strict comptent comme F1 nul. Elle est reportée pour
transparence, mais la convention `136 classes présentes` est la plus
interprétable pour ce diagnostic.

---

## 8. Analyse des erreurs — F2 seed {selected_seed}

La matrice de confusion normalisée et les principales confusions sont
calculées sur les 1 328 images de Validation.

![Matrice de confusion](figures/fig_confusion_matrix.png)

![Principales confusions](figures/fig_top_confusions.png)

Les confusions dominantes sont cohérentes avec les proximités visuelles et
taxonomiques : Common Raven → Fish Crow (6/9), Song Sparrow → Vesper Sparrow
(4/9), Annas Hummingbird → Ruby-throated Hummingbird (3/9), Baird's Sparrow →
Henslow's Sparrow (3/9), Caspian Tern → Arctic Tern (3/9), Clay-colored
Sparrow → Brewer's Sparrow (3/9), Common Tern → Arctic Tern (3/9). Les goélands,
sternes, corvidés et bruants concentrent l'essentiel des erreurs.

Les classes les mieux classées atteignent un F1 de 1,00 avec 9 images de
support (Rose-breasted Grosbeak, Green Violetear, Gray Kingbird,
White-breasted Nuthatch, Brown Pelican, Loggerhead Shrike, Green-tailed Towhee,
Pileated Woodpecker, Red-bellied Woodpecker, Red-headed Woodpecker). Les plus
difficiles avec un support d'au moins 5 images sont :

{worst_table}

![F1 par espèce](figures/fig_per_class_f1.png)

F2 ne domine pas F1 tardive sur toutes les classes. Il progresse fortement sur
certaines (House Sparrow, White-throated Sparrow, Gray Kingbird, Winter Wren,
Le Conte's Sparrow) mais recule sur d'autres (Long-tailed Jaeger, Common Raven,
Palm Warbler, California Gull, Common Tern). Le gain global de
**{f2_gain:+.2f} point** est donc une moyenne, pas une amélioration uniforme.

{class_delta_table}

Face à Text-only, les gains les plus nets concernent des espèces où l'image
apporte un indice visuel discriminant :

{class_text_table}

À l'inverse, F2 perd jusqu'à 19 points sur California Gull et 17 points sur
Long-tailed Jaeger par rapport au texte seul, ce qui suggère que la fusion
précoce ne préserve pas toujours les indices textuels fins.

### 8.1 Erreurs à forte confiance

{error_table}

Ces erreurs sont plausibles pour un ornithologue : mergansers, engoulevents,
vireos, martins-pêcheurs et sternes. La confiance affichée n'est cependant pas
calibrée : l'ECE est de **{100.0 * float(calibration['ece']):.1f} points** et le
modèle est globalement **sous-confiant** (confiance moyenne
{_pct(calibration['mean_confidence'])} pour une accuracy de
{_pct(calibration['accuracy'])}). La label smoothing 0,1 et l'arrêt précoce à
l'époque 2 expliquent probablement une partie de ce phénomène.

![Calibration](figures/fig_calibration.png)

Le Top-k montre que le gain F2 se concentre sur le Top-1 ; le Top-3 et le
Top-5 progressent peu par rapport à F1 :

![Top-k](figures/fig_topk_curve.png)

---

## 9. Analyse des portes F3

{gate_table}

![Portes par époque](figures/fig_gate_curves.png)

![Distribution des portes](figures/fig_gate_distribution.png)

La porte s'effondre vers le texte. Pour la meilleure seed F3 ({int(f3_best_record['seed'])}),
{f3_gate_text}. La seed 42 conserve une minorité d'images avec une porte
supérieure à 0,5, mais les seeds 43 et 44 sont presque entièrement sous 0,01.
F3 est donc effectivement un modèle texte avec une correction image
marginale ; il sous-performe Text-only E2
({100.0 * f3_mean_f1:.2f} % vs {100.0 * text_f1:.2f} %). Ce résultat négatif
est conservé : il montre que la paramétrisation actuelle de la porte n'apprend
pas un compromis utile, probablement parce que les features texte dominent et
qu'aucune régularisation de la porte n'est imposée.

---

## 10. Analyse statistique descriptive

Les tests suivants sont **descriptifs** : ils n'ont pas servi à la sélection,
qui reste régie par la règle de la section 6. Le bootstrap est stratifié par
classe (3 000 rééchantillonnages, graine 42) et porte sur le F1 macro à
150 labels. McNemar porte sur l'accuracy image-level.

{mcnemar_table}

{bootstrap_table}

Pour la seed {selected_seed} retenue, le gain F2 vs F1 est à la limite de
l'incertitude : différence observée
**{100.0 * float(statistics['comparisons']['F2_vs_F1']['macro_f1']['difference']):+.2f} point**,
IC 95 % **[ {100.0 * float(statistics['comparisons']['F2_vs_F1']['macro_f1']['bootstrap']['ci_low']):+.2f} ; {100.0 * float(statistics['comparisons']['F2_vs_F1']['macro_f1']['bootstrap']['ci_high']):+.2f} ]**,
p bootstrap {_format_p(float(statistics['comparisons']['F2_vs_F1']['macro_f1']['bootstrap']['p_bootstrap']))},
McNemar p = {_format_p(float(statistics['comparisons']['F2_vs_F1']['accuracy']['mcnemar']['p_exact']))}.
Après correction de Holm sur les trois comparaisons, le p bootstrap devient
{_format_p(float(statistics['comparisons']['F2_vs_F1']['macro_f1']['holm_adjusted_p']))}.
Le signal est donc **faible à modéré**, contrairement au gain F2 vs Text-only,
très net (**{100.0 * float(statistics['comparisons']['F2_vs_Text']['macro_f1']['difference']):+.2f} points**,
IC 95 % **[ {100.0 * float(statistics['comparisons']['F2_vs_Text']['macro_f1']['bootstrap']['ci_low']):+.2f} ; {100.0 * float(statistics['comparisons']['F2_vs_Text']['macro_f1']['bootstrap']['ci_high']):+.2f} ]**,
p {_format_p(float(statistics['comparisons']['F2_vs_Text']['macro_f1']['bootstrap']['p_bootstrap']))}).

Ces intervalles reflètent l'échantillonnage de Validation, pas la variabilité
d'entraînement. Celle-ci est déjà visible dans l'écart-type F2 de
**{100.0 * f2_std_f1:.2f} point** entre seeds. Les deux sources d'incertitude
vont dans le même sens : le gain F2 vs F1 est modéré.

---

## 11. Limites

1. **Test scellé** : aucune estimation de généralisation Phase 4 n'est
   disponible. Toute évaluation future nécessiterait une autorisation
   explicite et le gel préalable du modèle.
2. **Validation unique de 1 328 images** : environ 8,9 images par classe ; le
   F1 macro est sensible aux classes à faible support.
3. **Sélection de seed sur Validation** : la seed {selected_seed} est la
   meilleure des trois, ce qui peut surestimer légèrement le score final. La
   moyenne F2 est l'estimation robuste.
4. **Arrêt précoce** : les meilleures époques F2 sont 2, 4 et 2 ; le modèle est
   peu entraîné et la calibration est mauvaise (ECE
   {100.0 * float(calibration['ece']):.1f} points).
5. **Gain F2 vs F1 proche du seuil** : {f2_gain:+.2f} point, avec un intervalle
   de confiance bootstrap proche de zéro. La décision respecte la règle, mais
   le gain ne doit pas être présenté comme une supériorité fortement établie.
6. **Hétérogénéité stricte** : la seed 42 perd plus de 3 points sur le
   sous-ensemble strict ; la moyenne passe, la stabilité par seed est
   imparfaite.
7. **F3 négatif** : la porte s'effondre vers le texte ; la paramétrisation
   actuelle n'exploite pas l'image. Une porte avec dropout de modalité,
   supervision auxiliaire ou initialisation différente pourrait être testée,
   mais hors du périmètre approuvé.
8. **Représentations gelées** : la fusion ne peut pas réparer les erreurs des
   branches. Un fine-tuning multimodal complet n'a pas été réalisé.
9. **Valeur `v576` non utilisée** : l'ablation optionnelle `v576` n'a pas été
   exécutée ; `v512` était la représentation principale approuvée.
10. **Répétitions de descriptions** : 72 % des images de Validation ont au
    moins une correspondance textuelle exacte de même espèce dans Train. Le
    sous-ensemble strict quantifie cette dépendance mais ne remplace pas une
    validation indépendante.

---

## 12. Reproductibilité et artefacts

Commandes utilisées :

```text
python -B -m src.phase4.preflight --num-threads 6
python -B -m src.phase4.features extract-and-verify --num-threads 6
python -B -m src.phase4.smoke_test
python -B -m src.phase4.train_multimodal --num-threads 6 --seeds 42,43,44 --max-epochs 40 --patience 8
python -B -m src.phase4.report_multimodal --num-threads 6
python -B -m src.phase4.build_notebook
```

Artefacts principaux :

- `models/phase4/fusion/selection.json` et `data/reports/04_multimodal/selection.json`
- `models/phase4/fusion/f2/seed42.pt`, `seed43.pt`, `seed44.pt`
- `models/phase4/fusion/f3/seed42.pt`, `seed43.pt`, `seed44.pt`
- `data/reports/04_multimodal/metrics.json`, `metrics_table.csv`, `seed_metrics.csv`
- `late_fusion_grid.csv`, `predictions_val.csv`, `predictions_val_strict.csv`
- `classification_report.csv`, `classification_report_strict.csv`
- `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion_matrix_strict.csv`
- `top_confused_pairs.csv`, `selected_class_extremes.json`
- `per_class_f1_comparison.csv`, `gate_stats.csv`, `gate_values_val.csv`
- `statistical_analysis.json`
- `figures/`, `05_multimodal_report.md`
- `notebooks/05_multimodal.ipynb`

Contrôles d'intégrité :

- Hash Image-only :
  `{config.EXPECTED_IMAGE_ONLY_SHA256}`
- Hash Text-only E2 :
  `{config.EXPECTED_TEXT_ONLY_SHA256}`
- Aucun artefact Phase 4 ne porte le nom du split interne de test.
- Aucune métrique Test Phase 4 n'a été produite.
- Le préflight final vérifie à nouveau ces points.

---

## 13. Conclusion

La fusion **F2** est retenue par la règle approuvée. Elle atteint
**{100.0 * f2_mean_f1:.2f} % ± {100.0 * f2_std_f1:.2f}** de F1 macro en moyenne
sur 3 seeds, contre **{_pct(late_f1)}** pour F1 tardive, soit un gain de
**{f2_gain:+.2f} point**. La seed {selected_seed} atteint
**{_pct(selected_metrics['f1_macro'])}** et **{_pct(selected_metrics['accuracy'])}**
d'accuracy, avec un F1 strict de **{_pct(selected_strict['f1_macro'])}** sur les
136 classes présentes. Pour cette seed, le gain vs Text-only est net
(**{selected_gain_text:+.2f} points**) et le gain vs Image-only très important
(**{selected_gain_image:+.2f} points**).

F3 est un résultat négatif instructif : la porte s'effondre vers le texte et
le modèle sous-performe la branche texte seule. F2 reste la meilleure fusion,
mais son avantage sur F1 est modéré et proche du seuil de 1 point ; l'analyse
statistique invite à ne pas surinterpréter ce gain.

Le Test interne n'a pas été évalué. Les splits, checkpoints, rapports et
sélections Phase 3 sont inchangés. La prochaine étape, si elle est autorisée,
serait une évaluation Test unique du modèle F2 seed {selected_seed} gelé, sans
réentraînement ni nouvelle sélection.
"""
    return report


def run_report(n_boot: int = 3000) -> dict[str, Any]:
    ensure_directories(config.REPORT_DIR, config.FIGURE_DIR)
    metrics = read_json(config.METRICS_JSON)
    selection = read_json(config.SELECTION_JSON)
    verification = read_json(config.FEATURE_VERIFICATION_JSON)
    manifest = read_json(config.FEATURE_MANIFEST_JSON)
    if str(selection.get("selected")) != "F2":
        raise RuntimeError(
            "Ce rapport est concu pour la selection F2 issue de la Phase 4."
        )
    class_names = load_class_names()
    val_frame = load_split_frame("val")
    tensors = load_training_tensors("val")
    labels = tensors["labels"].numpy().astype(np.int64)
    _, strict_details = strict_val_mask()

    pred_frame = pd.read_csv(config.PREDICTIONS_VAL_CSV)
    if not np.array_equal(pred_frame["true_label"].to_numpy(), labels):
        raise ValueError("Les labels de predictions_val.csv ne correspondent pas a Validation.")
    if len(pred_frame) != len(labels):
        raise ValueError("predictions_val.csv n'a pas une ligne par image Validation.")

    image_scores = softmax(tensors["image_logits"].numpy())
    text_scores = softmax(tensors["text_logits"].numpy())
    alpha = float(selection["reference_F1"]["alpha_image"])
    late_scores = alpha * image_scores + (1.0 - alpha) * text_scores

    f2_seed = int(selection["selected_seed"])
    f2_eval = _evaluate_checkpoint("F2", f2_seed, tensors)
    f2_predictions = f2_eval["scores"].argmax(axis=1)
    if not np.array_equal(pred_frame["predicted_label"].to_numpy(), f2_predictions):
        raise ValueError("Le checkpoint F2 recharge ne reproduit pas predictions_val.csv.")

    f3_records = metrics["learned_fusion"]["F3"]["records"]
    f3_best_record = max(
        f3_records, key=lambda record: float(record["best_val_f1_macro"])
    )
    f3_seed = int(f3_best_record["seed"])
    f3_eval = _evaluate_checkpoint("F3", f3_seed, tensors)

    gates_by_seed: dict[int, np.ndarray] = {}
    for record in f3_records:
        seed = int(record["seed"])
        gates_by_seed[seed] = _collect_gates("F3", seed, tensors)
    gate_stats = _gate_rows(gates_by_seed)
    gate_frame = pd.DataFrame(
        {
            "image_id": val_frame["image_id"].to_numpy(dtype=np.int64),
            "true_label": labels,
            "true_species": [class_names[int(label)] for label in labels],
        }
    )
    for seed, gates in gates_by_seed.items():
        gate_frame[f"gate_seed{int(seed)}"] = gates
    gate_frame["correct_f2"] = pred_frame["correct"].to_numpy(dtype=bool)
    gate_frame.to_csv(
        config.GATE_VALUES_VAL_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.8f",
    )

    predictions = {
        "image": image_scores.argmax(axis=1),
        "text": text_scores.argmax(axis=1),
        "late": late_scores.argmax(axis=1),
        "early": f2_predictions,
        "gated": f3_eval["scores"].argmax(axis=1),
    }
    for name, predicted in predictions.items():
        observed = _macro_f1(labels, predicted)
        print(f"  F1 macro {name:7s} : {100.0 * observed:.4f} %")

    per_class = _per_class_frame(labels, predictions, class_names)
    calibration = _calibration(
        pred_frame["confidence"].to_numpy(dtype=np.float64),
        pred_frame["correct"].to_numpy(dtype=bool),
    )
    topk = {
        "Image seul": _topk_from_scores(labels, image_scores),
        "Texte E2": _topk_from_scores(labels, text_scores),
        "F1 tardive": _topk_from_scores(labels, late_scores),
        f"F2 seed {f2_seed}": _topk_from_scores(labels, f2_eval["scores"]),
        f"F3 seed {f3_seed}": _topk_from_scores(labels, f3_eval["scores"]),
    }

    statistics = _build_statistics(
        labels,
        predictions,
        per_class,
        calibration,
        topk,
        n_boot=int(n_boot),
    )
    _write_tables(per_class, gate_stats, statistics)

    _plot_validation_comparison(
        metrics["baselines"]["image_only"]["metrics"],
        metrics["baselines"]["text_only_e2"]["metrics"],
        metrics["late_fusion"]["best"],
        metrics["learned_fusion"]["F2"]["summary"],
        metrics["learned_fusion"]["F3"]["summary"],
        selection["selected_metrics"],
        int(selection["selected_seed"]),
        config.FIGURE_DIR / "fig_val_comparison.png",
    )
    _plot_late_grid(config.FIGURE_DIR / "fig_late_fusion_grid.png")
    _plot_training_curves(config.FIGURE_DIR / "fig_training_curves.png")
    _plot_strict_sensitivity(
        metrics["baselines"]["image_only"]["metrics"],
        metrics["baselines"]["text_only_e2"]["metrics"],
        metrics["late_fusion"]["best"],
        metrics["learned_fusion"]["F2"]["summary"],
        metrics["learned_fusion"]["F3"]["summary"],
        verification,
        config.FIGURE_DIR / "fig_strict_sensitivity.png",
    )
    _plot_confusion(config.FIGURE_DIR / "fig_confusion_matrix.png")
    _plot_top_confusions(config.FIGURE_DIR / "fig_top_confusions.png")
    _plot_per_class(per_class, config.FIGURE_DIR / "fig_per_class_f1.png")
    _plot_calibration(calibration, config.FIGURE_DIR / "fig_calibration.png")
    _plot_topk(topk, config.FIGURE_DIR / "fig_topk_curve.png")
    _plot_gate_curves(config.FIGURE_DIR / "fig_gate_curves.png")
    _plot_gate_distribution(gates_by_seed, config.FIGURE_DIR / "fig_gate_distribution.png")

    report = _build_report(
        metrics,
        selection,
        verification,
        manifest,
        per_class,
        gate_stats,
        statistics,
        calibration,
        pred_frame,
        strict_details,
    )
    config.REPORT_MD.write_text(report, encoding="utf-8")

    summary = {
        "phase": 4,
        "created_at": now_string(),
        "selected_model": selection["selected"],
        "selected_seed": selection["selected_seed"],
        "validation_f1_macro": float(selection["selected_metrics"]["f1_macro"]),
        "validation_accuracy": float(selection["selected_metrics"]["accuracy"]),
        "f2_mean_f1_macro": float(
            metrics["learned_fusion"]["F2"]["summary"]["val_f1_macro"]["mean"]
        ),
        "f2_std_f1_macro": float(
            metrics["learned_fusion"]["F2"]["summary"]["val_f1_macro"]["std"]
        ),
        "statistical_analysis": str(config.STATISTICAL_ANALYSIS_JSON),
        "report": str(config.REPORT_MD),
        "figures": str(config.FIGURE_DIR),
        "test_evaluated_phase4": False,
        "test_used_for_selection": False,
    }
    write_json(config.REPORT_SUMMARY_JSON, summary)
    print(f"Rapport : {config.REPORT_MD}")
    print(f"Figures : {config.FIGURE_DIR}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Rapport final Phase 4 Multimodal")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--n-boot", type=int, default=3000)
    args = parser.parse_args()
    configure_threads(args.num_threads)
    run_report(args.n_boot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
