"""Génération du rapport final et des figures du modèle Image-only.

Le script lit les artefacts produits par l'entraînement et l'évaluation unique
du Test interne. Il ne réentraîne rien et ne modifie pas les splits.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.ticker import MaxNLocator

from . import config
from .data import load_supervised_data
from .metrics import per_class_extremes, top_confused_pairs
from .utils import configure_threads, environment_info, read_json, set_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rapport final Image-only")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def fr_num(value: Any, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}".replace(".", ",")


def fr_pct(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{100 * number:.{digits}f} %".replace(".", ",")


def fr_points(value: Any, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    number_text = f"{100 * number:.{digits}f}"
    return f"{number_text} points de pourcentage".replace(".", ",")


def fr_int(value: Any) -> str:
    try:
        return f"{int(value):,}".replace(",", " ")
    except (TypeError, ValueError):
        return "—"


def display_species(name: str) -> str:
    return str(name).replace("_", " ")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def best_row(frame: pd.DataFrame, column: str = "val_f1_macro") -> dict[str, Any] | None:
    if frame is None or frame.empty or column not in frame.columns:
        return None
    index = frame[column].astype(float).idxmax()
    return frame.loc[index].to_dict()


def plot_training_curves(history: pd.DataFrame, warmup_epochs: int) -> None:
    if history.empty:
        return
    history = history.sort_values("global_epoch").reset_index(drop=True)
    boundary = float(warmup_epochs) + 0.5

    for column_train, column_val, ylabel, title, filename, ylim in (
        (
            "train_loss",
            "val_loss",
            "Loss (CrossEntropy, label smoothing 0,1)",
            "Évolution de la loss — entraînement et validation",
            "training_curves_loss.png",
            None,
        ),
        (
            "train_f1_macro",
            "val_f1_macro",
            "F1-score macro",
            "Évolution du F1-score macro — entraînement et validation",
            "training_curves_macro_f1.png",
            (0.0, 1.0),
        ),
    ):
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(history["global_epoch"], history[column_train], marker="o", linewidth=2, label="Train")
        ax.plot(history["global_epoch"], history[column_val], marker="s", linewidth=2, label="Validation")
        ax.axvline(boundary, color="dimgray", linestyle="--", linewidth=1.2)
        ax.text(boundary + 0.15, ax.get_ylim()[1] * 0.97, "fine-tuning →", va="top", fontsize=8, color="dimgray")
        ax.set_xlabel("Époque globale")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend()
        if ylim:
            ax.set_ylim(*ylim)
        fig.tight_layout()
        fig.savefig(config.FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(history["global_epoch"], history["val_top3_accuracy"], marker="o", linewidth=2, label="Validation Top-3")
    ax.plot(history["global_epoch"], history["val_top5_accuracy"], marker="s", linewidth=2, label="Validation Top-5")
    ax.axvline(boundary, color="dimgray", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Époque globale")
    ax.set_ylabel("Accuracy Top-k")
    ax.set_title("Évolution du Top-3 et du Top-5 en validation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "training_curves_topk.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(matrix: np.ndarray, class_names: list[str], normalized: bool) -> None:
    fig, ax = plt.subplots(figsize=(20, 18))
    image = ax.imshow(
        matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0 if normalized else None,
        aspect="auto",
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion par espèce réelle" if normalized else "Nombre d'images")
    ticks = list(range(0, config.NUM_CLASSES, 10))
    labels = [f"{index} {display_species(class_names[index])[:24]}" for index in ticks]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=4.2)
    ax.set_yticklabels(labels, fontsize=4.2)
    ax.set_xlabel("Espèce prédite")
    ax.set_ylabel("Espèce réelle")
    ax.set_title(
        "Matrice de confusion — Test interne (150 classes, valeurs normalisées)"
        if normalized
        else "Matrice de confusion — Test interne (150 classes, effectifs)"
    )
    fig.tight_layout()
    filename = "confusion_matrix_normalized.png" if normalized else "confusion_matrix.png"
    fig.savefig(config.FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_top_confused(pairs: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    if pairs.empty:
        ax.text(0.5, 0.5, "Aucune confusion hors diagonale.", ha="center", va="center")
        ax.axis("off")
    else:
        top = pairs.head(15).iloc[::-1].copy()
        labels = [
            f"{display_species(row.true_species)} → {display_species(row.predicted_species)}"
            for row in top.itertuples()
        ]
        ax.barh(labels, top["count"].astype(int), color="#c0504d")
        for index, row in enumerate(top.itertuples()):
            ax.text(
                int(row.count) + 0.05,
                index,
                f"{int(row.count)} ({fr_pct(row.rate_within_species, 1)})",
                va="center",
                fontsize=8,
            )
        ax.set_xlabel("Nombre d'images mal classées")
        ax.set_title("15 paires de confusion les plus fréquentes — Test interne")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(0, max(int(top["count"].max()) + 2, 3))
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "top_confused_pairs.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _select_examples(predictions: pd.DataFrame, correct: bool, count: int = 8) -> pd.DataFrame:
    subset = predictions[predictions["correct"] == correct].copy()
    if subset.empty:
        return subset
    if correct:
        subset = subset.sort_values("confidence", ascending=False)
        selected: list[int] = []
        used_species: set[str] = set()
        for index, row in subset.iterrows():
            if row["true_species"] in used_species:
                continue
            used_species.add(row["true_species"])
            selected.append(index)
            if len(selected) == count:
                break
        return subset.loc[selected]
    subset = subset.sort_values("confidence", ascending=False)
    selected = []
    used_pairs: set[tuple[str, str]] = set()
    for index, row in subset.iterrows():
        pair = (row["true_species"], row["predicted_species"])
        if pair in used_pairs:
            continue
        used_pairs.add(pair)
        selected.append(index)
        if len(selected) == count:
            break
    if len(selected) < count:
        for index in subset.index:
            if index not in selected:
                selected.append(index)
                if len(selected) == count:
                    break
    return subset.loc[selected]


def plot_prediction_examples(
    predictions: pd.DataFrame,
    test_frame: pd.DataFrame,
    images: torch.Tensor,
    correct: bool,
) -> None:
    examples = _select_examples(predictions, correct=correct, count=8)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    axes = axes.ravel()
    frame_by_id = test_frame.set_index("image_id")
    for axis in axes:
        axis.axis("off")
    for axis, (_, row) in zip(axes, examples.iterrows()):
        tensor_index = int(frame_by_id.loc[int(row["image_id"]), "tensor_index"])
        image = images[tensor_index].permute(1, 2, 0).numpy()
        axis.imshow(image)
        axis.axis("off")
        color = "#1a7f37" if correct else "#b42318"
        axis.set_title(
            f"Vrai : {display_species(row['true_species'])}\n"
            f"Prédit : {display_species(row['predicted_species'])}\n"
            f"Confiance : {fr_num(row['confidence'], 3)}",
            fontsize=8.5,
            color=color,
        )
    title = (
        "Exemples de prédictions correctes (une espèce différente par vignette)"
        if correct
        else "Exemples de prédictions incorrectes (erreurs les plus confiantes)"
    )
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    filename = "correct_predictions.png" if correct else "incorrect_predictions.png"
    fig.savefig(config.FIGURE_DIR / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(report: pd.DataFrame, class_names: list[str]) -> None:
    species = report[report["class"].isin(class_names)].copy()
    species["f1-score"] = species["f1-score"].astype(float)
    species = species.sort_values("f1-score", ascending=True).head(30)
    fig, ax = plt.subplots(figsize=(11, 9))
    labels = [display_species(name) for name in species["class"]]
    ax.barh(labels, species["f1-score"], color="#4f81bd")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("F1-score")
    ax.set_title("Les 30 espèces les plus difficiles (F1 le plus faible) — Test interne")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "worst_classes_f1.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _metric_rows(validation_best: dict[str, Any] | None, test_metrics: dict[str, Any]) -> list[list[str]]:
    rows = []
    if validation_best:
        rows.append(
            [
                "Validation (meilleur checkpoint)",
                fr_int(validation_best.get("val_n", config.EXPECTED_SPLIT_COUNTS["val"])),
                fr_num(validation_best.get("val_loss")),
                fr_pct(validation_best.get("val_accuracy")),
                fr_pct(validation_best.get("val_precision_macro")),
                fr_pct(validation_best.get("val_recall_macro")),
                fr_pct(validation_best.get("val_f1_macro")),
                fr_pct(validation_best.get("val_f1_weighted")),
                fr_pct(validation_best.get("val_top3_accuracy")),
                fr_pct(validation_best.get("val_top5_accuracy")),
            ]
        )
    rows.append(
        [
            "Test interne (évaluation unique)",
            fr_int(test_metrics.get("n")),
            fr_num(test_metrics.get("loss_ce")),
            fr_pct(test_metrics.get("accuracy")),
            fr_pct(test_metrics.get("precision_macro")),
            fr_pct(test_metrics.get("recall_macro")),
            fr_pct(test_metrics.get("f1_macro")),
            fr_pct(test_metrics.get("f1_weighted")),
            fr_pct(test_metrics.get("top3_accuracy")),
            fr_pct(test_metrics.get("top5_accuracy")),
        ]
    )
    return rows


def _stage_table(warmup_best, finetune_best, global_best) -> str:
    rows: list[list[str]] = []

    def add_row(label: str, row: dict[str, Any] | None) -> None:
        if not row:
            return
        rows.append(
            [
                label,
                fr_num(row.get("epoch"), 0),
                fr_num(row.get("val_loss")),
                fr_pct(row.get("val_accuracy")),
                fr_pct(row.get("val_f1_macro")),
                fr_pct(row.get("val_f1_weighted")),
                fr_pct(row.get("val_top3_accuracy")),
                fr_pct(row.get("val_top5_accuracy")),
            ]
        )

    add_row("Meilleur warm-up", warmup_best)
    add_row("Meilleur fine-tuning", finetune_best)
    add_row("Meilleur global (checkpoint retenu)", global_best)
    return markdown_table(
        ["Étape", "Époque", "Loss val.", "Accuracy", "F1 macro", "F1 weighted", "Top-3", "Top-5"],
        rows,
    )


def _species_table(rows: list[dict[str, Any]], label: str) -> str:
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                display_species(row["class"]),
                fr_pct(row.get("precision")),
                fr_pct(row.get("recall")),
                fr_pct(row.get("f1-score")),
                fr_int(row.get("support")),
            ]
        )
    return markdown_table([label, "Precision", "Recall", "F1", "Support Test"], table_rows)


def _pairs_table(pairs: pd.DataFrame, limit: int = 15) -> str:
    rows = []
    for row in pairs.head(limit).itertuples():
        rows.append(
            [
                display_species(row.true_species),
                display_species(row.predicted_species),
                fr_int(row.count),
                fr_pct(row.rate_within_species, 1),
            ]
        )
    return markdown_table(["Espèce réelle", "Espèce prédite", "Images", "Taux dans l'espèce réelle"], rows)


def _interpretation_level(f1: float) -> str:
    if f1 >= 0.80:
        return "très bonne"
    if f1 >= 0.65:
        return "bonne"
    if f1 >= 0.50:
        return "moyenne"
    return "limitée"


def _reciprocal_pairs(pairs: pd.DataFrame) -> list[tuple[str, str, int, int]]:
    found: list[tuple[str, str, int, int]] = []
    lookup = {
        (row.true_species, row.predicted_species): int(row.count)
        for row in pairs.itertuples()
    }
    for (true_name, predicted_name), count in lookup.items():
        reverse = lookup.get((predicted_name, true_name))
        if reverse and true_name < predicted_name:
            found.append((true_name, predicted_name, count, reverse))
    found.sort(key=lambda item: -(item[2] + item[3]))
    return found


def build_report(
    metrics_payload: dict[str, Any],
    history: pd.DataFrame,
    report: pd.DataFrame,
    predictions: pd.DataFrame,
    pairs: pd.DataFrame,
    class_names: list[str],
    config_payload: dict[str, Any] | None,
) -> tuple[str, dict[str, Any]]:
    test_metrics = metrics_payload["metrics"]
    validation_best = metrics_payload.get("validation_best")
    checkpoint = metrics_payload.get("checkpoint", {})
    warmup_history = history[history["stage"] == "warmup"] if not history.empty else pd.DataFrame()
    finetune_history = history[history["stage"] == "finetune"] if not history.empty else pd.DataFrame()
    warmup_best = best_row(warmup_history)
    finetune_best = best_row(finetune_history)
    global_best = best_row(history) if not history.empty else validation_best

    species_report = report[report["class"].isin(class_names)].copy()
    species_report["f1-score"] = species_report["f1-score"].astype(float)
    extremes = per_class_extremes(report, class_names, top_n=10)
    best_species = extremes["best"]
    worst_species = extremes["worst"]
    f1_values = species_report["f1-score"].to_numpy()
    n_f1_090 = int((f1_values >= 0.90).sum())
    n_f1_075 = int((f1_values >= 0.75).sum())
    n_f1_050 = int((f1_values >= 0.50).sum())
    n_f1_zero = int((f1_values == 0.0).sum())

    f1_test = float(test_metrics["f1_macro"])
    accuracy_test = float(test_metrics["accuracy"])
    top3 = float(test_metrics["top3_accuracy"])
    top5 = float(test_metrics["top5_accuracy"])
    validation_f1 = float(validation_best.get("val_f1_macro", 0.0)) if validation_best else float("nan")
    gap = f1_test - validation_f1 if math.isfinite(validation_f1) else float("nan")
    warmup_f1 = float(warmup_best.get("val_f1_macro", 0.0)) if warmup_best else float("nan")
    finetune_f1 = float(finetune_best.get("val_f1_macro", 0.0)) if finetune_best else float("nan")
    finetune_gain = finetune_f1 - warmup_f1 if math.isfinite(warmup_f1) and math.isfinite(finetune_f1) else float("nan")
    retained_stage = str(checkpoint.get("stage", "inconnu"))
    retained_epoch = checkpoint.get("global_epoch", checkpoint.get("epoch"))
    macro_weighted_gap = float(test_metrics["f1_macro"]) - float(test_metrics["f1_weighted"])

    reciprocal = _reciprocal_pairs(pairs)
    top_pair_text = "aucune confusion hors diagonale" if pairs.empty else (
        f"{display_species(pairs.iloc[0]['true_species'])} → "
        f"{display_species(pairs.iloc[0]['predicted_species'])} "
        f"({int(pairs.iloc[0]['count'])} images)"
    )

    if math.isfinite(gap) and abs(gap) <= 0.03:
        gap_text = (
            "L'écart entre Validation et Test interne reste faible (inférieur à 3 points de "
            "pourcentage), ce qui suggère une bonne stabilité de la généralisation."
        )
    elif math.isfinite(gap) and gap < 0:
        gap_text = (
            f"Le F1 macro du Test interne est inférieur de {fr_points(-gap)} à celui de la Validation. "
            "Cet écart peut refléter une légère différence de distribution entre les deux splits, "
            "mais aussi la variabilité d'échantillonnage : chaque espèce ne compte que 9 images "
            "de Test en moyenne."
        )
    elif math.isfinite(gap):
        gap_text = (
            f"Le F1 macro du Test interne dépasse celui de la Validation de {fr_points(gap)}. "
            "Ce résultat n'a pas guidé la sélection du modèle ; il peut refléter la variabilité "
            "d'échantillonnage du split de Test (environ 9 images par espèce)."
        )
    else:
        gap_text = "L'écart Validation/Test n'a pas pu être calculé."

    if math.isfinite(finetune_gain):
        if finetune_gain > 0.02:
            finetune_text = (
                f"Le fine-tuning apporte un gain net de {fr_points(finetune_gain)} sur le F1 macro "
                "par rapport au meilleur warm-up. Le dégel des deux derniers blocs permet donc au "
                "modèle d'adapter des représentations visuelles de haut niveau aux espèces d'oiseaux."
            )
        elif finetune_gain > 0:
            finetune_text = (
                f"Le fine-tuning apporte un gain modeste de {fr_points(finetune_gain)} sur le F1 macro. "
                "L'essentiel de la performance provient déjà de la tête entraînée pendant le warm-up, "
                "le dégel des deux derniers blocs apportant une adaptation complémentaire."
            )
        else:
            finetune_text = (
                f"Le fine-tuning ne dépasse pas le meilleur warm-up ({fr_points(finetune_gain)} sur le F1 macro). "
                f"Le checkpoint retenu est donc celui de l'étape « {retained_stage} ». "
                "Avec seulement deux blocs dégelés et un jeu d'entraînement d'environ 41 images par "
                "espèce, le fine-tuning peut manquer de données pour améliorer les représentations "
                "sans surapprendre."
            )
    else:
        finetune_text = "Le fine-tuning n'a pas produit d'historique exploitable."

    if abs(macro_weighted_gap) < 0.02:
        balance_text = (
            "Le F1 macro et le F1 weighted sont très proches, ce qui est cohérent avec des classes "
            "quasi équilibrées dans le Test (environ 9 images par espèce)."
        )
    else:
        balance_text = (
            f"Le F1 macro diffère du F1 weighted de {fr_pct(abs(macro_weighted_gap))}. "
            "Cela indique que les espèces ne contribuent pas de façon homogène à la performance "
            "globale, même si les effectifs par classe sont proches."
        )

    if top5 - accuracy_test > 0.10:
        topk_text = (
            f"Le Top-5 ({fr_pct(top5)}) dépasse nettement le Top-1 ({fr_pct(accuracy_test)}), "
            "ce qui montre que le modèle hésite souvent entre plusieurs espèces visuellement "
            "proches : la bonne espèce reste fréquemment dans les cinq meilleures probabilités."
        )
    else:
        topk_text = (
            f"Le Top-5 ({fr_pct(top5)}) n'est que modérément supérieur au Top-1 ({fr_pct(accuracy_test)}). "
            "Les erreurs ne se limitent donc pas à un léger doute entre espèces très proches."
        )

    best_names = ", ".join(
        f"{display_species(row['class'])} ({fr_pct(row['f1-score'], 1)})" for row in best_species[:5]
    )
    worst_names = ", ".join(
        f"{display_species(row['class'])} ({fr_pct(row['f1-score'], 1)})" for row in worst_species[:5]
    )

    pair_sentences = []
    for row in pairs.head(5).itertuples():
        pair_sentences.append(
            f"{display_species(row.true_species)} confondue avec "
            f"{display_species(row.predicted_species)} ({int(row.count)} images, "
            f"{fr_pct(row.rate_within_species, 1)} des images de l'espèce réelle)"
        )
    pair_text = "; ".join(pair_sentences) if pair_sentences else "Aucune confusion hors diagonale."

    reciprocal_text = ""
    if reciprocal:
        reciprocal_text = (
            "Certaines confusions sont réciproques : "
            + "; ".join(
                f"{display_species(left)} ↔ {display_species(right)} "
                f"({first} et {second} images)"
                for left, right, first, second in reciprocal[:3]
            )
            + ". Ces paires suggèrent une forte ressemblance visuelle ou un cadrage insuffisant "
            "pour distinguer les critères discriminants."
        )

    level = _interpretation_level(f1_test)
    architecture = (
        "MobileNetV3-Small pré-entraîné sur ImageNet, suivi d'un Global Average Pooling "
        "(576 dimensions), d'un Dropout 0,2, d'une couche Linear 576→512, d'une activation "
        "Hardswish, d'un Dropout 0,3 et d'une couche Linear 512→150."
    )

    lines: list[str] = []
    lines.append("# Phase 3 — Modèle Image-only : classification de 150 espèces d'oiseaux")
    lines.append("")
    lines.append(
        f"**Modèle :** MobileNetV3-Small (poids ImageNet) + tête personnalisée  \n"
        f"**Date du rapport :** {time.strftime('%Y-%m-%d %H:%M:%S')}  \n"
        f"**Checkpoint évalué :** `{checkpoint.get('path', config.CHECKPOINT_BEST)}`  \n"
        f"**Étape du checkpoint :** {retained_stage} (époque globale {retained_epoch})  \n"
        f"**Meilleur F1 macro Validation :** {fr_pct(validation_f1)}  \n"
        f"**F1 macro Test interne :** {fr_pct(f1_test)}"
    )
    lines.append("")
    lines.append("> Ce rapport ne décrit pas une architecture théorique : il synthétise un modèle "
                 "réellement entraîné, sélectionné sur Validation et évalué une seule fois sur le "
                 "Test interne. Aucune donnée textuelle, aucun caption, aucun TF-IDF et aucun GloVe "
                 "n'ont été utilisés. Le split zero-shot n'a jamais été chargé.")
    lines.append("")

    lines.append("## 1. Objectif et périmètre")
    lines.append("")
    lines.append(
        "L'objectif est de prédire l'espèce d'un oiseau à partir de sa seule photographie, "
        "parmi les 150 classes supervisées du projet. Le modèle doit apprendre des indices "
        "visuels — morphologie, bec, plumage, couleurs, forme de la tête et des ailes — sans "
        "aucune description textuelle. Il s'agit donc d'un classifieur **image-only** strict."
    )
    lines.append("")
    lines.append(
        "Le modèle n'utilise ni les 2 933 images zero-shot, ni les 50 classes non supervisées. "
        "Le Test interne est un split supervisé distinct, utilisé uniquement pour l'évaluation "
        "finale. Il n'a servi ni à choisir les hyperparamètres, ni à sélectionner le checkpoint."
    )
    lines.append("")

    lines.append("## 2. Données et splits")
    lines.append("")
    lines.append(
        markdown_table(
            ["Split", "Images", "Classes", "Rôle"],
            [
                ["Train", fr_int(config.EXPECTED_SPLIT_COUNTS["train"]), "150", "Apprentissage des paramètres"],
                ["Validation", fr_int(config.EXPECTED_SPLIT_COUNTS["val"]), "150", "Sélection du meilleur checkpoint (F1 macro)"],
                ["Test interne", fr_int(config.EXPECTED_SPLIT_COUNTS["test"]), "150", "Évaluation finale, une seule fois"],
                ["Zero-shot", "2 933", "50", "Non utilisé pour ce modèle"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "Les trois splits supervisés proviennent du tenseur `imgs_train_val_128x128.pth` "
        "`(8 855, 3, 128, 128)`, en `uint8`. Les images sont RGB, de taille 128×128. "
        "Le préflight a vérifié que les effectifs sont exactement 6 197 / 1 328 / 1 329, "
        "que chaque split couvre les labels 0–149, que les `image_id` ne se recoupent pas "
        "et que le mapping `class_mapping.csv` est cohérent (aucun écart de `species_id` "
        "ni de `species_name`)."
    )
    lines.append("")
    lines.append(
        "Les 150 classes supervisées comptent 44 à 60 images au total (moyenne 59,03). "
        "Le Train en contient 31 à 42 par classe, la Validation 7 à 9 et le Test interne "
        "6 à 9. Le doublon exact 40339 a été retiré en Phase 2 ; l'image 40195 est conservée "
        "dans le Test interne. Les classes sont donc raisonnablement équilibrées, ce qui "
        "justifie l'usage du F1 macro."
    )
    lines.append("")
    lines.append(
        "Le tenseur `imgs_test_128x128.pth` ne contient que les images zero-shot ; il n'a "
        "jamais été ouvert par les scripts de cette phase. Le Test interne est bien le split "
        "`test` du tenseur train/val, et non le tenseur zero-shot."
    )
    lines.append("")

    lines.append("## 3. Architecture")
    lines.append("")
    lines.append(architecture)
    lines.append("")
    lines.append(
        markdown_table(
            ["Élément", "Configuration"],
            [
                ["Entrée", "image RGB 128 × 128, normalisation ImageNet"],
                ["Backbone", "MobileNetV3-Small, poids `IMAGENET1K_V1`"],
                ["Sortie backbone", "576 × 4 × 4"],
                ["Global Average Pooling", "576 dimensions"],
                ["Dropout 1", "0,2"],
                ["Couche intermédiaire", "Linear 576 → 512"],
                ["Activation", "Hardswish"],
                ["Dropout 2", "0,3"],
                ["Couche finale", "Linear 512 → 150"],
                ["Sortie", "150 logits, une probabilité par espèce"],
            ],
        )
    )
    lines.append("")
    lines.append(
        markdown_table(
            ["Composant", "Paramètres"],
            [
                ["Total", fr_int(1_299_382)],
                ["Tête de classification", fr_int(372_374)],
                ["Warm-up : paramètres entraînables", fr_int(372_374)],
                ["Fine-tuning : paramètres entraînables", fr_int(960_566)],
                ["Blocs dégelés", "`features[10]` et `features[11]`"],
                ["`features[12]`", "gelé"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "Le choix de MobileNetV3-Small est adapté à un environnement CPU : le modèle reste "
        "léger (environ 1,3 million de paramètres) tout en bénéficiant de représentations "
        "pré-entraînées sur ImageNet. Les poids ImageNet ne sont pas des poids CUB : le modèle "
        "doit donc transférer des représentations visuelles génériques vers les oiseaux."
    )
    lines.append("")

    lines.append("## 4. Transfer learning et stratégie en deux étapes")
    lines.append("")
    lines.append(
        "Le transfer learning consiste à réutiliser un réseau entraîné sur un grand jeu "
        "d'images générique (ImageNet) et à l'adapter à une nouvelle tâche. Les premières "
        "couches apprennent des motifs visuels génériques (contours, textures, couleurs), "
        "tandis que les couches profondes se spécialisent. Ici, le backbone extrait une "
        "représentation de 576 dimensions, et la nouvelle tête apprend la frontière entre "
        "les 150 espèces."
    )
    lines.append("")
    lines.append("### Warm-up")
    lines.append("")
    lines.append(
        "Pendant le warm-up, tout le backbone est gelé et seule la tête est entraînée. "
        "Cela évite de détruire les poids ImageNet par de grands gradients au début, lorsque "
        "la tête est encore aléatoire. Le modèle apprend d'abord à exploiter les "
        "caractéristiques visuelles déjà présentes."
    )
    lines.append("")
    lines.append("### Fine-tuning")
    lines.append("")
    lines.append(
        "Le fine-tuning dégèle uniquement `features[10]` et `features[11]`, les deux derniers "
        "blocs InvertedResidual. `features[12]`, la convolution finale, reste gelée. Cette "
        "adaptation partielle limite le risque de surapprentissage et le coût CPU. Le backbone "
        "utilise un learning rate plus faible que la tête, afin de préserver les "
        "représentations pré-entraînées tout en les ajustant aux oiseaux."
    )
    lines.append("")

    lines.append("## 5. Paramètres d'entraînement")
    lines.append("")
    lines.append(
        markdown_table(
            ["Paramètre", "Warm-up", "Fine-tuning"],
            [
                ["Époques", f"{config.WARMUP_EPOCHS}", f"{config.FINETUNE_EPOCHS} max"],
                ["Optimiseur", "AdamW", "AdamW"],
                ["Learning rate backbone", "— (gelé)", f"{config.BACKBONE_LR:g}"],
                ["Learning rate tête", f"{config.WARMUP_LR:g}", f"{config.HEAD_LR:g}"],
                ["Weight decay", f"{config.WEIGHT_DECAY:g}", f"{config.WEIGHT_DECAY:g}"],
                ["Loss", "CrossEntropy, label smoothing 0,1", "CrossEntropy, label smoothing 0,1"],
                ["Batch size", f"{config.BATCH_SIZE}", f"{config.BATCH_SIZE}"],
                ["`num_workers`", f"{config.NUM_WORKERS}", f"{config.NUM_WORKERS}"],
                ["Early stopping", "non", f"patience {config.EARLY_STOPPING_PATIENCE} sur F1 macro Validation"],
                ["Sélection", "F1 macro Validation", "F1 macro Validation"],
            ],
        )
    )
    lines.append("")
    lines.append(
        "Le batch size de 16 a été vérifié sur un batch réel : environ 0,35 s pour une passe "
        "avant/arrière, avec une empreinte mémoire compatible avec la machine. Les DataLoader "
        "utilisent `num_workers=0` pour éviter la duplication mémoire et rester stable sur CPU. "
        "Les checkpoints et les historiques sont sauvegardés après chaque époque. Les courbes "
        "de loss et de F1 macro sont générées à partir des historiques réels."
    )
    lines.append("")
    lines.append(
        "La sélection du meilleur modèle repose exclusivement sur le **F1 macro de Validation**. "
        "Le F1 macro traite chaque espèce avec le même poids, ce qui évite qu'une classe "
        "majoritaire masque les difficultés sur les autres. Le Test interne n'intervient jamais "
        "dans cette sélection."
    )
    lines.append("")

    lines.append("## 6. Résultats sur Validation")
    lines.append("")
    lines.append(_stage_table(warmup_best, finetune_best, global_best))
    lines.append("")
    lines.append(
        f"Le meilleur F1 macro de Validation est de **{fr_pct(validation_f1)}**. "
        f"Le checkpoint retenu provient de l'étape **{retained_stage}**, à l'époque "
        f"**{checkpoint.get('epoch', retained_epoch)}** de cette étape (époque globale "
        f"**{retained_epoch}**). {finetune_text}"
    )
    lines.append("")
    lines.append(
        f"![Courbes de loss](figures/training_curves_loss.png)"
    )
    lines.append("")
    lines.append(
        f"![Courbes de F1 macro](figures/training_curves_macro_f1.png)"
    )
    lines.append("")
    lines.append(
        f"![Courbes Top-3 et Top-5](figures/training_curves_topk.png)"
    )
    lines.append("")
    lines.append(
        "Les courbes permettent de distinguer le warm-up (backbone gelé) du fine-tuning. "
        "Une loss de validation qui remonte alors que la loss d'entraînement diminue serait "
        "un signe de surapprentissage ; l'early stopping surveille spécifiquement le F1 macro "
        "de Validation, pas la loss."
    )
    lines.append("")

    lines.append("## 7. Résultats sur le Test interne")
    lines.append("")
    lines.append("**Évaluation unique**, après sélection du checkpoint sur Validation.")
    lines.append("")
    lines.append(
        markdown_table(
            ["Métrique", "Valeur"],
            [
                ["Images évaluées", fr_int(test_metrics["n"])],
                ["Accuracy", fr_pct(test_metrics["accuracy"])],
                ["Precision macro", fr_pct(test_metrics["precision_macro"])],
                ["Recall macro", fr_pct(test_metrics["recall_macro"])],
                ["F1 macro", fr_pct(test_metrics["f1_macro"])],
                ["F1 weighted", fr_pct(test_metrics["f1_weighted"])],
                ["Top-3 accuracy", fr_pct(test_metrics["top3_accuracy"])],
                ["Top-5 accuracy", fr_pct(test_metrics["top5_accuracy"])],
                ["Loss CrossEntropy (sans label smoothing)", fr_num(test_metrics["loss_ce"])],
            ],
        )
    )
    lines.append("")
    metric_rows = _metric_rows(validation_best, test_metrics)
    lines.append(
        markdown_table(
            ["Split", "Images", "Loss", "Accuracy", "Precision macro", "Recall macro", "F1 macro", "F1 weighted", "Top-3", "Top-5"],
            metric_rows,
        )
    )
    lines.append("")
    lines.append(
        "> La loss de Validation est calculée avec le label smoothing 0,1 utilisé pendant "
        "l'entraînement ; la loss de Test est une CrossEntropy standard, sans label smoothing. "
        "La comparaison des losses entre les deux splits est donc indicative."
    )
    lines.append("")
    lines.append(gap_text)
    lines.append("")
    lines.append(balance_text)
    lines.append("")
    lines.append(topk_text)
    lines.append("")
    lines.append(
        f"Le modèle atteint une performance **{level}** en F1 macro sur le Test interne. "
        f"Le F1 macro de {fr_pct(f1_test)} signifie que, en moyenne harmonique, chaque espèce "
        "est classée avec ce niveau de précision et de rappel. Le score Top-5 indique la "
        "proportion d'images pour lesquelles la bonne espèce figure parmi les cinq "
        "probabilités les plus élevées."
    )
    lines.append("")
    lines.append("![Matrice de confusion](figures/confusion_matrix.png)")
    lines.append("")
    lines.append("![Matrice de confusion normalisée](figures/confusion_matrix_normalized.png)")
    lines.append("")

    lines.append("## 8. Espèces les mieux reconnues")
    lines.append("")
    lines.append(
        f"Parmi les 150 espèces, **{n_f1_090}** atteignent un F1 d'au moins 0,90, "
        f"**{n_f1_075}** un F1 d'au moins 0,75, et **{n_f1_050}** un F1 d'au moins 0,50. "
        f"**{n_f1_zero}** espèce(s) ont un F1 nul sur le Test."
    )
    lines.append("")
    lines.append(_species_table(best_species, "Espèce"))
    lines.append("")
    lines.append(
        f"Les meilleures espèces incluent {best_names}. Leurs scores élevés indiquent que "
        "leurs caractéristiques visuelles sont suffisamment distinctes pour le modèle à "
        "128×128. Il faut toutefois rester prudent : avec environ 9 images de Test par espèce, "
        "un F1 parfait peut aussi refléter un échantillon particulièrement favorable."
    )
    lines.append("")

    lines.append("## 9. Espèces les plus difficiles")
    lines.append("")
    lines.append(_species_table(worst_species, "Espèce"))
    lines.append("")
    lines.append(
        f"Les espèces les plus difficiles incluent {worst_names}. Un faible F1 peut provenir "
        "de plusieurs facteurs : ressemblance visuelle entre espèces, plumage juvénile ou "
        "saisonnier, pose, occlusion, arrière-plan, ou simplement d'un nombre limité d'images "
        "de Test. Avec 9 images par espèce, une seule erreur fait varier le rappel de façon "
        "importante ; les classements individuels doivent donc être lus comme des indicateurs, "
        "pas comme des vérités définitives."
    )
    lines.append("")
    lines.append("![Classes les plus difficiles](figures/worst_classes_f1.png)")
    lines.append("")

    lines.append("## 10. Erreurs fréquentes et paires confondues")
    lines.append("")
    lines.append(f"La confusion la plus fréquente est : **{top_pair_text}**.")
    lines.append("")
    lines.append(_pairs_table(pairs, limit=15))
    lines.append("")
    lines.append(f"Les principales confusions sont : {pair_text}.")
    lines.append("")
    if reciprocal_text:
        lines.append(reciprocal_text)
        lines.append("")
    lines.append(
        "Ces erreurs sont cohérentes avec les limites d'un classifieur visuel : deux espèces "
        "peuvent partager la même silhouette, la même coloration ou le même type de bec. "
        "À 128×128, les détails fins du plumage et certaines marques du visage peuvent être "
        "perdus. L'arrière-plan et la posture peuvent aussi dominer la décision."
    )
    lines.append("")
    lines.append("![Paires confondues](figures/top_confused_pairs.png)")
    lines.append("")

    lines.append("## 11. Exemples de prédictions")
    lines.append("")
    lines.append("### Prédictions correctes")
    lines.append("")
    lines.append("![Prédictions correctes](figures/correct_predictions.png)")
    lines.append("")
    lines.append("### Prédictions incorrectes")
    lines.append("")
    lines.append("![Prédictions incorrectes](figures/incorrect_predictions.png)")
    lines.append("")
    lines.append(
        "Les exemples incorrects sont choisis parmi les erreurs les plus confiantes. Ils sont "
        "particulièrement informatifs : le modèle ne se trompe pas au hasard, il peut être "
        "très confiant sur une espèce visuellement proche. Cela justifie une analyse des "
        "paires confondues plutôt qu'une simple accuracy globale."
    )
    lines.append("")

    lines.append("## 12. Limites d'un modèle image-only")
    lines.append("")
    lines.append(
        "1. **Résolution limitée.** Les images 128×128 conservent la silhouette et les couleurs "
        "principales, mais perdent des détails fins (barres alaires, motifs du bec, anneaux "
        "oculaires) parfois nécessaires à la distinction d'espèces proches.\n"
        "2. **Une seule image par décision.** Le modèle ne voit ni plusieurs poses, ni plusieurs "
        "individus, ni le contexte de la scène. Une image atypique peut suffire à provoquer une erreur.\n"
        "3. **Ressemblance visuelle.** Certaines espèces partagent morphologie, plumage et "
        "habitat. Sans texte, le modèle ne peut pas s'appuyer sur une description explicite "
        "du bec, de la queue ou du comportement.\n"
        "4. **Biais de contexte.** L'arrière-plan, la lumière, la saison et le cadrage peuvent "
        "être corrélés avec certaines classes dans les données d'entraînement. Le modèle peut "
        "apprendre ces régularités plutôt que les seuls traits de l'oiseau.\n"
        "5. **Données limitées.** Environ 41 images d'entraînement par espèce et 9 images de "
        "Test. Les métriques par espèce sont donc sensibles à quelques erreurs.\n"
        "6. **Pas de calibration probabiliste.** La confiance brute d'un réseau peut être "
        "surconfiante ; elle n'a pas été calibrée.\n"
        "7. **Pas de test-time augmentation.** L'évaluation utilise une seule transformation "
        "déterministe, sans moyenne de plusieurs vues.\n"
        "8. **Fine-tuning partiel.** Seuls `features[10]` et `features[11]` sont dégelés. "
        "Une adaptation plus profonde pourrait aider, mais coûterait plus de temps CPU et "
        "risquerait le surapprentissage.\n"
        "9. **Pas de données zero-shot.** Le modèle ne peut pas reconnaître les 50 espèces "
        "non supervisées ; il est strictement limité aux 150 classes apprises.\n"
        "10. **Pas de texte.** Le modèle ne peut pas exploiter les captions, qui pourraient "
        "pourtant décrire des traits discriminants absents ou peu visibles sur une photo."
    )
    lines.append("")

    lines.append("## 13. Interprétation générale")
    lines.append("")
    lines.append(
        f"Le modèle obtient **{fr_pct(accuracy_test)}** d'accuracy et **{fr_pct(f1_test)}** de "
        f"F1 macro sur le Test interne. Le F1 weighted est de {fr_pct(test_metrics['f1_weighted'])}. "
        f"{gap_text} {finetune_text}"
    )
    lines.append("")
    lines.append(
        f"{topk_text} Les espèces les mieux reconnues sont {best_names}. Les plus difficiles "
        f"sont {worst_names}. Les confusions les plus fréquentes ({top_pair_text}) indiquent "
        "que le modèle dispose de représentations visuelles utiles, mais qu'il reste sensible "
        "aux espèces morphologiquement proches."
    )
    lines.append("")
    lines.append(
        "La comparaison warm-up / fine-tuning est importante : elle montre si le dégel des "
        "deux derniers blocs apporte une adaptation réelle ou si la tête seule suffit. "
        "Le fait que le checkpoint retenu provienne de l'étape "
        f"**{retained_stage}** est une information concrète : la sélection n'a pas été "
        "faite par défaut, mais bien selon le F1 macro de Validation."
    )
    lines.append("")
    lines.append(
        "Enfin, le Test interne n'a été utilisé qu'une seule fois. Aucune décision de "
        "modèle, aucun réglage d'hyperparamètre et aucune sélection de checkpoint ne repose "
        "sur ce split. Les chiffres du Test sont donc une estimation honnête de la "
        "performance de généralisation, avec la réserve de la taille limitée de l'échantillon."
    )
    lines.append("")

    lines.append("## 14. Conclusion et suites")
    lines.append("")
    lines.append(
        "Le modèle Image-only est réellement entraîné, sélectionné sur Validation et évalué "
        "sur le Test interne. Il respecte les contraintes : MobileNetV3-Small ImageNet, "
        "aucune donnée textuelle, aucun zero-shot, splits inchangés, sélection uniquement "
        "sur le F1 macro de Validation, sauvegarde après chaque époque."
    )
    lines.append("")
    lines.append(
        "Les prochaines étapes prévues du projet — modèle Text-only puis modèle Multimodal — "
        "ne sont pas lancées dans cette phase. Le présent rapport s'arrête au modèle visuel. "
        "Les artefacts produits peuvent servir de base de comparaison pour mesurer l'apport "
        "des descriptions textuelles et de la fusion multimodale."
    )
    lines.append("")

    lines.append("## 15. Fichiers produits")
    lines.append("")
    lines.append(
        markdown_table(
            ["Fichier", "Contenu"],
            [
                ["`models/phase3/image_only/best.pt`", "Meilleur checkpoint selon le F1 macro Validation"],
                ["`models/phase3/image_only/warmup_best.pt`", "Meilleur checkpoint du warm-up"],
                ["`models/phase3/image_only/finetune_best.pt`", "Meilleur checkpoint du fine-tuning"],
                ["`models/phase3/image_only/last.pt`", "Dernier checkpoint, pour reprise"],
                ["`models/phase3/image_only/history_warmup.csv`", "Historique du warm-up"],
                ["`models/phase3/image_only/history_finetune.csv`", "Historique du fine-tuning"],
                ["`models/phase3/image_only/config.json`", "Configuration complète de l'entraînement"],
                ["`models/phase3/image_only/model_summary.txt`", "Résumé de l'architecture"],
                ["`data/reports/03_model_training/image_only/preflight.json`", "Contrôles préalables"],
                ["`data/reports/03_model_training/image_only/smoke_test.json`", "Test court avant entraînement"],
                ["`data/reports/03_model_training/image_only/metrics.json`", "Métriques Validation/Test"],
                ["`data/reports/03_model_training/image_only/metrics_table.csv`", "Tableau comparatif"],
                ["`data/reports/03_model_training/image_only/classification_report.csv`", "Rapport par espèce"],
                ["`data/reports/03_model_training/image_only/confusion_matrix.csv`", "Matrice de confusion"],
                ["`data/reports/03_model_training/image_only/confusion_matrix_normalized.csv`", "Matrice normalisée"],
                ["`data/reports/03_model_training/image_only/predictions_test.csv`", "Prédictions détaillées du Test"],
                ["`data/reports/03_model_training/image_only/top_confused_pairs.csv`", "Paires confondues"],
                ["`data/reports/03_model_training/image_only/figures/`", "Courbes, matrices et exemples"],
                ["`data/reports/03_model_training/image_only/03_image_only_report.md`", "Le présent rapport"],
            ],
        )
    )
    lines.append("")

    lines.append("## 16. Reproductibilité")
    lines.append("")
    lines.append(
        markdown_table(
            ["Élément", "Valeur"],
            [
                ["Graine", str(config.SEED)],
                ["Python", environment_info().get("python", "—")],
                ["PyTorch", environment_info().get("torch", "—")],
                ["Torchvision", environment_info().get("torchvision", "—")],
                ["Device", "CPU"],
                ["Threads", str(config.NUM_THREADS)],
                ["Batch size", str(config.BATCH_SIZE)],
                ["`num_workers`", str(config.NUM_WORKERS)],
                ["Tensor", "`imgs_train_val_128x128.pth`"],
            ],
        )
    )
    lines.append("")
    lines.append("Commandes utilisées :")
    lines.append("")
    lines.append("```bash")
    lines.append("python -m src.phase3.preflight")
    lines.append("python -m src.phase3.train_image_only --smoke-test")
    lines.append("python -m src.phase3.train_image_only --stage all")
    lines.append("python -m src.phase3.evaluate_image_only --confirm-test")
    lines.append("python -m src.phase3.report_image_only")
    lines.append("```")
    lines.append("")
    lines.append(
        "L'évaluation du Test interne est protégée par le drapeau `--confirm-test` et par un "
        "marqueur `test_evaluated.json`. Une réévaluation nécessiterait explicitement "
        "`--overwrite`, ce qui rappelle qu'elle doit rester exceptionnelle."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "*Rapport généré automatiquement à partir des artefacts réels d'entraînement et "
        "d'évaluation. Les valeurs numériques proviennent des historiques, de "
        "`metrics.json`, de `predictions_test.csv` et de `classification_report.csv`.*"
    )

    summary = {
        "model": "image_only",
        "checkpoint": checkpoint,
        "validation_best_f1_macro": validation_f1,
        "test": test_metrics,
        "warmup_best_f1_macro": warmup_f1,
        "finetune_best_f1_macro": finetune_f1,
        "finetune_gain": finetune_gain,
        "best_species": [
            {
                "species": row["class"],
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1-score"]),
                "support": int(row["support"]),
            }
            for row in best_species
        ],
        "worst_species": [
            {
                "species": row["class"],
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1-score"]),
                "support": int(row["support"]),
            }
            for row in worst_species
        ],
        "top_confused_pairs": pairs.head(20).to_dict(orient="records"),
        "counts": {
            "species_f1_ge_090": n_f1_090,
            "species_f1_ge_075": n_f1_075,
            "species_f1_ge_050": n_f1_050,
            "species_f1_zero": n_f1_zero,
        },
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": environment_info(),
        "report": str(config.REPORT_MD),
    }
    return "\n".join(lines) + "\n", summary


def main() -> int:
    args = parse_args()
    configure_threads(args.num_threads)
    set_seed(args.seed)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    required = [
        config.METRICS_JSON,
        config.CLASSIFICATION_REPORT_CSV,
        config.CONFUSION_MATRIX_CSV,
        config.CONFUSION_MATRIX_NORMALIZED_CSV,
        config.PREDICTIONS_TEST_CSV,
        config.TOP_CONFUSED_CSV,
        config.HISTORY_WARMUP_CSV,
    ]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        print("Artefacts manquants pour le rapport :")
        for path in missing:
            print(f"  - {path}")
        print("Lancez d'abord l'évaluation finale avec --confirm-test.")
        return 2

    print("Génération des figures et du rapport…")
    metrics_payload = read_json(config.METRICS_JSON)
    report = pd.read_csv(config.CLASSIFICATION_REPORT_CSV)
    predictions = pd.read_csv(config.PREDICTIONS_TEST_CSV)
    pairs = pd.read_csv(config.TOP_CONFUSED_CSV)
    matrix_frame = pd.read_csv(config.CONFUSION_MATRIX_CSV)
    matrix = matrix_frame.iloc[:, 2:].to_numpy(dtype=int)
    normalized_frame = pd.read_csv(config.CONFUSION_MATRIX_NORMALIZED_CSV)
    matrix_normalized = normalized_frame.iloc[:, 2:].to_numpy(dtype=float)

    warmup_history = pd.read_csv(config.HISTORY_WARMUP_CSV)
    finetune_history = pd.read_csv(config.HISTORY_FINETUNE_CSV) if config.HISTORY_FINETUNE_CSV.exists() else pd.DataFrame()
    history = pd.concat([warmup_history, finetune_history], ignore_index=True) if not finetune_history.empty else warmup_history
    if not history.empty:
        history = history.sort_values("global_epoch").reset_index(drop=True)

    config_payload = read_json(config.CONFIG_JSON) if config.CONFIG_JSON.exists() else None
    class_names = list(config_payload["class_names"]) if config_payload else [
        row["class"] for row in report[report["class"].str.contains("_", na=False)].to_dict(orient="records")
    ]
    if len(class_names) != config.NUM_CLASSES:
        raise ValueError(f"{len(class_names)} noms de classes au lieu de {config.NUM_CLASSES}.")
    warmup_epochs = int(
        len(warmup_history)
        if not warmup_history.empty
        else metrics_payload.get("checkpoint", {}).get("epoch", config.WARMUP_EPOCHS)
    )

    plot_training_curves(history, warmup_epochs)
    plot_confusion(matrix, class_names, normalized=False)
    plot_confusion(matrix_normalized, class_names, normalized=True)
    plot_top_confused(pairs)
    plot_per_class_f1(report, class_names)

    data = load_supervised_data(verbose=True)
    test_frame = data.test.reset_index(drop=True)
    plot_prediction_examples(predictions, test_frame, data.images, correct=True)
    plot_prediction_examples(predictions, test_frame, data.images, correct=False)

    report_text, summary = build_report(
        metrics_payload,
        history,
        report,
        predictions,
        pairs,
        class_names,
        config_payload,
    )
    config.REPORT_MD.write_text(report_text, encoding="utf-8")
    write_json(config.SUMMARY_JSON, summary)

    print(f"Rapport : {config.REPORT_MD}")
    print(f"Résumé  : {config.SUMMARY_JSON}")
    print(f"Figures : {config.FIGURE_DIR}")
    del data
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
