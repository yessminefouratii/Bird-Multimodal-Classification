"""
Analyse exploratoire (EDA) de la Phase 2.

Toutes les figures sont sauvegardées dans `data/reports/figures/` avec un
titre, des axes nommés et une unité. Les interprétations sont rédigées dans
`data/reports/02_preprocessing_eda_report.md`.

Aucun modèle n'est entraîné : les figures décrivent uniquement le dataset
préparé.
"""

from __future__ import annotations

import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

try:
    from .config import FIGURES_DIR, SEED
    from .image_preprocessing import get_image, image_to_display
    from .text_preprocessing import top_word_frequencies
    from .transforms import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        build_eval_transform,
        build_train_transform,
        denormalize,
    )
except ImportError:  # exécution directe
    from config import FIGURES_DIR, SEED
    from image_preprocessing import get_image, image_to_display
    from text_preprocessing import top_word_frequencies
    from transforms import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        build_eval_transform,
        build_train_transform,
        denormalize,
    )

SPLIT_COLORS = {
    "train": "#1f77b4",
    "val": "#ff7f0e",
    "test": "#2ca02c",
    "zero_shot": "#9467bd",
}
SPLIT_LABELS = {
    "train": "Train (70 %)",
    "val": "Validation (15 %)",
    "test": "Test interne (15 %)",
    "zero_shot": "Zero-shot (50 classes)",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:,}") -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(int(height)).replace(",", " "),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


# ---------------------------------------------------------------------------
# 1. Répartition des splits
# ---------------------------------------------------------------------------
def plot_split_distribution(images: pd.DataFrame, captions: pd.DataFrame) -> Path:
    splits = ["train", "val", "test", "zero_shot"]
    img_counts = [int((images["split"] == s).sum()) for s in splits]
    cap_counts = [int((captions["split"] == s).sum()) for s in splits]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, counts, title, ylabel in [
        (axes[0], img_counts, "Images par sous-ensemble", "Nombre d'images"),
        (axes[1], cap_counts, "Descriptions par sous-ensemble", "Nombre de descriptions"),
    ]:
        bars = ax.bar(
            [SPLIT_LABELS[s] for s in splits],
            counts,
            color=[SPLIT_COLORS[s] for s in splits],
        )
        _annotate_bars(ax, bars)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        top = max(counts) * 1.18
        ax.set_ylim(0, top)
    fig.suptitle(
        "Répartition du dataset final : split supervisé 70/15/15 et holdout zero-shot",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_split_distribution.png")


# ---------------------------------------------------------------------------
# 2. Images par espèce
# ---------------------------------------------------------------------------
def plot_images_per_species(images: pd.DataFrame) -> Path:
    pool = images[images["pool"] == "train_val"]
    counts = pool.groupby("species_name").size().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axes[0]
    ax.hist(counts.values, bins=30, color="#4c72b0", edgecolor="white", alpha=0.9)
    ax.axvline(counts.mean(), color="#c44e52", linestyle="--", linewidth=1.6, label=f"Moyenne = {counts.mean():.1f}")
    ax.axvline(counts.median(), color="#55a868", linestyle=":", linewidth=1.6, label=f"Médiane = {counts.median():.0f}")
    ax.set_title("Distribution du nombre d'images par espèce (150 classes)")
    ax.set_xlabel("Images par espèce")
    ax.set_ylabel("Nombre d'espèces")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    x = np.arange(len(counts))
    ax.plot(x, counts.values, color="#4c72b0", linewidth=1.6)
    ax.fill_between(x, counts.values, color="#4c72b0", alpha=0.18)
    ax.axhline(counts.mean(), color="#c44e52", linestyle="--", linewidth=1.4, label="Moyenne")
    ax.set_title("Nombre d'images par espèce, classes triées")
    ax.set_xlabel("Rang de l'espèce (tri décroissant)")
    ax.set_ylabel("Images par espèce")
    ax.set_ylim(0, counts.max() * 1.12)
    ax.annotate(
        f"max : {counts.index[0]} ({counts.iloc[0]})",
        xy=(0, counts.iloc[0]),
        xytext=(12, -2),
        textcoords="offset points",
        fontsize=8,
        color="#333333",
    )
    ax.annotate(
        f"min : {counts.index[-1]} ({counts.iloc[-1]})",
        xy=(len(counts) - 1, counts.iloc[-1]),
        xytext=(-12, 12),
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color="#333333",
    )
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        f"Équilibre des classes : {counts.min()} à {counts.max()} images par espèce "
        f"(total {counts.sum():,} images)".replace(",", " "),
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_images_per_species.png")


# ---------------------------------------------------------------------------
# 3. Répartition des classes entre splits
# ---------------------------------------------------------------------------
def plot_class_distribution(split_counts: pd.DataFrame) -> Path:
    df = split_counts.sort_values("n_total", ascending=False).reset_index(drop=True)
    x = np.arange(len(df))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8.0), gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax = axes[0]
    bottom = np.zeros(len(df))
    for split, color in [("n_train", "#1f77b4"), ("n_val", "#ff7f0e"), ("n_test", "#2ca02c")]:
        values = df[split].to_numpy()
        ax.bar(x, values, bottom=bottom, width=1.0, color=color, label=split.replace("n_", ""))
        bottom += values
    ax.set_title("Composition des 150 classes : images train / validation / test")
    ax.set_xlabel("Rang de l'espèce (tri par nombre total d'images)")
    ax.set_ylabel("Images par espèce")
    ax.set_xlim(-1, len(df))
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.text(
        0.01,
        0.95,
        f"Total par classe : {df['n_total'].min()} à {df['n_total'].max()} images",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
    )

    ax = axes[1]
    deviations = [
        df["pct_train"] - 70.0,
        df["pct_val"] - 15.0,
        df["pct_test"] - 15.0,
    ]
    box = ax.boxplot(
        deviations,
        tick_labels=["Train (cible 70 %)", "Validation (cible 15 %)", "Test (cible 15 %)"],
        patch_artist=True,
        widths=0.45,
        showfliers=True,
    )
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.axhspan(-2, 2, color="#999999", alpha=0.15, label="Tolérance ±2 points")
    ax.set_title("Écart des proportions par classe à la cible (points de pourcentage)")
    ax.set_ylabel("Écart à la cible (points de %)")
    ax.set_ylim(-6, 6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(
        0.01,
        0.06,
        "Les écarts restent faibles : la stratification par classe est respectée.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )

    fig.suptitle("Répartition des classes et qualité de la stratification", fontsize=13, y=1.01)
    fig.tight_layout()
    return _save(fig, "eda_class_distribution.png")


# ---------------------------------------------------------------------------
# 4. Longueurs des descriptions
# ---------------------------------------------------------------------------
def plot_caption_lengths(captions: pd.DataFrame) -> Path:
    caps = captions[captions["pool"] == "train_val"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax = axes[0]
    ax.hist(caps["n_words"], bins=40, color="#4c72b0", edgecolor="white", alpha=0.9)
    ax.axvline(caps["n_words"].mean(), color="#c44e52", linestyle="--", linewidth=1.5, label=f"Moyenne = {caps['n_words'].mean():.1f}")
    ax.axvline(caps["n_words"].median(), color="#55a868", linestyle=":", linewidth=1.5, label=f"Médiane = {caps['n_words'].median():.0f}")
    ax.set_title("Nombre de mots par description")
    ax.set_xlabel("Mots (texte nettoyé)")
    ax.set_ylabel("Nombre de descriptions")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.hist(caps["n_chars"], bins=40, color="#8172b3", edgecolor="white", alpha=0.9)
    ax.axvline(caps["n_chars"].mean(), color="#c44e52", linestyle="--", linewidth=1.5, label=f"Moyenne = {caps['n_chars'].mean():.0f}")
    ax.axvline(caps["n_chars"].median(), color="#55a868", linestyle=":", linewidth=1.5, label=f"Médiane = {caps['n_chars'].median():.0f}")
    ax.set_title("Longueur en caractères")
    ax.set_xlabel("Caractères (texte original décodé)")
    ax.set_ylabel("Nombre de descriptions")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    by_index = caps.groupby("caption_index")["n_words"].agg(["mean", "median", "count"])
    ax.plot(by_index.index + 1, by_index["mean"], marker="o", color="#4c72b0", label="Moyenne")
    ax.plot(by_index.index + 1, by_index["median"], marker="s", color="#55a868", label="Médiane")
    ax.set_title("Longueur moyenne selon la position de la description")
    ax.set_xlabel("Description n° (1 à 10)")
    ax.set_ylabel("Mots")
    ax.set_xticks(range(1, 11))
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Distribution des longueurs : les 10 descriptions d'une image ne sont pas toutes de même taille",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_caption_lengths.png")


# ---------------------------------------------------------------------------
# 5. Exemples d'images avec leurs 10 descriptions
# ---------------------------------------------------------------------------
def select_example_images(images: pd.DataFrame, captions: pd.DataFrame | None = None) -> list[pd.Series]:
    """Sélectionne une image par split, avec trois espèces distinctes si possible."""
    preferred = ["Cardinal", "Blue_Jay", "Scarlet_Tanager", "American_Goldfinch"]
    selected: list[pd.Series] = []
    selected_species: set[str] = set()

    for split in ["train", "val", "test"]:
        chosen = None
        for species in preferred:
            if species in selected_species:
                continue
            candidates = images[(images["split"] == split) & (images["species_name"] == species)]
            if not candidates.empty:
                chosen = candidates.iloc[0]
                break
        if chosen is None:
            candidates = images[
                (images["split"] == split) & (~images["species_name"].isin(selected_species))
            ]
            if candidates.empty:
                candidates = images[images["split"] == split]
            chosen = candidates.iloc[0]
        selected.append(chosen)
        selected_species.add(str(chosen["species_name"]))
    return selected


def plot_examples_with_captions(
    images: pd.DataFrame,
    captions: pd.DataFrame,
    tensors: dict[str, torch.Tensor],
) -> Path:
    examples = select_example_images(images, captions)
    fig = plt.figure(figsize=(15, 12.5))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.0, 2.6], hspace=0.35, wspace=0.12)

    for row_idx, image_row in enumerate(examples):
        image_id = int(image_row["image_id"])
        image = get_image(tensors, str(image_row["tensor_file"]), int(image_row["tensor_index"]))

        ax_img = fig.add_subplot(grid[row_idx, 0])
        ax_img.imshow(image_to_display(image))
        ax_img.axis("off")
        ax_img.set_title(
            f"{image_row['species_name']}\nsplit = {image_row['split']} | img_id = {image_id}",
            fontsize=10,
        )

        ax_txt = fig.add_subplot(grid[row_idx, 1])
        ax_txt.axis("off")
        caps = captions[captions["image_id"] == image_id].sort_values("caption_index")
        lines = []
        for cap in caps.itertuples(index=False):
            wrapped = textwrap.fill(cap.description_original, width=92)
            lines.append(f"{cap.caption_index + 1:>2}. {wrapped}")
        ax_txt.text(
            0.0,
            1.0,
            "\n\n".join(lines),
            transform=ax_txt.transAxes,
            va="top",
            ha="left",
            fontsize=7.2,
            linespacing=1.25,
            family="DejaVu Sans",
        )

    fig.suptitle(
        "Exemples d'images avec leurs 10 descriptions complètes (texte décodé, non tronqué)",
        fontsize=14,
        y=0.995,
    )
    return _save(fig, "eda_examples_10_captions.png")


# ---------------------------------------------------------------------------
# 6. Fréquence des mots
# ---------------------------------------------------------------------------
def plot_top_words(captions: pd.DataFrame) -> Path:
    caps = captions[captions["pool"] == "train_val"]
    freqs = top_word_frequencies(caps, n=25)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    for ax, key, title, color in [
        (axes[0], "raw_top", "Mots bruts les plus fréquents (stop words inclus)", "#4c72b0"),
        (axes[1], "content_top", "Mots de contenu les plus fréquents (stop words retirés)", "#55a868"),
    ]:
        rows = freqs[key][::-1]
        words = [r["word"] for r in rows]
        counts = [r["count"] for r in rows]
        ax.barh(words, counts, color=color, alpha=0.9)
        ax.set_title(title)
        ax.set_xlabel("Nombre d'occurrences")
        ax.set_ylabel("Mot")
        ax.tick_params(axis="y", labelsize=8)

    fig.suptitle(
        f"Fréquence des mots dans les {len(caps):,} descriptions du pool supervisé".replace(",", " "),
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_top_words.png")


# ---------------------------------------------------------------------------
# 7. Descriptions répétées entre espèces
# ---------------------------------------------------------------------------
def build_repeated_captions_table(captions: pd.DataFrame) -> pd.DataFrame:
    """Agrège les descriptions identiques et leur dispersion entre espèces."""
    grouped = (
        captions.groupby("description_original", dropna=False)
        .agg(
            n_occurrences=("caption_id", "count"),
            n_images=("image_id", "nunique"),
            n_species=("species_name", "nunique"),
            n_splits=("split", "nunique"),
            species_examples=("species_name", lambda s: " | ".join(sorted(set(s))[:8])),
            split_examples=("split", lambda s: " | ".join(sorted(set(s)))),
        )
        .reset_index()
        .sort_values(["n_species", "n_occurrences"], ascending=False)
    )
    grouped["caption_length"] = grouped["description_original"].str.len()
    return grouped.reset_index(drop=True)


def plot_repeated_captions(captions: pd.DataFrame, repeated: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [2.4, 1.0]})

    ax = axes[0]
    top = repeated.head(12).iloc[::-1]
    labels = [textwrap.shorten(t, width=62, placeholder="…") for t in top["description_original"]]
    y = np.arange(len(top))
    ax.barh(y, top["n_species"], color="#c44e52", alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Nombre d'espèces différentes où la description apparaît")
    ax.set_ylabel("Description")
    ax.set_title("Top 12 des descriptions les plus partagées entre espèces")
    for yi, (n_species, n_occ) in enumerate(zip(top["n_species"], top["n_occurrences"])):
        ax.text(n_species + 0.5, yi, f"{n_species} esp. / {n_occ:,} occ.".replace(",", " "), va="center", fontsize=7.5)
    ax.set_xlim(0, top["n_species"].max() * 1.28)

    ax = axes[1]
    repeated_counts = repeated["n_species"].value_counts().sort_index()
    ax.bar(repeated_counts.index, repeated_counts.values, color="#8172b3", alpha=0.9)
    ax.set_yscale("log")
    ax.set_title("Distribution des descriptions répétées")
    ax.set_xlabel("Nombre d'espèces concernées")
    ax.set_ylabel("Nombre de descriptions (échelle log)")
    ax.text(
        0.03,
        0.95,
        f"{len(repeated):,} descriptions uniques\n"
        f"{int((repeated['n_species'] > 1).sum()):,} apparaissent dans >1 espèce\n"
        f"max = {int(repeated['n_species'].max())} espèces".replace(",", " "),
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )

    fig.suptitle(
        "Répétition des descriptions sur les 200 espèces : un bruit intrinsèque de la modalité texte",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_repeated_captions.png")


# ---------------------------------------------------------------------------
# 8. Aperçu de l'augmentation
# ---------------------------------------------------------------------------
def plot_augmentation_preview(
    images: pd.DataFrame,
    tensors: dict[str, torch.Tensor],
) -> Path:
    train_rows = images[images["split"] == "train"]
    image_row = train_rows.iloc[0]
    image = get_image(tensors, str(image_row["tensor_file"]), int(image_row["tensor_index"]))

    train_tf = build_train_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    eval_tf = build_eval_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    views = [("Original", image_to_display(image).astype(np.float32) / 255.0)]
    for i in range(5):
        torch.manual_seed(SEED + i)
        aug = train_tf(image)
        views.append((f"Train aug. {i + 1}", denormalize(aug, IMAGENET_MEAN, IMAGENET_STD).permute(1, 2, 0).numpy()))
    val = eval_tf(image)
    views.append(("Val/Test (déterministe)", denormalize(val, IMAGENET_MEAN, IMAGENET_STD).permute(1, 2, 0).numpy()))

    fig, axes = plt.subplots(1, len(views), figsize=(17, 3.4))
    for ax, (title, view) in zip(axes, views):
        ax.imshow(np.clip(view, 0, 1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"Aperçu des transformations — {image_row['species_name']} (img_id {image_row['image_id']}) : "
        "augmentation réservée au train, validation/test déterministes",
        fontsize=12,
        y=1.05,
    )
    fig.tight_layout()
    return _save(fig, "eda_augmentation_preview.png")


# ---------------------------------------------------------------------------
# 9. Statistiques photométriques
# ---------------------------------------------------------------------------
def plot_image_statistics(brightness: np.ndarray, contrast: np.ndarray) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.hist(brightness, bins=50, color="#4c72b0", edgecolor="white", alpha=0.9)
    ax.axvline(brightness.mean(), color="#c44e52", linestyle="--", linewidth=1.5, label=f"Moyenne = {brightness.mean():.3f}")
    ax.set_title("Luminosité moyenne par image")
    ax.set_xlabel("Luminosité moyenne (pixels 0–1)")
    ax.set_ylabel("Nombre d'images")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.hist(contrast, bins=50, color="#55a868", edgecolor="white", alpha=0.9)
    ax.axvline(contrast.mean(), color="#c44e52", linestyle="--", linewidth=1.5, label=f"Moyenne = {contrast.mean():.3f}")
    ax.set_title("Contraste par image (écart-type des pixels)")
    ax.set_xlabel("Écart-type des pixels (0–1)")
    ax.set_ylabel("Nombre d'images")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(
        "Contrôle photométrique : luminosité et contraste des 11 787 images utilisées",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    return _save(fig, "eda_image_statistics.png")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def make_eda_figures(
    images: pd.DataFrame,
    captions: pd.DataFrame,
    split_counts: pd.DataFrame,
    tensors: dict[str, torch.Tensor],
    brightness: np.ndarray,
    contrast: np.ndarray,
) -> tuple[dict[str, Path], pd.DataFrame]:
    """Génère toutes les figures EDA et le tableau des descriptions répétées."""
    _setup_style()
    figures: dict[str, Path] = {}
    figures["split_distribution"] = plot_split_distribution(images, captions)
    figures["images_per_species"] = plot_images_per_species(images)
    figures["class_distribution"] = plot_class_distribution(split_counts)
    figures["caption_lengths"] = plot_caption_lengths(captions)
    figures["examples_10_captions"] = plot_examples_with_captions(images, captions, tensors)
    figures["top_words"] = plot_top_words(captions)
    repeated = build_repeated_captions_table(captions)
    figures["repeated_captions"] = plot_repeated_captions(captions, repeated)
    figures["augmentation_preview"] = plot_augmentation_preview(images, tensors)
    figures["image_statistics"] = plot_image_statistics(brightness, contrast)
    return figures, repeated
