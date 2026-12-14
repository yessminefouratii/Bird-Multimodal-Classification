"""Generate all Phase 5 zero-shot figures from real metrics and predictions."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from common import (
    CACHE_DIR,
    FIGURES_DIR,
    IMAGE_TENSOR_256,
    PREDICTIONS_DIR,
    SEALED_DIR,
    ensure_dirs,
)

FOREST = "#1F3D2E"
FOREST_DARK = "#162D22"
SAGE = "#8FA98C"
CREAM = "#F7F3E9"
PAPER = "#FCFAF4"
GOLD = "#B8925A"
GREY = "#6B756C"
INK = "#3A463E"
RED = "#A34A3A"
GREEN = "#3F6B4F"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

CLASSES_CSV = CACHE_DIR / "unseen_classes.csv"
PER_SPECIES_CSV = Path("data/reports/07_zero_shot/zero_shot_per_species.csv")
PREDICTIONS_CSV = Path("data/reports/07_zero_shot/zero_shot_predictions.csv")
EVAL_JSON = PREDICTIONS_DIR / "zero_shot_evaluation.json"


def project(path: Path) -> Path:
    from common import PROJECT_ROOT

    return PROJECT_ROOT / path


def pretty(name: str) -> str:
    return name.replace("_", " ")


def save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("OK", name)


def box(ax, x, y, w, h, text, fc=PAPER, ec=FOREST, fs=10, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor=fc, edgecolor=ec, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=color, wrap=True)


def arrow(ax, x0, y0, x1, y1, color=FOREST):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="->", mutation_scale=14, color=color, linewidth=1.4))


def fig01_architecture() -> None:
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.4, 8.45, "Architecture Zero-Shot CLIP ViT-B/32 — 50 espèces Unseen", fontsize=19, fontweight="bold", color=FOREST)
    ax.text(0.4, 8.05, "Modèle gelé · aucun fine-tuning · similarité cosinus · prédiction restreinte aux 50 classes Unseen", fontsize=11, color=GREY)

    # Image branch
    box(ax, 0.5, 5.4, 3.0, 1.35, "Image RGB\n256 × 256", fc=CREAM, bold=True)
    box(ax, 4.0, 5.4, 3.1, 1.35, "CLIPProcessor officiel\nresize 224 + center crop 224\nnormalisation CLIP", fs=9)
    box(ax, 7.6, 5.4, 3.0, 1.35, "Encodeur visuel\nViT-B/32", fc=CREAM, bold=True)
    box(ax, 11.1, 5.4, 2.6, 1.35, "Embedding image\n512-d, L2 = 1", fc=FOREST, ec=FOREST, color="white", bold=True)
    for x0, x1 in ((3.5, 4.0), (7.1, 7.6), (10.6, 11.1)):
        arrow(ax, x0, 6.075, x1, 6.075)

    # Text branch
    box(ax, 0.5, 2.5, 3.0, 1.65, "50 noms officiels\nd'espèces\n(underscores → espaces)", fc=CREAM, bold=True)
    box(ax, 4.0, 2.5, 3.1, 1.65, "7 templates anglais figés\nZS-1 : template 1 seul\nZS-2 : moyenne des 7", fs=9)
    box(ax, 7.6, 2.5, 3.0, 1.65, "Encodeur texte\nCLIP", fc=CREAM, bold=True)
    box(ax, 11.1, 2.5, 2.6, 1.65, "Prototypes texte\n50 × 512-d\nL2 = 1", fc=FOREST, ec=FOREST, color="white", bold=True)
    for x0, x1 in ((3.5, 4.0), (7.1, 7.6), (10.6, 11.1)):
        arrow(ax, x0, 3.325, x1, 3.325)

    # Similarity
    box(ax, 4.6, 0.55, 6.8, 1.1, "Similarité cosinus 2933 × 50  →  Top-1 / Top-3 / Top-5", fc=CREAM, ec=GOLD, fs=13, bold=True)
    # Route the image embedding above the text branch, then down through the
    # gap between the text encoder and the text prototypes.
    ax.plot([12.4, 12.4], [5.4, 4.75], color=FOREST, linewidth=1.4)
    ax.plot([12.4, 10.85], [4.75, 4.75], color=FOREST, linewidth=1.4)
    arrow(ax, 10.85, 4.75, 10.85, 1.65)
    # Text prototypes enter the similarity box from the right.
    ax.plot([12.4, 12.4], [2.5, 1.65], color=FOREST, linewidth=1.4)
    arrow(ax, 12.4, 1.65, 11.4, 1.65)
    ax.text(12.5, 4.85, "produit scalaire\nde vecteurs L2", fontsize=9, color=GREY, ha="left")
    ax.text(8.0, 6.95, "Branche image", fontsize=12, color=FOREST, fontweight="bold")
    ax.text(8.0, 4.35, "Branche texte", fontsize=12, color=FOREST, fontweight="bold")
    ax.text(0.5, 0.25, "Aucune caption Unseen, aucun label Unseen, aucun entraînement. Scores = similarités cosinus brutes (non calibrées).", fontsize=9, color=GREY)
    save(fig, "fig01_clip_zero_shot_architecture.png")


def fig02_images_per_species(classes: pd.DataFrame) -> None:
    per = classes.copy()
    counts = pd.read_csv(project(Path("data/processed/splits/zero_shot_images.csv")), usecols=["species_id"]).groupby("species_id").size()
    per["n"] = per["species_id"].map(counts)
    per = per.sort_values(["n", "species_name"], ascending=[True, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(16, 8))
    colors = [GOLD if n == per["n"].min() else SAGE for n in per["n"]]
    bars = ax.bar(range(len(per)), per["n"], color=colors, edgecolor=FOREST, linewidth=0.4)
    ax.axhline(per["n"].mean(), color=FOREST, linestyle="--", linewidth=1.2, label=f"Moyenne = {per['n'].mean():.2f}")
    ax.set_xticks(range(len(per)))
    ax.set_xticklabels([pretty(s) for s in per["species_name"]], rotation=90, fontsize=7.2)
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Répartition des 2 933 images Unseen par espèce (50 classes)", fontsize=16, fontweight="bold", color=FOREST, pad=12)
    ax.set_ylim(0, per["n"].max() + 5)
    for i, bar in enumerate(bars):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7, str(int(bar.get_height())), ha="center", va="bottom", fontsize=6.2, color=INK)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.99, 0.02, "Source : data/processed/splits/zero_shot_images.csv", transform=ax.transAxes, ha="right", fontsize=8, color=GREY)
    save(fig, "fig02_unseen_images_per_species.png")


def fig03_zs1_vs_zs2(metrics: pd.DataFrame) -> None:
    metrics = metrics.set_index("config")
    labels = ["Top-1", "Top-3", "Top-5", "F1 macro"]
    keys = ["accuracy_top1_pct", "top3_accuracy_pct", "top5_accuracy_pct", "f1_macro_pct"]
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    v1 = [metrics.loc["zs1", k] for k in keys]
    v2 = [metrics.loc["zs2", k] for k in keys]
    b1 = ax.bar(x - width / 2, v1, width, label="ZS-1 (1 prompt)", color=SAGE, edgecolor=FOREST)
    b2 = ax.bar(x + width / 2, v2, width, label="ZS-2 (7 prompts)", color=FOREST, edgecolor=FOREST)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.45, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Pourcentage (%)")
    ax.set_title("Performances réelles sur les 50 classes Unseen", fontsize=14, fontweight="bold", color=FOREST)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    delta = np.array(v2) - np.array(v1)
    colors = [GREEN if d >= 0 else RED for d in delta]
    bars = ax.bar(labels, delta, color=colors, edgecolor=FOREST, linewidth=0.6)
    ax.axhline(0, color=INK, linewidth=0.8)
    for bar, d in zip(bars, delta):
        ax.text(bar.get_x() + bar.get_width() / 2, d + (0.03 if d >= 0 else -0.12), f"{d:+.2f} pt", ha="center", va="bottom" if d >= 0 else "top", fontsize=10, fontweight="bold")
    ax.set_ylim(min(delta) - 0.5, max(delta) + 0.5)
    ax.set_ylabel("Écart ZS-2 − ZS-1 (points)")
    ax.set_title("Différence descriptive entre templates", fontsize=14, fontweight="bold", color=FOREST)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig03_zs1_vs_zs2.png")


def fig_confusion(config: str, classes: pd.DataFrame) -> None:
    path = project(Path(f"data/reports/07_zero_shot/zero_shot_confusion_matrix_{config}.csv"))
    matrix = pd.read_csv(path, index_col=0).to_numpy()
    fig, ax = plt.subplots(figsize=(17, 15))
    masked = np.ma.masked_where(matrix == 0, matrix)
    im = ax.imshow(masked, cmap="Greens", norm=LogNorm(vmin=1, vmax=matrix.max()))
    ax.set_xticks(range(50))
    ax.set_yticks(range(50))
    ax.set_xticklabels([pretty(s) for s in classes["species_name"]], rotation=90, fontsize=5.8)
    ax.set_yticklabels([pretty(s) for s in classes["species_name"]], fontsize=5.8)
    ax.set_xlabel("Espèce prédite", fontsize=11)
    ax.set_ylabel("Espèce réelle", fontsize=11)
    ax.set_title(f"Matrice de confusion {config.upper()} — 50 classes Unseen (effectifs, échelle log)", fontsize=15, fontweight="bold", color=FOREST, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Nombre d'images", fontsize=10)
    ax.set_xticks(np.arange(-0.5, 50, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 50, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.25, alpha=0.5)
    ax.tick_params(which="minor", length=0)
    save(fig, f"fig04{'' if config == 'zs2' else 'b'}_confusion_matrix_{config}.png")


def fig05_f1_per_species(per_species: pd.DataFrame) -> None:
    frame = per_species[per_species["config"] == "zs2"].sort_values("f1", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(15, 12))
    colors = [GOLD if i < 5 else SAGE for i in range(len(frame))]
    ax.barh(range(len(frame)), frame["f1"] * 100, color=colors, edgecolor=FOREST, linewidth=0.4)
    ax.set_yticks(range(len(frame)))
    ax.set_yticklabels([pretty(s) for s in frame["species_name"]], fontsize=7.5)
    ax.set_xlabel("F1-score par espèce (%)")
    ax.set_xlim(0, 105)
    ax.set_title("F1-score par espèce — ZS-2 (50 classes Unseen)", fontsize=16, fontweight="bold", color=FOREST, pad=12)
    for i, value in enumerate(frame["f1"] * 100):
        ax.text(value + 0.8, i, f"{value:.1f}", va="center", fontsize=6.2, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.99, 0.01, "Source : zero_shot_per_species.csv · support variable (41 à 60 images/espèce)", transform=ax.transAxes, ha="right", fontsize=8, color=GREY)
    save(fig, "fig05_f1_per_species.png")


def fig_best_worst(per_species: pd.DataFrame, best: bool) -> None:
    frame = per_species[per_species["config"] == "zs2"].copy()
    if best:
        frame = frame.sort_values(["accuracy", "f1", "support"], ascending=[False, False, False]).head(10)
        frame = frame.iloc[::-1]
        title = "Top 10 des espèces les mieux reconnues — ZS-2"
        color = GREEN
        filename = "fig06_top10_best_species.png"
    else:
        frame = frame.sort_values(["accuracy", "f1", "support"], ascending=[True, True, False]).head(10)
        frame = frame.iloc[::-1]
        title = "Top 10 des espèces les moins reconnues — ZS-2"
        color = RED
        filename = "fig07_top10_worst_species.png"
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(range(len(frame)), frame["accuracy"] * 100, color=color if best else GOLD, edgecolor=FOREST, linewidth=0.5)
    ax.set_yticks(range(len(frame)))
    ax.set_yticklabels([pretty(s) for s in frame["species_name"]], fontsize=9.5)
    ax.set_xlabel("Accuracy par espèce (%)")
    ax.set_xlim(0, 105)
    ax.set_title(title, fontsize=15, fontweight="bold", color=FOREST, pad=12)
    for i, row in enumerate(frame.itertuples(index=False)):
        ax.text(row.accuracy * 100 + 0.8, i, f"{row.accuracy*100:.1f}%  (F1 {row.f1*100:.1f}%, n={row.support})", va="center", fontsize=8.2, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, filename)


def fig08_examples(evaluation: dict, classes: pd.DataFrame) -> None:
    examples = evaluation["variants"]["zs2"]["examples"]
    # Read-only load of the 256x256 Unseen tensor for illustration.
    import torch
    images = torch.load(IMAGE_TENSOR_256, map_location="cpu", weights_only=True)
    order = pd.read_csv(project(Path("data/processed/splits/zero_shot_images.csv")), usecols=["image_id", "tensor_index"])
    index = dict(zip(order["image_id"].astype(int), order["tensor_index"].astype(int)))

    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    for row_idx, kind in enumerate(("correct", "incorrect")):
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(examples[kind]):
                ax.axis("off")
                continue
            item = examples[kind][col_idx]
            idx = index[item["image_id"]]
            image = images[idx].permute(1, 2, 0).numpy()
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            color = GREEN if item["correct"] else RED
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(3)
            true_name = pretty(item["true_species"])
            pred_name = pretty(item["predicted_species"])
            if item["correct"]:
                heading = f"✓ Correct : {true_name}"
            else:
                heading = f"✗ {true_name}\n→ {pred_name}"
            ax.set_title(heading, fontsize=9.5, color=color, fontweight="bold", pad=5)
            top5 = "\n".join(
                f"{entry['rank']}. {pretty(entry['species'])}  {entry['cosine']:.3f}"
                for entry in item["top5"]
            )
            ax.text(0.5, -0.06, "Top-5 (cosinus)\n" + top5, transform=ax.transAxes, ha="center", va="top", fontsize=7.2, color=INK)
    fig.suptitle("Exemples réels de prédictions ZS-2 — 4 correctes et 4 incorrectes", fontsize=16, fontweight="bold", color=FOREST, y=1.02)
    fig.text(0.5, -0.01, "Les erreurs incorrectes sont les erreurs les plus confiantes (cosinus Top-1 le plus élevé), avec des espèces réelles distinctes. Aucune donnée simulée.", ha="center", fontsize=8.5, color=GREY)
    fig.subplots_adjust(hspace=0.55, wspace=0.08)
    save(fig, "fig08_examples_correct_incorrect.png")


def fig09_similarity(predictions: pd.DataFrame) -> None:
    zs2 = predictions[predictions["config"] == "zs2"]
    correct = zs2[zs2["correct"] == 1]
    incorrect = zs2[zs2["correct"] == 0]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    ax = axes[0]
    bins = np.linspace(zs2["top1_cosine"].min(), zs2["top1_cosine"].max(), 40)
    ax.hist(correct["top1_cosine"], bins=bins, alpha=0.65, color=GREEN, label=f"Correctes (n={len(correct)})", density=True)
    ax.hist(incorrect["top1_cosine"], bins=bins, alpha=0.65, color=RED, label=f"Incorrectes (n={len(incorrect)})", density=True)
    ax.axvline(correct["top1_cosine"].mean(), color=GREEN, linestyle="--", linewidth=1.2)
    ax.axvline(incorrect["top1_cosine"].mean(), color=RED, linestyle="--", linewidth=1.2)
    ax.set_xlabel("Similarité cosinus du Top-1")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution du score Top-1", fontsize=14, fontweight="bold", color=FOREST)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.02, 0.97, f"Moyenne correctes : {correct['top1_cosine'].mean():.4f}\nMoyenne incorrectes : {incorrect['top1_cosine'].mean():.4f}", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)

    ax = axes[1]
    bins = np.linspace(zs2["top1_minus_top2"].min(), zs2["top1_minus_top2"].max(), 40)
    ax.hist(correct["top1_minus_top2"], bins=bins, alpha=0.65, color=GREEN, label="Correctes", density=True)
    ax.hist(incorrect["top1_minus_top2"], bins=bins, alpha=0.65, color=RED, label="Incorrectes", density=True)
    ax.set_xlabel("Marge Top-1 − Top-2 (cosinus)")
    ax.set_ylabel("Densité")
    ax.set_title("Distribution de la marge de décision", fontsize=14, fontweight="bold", color=FOREST)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.02, 0.97, f"Marge moyenne correctes : {correct['top1_minus_top2'].mean():.4f}\nMarge moyenne incorrectes : {incorrect['top1_minus_top2'].mean():.4f}", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
    fig.text(0.01, 0.01, "Les scores sont des similarités cosinus brutes, non calibrées ; aucune température softmax n'est utilisée.", fontsize=8.5, color=GREY)
    save(fig, "fig09_similarity_distributions.png")


def fig10_topk(predictions: pd.DataFrame, evaluation: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ks = [1, 2, 3, 4, 5]
    for config, color, marker, linestyle, offset in (
        ("zs1", SAGE, "o", "--", -1.7),
        ("zs2", FOREST, "s", "-", 1.1),
    ):
        frame = predictions[predictions["config"] == config]
        values = []
        for k in ks:
            hits = sum(
                int(row[f"true_target"]) in [int(row[f"top{j}_target"]) for j in range(1, k + 1)]
                for _, row in frame.iterrows()
            )
            values.append(hits / len(frame) * 100)
        ax.plot(ks, values, marker=marker, color=color, linewidth=2.2, linestyle=linestyle, markersize=7, label=config.upper().replace("ZS", "ZS-"))
        for k, value in zip(ks, values):
            ax.text(k, value + offset, f"{value:.2f}%", ha="center", fontsize=8.2, color=color)
    ax.set_xticks(ks)
    ax.set_xlabel("k (nombre de prédictions examinées)")
    ax.set_ylabel("Top-k accuracy (%)")
    ax.set_ylim(65, 100)
    ax.set_title("Top-1 à Top-5 — comparaison ZS-1 / ZS-2", fontsize=15, fontweight="bold", color=FOREST)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.99, 0.02, "Source : zero_shot_predictions.csv (2 933 images, 50 classes)", transform=ax.transAxes, ha="right", fontsize=8, color=GREY)
    save(fig, "fig10_topk_curve.png")


def main() -> int:
    ensure_dirs()
    classes = pd.read_csv(CLASSES_CSV)
    metrics = pd.read_csv(project(Path("data/reports/07_zero_shot/zero_shot_metrics.csv")))
    per_species = pd.read_csv(project(PER_SPECIES_CSV))
    predictions = pd.read_csv(project(PREDICTIONS_CSV))
    evaluation = json.loads(EVAL_JSON.read_text(encoding="utf-8"))

    fig01_architecture()
    fig02_images_per_species(classes)
    fig03_zs1_vs_zs2(metrics)
    fig_confusion("zs2", classes)
    fig_confusion("zs1", classes)
    fig05_f1_per_species(per_species)
    fig_best_worst(per_species, best=True)
    fig_best_worst(per_species, best=False)
    fig08_examples(evaluation, classes)
    fig09_similarity(predictions)
    fig10_topk(predictions, evaluation)
    print("FIGURES_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
