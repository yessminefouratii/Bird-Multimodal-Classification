"""Génération du rapport final et des figures Text-only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .utils import ensure_directories, now_string, read_json, write_json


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


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _load_image_only_metrics() -> dict[str, Any] | None:
    path = config.IMAGE_ONLY_REPORT_DIR / "metrics.json"
    if not path.exists():
        return None
    return read_json(path)


def _plot_validation(experiments: pd.DataFrame, output: Path) -> None:
    frame = experiments.sort_values("val_f1_macro", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#4c72b0" if not selected else "#dd8452" for selected in frame["selected"]]
    ax.barh(frame["experiment"], frame["val_f1_macro"], color=colors)
    ax.set_xlabel("F1 macro Validation")
    ax.set_xlim(0, max(0.05, float(frame["val_f1_macro"].max()) * 1.15))
    ax.set_title("Comparaison des expériences sur Validation")
    for index, value in enumerate(frame["val_f1_macro"]):
        ax.text(float(value) + 0.005, index, f"{100*float(value):.2f} %", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_training_curves(output: Path) -> None:
    keys = [key for key in ("E2", "E3", "E4") if (config.experiment_dir(key) / "history.csv").exists()]
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 2, figsize=(11, 3.2 * len(keys)), squeeze=False)
    for row_index, key in enumerate(keys):
        history = pd.read_csv(config.experiment_dir(key) / "history.csv")
        ax_loss = axes[row_index, 0]
        ax_f1 = axes[row_index, 1]
        ax_loss.plot(history["epoch"], history["train_loss"], marker="o", label="Train")
        ax_loss.plot(history["epoch"], history["val_loss"], marker="o", label="Validation")
        ax_loss.set_title(f"{key} — perte")
        ax_loss.set_xlabel("Époque")
        ax_loss.set_ylabel("CrossEntropy")
        ax_loss.legend()
        ax_loss.grid(alpha=0.25)
        ax_f1.plot(history["epoch"], history["val_f1_macro"], marker="o", color="#55a868")
        ax_f1.set_title(f"{key} — F1 macro Validation")
        ax_f1.set_xlabel("Époque")
        ax_f1.set_ylim(0, max(0.05, float(history["val_f1_macro"].max()) * 1.15))
        ax_f1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_test_vs_strict(metrics: dict[str, Any], output: Path) -> None:
    full = metrics["metrics"]
    strict = metrics["strict_subset"]["metrics"]
    labels = ["Test complet", "Sous-ensemble strict"]
    f1 = [float(full["f1_macro"]), float(strict["f1_macro"])]
    accuracy = [float(full["accuracy"]), float(strict["accuracy"])]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, f1, width, label="F1 macro", color="#4c72b0")
    ax.bar(x + width / 2, accuracy, width, label="Accuracy", color="#dd8452")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(0.1, max(f1 + accuracy) * 1.28))
    ax.set_ylabel("Score")
    ax.set_title("Test complet vs sous-ensemble strict")
    ax.legend(loc="upper right", framealpha=1.0)
    ax.grid(axis="y", alpha=0.25)
    for index, value in enumerate(f1):
        ax.text(index - width / 2, value + 0.01, f"{100*value:.1f} %", ha="center", fontsize=9)
    for index, value in enumerate(accuracy):
        ax.text(index + width / 2, value + 0.01, f"{100*value:.1f} %", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_confusion(output: Path) -> None:
    matrix_path = config.CONFUSION_MATRIX_NORMALIZED_CSV
    if not matrix_path.exists():
        return
    frame = pd.read_csv(matrix_path)
    matrix = frame.drop(columns=["true_label", "true_species"]).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=max(0.35, float(matrix.max())))
    ax.set_title("Matrice de confusion normalisée (150 classes)")
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_top_confusions(output: Path) -> None:
    path = config.TOP_CONFUSED_CSV
    if not path.exists():
        return
    frame = pd.read_csv(path).head(15).iloc[::-1]
    labels = [
        f"{row.true_species} → {row.predicted_species}"
        for row in frame.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(labels, frame["count"], color="#c44e52")
    ax.set_xlabel("Nombre de confusions")
    ax.set_title("Principales confusions sur le Test")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _plot_per_class_f1(output: Path) -> None:
    path = config.CLASSIFICATION_REPORT_CSV
    if not path.exists():
        return
    frame = pd.read_csv(path)
    species = frame[frame["class"].isin(frame["class"])].copy()
    species = species[~species["class"].isin(["accuracy", "macro avg", "weighted avg"])]
    values = pd.to_numeric(species["f1-score"], errors="coerce").dropna().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(values, bins=20, color="#4c72b0", edgecolor="white")
    ax.set_xlabel("F1 par espèce")
    ax.set_ylabel("Nombre d'espèces")
    ax.set_title("Distribution du F1 par espèce sur le Test")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _read_experiments() -> pd.DataFrame:
    if config.EXPERIMENTS_CSV.exists():
        return pd.read_csv(config.EXPERIMENTS_CSV)
    selection = read_json(config.SELECTION_JSON)
    return pd.DataFrame(selection["all_experiments"])


def main() -> int:
    ensure_directories(config.REPORT_DIR, config.FIGURE_DIR)
    if not config.METRICS_JSON.exists():
        print(f"Metrics introuvables : {config.METRICS_JSON}")
        return 1
    if not config.SELECTION_JSON.exists():
        print(f"Sélection introuvable : {config.SELECTION_JSON}")
        return 1

    metrics = read_json(config.METRICS_JSON)
    selection = read_json(config.SELECTION_JSON)
    experiments = _read_experiments()
    full = metrics["metrics"]
    strict = metrics["strict_subset"]["metrics"]
    audit = metrics["strict_subset"]["audit"]
    image_only = _load_image_only_metrics()

    _plot_validation(experiments, config.FIGURE_DIR / "fig_val_comparison.png")
    _plot_training_curves(config.FIGURE_DIR / "fig_training_curves.png")
    _plot_test_vs_strict(metrics, config.FIGURE_DIR / "fig_test_vs_strict.png")
    _plot_confusion(config.FIGURE_DIR / "fig_confusion_matrix.png")
    _plot_top_confusions(config.FIGURE_DIR / "fig_top_confusions.png")
    _plot_per_class_f1(config.FIGURE_DIR / "fig_per_class_f1.png")

    experiment_rows = []
    for row in experiments.itertuples(index=False):
        experiment_rows.append(
            [
                row.experiment,
                row.display_name,
                _pct(row.val_f1_macro),
                _pct(row.val_accuracy),
                f"{int(row.n_parameters):,}",
                str(int(row.best_epoch)) if not pd.isna(row.best_epoch) else "—",
                f"{float(row.best_C):g}" if not pd.isna(row.best_C) else "—",
                "oui" if bool(row.selected) else "non",
            ]
        )
    experiment_table = _markdown_table(
        ["ID", "Modèle", "F1 macro Validation", "Accuracy Validation", "Paramètres", "Époque", "C", "Sélectionné"],
        experiment_rows,
    )

    metric_rows = [
        ["Validation (meilleure)", int(selection["selected_val_metrics"]["n"]),
         _num(selection["selected_val_metrics"].get("loss_ce")),
         _pct(selection["selected_val_metrics"]["accuracy"]),
         _pct(selection["selected_val_metrics"].get("precision_macro")),
         _pct(selection["selected_val_metrics"].get("recall_macro")),
         _pct(selection["selected_val_metrics"]["f1_macro"]),
         _pct(selection["selected_val_metrics"]["f1_weighted"]),
         _pct(selection["selected_val_metrics"].get("top3_accuracy")),
         _pct(selection["selected_val_metrics"].get("top5_accuracy"))],
        ["Test interne (unique)", int(full["n"]), _num(full.get("loss_ce")),
         _pct(full["accuracy"]), _pct(full.get("precision_macro")),
         _pct(full.get("recall_macro")), _pct(full["f1_macro"]),
         _pct(full["f1_weighted"]), _pct(full.get("top3_accuracy")),
         _pct(full.get("top5_accuracy"))],
        ["Test strict (373 images)", int(strict["n"]), _num(strict.get("loss_ce")),
         _pct(strict["accuracy"]), _pct(strict.get("precision_macro")),
         _pct(strict.get("recall_macro")), _pct(strict["f1_macro"]),
         _pct(strict["f1_weighted"]), _pct(strict.get("top3_accuracy")),
         _pct(strict.get("top5_accuracy"))],
    ]
    metrics_table = _markdown_table(
        ["Split", "n", "Loss CE", "Accuracy", "Precision macro", "Recall macro",
         "F1 macro", "F1 weighted", "Top-3", "Top-5"],
        metric_rows,
    )

    if image_only is not None:
        io_metrics = image_only["metrics"]
        comparison_rows = [
            ["Image-only (MobileNetV3)", _pct(io_metrics["accuracy"]), _pct(io_metrics["f1_macro"]), _pct(io_metrics.get("top5_accuracy"))],
            [f"Text-only ({metrics['selected_experiment']})", _pct(full["accuracy"]), _pct(full["f1_macro"]), _pct(full.get("top5_accuracy"))],
        ]
        comparison_table = _markdown_table(
            ["Modèle", "Accuracy Test", "F1 macro Test", "Top-5 Test"], comparison_rows
        )
    else:
        comparison_table = "Métriques Image-only indisponibles."

    val = selection["selected_val_metrics"]
    val_f1_pct = 100.0 * float(selection["selected_val_f1_macro"])
    val_acc_pct = 100.0 * float(val["accuracy"])
    val_top5_pct = 100.0 * float(val["top5_accuracy"])
    test_f1_pct = 100.0 * float(full["f1_macro"])
    test_acc_pct = 100.0 * float(full["accuracy"])
    test_top5_pct = 100.0 * float(full["top5_accuracy"])
    strict_f1_pct = 100.0 * float(strict["f1_macro"])
    strict_acc_pct = 100.0 * float(strict["accuracy"])
    strict_top5_pct = 100.0 * float(strict["top5_accuracy"])

    top_confusions = pd.read_csv(config.TOP_CONFUSED_CSV).head(6)
    confusion_table = _markdown_table(
        ["Vraie espèce", "Espèce prédite", "Confusions", "Taux dans l'espèce"],
        [
            [
                row.true_species,
                row.predicted_species,
                int(row.count),
                _pct(row.rate_within_species),
            ]
            for row in top_confusions.itertuples(index=False)
        ],
    )

    species_frame = pd.read_csv(config.CLASSIFICATION_REPORT_CSV)
    species_frame = species_frame[
        ~species_frame["class"].isin(["accuracy", "macro avg", "weighted avg"])
    ].copy()
    species_frame["support"] = pd.to_numeric(species_frame["support"], errors="coerce")
    species_frame["f1-score"] = pd.to_numeric(species_frame["f1-score"], errors="coerce")
    hardest = species_frame[species_frame["support"] >= 5].nsmallest(5, "f1-score")
    hardest_table = _markdown_table(
        ["Espèce", "Precision", "Recall", "F1", "Support"],
        [
            [
                str(row[0]),
                _num(row[1], 3),
                _num(row[2], 3),
                _num(row[3], 3),
                int(row[4]),
            ]
            for row in hardest.itertuples(index=False, name=None)
        ],
    )

    predictions_frame = pd.read_csv(config.PREDICTIONS_TEST_CSV)
    zero_f1_species = species_frame.loc[species_frame["f1-score"] == 0, "class"].tolist()
    zero_rows = []
    for species in zero_f1_species:
        subset = predictions_frame[predictions_frame["true_species"] == species]
        if subset.empty:
            continue
        top_prediction = str(subset["predicted_species"].value_counts().idxmax())
        zero_rows.append(
            [
                species,
                int(len(subset)),
                top_prediction,
                int((subset["predicted_species"] == top_prediction).sum()),
            ]
        )
    zero_table = _markdown_table(
        ["Espèce (F1 = 0)", "Images", "Confusion dominante", "Images confondues"],
        zero_rows,
    )

    report = f"""# Phase 3 — Modèle Text-only

**Date :** {now_string()}  
**Modèle sélectionné :** {metrics['selected_experiment']} — {metrics['display_name']}  
**Sélection :** F1 macro de Validation uniquement, sans utilisation du Test.

---

## 1. Objectif et périmètre

Ce rapport documente le modèle **texte seul** de la Phase 3. Il utilise
exclusivement les **10 descriptions** de chaque image, le TF-IDF ajusté sur le
Train en Phase 2 et les embeddings GloVe fournis. Aucune image, aucun tenseur
visuel et aucune feature Image-only n'entrent dans l'entraînement ou dans
l'inférence.

Le split supervisé est identique à celui du modèle Image-only :

| Split | Images | Descriptions | Classes |
|---|---:|---:|---:|
| Train | {config.EXPECTED_SPLIT_COUNTS['train']:,} | {config.EXPECTED_CAPTION_COUNTS['train']:,} | 150 |
| Validation | {config.EXPECTED_SPLIT_COUNTS['val']:,} | {config.EXPECTED_CAPTION_COUNTS['val']:,} | 150 |
| Test interne | {config.EXPECTED_SPLIT_COUNTS['test']:,} | {config.EXPECTED_CAPTION_COUNTS['test']:,} | 150 |
| Zero-shot (exclu) | {config.EXPECTED_ZERO_SHOT_IMAGES:,} | {config.EXPECTED_ZERO_SHOT_CAPTIONS:,} | 50 |

Le Test interne n'a été évalué **qu'une seule fois**, après la sélection du
modèle sur Validation.

---

## 2. Audit des descriptions et des répétitions

- **96 706 textes uniques** sur 117 870 descriptions.
- **2 413 textes** apparaissent dans plusieurs splits.
- **941 textes** apparaissent à la fois dans Train et dans Test.
- **2 547 lignes de Test** ont un texte exact déjà présent dans Train sur une
  autre image.
- **1 599 lignes de Test** ont une correspondance exacte **de même espèce**
  dans Train.
- **{int(audit['n_test_images_with_same_label_match'])} images de Test** ont au
  moins une correspondance exacte de même espèce dans Train.
- **{int(audit['n_test_images_without_same_label_match'])} images de Test**
  n'ont aucune correspondance exacte de même espèce : c'est le sous-ensemble
  strict utilisé pour l'analyse secondaire.
- **1 182 images** ont moins de 10 descriptions distinctes (minimum 7), mais
  conservent toujours 10 lignes.

Ces répétitions ne sont pas une fuite d'image : les splits restent disjoints au
niveau image. Elles constituent cependant un risque de mémorisation textuelle.
Le sous-ensemble strict ne sert **jamais** à sélectionner le modèle.

---

## 3. Architectures comparées

| ID | Représentation | Modèle | Rôle |
|---|---|---|---|
| E1 | TF-IDF image (15 073) | LinearSVC, C choisi sur Validation | Baseline classique |
| E2 | TF-IDF image (15 073) | MLP 15 073 → 256 → 150 | Non-linéarité |
| E3 | Moyenne GloVe (50) | MLP 50 → 256 → 150 | Ablation de représentation |
| E4 | 10 séquences GloVe (10 × 32) | TextCNN partagé + attention sur les 10 descriptions | Modèle Deep Learning principal |

Pour E4, chaque description est encodée séparément par trois convolutions 1D
(noyaux 2, 3 et 4), puis un **Global Max Pooling masqué** ignore explicitement
les positions PAD. Une attention additive apprend un poids par description et
produit un embedding image de 128 dimensions. Les embeddings GloVe sont gelés.

Le masquage PAD a été vérifié par le préflight : une séquence de longueur 5
avec un noyau de taille 4 ne conserve que les positions 2 et 3, et modifier le
contenu des positions PAD ne change pas les logits.

---

## 4. Protocole d'entraînement et anti-fuite

- Splits figés de Phase 2, aucune recréation.
- TF-IDF ajusté sur le Train uniquement ; Validation/Test seulement transformés.
- GloVe externes et figés ; aucun vocabulaire appris sur Validation/Test.
- Zero-shot et tenseur zero-shot jamais utilisés.
- Aucune image en entrée.
- Sélection du modèle et de C uniquement sur le F1 macro de Validation.
- Early stopping sur Validation, patience 5.
- Test évalué une seule fois, avec `--confirm-test`.
- Aucun réentraînement sur Train + Validation.

---

## 5. Résultats de Validation

{experiment_table}

![Comparaison Validation](figures/fig_val_comparison.png)

![Courbes d'entraînement](figures/fig_training_curves.png)

Le modèle retenu est **{metrics['selected_experiment']} — {metrics['display_name']}**
avec un F1 macro de Validation de **{_pct(selection['selected_val_f1_macro'])}**.

---

## 6. Résultats du Test interne

{metrics_table}

La Loss CE est calculée sans label smoothing pour Validation et Test, alors que
la loss d'entraînement utilise un label smoothing de 0,1 : elle n'est donc pas
directement comparable à la courbe de perte d'entraînement.

![Test vs strict](figures/fig_test_vs_strict.png)

### 6.1 Comparaison avec Image-only

{comparison_table}

La comparaison porte sur le **même Test interne** de 1 329 images. Le modèle
texte seul ne dispose que des descriptions ; il ne voit jamais l'image.

Le modèle Text-only dépasse nettement Image-only sur ce Test. Une partie de cet
avantage est toutefois associée aux formulations déjà rencontrées : sur le
sous-ensemble strict, le F1 macro revient à {_pct(strict['f1_macro'])}, soit
{strict_f1_pct - test_f1_pct:+.2f} points par rapport au Test complet.

### 6.2 Analyse secondaire sur les 373 images strictes

Le sous-ensemble strict contient **{int(strict['n'])} images** et
**{int(metrics['strict_subset']['n_classes'])} classes**. Il exclut toute image
du Test ayant au moins une description dont le texte exact existe dans Train
avec le même label.

| Indicateur | Test complet | Sous-ensemble strict |
|---|---:|---:|
| Images | {int(full['n'])} | {int(strict['n'])} |
| Accuracy | {_pct(full['accuracy'])} | {_pct(strict['accuracy'])} |
| Precision macro | {_pct(full.get('precision_macro'))} | {_pct(strict.get('precision_macro'))} |
| Recall macro | {_pct(full.get('recall_macro'))} | {_pct(strict.get('recall_macro'))} |
| F1 macro | {_pct(full['f1_macro'])} | {_pct(strict['f1_macro'])} |
| F1 weighted | {_pct(full['f1_weighted'])} | {_pct(strict['f1_weighted'])} |
| Top-3 | {_pct(full.get('top3_accuracy'))} | {_pct(strict.get('top3_accuracy'))} |
| Top-5 | {_pct(full.get('top5_accuracy'))} | {_pct(strict.get('top5_accuracy'))} |

Une baisse sur ce sous-ensemble est attendue : elle mesure la part de
performance associée à des formulations déjà vues, sans modifier les splits.
Elle est plus marquée sur le F1 macro que sur l'accuracy, car le F1 macro
moyenne les 142 classes du sous-ensemble, dont certaines n'ont que quelques
images et sont donc très sensibles aux erreurs individuelles.

### 6.3 Écart Validation → Test

| Indicateur | Validation | Test complet | Écart |
|---|---:|---:|---:|
| Accuracy | {val_acc_pct:.2f} % | {test_acc_pct:.2f} % | {test_acc_pct - val_acc_pct:+.2f} pts |
| F1 macro | {val_f1_pct:.2f} % | {test_f1_pct:.2f} % | {test_f1_pct - val_f1_pct:+.2f} pts |
| Top-5 | {val_top5_pct:.2f} % | {test_top5_pct:.2f} % | {test_top5_pct - val_top5_pct:+.2f} pts |

L'écart Validation → Test reste faible : **{test_f1_pct - val_f1_pct:+.2f} point
de F1 macro** et **{test_acc_pct - val_acc_pct:+.2f} point d'accuracy**. Il
n'indique pas de sur-ajustement marqué à la Validation ni de fuite via la
sélection. La baisse est beaucoup plus nette sur le sous-ensemble strict :
**{strict_f1_pct - test_f1_pct:+.2f} points** de F1 macro et
**{strict_acc_pct - test_acc_pct:+.2f} points** d'accuracy par rapport au Test
complet. Cela suggère qu'une partie des performances provient de formulations
exactement déjà vues dans Train, sans que cela constitue une fuite d'image.

---

## 7. Erreurs et confusions

![Matrice de confusion](figures/fig_confusion_matrix.png)

![Principales confusions](figures/fig_top_confusions.png)

![F1 par espèce](figures/fig_per_class_f1.png)

Les confusions les plus fréquentes sont disponibles dans
`top_confused_pairs.csv`. Les espèces proches partageant les mêmes couleurs
(`black`, `white`, `brown`) et les mêmes parties du corps (`wings`, `belly`,
`beak`) sont les plus vulnérables.

{confusion_table}

Les cinq espèces les plus difficiles avec un support d'au moins 5 images sont :

{hardest_table}

Quatre espèces obtiennent un F1 nul sur le Test. Le tableau suivant indique
leur confusion dominante :

{zero_table}

---

## 8. Limites

1. **Répétitions de descriptions** : 72 % des images de Test ont au moins une
   correspondance exacte de même espèce dans Train. Le sous-ensemble strict
   quantifie cette dépendance, mais ne remplace pas le Test complet.
2. **GloVe non documenté** : l'origine exacte du corpus GloVe fourni n'est pas
   connue. Les embeddings sont traités comme une ressource externe figée.
3. **Descriptions génériques** : les textes très courts ou partagés par de
   nombreuses espèces apportent peu d'information discriminante.
4. **Doublons internes** : 1 182 images ont moins de 10 descriptions
   distinctes ; la moyenne TF-IDF peut surpondérer une formulation répétée.
5. **Capacité du modèle** : E4 reste volontairement compact pour un CPU avec
   environ 1 à 2 Go de RAM disponible ; un Transformer pré-entraîné n'a pas été
   utilisé.
6. **LinearSVC** : les scores utilisés pour le Top-3/Top-5 et la confiance sont
   une softmax non calibrée des `decision_function`, pas des probabilités
   calibrées.
7. **Comparabilité des pertes** : la Loss CE rapportée pour Validation et Test
   est calculée sans label smoothing, alors que la loss d'entraînement utilise
   un label smoothing de 0,1. Seules les métriques de classification sont
   directement comparables entre les splits.
8. **Taille du sous-ensemble strict** : 373 images et 142 classes, avec
   seulement 2 à 3 images par classe pour certaines espèces. Le F1 macro y est
   donc plus instable que sur le Test complet.

---

## 9. Conclusion

Le modèle texte seul atteint **{_pct(full['f1_macro'])} de F1 macro** et
**{_pct(full['accuracy'])} d'accuracy** sur le Test interne. L'écart avec la
Validation reste faible ({test_f1_pct - val_f1_pct:+.2f} point de F1 macro),
mais la performance descend à **{_pct(strict['f1_macro'])}** sur les 373 images
sans correspondance textuelle exacte de même espèce. Cette analyse quantifie la
part de l'avantage textuel liée aux formulations déjà vues, sans modifier les
splits ni la sélection. La comparaison avec Image-only permet de mesurer
l'apport respectif des deux modalités avant la fusion multimodale.

Le protocole est reproductible : splits figés, TF-IDF appris sur Train, GloVe
figés, sélection sur Validation, Test évalué une seule fois. Les artefacts
d'Image-only sont restés strictement inchangés.

---

## 10. Fichiers produits

- `metrics.json`, `metrics_table.csv`
- `classification_report.csv`, `confusion_matrix.csv`,
  `confusion_matrix_normalized.csv`, `top_confused_pairs.csv`
- `predictions_test.csv`
- `strict_subset_metrics.json`, `strict_subset_predictions.csv`,
  `strict_subset_classification_report.csv`,
  `strict_subset_confusion_matrix.csv`
- `test_evaluated.json`
- `figures/`
- `notebooks/04_text_only.ipynb`
"""

    config.REPORT_MD.write_text(report, encoding="utf-8")
    summary = {
        "timestamp": now_string(),
        "selected_experiment": metrics["selected_experiment"],
        "display_name": metrics["display_name"],
        "validation_f1_macro": float(selection["selected_val_f1_macro"]),
        "test": full,
        "strict_subset": {
            "n": int(strict["n"]),
            "n_classes": int(metrics["strict_subset"]["n_classes"]),
            "metrics": strict,
        },
        "image_only_comparison": (
            {
                "accuracy": float(image_only["metrics"]["accuracy"]),
                "f1_macro": float(image_only["metrics"]["f1_macro"]),
                "top5_accuracy": float(image_only["metrics"].get("top5_accuracy", float("nan"))),
            }
            if image_only is not None
            else None
        ),
        "test_used_for_selection": False,
    }
    write_json(config.SUMMARY_JSON, summary)
    print(f"Rapport écrit : {config.REPORT_MD}")
    print(f"Figures : {config.FIGURE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
