"""Génère le notebook explicatif `04_text_only.ipynb` (sans entraînement)."""

from __future__ import annotations

import nbformat as nbf

from . import config
from .utils import ensure_directories


def _cells() -> list:
    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Phase 3 — Modèle Text-only

Ce notebook lit les artefacts produits par les expériences **E1–E4**. Il
n'entraîne aucun modèle et n'utilise jamais le Test pour sélectionner.

Le modèle texte exploite uniquement les **10 descriptions** de chaque image,
le TF-IDF appris sur le Train et les embeddings GloVe fournis."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
REPORT = ROOT / "data" / "reports" / "03_model_training" / "text_only"
MODEL = ROOT / "models" / "phase3" / "text_only"
SPLITS = ROOT / "data" / "processed" / "splits"
print("Racine :", ROOT)
print("Rapport :", REPORT, REPORT.exists())
print("Modèle :", MODEL, MODEL.exists())"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Données et splits

Les splits sont ceux de la Phase 2 : 6 197 / 1 328 / 1 329 images.
Chaque image possède exactement 10 descriptions, et les 10 restent dans le
même split."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """rows = []
for split in ("train", "val", "test"):
    images = pd.read_csv(SPLITS / f"{split}_images.csv")
    captions = pd.read_csv(SPLITS / f"{split}_captions.csv")
    rows.append({
        "split": split,
        "images": len(images),
        "captions": len(captions),
        "classes": images["label"].nunique(),
        "captions_per_image_min": captions.groupby("image_id").size().min(),
        "captions_per_image_max": captions.groupby("image_id").size().max(),
    })
pd.DataFrame(rows)"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """captions = pd.read_csv(SPLITS / "train_captions.csv")
example_ids = captions["image_id"].drop_duplicates().head(2).tolist()
for image_id in example_ids:
    subset = captions[captions["image_id"] == image_id]
    print(f"Image {image_id} — {subset['species_name'].iloc[0]}")
    for row in subset.sort_values("caption_index").itertuples():
        print(f"  {row.caption_index}: {row.description_original}")
    print()"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Audit des répétitions Train → Test

Les répétitions de formulations sont quantifiées, sans modifier les splits.
Le sous-ensemble strict sert uniquement d'analyse de robustesse."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.phase3_text.data import compute_duplicate_audit
train_caps = pd.read_csv(SPLITS / "train_captions.csv")
test_caps = pd.read_csv(SPLITS / "test_captions.csv")
audit = compute_duplicate_audit(train_caps, test_caps)
{k: v for k, v in audit.items() if k not in ("strict_image_ids", "strict_labels")}"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Représentations textuelles

Le TF-IDF a été ajusté sur le Train uniquement. GloVe fournit des séquences
de 32 tokens et des moyennes par image."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """text_dir = ROOT / "data" / "processed" / "text"
tfidf_cfg = json.loads((text_dir / "tfidf_config.json").read_text(encoding="utf-8"))
glove_cfg = json.loads((text_dir / "glove_config.json").read_text(encoding="utf-8"))
print("TF-IDF :", tfidf_cfg["vocabulary_size"], "termes | fit :", tfidf_cfg["fit_split"])
print("GloVe  :", glove_cfg["max_len"], "tokens | couverture :", glove_cfg["coverage_at_max_len_pct"], "%")
pd.DataFrame(tfidf_cfg["top_terms"]).head(12)"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Architectures

| ID | Modèle |
|---|---|
| E1 | TF-IDF image + LinearSVC (C choisi sur Validation) |
| E2 | TF-IDF image + MLP 15 073 → 256 → 150 |
| E3 | Moyenne GloVe + MLP 50 → 256 → 150 |
| E4 | 10 séquences GloVe + TextCNN + attention |

Pour E4, le Global Max Pooling masque les positions PAD : seules les fenêtres
de convolution entièrement valides participent au maximum."""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell("""## 5. Résultats de Validation""")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """experiments_path = REPORT / "experiments.csv"
if experiments_path.exists():
    experiments = pd.read_csv(experiments_path)
    display(experiments)
else:
    print("experiments.csv absent : lancer les entraînements E1–E4.")"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """for name in ("fig_val_comparison.png", "fig_training_curves.png"):
    path = REPORT / "figures" / name
    if path.exists():
        display(Image(filename=str(path)))"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell("""## 6. Résultats du Test interne (évaluation unique)""")
    )
    cells.append(
        nbf.v4.new_code_cell(
            """metrics_path = REPORT / "metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    display(pd.DataFrame([
        {"split": "validation", **metrics["selection"]["selected_val_metrics"]},
        {"split": "test_internal", **metrics["metrics"]},
        {"split": "strict_subset", **metrics["strict_subset"]["metrics"]},
    ]))
    print("Modèle :", metrics["selected_experiment"], metrics["display_name"])
else:
    print("metrics.json absent : évaluation non encore réalisée.")"""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """for name in ("fig_test_vs_strict.png", "fig_confusion_matrix.png",
             "fig_top_confusions.png", "fig_per_class_f1.png"):
    path = REPORT / "figures" / name
    if path.exists():
        display(Image(filename=str(path)))"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Prédictions et sous-ensemble strict

`predictions_test.csv` contient une ligne par image, avec la classe vraie,
la classe prédite et l'indicateur `strict_subset`."""
        )
    )
    cells.append(
        nbf.v4.new_code_cell(
            """pred_path = REPORT / "predictions_test.csv"
if pred_path.exists():
    predictions = pd.read_csv(pred_path)
    display(predictions.head(10))
    print("Images strictes :", int(predictions["strict_subset"].sum()))
    print("Accuracy Test :", predictions["correct"].mean())
    print("Accuracy strict :", predictions.loc[predictions["strict_subset"], "correct"].mean())
else:
    print("predictions_test.csv absent.")"""
        )
    )
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. Limites et conclusion

- 72 % des images de Test ont au moins une description dont le texte exact
  existe dans Train avec le même label ; l'analyse stricte quantifie cette
  dépendance.
- Les embeddings GloVe sont une ressource externe non documentée.
- Les descriptions génériques et les doublons internes limitent la
  discrimination entre espèces proches.
- Le Test interne n'a été évalué qu'une fois, après sélection sur Validation.
- Les artefacts Image-only sont restés inchangés."""
        )
    )
    return cells


def main() -> int:
    ensure_directories(config.NOTEBOOK_PATH.parent)
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = _cells()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    nbf.write(notebook, config.NOTEBOOK_PATH)
    print(f"Notebook écrit : {config.NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
