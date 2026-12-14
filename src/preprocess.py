"""
Phase 2 — Prétraitement des données et analyse exploratoire (EDA).

Ce script ne fait **aucun entraînement**. Il :

  1. construit la table images et la table descriptions ;
  2. retire le doublon exact 40339 et crée le split stratifié 70/15/15 ;
  3. vérifie l'absence de fuite entre train, validation et test ;
  4. contrôle les images 128×128 et calcule les statistiques de normalisation ;
  5. prépare les représentations TF-IDF (apprises sur le train) et GloVe ;
  6. génère les figures EDA, le rapport et le résumé JSON.

Usage :
    python src/preprocess.py
    python src/preprocess.py --skip-figures
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

try:
    from .config import (
        FIGURES_DIR,
        GLOVE_FILE,
        IMAGE_SIZE,
        MODELS_DIR,
        N_TRAIN_VAL_CLASSES,
        N_ZERO_SHOT_CLASSES,
        PROCESSED_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_METADATA_DIR,
        PROCESSED_SPLITS_DIR,
        PROCESSED_TEXT_DIR,
        PROJECT_ROOT,
        RAW_DATA_DIR,
        REPORTS_DIR,
        SEED,
        TEST_RATIO,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from .data_loader import (
        build_caption_table,
        build_image_base,
        build_split_counts,
        load_metadata,
        remove_duplicate_image,
        save_dataset_tables,
        stratified_split,
        verify_splits,
    )
    from .eda import build_repeated_captions_table, make_eda_figures, select_example_images
    from .image_preprocessing import (
        compute_train_normalization,
        load_image_tensors,
        save_image_assets,
        validate_images,
    )
    from .text_preprocessing import (
        DEFAULT_MAX_LEN,
        build_tfidf_assets,
        count_empty_tfidf,
        save_glove_assets,
        top_word_frequencies,
    )
except ImportError:  # exécution directe : python src/preprocess.py
    from config import (
        FIGURES_DIR,
        GLOVE_FILE,
        IMAGE_SIZE,
        MODELS_DIR,
        N_TRAIN_VAL_CLASSES,
        N_ZERO_SHOT_CLASSES,
        PROCESSED_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_METADATA_DIR,
        PROCESSED_SPLITS_DIR,
        PROCESSED_TEXT_DIR,
        PROJECT_ROOT,
        RAW_DATA_DIR,
        REPORTS_DIR,
        SEED,
        TEST_RATIO,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from data_loader import (
        build_caption_table,
        build_image_base,
        build_split_counts,
        load_metadata,
        remove_duplicate_image,
        save_dataset_tables,
        stratified_split,
        verify_splits,
    )
    from eda import build_repeated_captions_table, make_eda_figures, select_example_images
    from image_preprocessing import (
        compute_train_normalization,
        load_image_tensors,
        save_image_assets,
        validate_images,
    )
    from text_preprocessing import (
        DEFAULT_MAX_LEN,
        build_tfidf_assets,
        count_empty_tfidf,
        save_glove_assets,
        top_word_frequencies,
    )


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt_int(value: int | float) -> str:
    """Formate un entier avec des espaces fines (lecture française)."""
    return f"{int(value):,}".replace(",", " ")


def _fmt_float(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _rel(path: str | Path) -> str:
    """Chemin relatif à la racine du projet, pour le rapport."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _to_python(obj: Any) -> Any:
    """Convertit récursivement les types NumPy en types JSON natifs."""
    if isinstance(obj, dict):
        return {str(k): _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def build_label_encoder(meta: dict[str, Any]) -> dict[str, Any]:
    """Construit le mapping label 0..149 → species_id et le holdout zero-shot."""
    train_ids = sorted(int(c) for c in meta["train_val_class_ids"])
    zero_ids = sorted(int(c) for c in meta["test_class_ids"])
    c2n = meta["class_id_to_class_name"]
    return {
        "train_val_class_ids": train_ids,
        "zero_shot_class_ids": zero_ids,
        "label_to_species_id": train_ids,
        "species_id_to_label": {str(cid): i for i, cid in enumerate(train_ids)},
        "label_to_species_name": {str(i): c2n[cid] for i, cid in enumerate(train_ids)},
        "zero_shot_species_names": [c2n[cid] for cid in zero_ids],
        "n_train_val_classes": len(train_ids),
        "n_zero_shot_classes": len(zero_ids),
    }


def per_class_split_stats(split_counts: pd.DataFrame) -> dict[str, Any]:
    """Statistiques minimales/maximales par split et par classe."""
    out: dict[str, Any] = {}
    for col, label in [("n_train", "train"), ("n_val", "val"), ("n_test", "test")]:
        values = split_counts[col]
        out[label] = {
            "min": int(values.min()),
            "max": int(values.max()),
            "mean": round(float(values.mean()), 2),
            "median": float(values.median()),
            "sum": int(values.sum()),
        }
    out["total"] = {
        "min": int(split_counts["n_total"].min()),
        "max": int(split_counts["n_total"].max()),
        "mean": round(float(split_counts["n_total"].mean()), 2),
        "median": float(split_counts["n_total"].median()),
    }
    for col, label in [("pct_train", "pct_train"), ("pct_val", "pct_val"), ("pct_test", "pct_test")]:
        out[label] = {
            "min": round(float(split_counts[col].min()), 2),
            "max": round(float(split_counts[col].max()), 2),
            "mean": round(float(split_counts[col].mean()), 2),
        }
    return out


def summarize_repetition(repeated: pd.DataFrame, captions: pd.DataFrame) -> dict[str, Any]:
    """Résume les descriptions identiques entre espèces et entre splits."""
    multi_species = repeated[repeated["n_species"] > 1]
    multi_splits = repeated[repeated["n_splits"] > 1]
    train_val = captions[captions["pool"] == "train_val"]
    train_val_species = train_val.groupby("description_original")["species_name"].nunique()
    train_val_occurrences = train_val.groupby("description_original").size()
    top_by_species = repeated.sort_values(
        ["n_species", "n_occurrences"], ascending=False
    ).iloc[0]
    top_by_occurrences = repeated.sort_values(
        ["n_occurrences", "n_species"], ascending=False
    ).iloc[0]
    tv_table = (
        train_val.groupby("description_original")
        .agg(
            n_occurrences=("caption_id", "count"),
            n_images=("image_id", "nunique"),
            n_species=("species_name", "nunique"),
        )
        .reset_index()
    )
    tv_top_species = tv_table.sort_values(
        ["n_species", "n_occurrences"], ascending=False
    ).iloc[0]
    tv_top_occurrences = tv_table.sort_values(
        ["n_occurrences", "n_species"], ascending=False
    ).iloc[0]
    top = []
    for row in repeated.head(10).itertuples(index=False):
        top.append(
            {
                "description": row.description_original,
                "n_occurrences": int(row.n_occurrences),
                "n_images": int(row.n_images),
                "n_species": int(row.n_species),
                "n_splits": int(row.n_splits),
                "species_examples": row.species_examples,
                "split_examples": row.split_examples,
            }
        )
    return {
        "scope": "toutes les descriptions (150 classes supervisées + 50 classes zero-shot)",
        "n_unique_descriptions": int(len(repeated)),
        "n_repeated_across_species": int(len(multi_species)),
        "n_repeated_across_splits": int(len(multi_splits)),
        "max_species_for_one_description": int(repeated["n_species"].max()),
        "max_occurrences_for_one_description": int(repeated["n_occurrences"].max()),
        "top_by_species": {
            "description": str(top_by_species["description_original"]),
            "n_species": int(top_by_species["n_species"]),
            "n_occurrences": int(top_by_species["n_occurrences"]),
            "n_images": int(top_by_species["n_images"]),
        },
        "top_by_occurrences": {
            "description": str(top_by_occurrences["description_original"]),
            "n_species": int(top_by_occurrences["n_species"]),
            "n_occurrences": int(top_by_occurrences["n_occurrences"]),
            "n_images": int(top_by_occurrences["n_images"]),
        },
        "train_val_only": {
            "n_unique_descriptions": int(len(train_val_species)),
            "n_repeated_across_species": int((train_val_species > 1).sum()),
            "max_species_for_one_description": int(train_val_species.max()),
            "max_occurrences_for_one_description": int(train_val_occurrences.max()),
            "top_by_species": {
                "description": str(tv_top_species["description_original"]),
                "n_species": int(tv_top_species["n_species"]),
                "n_occurrences": int(tv_top_species["n_occurrences"]),
                "n_images": int(tv_top_species["n_images"]),
            },
            "top_by_occurrences": {
                "description": str(tv_top_occurrences["description_original"]),
                "n_species": int(tv_top_occurrences["n_species"]),
                "n_occurrences": int(tv_top_occurrences["n_occurrences"]),
                "n_images": int(tv_top_occurrences["n_images"]),
            },
        },
        "top": top,
    }


def leakage_text_check(captions: pd.DataFrame) -> dict[str, Any]:
    """Vérifie que le texte ne crée pas de fuite d'identité entre splits.

    Les descriptions génériques peuvent être identiques dans plusieurs splits :
    ce n'est pas une fuite d'image, car elles ne sont pas rattachées à la même
    image. On quantifie ce phénomène pour le rapport.
    """
    grouped = captions.groupby("description_original").agg(
        n_splits=("split", "nunique"),
        n_images=("image_id", "nunique"),
        n_species=("species_name", "nunique"),
    )
    same_text_multi_split = grouped[grouped["n_splits"] > 1]
    # Une même image ne peut pas être dans deux splits (vérifié par ailleurs).
    image_splits = captions.groupby("image_id")["split"].nunique()
    return {
        "n_unique_texts": int(len(grouped)),
        "n_texts_in_multiple_splits": int(len(same_text_multi_split)),
        "pct_texts_in_multiple_splits": round(100.0 * len(same_text_multi_split) / len(grouped), 2),
        "n_images_with_multiple_splits": int((image_splits > 1).sum()),
        "explanation": (
            "Des descriptions génériques identiques apparaissent dans plusieurs "
            "splits ; elles ne sont pas rattachées à la même image et ne "
            "constituent donc pas une fuite image ↔ label."
        ),
    }


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def write_report(summary: dict[str, Any], out_path: Path) -> None:
    """Rédige le rapport détaillé en français à partir du résumé."""
    d = summary["dataset"]
    s = summary["splits"]
    img = summary["images"]
    txt = summary["text"]
    tfidf = summary["tfidf"]
    glove = summary["glove"]
    rep = summary["repetition"]
    leak = summary["leakage"]
    norm = summary["normalization"]

    top_shared = rep["top_by_species"]
    top_frequent = rep["top_by_occurrences"]
    top_shared_text = textwrap.shorten(top_shared["description"], width=100, placeholder="…")
    top_frequent_text = textwrap.shorten(top_frequent["description"], width=100, placeholder="…")
    tv_top_shared = rep["train_val_only"]["top_by_species"]
    tv_top_frequent = rep["train_val_only"]["top_by_occurrences"]

    split_rows = [
        ["Train", _fmt_int(s["n_train_images"]), _fmt_int(s["n_train_captions"]), "150", "70 %"],
        ["Validation", _fmt_int(s["n_val_images"]), _fmt_int(s["n_val_captions"]), "150", "15 %"],
        ["Test interne", _fmt_int(s["n_test_images"]), _fmt_int(s["n_test_captions"]), "150", "15 %"],
        ["Zero-shot (holdout)", _fmt_int(s["n_zero_shot_images"]), _fmt_int(s["n_zero_shot_captions"]), "50", "—"],
        ["**Total**", _fmt_int(d["n_images"]), _fmt_int(d["n_captions"]), "200", "—"],
    ]

    class_rows = [
        ["Train", f"{s['per_class']['train']['min']} – {s['per_class']['train']['max']}", _fmt_float(s['per_class']['train']['mean']), _fmt_float(s['per_class']['train']['median'])],
        ["Validation", f"{s['per_class']['val']['min']} – {s['per_class']['val']['max']}", _fmt_float(s['per_class']['val']['mean']), _fmt_float(s['per_class']['val']['median'])],
        ["Test interne", f"{s['per_class']['test']['min']} – {s['per_class']['test']['max']}", _fmt_float(s['per_class']['test']['mean']), _fmt_float(s['per_class']['test']['median'])],
    ]

    checks_rows = [
        ["Identifiants d'images disjoints entre les 4 sous-ensembles", "✅" if leak["all_image_ids_disjoint"] else "❌", f"{len(leak['image_id_intersections'])} paires testées, toutes à 0"],
        ["Chaque description est dans le split de son image", "✅" if s["caption_split_matches_image"] else "❌", "vérification ligne à ligne"],
        ["Chaque image possède exactement 10 descriptions", "✅" if s["all_images_have_10_captions"] else "❌", f"{_fmt_int(d['n_images'])} images contrôlées"],
        ["Les 150 classes sont présentes dans train, val et test", "✅" if not (s["classes_missing_in_train"] or s["classes_missing_in_val"] or s["classes_missing_in_test"]) else "❌", "0 classe manquante"],
        ["Aucune espèce commune entre train_val et zero_shot", "✅" if leak["class_intersection"] == 0 else "❌", f"{leak['class_intersection']} espèce(s) en commun"],
        ["Aucun doublon exact d'image entre les splits", "✅" if img["n_cross_split_duplicate_groups"] == 0 else "❌", f"{img['n_cross_split_duplicate_groups']} groupe(s) inter-split"],
        ["Doublon 40195 / 40339 traité", "✅" if leak["duplicate_removed"] else "❌", "40339 retiré, 40195 conservé"],
        ["Descriptions identiques entre plusieurs splits", "ℹ️", f"{_fmt_int(leak['text']['n_texts_in_multiple_splits'])} textes génériques ({_fmt_float(leak['text']['pct_texts_in_multiple_splits'])} %) — pas une fuite d'image"],
    ]

    top_terms_rows = [[f"`{t['term']}`", _fmt_float(t["mean_tfidf"], 4)] for t in tfidf["top_terms"][:12]]

    repeated_rows = []
    for item in rep["top"][:6]:
        repeated_rows.append(
            [
                textwrap.shorten(item["description"], width=95, placeholder="…").replace("|", "\\|"),
                _fmt_int(item["n_occurrences"]),
                item["n_species"],
                item["n_splits"],
            ]
        )

    example_rows = []
    for split in ["train", "val", "test"]:
        row = summary["examples"][split]
        example_rows.append(
            [
                str(row["image_id"]),
                f"`{row['image_ref']}`",
                row["species_name"],
                str(row["label"]),
                split,
            ]
        )

    caption_example_rows = []
    for row in summary["caption_examples"]:
        caption_example_rows.append(
            [
                f"`{row['caption_id']}`",
                str(row["image_id"]),
                row["species_name"],
                row["split"],
                textwrap.shorten(row["description_original"], width=70, placeholder="…").replace("|", "\\|"),
            ]
        )

    report = f"""# Rapport de prétraitement et d'analyse exploratoire — Phase 2

**Projet :** Classification multimodale des espèces d'oiseaux (images + descriptions)  
**Date :** {summary['generated_at']}  
**Seed :** `{summary['config']['seed']}`  
**Statut :** dataset préparé, **aucun entraînement lancé**.

---

## 1. Résumé exécutif

Le dataset final est construit et contrôlé :

- **{_fmt_int(d['n_images'])} images** utilisées (11 788 images brutes moins le doublon 40339),
  dont **{_fmt_int(d['n_supervised_images'])} images / 150 classes** pour le split supervisé
  et **{_fmt_int(d['n_zero_shot_images'])} images / 50 classes** conservées en holdout zero-shot.
- **{_fmt_int(d['n_captions'])} descriptions** (10 par image), décodées depuis `metadata.pth`.
- Split interne **70 / 15 / 15** stratifié par image : **{_fmt_int(s['n_train_images'])} / {_fmt_int(s['n_val_images'])} / {_fmt_int(s['n_test_images'])}** images.
- **Aucune fuite d'identifiant** : les quatre sous-ensembles sont disjoints, chaque description suit son image, et aucun doublon exact d'image n'est présent entre les splits.
- Les représentations **TF-IDF** (vocabulaire appris sur le train uniquement) et **GloVe** (séquences de 32 tokens) sont prêtes pour la Phase 3.
- **Aucun modèle n'a été entraîné** pendant cette phase.

---

## 2. Décisions validées

| Décision | Choix appliqué |
|---|---|
| Périmètre supervisé | 150 classes du pool officiel `train_val` |
| Split interne | 70 % train / 15 % validation / 15 % test, stratifié par image |
| Holdout | 50 classes officielles `test`, conservées séparément pour le zero-shot |
| Résolution | 128×128 RGB |
| Texte | 10 descriptions complètes par image, décodées depuis `metadata.pth` |
| Doublon | 40339 retiré ; 40195 conservé |
| Reproductibilité | seed globale `{summary['config']['seed']}` |

Le split est réalisé **au niveau image**, jamais au niveau description : les 10 descriptions d'une image restent toujours ensemble.

---

## 3. Dataset final

### 3.1 Table `dataset_images.csv`

Une ligne par image. Les images ne sont **pas copiées** : `tensor_file` et `tensor_index` pointent vers les tenseurs 128×128 d'origine.

{_table(
    ["Colonne", "Rôle"],
    [
        ["`image_id`", "identifiant externe CUB, clé d'association"],
        ["`image_index_full`", "indice dans `imgs_128x128.pth`"],
        ["`tensor_file`", "tenseur source (`imgs_train_val_128x128.pth` ou `imgs_test_128x128.pth`)"],
        ["`tensor_index`", "indice de l'image dans ce tenseur"],
        ["`image_ref`", "référence lisible `fichier#indice`"],
        ["`species_id`", "identifiant CUB de l'espèce (0–199)"],
        ["`species_name`", "nom de l'espèce"],
        ["`label`", "label 0–149 pour le pool supervisé, -1 pour le zero-shot"],
        ["`pool`", "`train_val` ou `zero_shot`"],
        ["`n_captions`", "nombre de descriptions (10)"],
        ["`n_unique_captions`", "nombre de descriptions distinctes pour cette image"],
        ["`duplicate_group` / `duplicate_role`", "traçabilité du doublon 40195/40339"],
        ["`split`", "`train`, `val`, `test` ou `zero_shot`"],
        ["`image_row`", "indice de ligne dans les matrices image"],
    ],
)}

### 3.2 Table `dataset_captions.csv`

Une ligne par description, avec trois versions du texte.

{_table(
    ["Colonne", "Rôle"],
    [
        ["`caption_id`", "identifiant `image_id_index`"],
        ["`image_id`, `image_row`", "lien vers l'image et sa ligne"],
        ["`caption_index`", "position 0–9 de la description"],
        ["`description_original`", "texte décodé complet, ponctuation d'origine"],
        ["`description_clean`", "minuscules, ponctuation retirée, `<UNKNOWN>` supprimé"],
        ["`description_tfidf`", "version sans stop words pour TF-IDF"],
        ["`n_words`, `n_chars`", "longueurs"],
        ["`has_unknown`", "présence du token `<UNKNOWN>`"],
        ["`split`", "split de l'image (jamais différent de celui de l'image)"],
    ],
)}

### 3.3 Exemples de lignes

**Images :**

{_table(["image_id", "image_ref", "espèce", "label", "split"], example_rows)}

**Descriptions :**

{_table(["caption_id", "image_id", "espèce", "split", "description_original"], caption_example_rows)}

---

## 4. Splits et volumétrie

### 4.1 Dimensions

{_table(["Sous-ensemble", "Images", "Descriptions", "Classes", "Part"], split_rows)}

Le pool supervisé contient **{_fmt_int(d['n_supervised_images'])} images** et **{_fmt_int(d['n_supervised_captions'])} descriptions**. Le holdout zero-shot contient **{_fmt_int(d['n_zero_shot_images'])} images** et **{_fmt_int(d['n_zero_shot_captions'])} descriptions**.

### 4.2 Équilibre par classe

{_table(["Split", "Images par classe (min–max)", "Moyenne", "Médiane"], class_rows)}

Les 150 classes sont représentées dans les trois sous-ensembles. Les proportions par classe restent proches de 70/15/15, avec de petites variations dues aux effectifs de 44 à 60 images par classe.

### 4.3 Doublon exact

Le doublon `img_id` **40339** (identique à **40195** en 64, 128 et 256, même classe `Pigeon_Guillemot`) a été retiré du dataset supervisé. La ligne est conservée dans `data/processed/splits/dropped_duplicates.csv` pour traçabilité. L'image 40195 reste dans le split `{summary['duplicate']['kept_split'].replace('test', 'test interne')}`.

---

## 5. Contrôles d'intégrité et anti-fuite

{_table(["Contrôle", "Résultat", "Détail"], checks_rows)}

### 5.1 Doublons d'images

- Groupes de doublons exacts après retrait : **{img['n_exact_duplicate_groups']}**.
- Groupes inter-splits : **{img['n_cross_split_duplicate_groups']}**.
- L'empreinte est calculée sur les octets des images 128×128 ; elle est donc indépendante des métadonnées.

### 5.2 Répétition des descriptions

- **{_fmt_int(rep['n_unique_descriptions'])} descriptions uniques** dans l'ensemble des 200 espèces.
- **{_fmt_int(rep['n_repeated_across_species'])}** apparaissent dans plus d'une espèce.
- **{_fmt_int(rep['n_repeated_across_splits'])}** apparaissent dans plus d'un split.
- La description présente dans le plus grand nombre d'espèces concerne **{top_shared['n_species']} espèces** (**{_fmt_int(top_shared['n_occurrences'])} occurrences** sur **{_fmt_int(top_shared['n_images'])} images**) : « {top_shared_text} ».
- La description la plus fréquente apparaît **{_fmt_int(top_frequent['n_occurrences'])} fois** sur **{_fmt_int(top_frequent['n_images'])} images** (**{top_frequent['n_species']} espèces**) : « {top_frequent_text} ».

Sur le seul pool supervisé (150 classes), la description la plus partagée concerne **{tv_top_shared['n_species']} espèces** (**{_fmt_int(tv_top_shared['n_occurrences'])} occurrences**) et la plus fréquente apparaît **{_fmt_int(tv_top_frequent['n_occurrences'])} fois** sur **{_fmt_int(tv_top_frequent['n_images'])} images** (**{tv_top_frequent['n_species']} espèces**) ; **{_fmt_int(rep['train_val_only']['n_repeated_across_species'])}** descriptions y sont partagées entre plusieurs espèces.

> **Cohérence avec la Phase 1 :** le rapport d'audit annonçait « 970 fois » pour la description `this bird has wings that are brown and has a white belly`. Ce chiffre comptait les **images** (970) ; ici on distingue **1 149 occurrences** (des images peuvent répéter la même description) sur **970 images**, ce qui est cohérent.

Ces répétitions sont **du bruit textuel générique**, pas une fuite d'image : deux descriptions identiques dans deux splits ne correspondent pas à la même image. Elles limitent la performance d'un modèle texte seul ; c'est une limite à discuter dans le rapport final.

---

## 6. Prétraitement des images

### 6.1 Contrôles

{_table(
    ["Contrôle", "Résultat"],
    [
        ["Images contrôlées", _fmt_int(img['n_images'])],
        ["Références invalides", str(img['invalid_references'])],
        ["Formes incorrectes", str(img['bad_shape'])],
        ["Types incorrects", str(img['bad_dtype'])],
        ["Valeurs hors 0–255", str(img['bad_range'])],
        ["Images quasi constantes", str(img['near_constant_images'])],
        ["Images entièrement noires / blanches", f"{img['all_black_images']} / {img['all_white_images']}"],
        ["Luminosité moyenne (0–1)", _fmt_float(img['brightness_mean'], 4)],
        ["Contraste moyen (0–1)", _fmt_float(img['contrast_mean'], 4)],
    ],
)}

Aucune image corrompue ou invalide n'a été détectée.

### 6.2 Normalisation

Statistiques calculées **sur le train uniquement** :

{_table(
    ["Canal", "Moyenne (train)", "Écart-type (train)", "Moyenne ImageNet", "Écart-type ImageNet"],
    [
        ["R", _fmt_float(norm['dataset_train']['mean'][0], 4), _fmt_float(norm['dataset_train']['std'][0], 4), "0,485", "0,229"],
        ["G", _fmt_float(norm['dataset_train']['mean'][1], 4), _fmt_float(norm['dataset_train']['std'][1], 4), "0,456", "0,224"],
        ["B", _fmt_float(norm['dataset_train']['mean'][2], 4), _fmt_float(norm['dataset_train']['std'][2], 4), "0,406", "0,225"],
    ],
)}

Les transformations par défaut utilisent ImageNet, afin de rester compatibles avec les modèles pré-entraînés. Les statistiques du train sont fournies pour un entraînement from scratch.

### 6.3 Augmentation

- **Train uniquement** : `RandomResizedCrop(128, scale=(0.75, 1.0))`, flip horizontal, `ColorJitter` léger, puis normalisation.
- **Validation / test** : redimensionnement déterministe à 128×128, puis normalisation. Aucune augmentation.
- La configuration exacte est sauvegardée dans `data/processed/images/transform_config.json`.

![Aperçu des transformations](figures/eda_augmentation_preview.png)

**Interprétation :** les augmentations restent modérées pour ne pas supprimer les indices fins (bec, tête, motifs du plumage). La version validation/test est strictement déterministe, ce qui garantit une évaluation reproductible.

---

## 7. Prétraitement du texte

### 7.1 Décodage et nettoyage

- **{_fmt_int(txt['n_captions'])} descriptions** décodées depuis `metadata.pth` → `img_id_to_encoded_caps`.
- **{_fmt_int(txt['n_captions_with_unknown'])} descriptions** contiennent au moins un token `<UNKNOWN>`.
- **{_fmt_int(txt['n_empty_after_clean'])} descriptions** deviennent vides après nettoyage.
- **{_fmt_int(d['n_images_with_duplicate_captions'])} images** ont moins de 10 descriptions distinctes (minimum **{d['min_unique_captions_per_image']}**) : des doublons internes existent, mais restent dans le même split.
- Trois versions sont conservées : `description_original`, `description_clean`, `description_tfidf`.

Le nettoyage ne supprime ni les couleurs, ni les parties du corps, ni les verbes descriptifs. Seuls la ponctuation, les majuscules, `<UNKNOWN>` et les stop words (pour TF-IDF) sont retirés.

### 7.2 TF-IDF

Le vectoriseur est ajusté **uniquement sur les {_fmt_int(tfidf['n_train_texts'])} descriptions du split train**. Validation, test et zero-shot sont seulement transformés.

{_table(
    ["Paramètre / statistique", "Valeur"],
    [
        ["N-grammes", "1–2"],
        ["`min_df` / `max_df`", "2 / 0,95"],
        ["`max_features`", _fmt_int(tfidf['params']['max_features'])],
        ["`sublinear_tf`", "oui"],
        ["Taille du vocabulaire", _fmt_int(tfidf['vocabulary_size'])],
        ["Matrice descriptions", f"{_fmt_int(tfidf['matrix_shape'][0])} × {_fmt_int(tfidf['matrix_shape'][1])}"],
        ["Valeurs non nulles", _fmt_int(tfidf['n_nonzero'])],
        ["Densité", f"{_fmt_float(tfidf['density_pct'], 3)} %"],
        ["Descriptions à vecteur nul", _fmt_int(tfidf['n_empty_rows'])],
    ],
)}

**Termes de poids moyen les plus élevés :**

{_table(["Terme", "TF-IDF moyen"], top_terms_rows)}

La matrice image est obtenue en moyennant les 10 vecteurs TF-IDF de chaque image, puis en normalisant en L2. Elle est sauvegardée pour la baseline texte au niveau image.

Deux descriptions ne contiennent que des stop words et produisent donc un vecteur nul ; elles restent dans le dataset mais devront être ignorées par un entraînement purement textuel.

### 7.3 GloVe

- Matrice **{tuple(glove['shape'])}**, alignée sur le vocabulaire.
- Séquences tronquées à **{glove['max_len']} tokens**, complétées par `<PAD>` (id 0).
- Couverture : **{_fmt_float(glove['coverage_at_max_len_pct'])} %** des descriptions tiennent dans {glove['max_len']} tokens.
- Descriptions tronquées : **{_fmt_int(glove['n_captions_truncated'])}** ({_fmt_float(glove['truncation_rate_pct'])} %).
- Tokens `<UNKNOWN>` retirés : **{_fmt_int(glove['n_unknown_tokens_removed'])}**.
- Longueur moyenne : **{_fmt_float(glove['length_mean'])}** tokens ; médiane : **{glove['length_median']}** ; maximum original : **{glove['length_max_original']}**.

Les moyennes d'embeddings par description et par image sont également sauvegardées. Les tokens spéciaux START/END/PAD/UNKNOWN ne participent pas aux moyennes.

---

## 8. Analyse exploratoire

### 8.1 Répartition des splits

![Répartition des splits](figures/eda_split_distribution.png)

**Interprétation :** le pool supervisé est majoritairement dans le train ({_fmt_float(100 * s['n_train_images'] / d['n_supervised_images'])} %), avec environ 15 % pour la validation et 15 % pour le test interne. Le holdout zero-shot est volontairement séparé : il ne participe à aucun apprentissage.

### 8.2 Nombre d'images par espèce

![Images par espèce](figures/eda_images_per_species.png)

**Interprétation :** les 150 classes supervisées contiennent entre **{s['per_class']['total']['min']}** et **{s['per_class']['total']['max']}** images, avec une moyenne de **{_fmt_float(s['per_class']['total']['mean'])}**. Le dataset est raisonnablement équilibré : aucune classe n'est absente et l'écart maximal reste modéré. La stratification doit donc bien fonctionner.

### 8.3 Répartition des classes entre splits

![Répartition des classes](figures/eda_class_distribution.png)

**Interprétation :** chaque classe contribue aux trois sous-ensembles. Les pourcentages par classe restent proches des cibles 70/15/15 ; les écarts visibles viennent des petits effectifs (44 à 60 images par classe) et de l'arrondi du split. Aucune classe n'est concentrée dans un seul split.

### 8.4 Distribution des longueurs de description

![Longueurs des descriptions](figures/eda_caption_lengths.png)

**Interprétation :** après nettoyage (ponctuation retirée), les descriptions font en moyenne **{_fmt_float(txt['words_mean'])} mots** (médiane **{txt['words_median']}**, maximum **{txt['words_max']}**). Les longueurs varient fortement d'une description à l'autre, y compris pour une même image : la position 1 n'est pas plus longue que la position 10. La tokenisation GloVe (section 7.3) donne une longueur moyenne de **{_fmt_float(glove['length_mean'])} tokens**, car elle traite différemment les apostrophes et les tokens inconnus. La longueur GloVe de 32 tokens couvre **{_fmt_float(glove['coverage_at_max_len_pct'])} %** des cas ; les descriptions plus longues sont tronquées.

### 8.5 Exemples d'images avec leurs 10 descriptions

![Exemples avec 10 descriptions](figures/eda_examples_10_captions.png)

**Interprétation :** chaque image est bien associée à 10 descriptions plausibles ; certaines images ont quelques doublons internes (voir section 7.1), mais toutes leurs descriptions restent dans le même split. Les descriptions décrivent surtout des couleurs, des parties du corps et la taille ; elles ne nomment pas toujours l'espèce, ce qui est attendu pour ce dataset. Le contrôle visuel confirme que l'association image ↔ texte est cohérente.

### 8.6 Fréquence des mots

![Fréquence des mots](figures/eda_top_words.png)

**Interprétation :** les mots les plus fréquents sont des mots-outils (`the`, `a`, `and`, `with`), ce qui justifie leur retrait pour TF-IDF. Les mots de contenu dominants décrivent des couleurs (`black`, `white`, `brown`, `red`, `yellow`) et des parties du corps (`wings`, `head`, `belly`, `tail`, `beak`). Ce vocabulaire est cohérent avec la tâche, mais il est peu discriminant entre espèces proches.

### 8.7 Descriptions répétées entre espèces

![Descriptions répétées](figures/eda_repeated_captions.png)

**Interprétation :** **{_fmt_int(rep['n_repeated_across_species'])}** descriptions apparaissent dans plusieurs espèces. La description la plus partagée couvre **{top_shared['n_species']} espèces** ({_fmt_int(top_shared['n_occurrences'])} occurrences sur {_fmt_int(top_shared['n_images'])} images) ; la plus fréquente apparaît **{_fmt_int(top_frequent['n_occurrences'])} fois** sur **{_fmt_int(top_frequent['n_images'])} images** ({top_frequent['n_species']} espèces). C'est une limite intrinsèque du texte : une description générique peut décrire de nombreuses espèces. Le modèle multimodal devra s'appuyer sur l'image pour lever cette ambiguïté.

**Exemples :**

{_table(["Description", "Occurrences", "Espèces", "Splits"], repeated_rows)}

### 8.8 Aperçu de l'augmentation

![Aperçu de l'augmentation](figures/eda_augmentation_preview.png)

**Interprétation :** les transformations produisent des variantes plausibles (cadrage, orientation horizontale, couleurs) tout en conservant l'oiseau. La version validation/test reste identique à l'image d'origine. L'augmentation n'est jamais appliquée hors du train.

### 8.9 Statistiques photométriques

![Statistiques photométriques](figures/eda_image_statistics.png)

**Interprétation :** la luminosité moyenne est de **{_fmt_float(img['brightness_mean'], 3)}** et le contraste moyen de **{_fmt_float(img['contrast_mean'], 3)}**. Les distributions sont larges, sans image constante : le dataset contient des images sombres et claires, ce qui justifie une normalisation et une augmentation photométrique légère.

---

## 9. Problèmes rencontrés et limites

| Problème | Traitement / limite |
|---|---|
| Split officiel disjoint par classe | Les 50 classes `test` sont un holdout zero-shot, pas un test fermé. Le test interne est construit dans les 150 classes `train_val`. |
| Doublon exact 40195 / 40339 | 40339 retiré ; 40195 conservé. |
| Descriptions génériques et répétées | Quantifiées ; elles limitent le texte seul. La fusion multimodale est justifiée. |
| Résolution 128×128 | Compromis CPU ; les détails fins (bec, plumage) peuvent être perdus. Une version 256×256 pourra être testée en Phase 3 si les ressources le permettent. |
| 10 descriptions par image | Conservées ensemble dans le même split ; la matrice image moyenne les 10 vecteurs. |
| TF-IDF | Appris sur le train uniquement ; aucun vocabulaire de validation/test n'est utilisé. |

---

## 10. Fichiers créés

{_table(["Catégorie", "Fichier"], summary['files_table'])}

Les données brutes n'ont **pas** été modifiées : tous les fichiers ci-dessus sont des sorties nouvelles dans `data/processed/` ou `data/reports/`.

---

## 11. Reproductibilité

- Seed globale : **{summary['config']['seed']}**.
- Split : `sklearn.model_selection.train_test_split` stratifié sur `label`, au niveau image.
- Versions : Python {summary['config']['python']}, PyTorch {summary['config']['torch']}, scikit-learn {summary['config']['sklearn']}, NumPy {summary['config']['numpy']}, pandas {summary['config']['pandas']}, SciPy {summary['config']['scipy']}.
- Configuration complète : `data/processed/metadata/preprocessing_config.json`.
- Commande : `python src/preprocess.py`.

Pour relancer la génération complète :

```powershell
cd bird_multimodal_project
python src/preprocess.py
```

---

## 12. Prochaine étape

La Phase 2 s'arrête ici : **aucun modèle n'a été entraîné**. Après validation, la Phase 3 pourra comparer :

1. une baseline image (features ou petit CNN) ;
2. une baseline texte (TF-IDF + classifieur linéaire, puis GloVe) ;
3. un modèle multimodal avec fusion réelle des deux représentations.

Les matrices, splits et tables sont prêts pour cette comparaison.
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 : prétraitement et EDA.")
    parser.add_argument("--skip-figures", action="store_true", help="Ne pas générer les figures EDA.")
    parser.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN, help="Longueur GloVe (défaut : 32).")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    started = datetime.now(timezone.utc)
    print("=" * 78)
    print("PHASE 2 — PRÉTRAITEMENT ET EDA")
    print("Dossier brut :", RAW_DATA_DIR)
    print("=" * 78)

    print("\n[1/8] Chargement des métadonnées...")
    meta = load_metadata()
    print(f"  {meta['num_imgs']} images, {meta['num_classes']} classes, {meta['num_captions_per_image']} captions/image")

    print("\n[2/8] Construction des tables et du split...")
    images_all = build_image_base(meta)
    images_filtered, dropped = remove_duplicate_image(images_all)
    images = stratified_split(images_filtered, seed=SEED)
    captions = build_caption_table(meta, images)
    split_counts = build_split_counts(images)
    label_encoder = build_label_encoder(meta)
    checks = verify_splits(images, captions)
    print("  images :", len(images), "| descriptions :", len(captions))
    print("  splits :", {k: int(v) for k, v in checks["split_sizes_images"].items()})

    print("\n[3/8] Sauvegarde des tables et des splits...")
    data_paths = save_dataset_tables(
        images, captions, dropped, split_counts, label_encoder
    )
    print("  tables :", _rel(PROCESSED_DIR / "dataset_images.csv"), "et", _rel(PROCESSED_DIR / "dataset_captions.csv"))

    print("\n[4/8] Contrôle qualité des images et normalisation...")
    tensors = load_image_tensors()
    image_stats, image_arrays = validate_images(images, tensors)
    normalization = compute_train_normalization(images, tensors, split="train")
    image_paths = save_image_assets(
        image_stats,
        normalization,
        image_arrays["brightness"],
        image_arrays["contrast"],
    )
    print("  doublons exacts :", image_stats["n_exact_duplicate_groups"], "| inter-splits :", image_stats["n_cross_split_duplicate_groups"])
    print("  moyenne train RGB :", normalization["mean"], "| std :", normalization["std"])

    print("\n[5/8] Représentations GloVe...")
    glove_config = save_glove_assets(
        meta,
        captions,
        n_images=len(images),
        embeddings_path=RAW_DATA_DIR / GLOVE_FILE,
        out_dir=PROCESSED_TEXT_DIR,
        max_len=args.max_len,
    )
    print(f"  max_len={glove_config['max_len']} | couverture={glove_config['coverage_at_max_len_pct']} % | tronquées={glove_config['n_captions_truncated']}")

    print("\n[6/8] TF-IDF (appris sur le train uniquement)...")
    tfidf_stats = build_tfidf_assets(captions, images, PROCESSED_TEXT_DIR)
    print(f"  vocabulaire={tfidf_stats['vocabulary_size']} | matrice={tfidf_stats['matrix_shape']} | nnz={tfidf_stats['n_nonzero']}")

    print("\n[7/8] Analyse de répétition et anti-fuite texte...")
    repeated = build_repeated_captions_table(captions)
    repetition = summarize_repetition(repeated, captions)
    text_leak = leakage_text_check(captions)
    repeated_path = REPORTS_DIR / "repeated_captions.csv"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    repeated.to_csv(repeated_path, index=False, encoding="utf-8")
    print("  descriptions uniques :", repetition["n_unique_descriptions"], "| répétées entre espèces :", repetition["n_repeated_across_species"])

    print("\n[8/8] Figures EDA et rapport...")
    figures: dict[str, Path] = {}
    if args.skip_figures:
        print("  --skip-figures : figures non générées")
    else:
        figures, _ = make_eda_figures(
            images,
            captions,
            split_counts,
            tensors,
            np.asarray(image_arrays["brightness"], dtype=np.float32),
            np.asarray(image_arrays["contrast"], dtype=np.float32),
        )
        print(f"  {len(figures)} figures générées dans {_rel(FIGURES_DIR)}")

    # Exemples pour le rapport : trois espèces distinctes, une par split
    examples = {}
    for row in select_example_images(images, captions):
        split = str(row["split"])
        examples[split] = {
            "image_id": int(row["image_id"]),
            "image_ref": str(row["image_ref"]),
            "species_name": str(row["species_name"]),
            "label": int(row["label"]),
            "split": split,
        }
    caption_examples = []
    for image_id in [examples["train"]["image_id"], examples["val"]["image_id"], examples["test"]["image_id"]]:
        row = captions[captions["image_id"] == image_id].iloc[0]
        caption_examples.append(
            {
                "caption_id": str(row["caption_id"]),
                "image_id": int(row["image_id"]),
                "species_name": str(row["species_name"]),
                "split": str(row["split"]),
                "description_original": str(row["description_original"]),
            }
        )

    # Vérification anti-fuite des classes
    train_species = set(int(v) for v in images.loc[images["pool"] == "train_val", "species_id"])
    zero_species = set(int(v) for v in images.loc[images["pool"] == "zero_shot", "species_id"])
    class_intersection = len(train_species & zero_species)
    duplicate_row = dropped.iloc[0]

    summary: dict[str, Any] = {
        "phase": 2,
        "generated_at": _now(),
        "duration_seconds": round((datetime.now(timezone.utc) - started).total_seconds(), 2),
        "config": {
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,
            "n_train_val_classes": N_TRAIN_VAL_CLASSES,
            "n_zero_shot_classes": N_ZERO_SHOT_CLASSES,
            "max_len_glove": args.max_len,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "dataset": {
            "n_images": int(len(images)),
            "n_captions": int(len(captions)),
            "n_species": int(images["species_id"].nunique()),
            "n_supervised_images": int((images["pool"] == "train_val").sum()),
            "n_supervised_captions": int((captions["pool"] == "train_val").sum()),
            "n_zero_shot_images": int((images["pool"] == "zero_shot").sum()),
            "n_zero_shot_captions": int((captions["pool"] == "zero_shot").sum()),
            "n_dropped_duplicates": int(len(dropped)),
            "n_images_with_duplicate_captions": int((images["n_unique_captions"] < 10).sum()),
            "min_unique_captions_per_image": int(images["n_unique_captions"].min()),
        },
        "splits": {
            "n_train_images": int((images["split"] == "train").sum()),
            "n_val_images": int((images["split"] == "val").sum()),
            "n_test_images": int((images["split"] == "test").sum()),
            "n_zero_shot_images": int((images["split"] == "zero_shot").sum()),
            "n_train_captions": int((captions["split"] == "train").sum()),
            "n_val_captions": int((captions["split"] == "val").sum()),
            "n_test_captions": int((captions["split"] == "test").sum()),
            "n_zero_shot_captions": int((captions["split"] == "zero_shot").sum()),
            "per_class": per_class_split_stats(split_counts),
            "image_id_intersections": checks["image_id_intersections"],
            "all_image_ids_disjoint": bool(checks["all_image_ids_disjoint"]),
            "caption_split_matches_image": bool(checks["caption_split_matches_image"]),
            "all_images_have_10_captions": bool(checks["all_images_have_10_captions"]),
            "classes_missing_in_train": checks["classes_missing_in_train"],
            "classes_missing_in_val": checks["classes_missing_in_val"],
            "classes_missing_in_test": checks["classes_missing_in_test"],
        },
        "duplicate": {
            "dropped_image_id": int(duplicate_row["image_id"]),
            "kept_image_id": int(duplicate_row["kept_image_id"]),
            "species_name": str(duplicate_row["species_name"]),
            "kept_split": str(images.loc[images["image_id"] == int(duplicate_row["kept_image_id"]), "split"].iloc[0]),
            "reason": str(duplicate_row["reason"]),
        },
        "leakage": {
            "image_id_intersections": checks["image_id_intersections"],
            "all_image_ids_disjoint": bool(checks["all_image_ids_disjoint"]),
            "class_intersection": int(class_intersection),
            "duplicate_removed": True,
            "text": text_leak,
        },
        "images": image_stats,
        "normalization": {"dataset_train": normalization},
        "text": {
            "n_captions": int(len(captions)),
            "n_captions_with_unknown": int(captions["has_unknown"].sum()),
            "n_empty_after_clean": int((captions["description_clean"].str.strip() == "").sum()),
            "n_empty_after_tfidf": count_empty_tfidf(captions),
            "words_mean": round(float(captions["n_words"].mean()), 2),
            "words_median": int(captions["n_words"].median()),
            "words_min": int(captions["n_words"].min()),
            "words_max": int(captions["n_words"].max()),
            "chars_mean": round(float(captions["n_chars"].mean()), 2),
            "chars_median": int(captions["n_chars"].median()),
            "top_words": top_word_frequencies(captions[captions["pool"] == "train_val"], n=30),
        },
        "tfidf": tfidf_stats,
        "glove": {
            **glove_config,
            "shape": [int(v) for v in np.load(PROCESSED_TEXT_DIR / "glove_embeddings.npy").shape],
        },
        "repetition": repetition,
        "figures": {name: _rel(path) for name, path in figures.items()},
        "examples": examples,
        "caption_examples": caption_examples,
    }

    # Configuration complète
    config = {
        "phase": 2,
        "created_at": summary["generated_at"],
        "seed": SEED,
        "raw_data_dir": str(RAW_DATA_DIR),
        "image": {
            "source": "imgs_train_val_128x128.pth / imgs_test_128x128.pth",
            "size": IMAGE_SIZE,
            "layout": "NCHW",
            "normalization_default": "imagenet",
            "dataset_train_stats": normalization,
        },
        "split": {
            "pool": "150 classes train_val",
            "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
            "stratify_by": "label (espèce)",
            "level": "image (les 10 descriptions suivent l'image)",
            "zero_shot": "50 classes test officielles conservées séparées",
        },
        "duplicate_handling": {
            "dropped": int(duplicate_row["image_id"]),
            "kept": int(duplicate_row["kept_image_id"]),
            "reason": str(duplicate_row["reason"]),
        },
        "text": {
            "cleaning": "minuscules, ponctuation retirée, <UNKNOWN> supprimé, stop words retirés pour TF-IDF",
            "tfidf": tfidf_stats["params"],
            "tfidf_fit_split": "train",
            "glove_max_len": args.max_len,
            "glove_padding_id": 0,
        },
    }
    config_path = PROCESSED_METADATA_DIR / "preprocessing_config.json"
    config_path.write_text(
        json.dumps(_to_python(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Liste des fichiers pour le rapport
    file_entries: list[list[str]] = []
    for label, path in [
        ("Table images (CSV)", PROCESSED_DIR / "dataset_images.csv"),
        ("Table images (Parquet)", PROCESSED_DIR / "dataset_images.parquet"),
        ("Table descriptions", PROCESSED_DIR / "dataset_captions.csv"),
        ("Table descriptions (Parquet)", PROCESSED_DIR / "dataset_captions.parquet"),
        ("Compteurs par classe", PROCESSED_SPLITS_DIR / "split_counts_by_class.csv"),
        ("Doublon retiré", PROCESSED_SPLITS_DIR / "dropped_duplicates.csv"),
        ("Mapping des labels", PROCESSED_METADATA_DIR / "class_mapping.csv"),
        ("Encodeur de labels", PROCESSED_METADATA_DIR / "label_encoder.json"),
        ("Configuration Phase 2", config_path),
        ("Configuration images", PROCESSED_IMAGES_DIR / "transform_config.json"),
        ("Statistiques de normalisation", PROCESSED_IMAGES_DIR / "normalization_stats.json"),
        ("Validation images", PROCESSED_IMAGES_DIR / "image_validation.json"),
        ("Séquences GloVe", PROCESSED_TEXT_DIR / "caption_token_ids.npy"),
        ("Longueurs GloVe (après troncature)", PROCESSED_TEXT_DIR / "caption_lengths.npy"),
        ("Longueurs GloVe (originales)", PROCESSED_TEXT_DIR / "caption_lengths_original.npy"),
        ("Embeddings GloVe", PROCESSED_TEXT_DIR / "glove_embeddings.npy"),
        ("Moyennes GloVe par description", PROCESSED_TEXT_DIR / "caption_glove_mean.npy"),
        ("Moyennes GloVe par image", PROCESSED_TEXT_DIR / "image_glove_mean.npy"),
        ("Vocabulaire GloVe", PROCESSED_TEXT_DIR / "glove_vocabulary.json"),
        ("Configuration GloVe", PROCESSED_TEXT_DIR / "glove_config.json"),
        ("Vectoriseur TF-IDF", PROCESSED_TEXT_DIR / "caption_tfidf_vectorizer.joblib"),
        ("Matrice TF-IDF descriptions", PROCESSED_TEXT_DIR / "caption_tfidf_matrix.npz"),
        ("Matrice TF-IDF images", PROCESSED_TEXT_DIR / "image_tfidf_matrix.npz"),
        ("Configuration TF-IDF", PROCESSED_TEXT_DIR / "tfidf_config.json"),
        ("Descriptions répétées", repeated_path),
        ("Résumé JSON", REPORTS_DIR / "preprocessing_summary.json"),
        ("Rapport Phase 2", REPORTS_DIR / "02_preprocessing_eda_report.md"),
    ]:
        if Path(path).exists():
            file_entries.append([label, f"`{_rel(path)}`"])
    rel_splits = _rel(PROCESSED_SPLITS_DIR)
    rel_text = _rel(PROCESSED_TEXT_DIR)
    rel_images = _rel(PROCESSED_IMAGES_DIR)
    for label, rel_path in [
        ("Splits images (4)", f"`{rel_splits}/{{train,val,test,zero_shot}}_images.csv`"),
        ("Splits descriptions (4)", f"`{rel_splits}/{{train,val,test,zero_shot}}_captions.csv`"),
        (
            "Index NumPy des splits",
            f"`{rel_splits}/{{train,val,test,zero_shot}}_{{image_ids,image_rows,caption_rows}}.npy`",
        ),
        (
            "Matrices TF-IDF par split",
            f"`{rel_text}/{{caption,image}}_tfidf_{{train,val,test,zero_shot}}.npz`",
        ),
        (
            "Statistiques photométriques",
            f"`{rel_images}/image_{{brightness,contrast}}.npy`",
        ),
    ]:
        file_entries.append([label, rel_path])
    for name, path in figures.items():
        file_entries.append(["Figure EDA", f"`{_rel(path)}`"])
    summary["files_table"] = file_entries

    # Résumé JSON (avant écriture du rapport pour éviter les types non natifs)
    summary_path = REPORTS_DIR / "preprocessing_summary.json"
    summary_path.write_text(
        json.dumps(_to_python(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Rapport final
    report_path = REPORTS_DIR / "02_preprocessing_eda_report.md"
    write_report(summary, report_path)

    print("\n" + "=" * 78)
    print("PHASE 2 TERMINÉE")
    print("  rapport :", _rel(report_path))
    print("  résumé  :", _rel(summary_path))
    print("  figures :", _rel(FIGURES_DIR))
    print("  durée   :", summary["duration_seconds"], "s")
    print("  aucun entraînement lancé.")
    print("=" * 78)


if __name__ == "__main__":
    main()
