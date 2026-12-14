"""
Construction du dataset tabulaire et des splits stratifiés (Phase 2).

Principes :
  - une ligne par image dans `dataset_images` ;
  - une ligne par description dans `dataset_captions` ;
  - le split est fait par image, jamais par description ;
  - les 10 descriptions d'une image restent dans le même split ;
  - le doublon exact 40195/40339 est retiré du dataset supervisé ;
  - les 50 classes zero-shot restent séparées.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

try:
    from .config import (
        DROPPED_DUPLICATE_ID,
        DUPLICATE_IDS,
        KEEP_DUPLICATE_ID,
        METADATA_FILE,
        PROCESSED_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_METADATA_DIR,
        PROCESSED_SPLITS_DIR,
        PROCESSED_TEXT_DIR,
        RAW_DATA_DIR,
        SEED,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from .text_preprocessing import clean_text, text_for_tfidf
except ImportError:  # exécution directe
    from config import (
        DROPPED_DUPLICATE_ID,
        DUPLICATE_IDS,
        KEEP_DUPLICATE_ID,
        METADATA_FILE,
        PROCESSED_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_METADATA_DIR,
        PROCESSED_SPLITS_DIR,
        PROCESSED_TEXT_DIR,
        RAW_DATA_DIR,
        SEED,
        TRAIN_RATIO,
        VAL_RATIO,
    )
    from text_preprocessing import clean_text, text_for_tfidf


# ---------------------------------------------------------------------------
# Chargement et décodage
# ---------------------------------------------------------------------------
def load_metadata(base: Path | None = None) -> dict[str, Any]:
    """Charge metadata.pth (source authoritative de la Phase 1)."""
    base = base or RAW_DATA_DIR
    return torch.load(base / METADATA_FILE, map_location="cpu", weights_only=False)


def decode_caption(token_ids: list[int] | tuple[int, ...], id_to_word: list[str]) -> str:
    """Décode une suite d'identifiants en texte anglais (sans les <PAD>)."""
    return " ".join(id_to_word[int(t)] for t in token_ids if int(t) != 0)


# ---------------------------------------------------------------------------
# Tables images et descriptions
# ---------------------------------------------------------------------------
def build_image_base(meta: dict[str, Any]) -> pd.DataFrame:
    """Construit une ligne par image, avec sa référence vers le tenseur 128x128.

    On n'écrit aucune image dans data/processed : on stocke le nom du tenseur
    source et l'indice de la ligne. Cela évite de dupliquer 435 Mo d'images.
    """
    img_ids = meta["img_ids"]
    img_to_class = meta["img_id_to_class_id"]
    c2n = meta["class_id_to_class_name"]
    caps = meta["img_id_to_encoded_caps"]
    train_val_ids = set(meta["train_val_img_ids"])
    test_ids = set(meta["test_img_ids"])

    train_classes = sorted(int(c) for c in meta["train_val_class_ids"])
    label_of = {cid: i for i, cid in enumerate(train_classes)}

    tv_pos = {iid: k for k, iid in enumerate(meta["train_val_img_ids"])}
    te_pos = {iid: k for k, iid in enumerate(meta["test_img_ids"])}
    full_pos = {iid: k for k, iid in enumerate(img_ids)}

    rows = []
    for iid in img_ids:
        cls = int(img_to_class[iid])
        is_train_val = iid in train_val_ids
        is_test = iid in test_ids
        if is_train_val == is_test:
            raise ValueError(f"Image {iid} présente dans 0 ou 2 splits officiels.")

        tensor_file = "imgs_train_val_128x128.pth" if is_train_val else "imgs_test_128x128.pth"
        tensor_index = tv_pos[iid] if is_train_val else te_pos[iid]
        captions = caps[iid]

        rows.append(
            {
                "image_id": int(iid),
                "image_index_full": int(full_pos[iid]),
                "tensor_file": tensor_file,
                "tensor_index": int(tensor_index),
                "image_ref": f"{tensor_file}#{tensor_index}",
                "species_id": cls,
                "species_name": c2n[cls],
                "label": int(label_of[cls]) if is_train_val else -1,
                "pool": "train_val" if is_train_val else "zero_shot",
                "n_captions": len(captions),
                "n_unique_captions": len({tuple(c) for c in captions}),
                "duplicate_group": (
                    f"dup_{KEEP_DUPLICATE_ID}_{DROPPED_DUPLICATE_ID}"
                    if iid in DUPLICATE_IDS
                    else ""
                ),
                "duplicate_role": (
                    "kept"
                    if iid == KEEP_DUPLICATE_ID
                    else ("dropped" if iid == DROPPED_DUPLICATE_ID else "")
                ),
            }
        )

    df = pd.DataFrame(rows)
    return df


def remove_duplicate_image(images: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retire 40339 (doublon exact de 40195) et documente l'opération."""
    dropped = images[images["image_id"] == DROPPED_DUPLICATE_ID].copy()
    kept = images[images["image_id"] == KEEP_DUPLICATE_ID].copy()

    if dropped.empty or kept.empty:
        raise ValueError("Doublon attendu introuvable : vérifier les img_id 40195/40339.")

    dropped["reason"] = (
        f"Doublon exact de l'image {KEEP_DUPLICATE_ID} aux résolutions 64, 128 et 256 ; "
        "retiré pour éviter une fuite entre sous-ensembles."
    )
    dropped["kept_image_id"] = KEEP_DUPLICATE_ID

    filtered = images[images["image_id"] != DROPPED_DUPLICATE_ID].copy()
    return filtered.reset_index(drop=True), dropped.reset_index(drop=True)


def stratified_split(images: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Split 70/15/15 stratifié par espèce, au niveau image.

    Le split officiel 150/50 est respecté : seules les images du pool
    `train_val` sont réparties. Les 50 classes `zero_shot` sont conservées
    séparément et ne participent ni au train ni à la validation ni au test.
    """
    pool = images[images["pool"] == "train_val"].copy()
    zero = images[images["pool"] == "zero_shot"].copy()

    if pool.empty:
        raise ValueError("Aucune image train_val à spliter.")

    train_df, temp_df = train_test_split(
        pool,
        test_size=1.0 - TRAIN_RATIO,
        stratify=pool["label"],
        random_state=seed,
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=VAL_RATIO / (VAL_RATIO + (1.0 - TRAIN_RATIO - VAL_RATIO)),
        stratify=temp_df["label"],
        random_state=seed,
        shuffle=True,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    zero = zero.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"
    zero["split"] = "zero_shot"

    out = pd.concat([train_df, val_df, test_df, zero], ignore_index=True)
    out = out.sort_values("image_id").reset_index(drop=True)
    out["image_row"] = np.arange(len(out), dtype=np.int64)
    return out


def build_caption_table(meta: dict[str, Any], images: pd.DataFrame) -> pd.DataFrame:
    """Construit une ligne par description, alignée sur `image_row`.

    `caption_row` est l'ordre de référence des matrices TF-IDF et GloVe.
    """
    id_to_word = meta["word_id_to_word"]
    caps = meta["img_id_to_encoded_caps"]

    rows = []
    for img in images.itertuples(index=False):
        for caption_index, token_ids in enumerate(caps[int(img.image_id)]):
            original = decode_caption(token_ids, id_to_word)
            clean = clean_text(original)
            tfidf_text = text_for_tfidf(clean)
            rows.append(
                {
                    "image_row": int(img.image_row),
                    "image_id": int(img.image_id),
                    "species_id": int(img.species_id),
                    "species_name": img.species_name,
                    "label": int(img.label),
                    "pool": img.pool,
                    "split": img.split,
                    "caption_index": int(caption_index),
                    "caption_id": f"{int(img.image_id)}_{int(caption_index)}",
                    "description_original": original,
                    "description_clean": clean,
                    "description_tfidf": tfidf_text,
                    "n_words": len(clean.split()),
                    "n_chars": len(original),
                    "has_unknown": "<UNKNOWN>" in original,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(["image_row", "caption_index"]).reset_index(drop=True)
    df["caption_row"] = np.arange(len(df), dtype=np.int64)
    return df


# ---------------------------------------------------------------------------
# Vérifications anti-fuite
# ---------------------------------------------------------------------------
def verify_splits(images: pd.DataFrame, captions: pd.DataFrame) -> dict[str, Any]:
    """Vérifie la cohérence images/captions et l'absence de fuite évidente."""
    split_names = ["train", "val", "test", "zero_shot"]
    sets = {name: set(images.loc[images["split"] == name, "image_id"]) for name in split_names}

    intersections = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            intersections[f"{a}__{b}"] = len(sets[a] & sets[b])

    # Chaque caption doit être dans le même split que son image.
    img_split = dict(zip(images["image_id"], images["split"]))
    caption_split_ok = bool((captions["image_id"].map(img_split) == captions["split"]).all())

    # Chaque image doit avoir exactement 10 captions.
    cap_counts = captions.groupby("image_id").size()
    all_10 = bool((cap_counts.reindex(images["image_id"]).fillna(0) == 10).all())

    # Chaque classe train_val doit être présente dans les 3 sous-ensembles.
    classes = sorted(images.loc[images["pool"] == "train_val", "label"].unique())
    missing_train = []
    missing_val = []
    missing_test = []
    for label in classes:
        sub = images[images["label"] == label]
        if not (sub["split"] == "train").any():
            missing_train.append(int(label))
        if not (sub["split"] == "val").any():
            missing_val.append(int(label))
        if not (sub["split"] == "test").any():
            missing_test.append(int(label))

    return {
        "split_sizes_images": {name: int((images["split"] == name).sum()) for name in split_names},
        "split_sizes_captions": {name: int((captions["split"] == name).sum()) for name in split_names},
        "image_id_intersections": intersections,
        "all_image_ids_disjoint": all(v == 0 for v in intersections.values()),
        "caption_split_matches_image": caption_split_ok,
        "all_images_have_10_captions": all_10,
        "n_classes_train_val": len(classes),
        "classes_missing_in_train": missing_train,
        "classes_missing_in_val": missing_val,
        "classes_missing_in_test": missing_test,
        "train_val_label_min": int(images.loc[images["pool"] == "train_val", "label"].min()),
        "train_val_label_max": int(images.loc[images["pool"] == "train_val", "label"].max()),
        "zero_shot_images": int((images["pool"] == "zero_shot").sum()),
        "zero_shot_classes": int(images.loc[images["pool"] == "zero_shot", "species_id"].nunique()),
    }


def build_split_counts(images: pd.DataFrame) -> pd.DataFrame:
    """Tableau du nombre d'images par espèce et par split."""
    train_val = images[images["pool"] == "train_val"]
    pivot = (
        train_val.pivot_table(
            index=["species_id", "species_name"],
            columns="split",
            values="image_id",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ["train", "val", "test"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot["total"] = pivot[["train", "val", "test"]].sum(axis=1)
    pivot["pct_train"] = (100 * pivot["train"] / pivot["total"]).round(2)
    pivot["pct_val"] = (100 * pivot["val"] / pivot["total"]).round(2)
    pivot["pct_test"] = (100 * pivot["test"] / pivot["total"]).round(2)
    pivot = pivot.rename(
        columns={
            "species_id": "species_id",
            "species_name": "species_name",
            "train": "n_train",
            "val": "n_val",
            "test": "n_test",
            "total": "n_total",
        }
    )
    return pivot.sort_values("species_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sauvegarde
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    for path in [
        PROCESSED_DIR,
        PROCESSED_SPLITS_DIR,
        PROCESSED_METADATA_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_TEXT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def save_dataset_tables(
    images: pd.DataFrame,
    captions: pd.DataFrame,
    dropped: pd.DataFrame,
    split_counts: pd.DataFrame,
    label_encoder: dict[str, Any],
) -> dict[str, str]:
    """Sauvegarde les tables, les splits et les métadonnées de labels."""
    ensure_directories()
    paths: dict[str, str] = {}

    # Tables principales
    images_csv = PROCESSED_DIR / "dataset_images.csv"
    captions_csv = PROCESSED_DIR / "dataset_captions.csv"
    images.to_csv(images_csv, index=False, encoding="utf-8")
    captions.to_csv(captions_csv, index=False, encoding="utf-8")
    paths["dataset_images_csv"] = str(images_csv)
    paths["dataset_captions_csv"] = str(captions_csv)

    try:
        images_parquet = PROCESSED_DIR / "dataset_images.parquet"
        captions_parquet = PROCESSED_DIR / "dataset_captions.parquet"
        images.to_parquet(images_parquet, index=False)
        captions.to_parquet(captions_parquet, index=False)
        paths["dataset_images_parquet"] = str(images_parquet)
        paths["dataset_captions_parquet"] = str(captions_parquet)
    except Exception as exc:  # pyarrow absent ou problème de version
        paths["parquet_warning"] = f"Parquet non écrit : {exc}"

    # Fichiers par split
    for split in ["train", "val", "test", "zero_shot"]:
        img_split = images[images["split"] == split].sort_values("image_row")
        cap_split = captions[captions["split"] == split].sort_values("caption_row")
        img_path = PROCESSED_SPLITS_DIR / f"{split}_images.csv"
        cap_path = PROCESSED_SPLITS_DIR / f"{split}_captions.csv"
        img_split.to_csv(img_path, index=False, encoding="utf-8")
        cap_split.to_csv(cap_path, index=False, encoding="utf-8")
        paths[f"{split}_images_csv"] = str(img_path)
        paths[f"{split}_captions_csv"] = str(cap_path)

        # Tableaux NumPy d'identifiants pour un chargement rapide en Phase 3
        np.save(PROCESSED_SPLITS_DIR / f"{split}_image_ids.npy", img_split["image_id"].to_numpy(np.int64))
        np.save(PROCESSED_SPLITS_DIR / f"{split}_image_rows.npy", img_split["image_row"].to_numpy(np.int64))
        np.save(PROCESSED_SPLITS_DIR / f"{split}_caption_rows.npy", cap_split["caption_row"].to_numpy(np.int64))

    # Compteurs, doublon, labels
    split_counts_path = PROCESSED_SPLITS_DIR / "split_counts_by_class.csv"
    split_counts.to_csv(split_counts_path, index=False, encoding="utf-8")
    paths["split_counts_csv"] = str(split_counts_path)

    dropped_path = PROCESSED_SPLITS_DIR / "dropped_duplicates.csv"
    dropped.to_csv(dropped_path, index=False, encoding="utf-8")
    paths["dropped_duplicates_csv"] = str(dropped_path)

    class_map = (
        images[["species_id", "species_name", "label", "pool"]]
        .drop_duplicates()
        .sort_values(["pool", "species_id"])
        .reset_index(drop=True)
    )
    class_map_path = PROCESSED_METADATA_DIR / "class_mapping.csv"
    class_map.to_csv(class_map_path, index=False, encoding="utf-8")
    paths["class_mapping_csv"] = str(class_map_path)

    label_path = PROCESSED_METADATA_DIR / "label_encoder.json"
    label_path.write_text(json.dumps(label_encoder, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["label_encoder_json"] = str(label_path)

    return paths
