"""Acces aux splits et aux representations gelees de la Phase 4.

Seuls les splits train et validation sont exposes. Les fichiers du split
interne de test et le tenseur zero-shot ne sont jamais references ici.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.phase3_text.data import load_class_names

from . import config


def load_split_frame(split: str) -> pd.DataFrame:
    """Charge un split dans l'ordre des lignes de la matrice TF-IDF."""
    if split not in config.EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Split Phase 4 inconnu : {split}")
    path = Path(config.SPLIT_IMAGES_CSV[split])
    if not path.is_file():
        raise FileNotFoundError(f"Images {split} introuvables : {path}")
    frame = pd.read_csv(path).sort_values("image_row").reset_index(drop=True)
    expected = int(config.EXPECTED_SPLIT_COUNTS[split])
    if len(frame) != expected:
        raise ValueError(f"Split {split} : {len(frame)} images au lieu de {expected}.")
    if not frame["image_id"].is_unique:
        raise ValueError(f"Split {split} : image_id duplique.")
    labels = frame["label"].to_numpy(dtype=np.int64)
    if labels.min() < 0 or labels.max() >= config.NUM_CLASSES:
        raise ValueError(f"Split {split} : labels hors 0-{config.NUM_CLASSES - 1}.")
    return frame


def load_feature_arrays(split: str) -> dict[str, np.ndarray]:
    """Charge les representations image et texte d'un split."""
    files = config.FEATURE_FILES[split]
    keys = ("image_v512", "image_v576", "image_logits", "text_h256", "text_logits")
    arrays: dict[str, np.ndarray] = {}
    for key in keys:
        path = files[key]
        if not Path(path).is_file():
            raise FileNotFoundError(f"Feature {split}/{key} introuvable : {path}")
        arrays[key] = np.load(path).astype(np.float32, copy=False)
    return arrays


def load_ids_labels(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Charge les identifiants et labels du split, dans l'ordre des features."""
    files = config.FEATURE_FILES[split]
    ids = np.load(files["ids"]).astype(np.int64, copy=False)
    labels = np.load(files["labels"]).astype(np.int64, copy=False)
    frame = load_split_frame(split)
    if len(ids) != len(frame) or len(labels) != len(frame):
        raise ValueError(f"Split {split} : longueur ids/labels incoherente.")
    if not np.array_equal(ids, frame["image_id"].to_numpy(dtype=np.int64)):
        raise ValueError(f"Split {split} : ids features desalignes de la table.")
    if not np.array_equal(labels, frame["label"].to_numpy(dtype=np.int64)):
        raise ValueError(f"Split {split} : labels features desalignes de la table.")
    return ids, labels


def softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax stable en float64, sans modifier les logits stockes."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("Les logits doivent avoir la forme (n, classes).")
    shifted = values - values.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(int(k), scores.shape[1])
    top_k = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean((top_k == y_true[:, None]).any(axis=1)))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    label_set: str = "all",
) -> dict[str, float | int]:
    """Metriques image-level.

    `label_set="all"` reproduit la convention Phase 3 (150 labels, y compris
    les classes absentes). `label_set="present"` reproduit le diagnostic
    strict initial (macro sur l'union des classes presentes dans y_true/y_pred).
    """
    if label_set not in {"all", "present"}:
        raise ValueError(f"label_set inconnu : {label_set}")
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred n'ont pas la meme longueur.")
    if len(y_true) == 0:
        raise ValueError("Metriques impossibles sur un ensemble vide.")
    labels = list(range(config.NUM_CLASSES)) if label_set == "all" else None
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    metrics: dict[str, float | int] = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "f1_weighted": float(f1_weighted),
    }
    if y_score is not None:
        scores = np.asarray(y_score, dtype=np.float64)
        if scores.shape != (len(y_true), config.NUM_CLASSES):
            raise ValueError(
                f"y_score doit avoir la forme ({len(y_true)}, {config.NUM_CLASSES})."
            )
        metrics["top3_accuracy"] = _top_k_accuracy(y_true, scores, 3)
        metrics["top5_accuracy"] = _top_k_accuracy(y_true, scores, 5)
    return metrics


def strict_val_mask() -> tuple[np.ndarray, dict[str, Any]]:
    """Masque des images Validation sans correspondance exacte same-label.

    La definition reproduit celle de la Phase 3 Text-only : une image est
    exclue si au moins une de ses descriptions originales exactes existe dans
    Train avec le meme label. Le masque ne sert qu'a l'analyse de sensibilite.
    """
    train_captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV["train"])
    val_captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV["val"])
    train_captions["description_original"] = (
        train_captions["description_original"].fillna("").astype(str)
    )
    val_captions["description_original"] = (
        val_captions["description_original"].fillna("").astype(str)
    )
    train_pairs = set(
        zip(
            train_captions["description_original"].tolist(),
            train_captions["label"].to_numpy(dtype=np.int64).tolist(),
        )
    )
    matched = np.fromiter(
        (
            (text, int(label)) in train_pairs
            for text, label in zip(
                val_captions["description_original"].tolist(),
                val_captions["label"].to_numpy(dtype=np.int64).tolist(),
            )
        ),
        dtype=bool,
        count=len(val_captions),
    )
    by_image = (
        pd.DataFrame(
            {
                "image_id": val_captions["image_id"].to_numpy(dtype=np.int64),
                "matched": matched,
            }
        )
        .groupby("image_id")["matched"]
        .any()
    )
    frame = load_split_frame("val")
    if not set(frame["image_id"].astype(int)).issubset(set(by_image.index.astype(int))):
        raise ValueError("Toutes les images Validation ne sont pas couvertes par les descriptions.")
    mask = ~frame["image_id"].astype(int).map(by_image).to_numpy(dtype=bool)
    labels = frame.loc[mask, "label"].to_numpy(dtype=np.int64)
    details = {
        "definition": (
            "Images de Validation sans aucune description dont le texte original "
            "exact existe dans Train avec le meme label."
        ),
        "n_images": int(mask.sum()),
        "n_classes": int(len(np.unique(labels))),
        "expected_images": int(config.EXPECTED_STRICT_VAL_IMAGES),
        "expected_classes": int(config.EXPECTED_STRICT_VAL_CLASSES),
        "n_val_images_with_same_label_match": int(
            (~mask).sum()
        ),
    }
    if details["n_images"] != config.EXPECTED_STRICT_VAL_IMAGES:
        raise ValueError(
            f"Validation stricte : {details['n_images']} images au lieu de "
            f"{config.EXPECTED_STRICT_VAL_IMAGES}."
        )
    if details["n_classes"] != config.EXPECTED_STRICT_VAL_CLASSES:
        raise ValueError(
            f"Validation stricte : {details['n_classes']} classes au lieu de "
            f"{config.EXPECTED_STRICT_VAL_CLASSES}."
        )
    return mask, details


def load_val_bundle() -> dict[str, Any]:
    """Charge toutes les representations Validation et le masque strict."""
    arrays = load_feature_arrays("val")
    ids, labels = load_ids_labels("val")
    mask, strict_details = strict_val_mask()
    class_names = load_class_names()
    return {
        "arrays": arrays,
        "ids": ids,
        "labels": labels,
        "strict_mask": mask,
        "strict_details": strict_details,
        "class_names": class_names,
    }
