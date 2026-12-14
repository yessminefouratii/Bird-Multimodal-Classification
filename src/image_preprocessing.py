"""
Prétraitement et contrôle qualité des images (Phase 2).

Les images ne sont **pas copiées** : la table finale stocke le nom du tenseur
source et l'indice de la ligne. Ce module :

  - charge les tenseurs 128×128 (NCHW, uint8) ;
  - vérifie les références, les formes, les types et les images constantes ;
  - calcule les statistiques de normalisation sur le train uniquement ;
  - détecte les doublons exacts par empreinte, notamment entre splits ;
  - sauvegarde la configuration des transformations.

Aucun entraînement n'est effectué.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

try:
    from .config import IMAGE_SIZE, PROCESSED_IMAGES_DIR, RAW_DATA_DIR
    from .transforms import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        describe_transforms,
    )
except ImportError:  # exécution directe
    from config import IMAGE_SIZE, PROCESSED_IMAGES_DIR, RAW_DATA_DIR
    from transforms import IMAGENET_MEAN, IMAGENET_STD, describe_transforms

TRAIN_TENSOR_FILE = "imgs_train_val_128x128.pth"
TEST_TENSOR_FILE = "imgs_test_128x128.pth"


def load_image_tensors(base: Path | None = None) -> dict[str, torch.Tensor]:
    """Charge les deux tenseurs 128×128 nécessaires à la Phase 2."""
    base = base or RAW_DATA_DIR
    return {
        TRAIN_TENSOR_FILE: torch.load(
            base / TRAIN_TENSOR_FILE, map_location="cpu", weights_only=False
        ),
        TEST_TENSOR_FILE: torch.load(
            base / TEST_TENSOR_FILE, map_location="cpu", weights_only=False
        ),
    }


def get_image(tensors: dict[str, torch.Tensor], tensor_file: str, tensor_index: int) -> torch.Tensor:
    """Retourne l'image CHW uint8 référencée par la table."""
    if tensor_file not in tensors:
        raise KeyError(f"Tenseur inconnu : {tensor_file}")
    tensor = tensors[tensor_file]
    if tensor_index < 0 or tensor_index >= len(tensor):
        raise IndexError(f"Indice {tensor_index} hors limites pour {tensor_file}")
    return tensor[int(tensor_index)]


def image_to_display(image: torch.Tensor) -> np.ndarray:
    """Convertit une image CHW uint8 en tableau HWC pour Matplotlib."""
    return image.permute(1, 2, 0).numpy()


def _digest(image: torch.Tensor) -> str:
    """Empreinte exacte des octets de l'image (détection de doublons)."""
    array = np.ascontiguousarray(image.numpy())
    return hashlib.blake2b(array, digest_size=16).hexdigest()


def validate_images(
    images: pd.DataFrame,
    tensors: dict[str, torch.Tensor],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Vérifie toutes les images et détecte les doublons exacts.

    Returns:
        (statistiques, groupes de doublons)
    """
    n = len(images)
    brightness = np.zeros(n, dtype=np.float32)
    contrast = np.zeros(n, dtype=np.float32)
    digest_map: dict[str, list[dict[str, Any]]] = {}

    bad_shape = 0
    bad_dtype = 0
    bad_range = 0
    constant = 0
    all_black = 0
    all_white = 0
    invalid_refs = 0

    for row in images.itertuples(index=False):
        try:
            image = get_image(tensors, row.tensor_file, row.tensor_index)
        except (KeyError, IndexError):
            invalid_refs += 1
            continue

        if tuple(image.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
            bad_shape += 1
            continue
        if image.dtype != torch.uint8:
            bad_dtype += 1
            continue

        array = image.numpy()
        lo, hi = int(array.min()), int(array.max())
        if lo < 0 or hi > 255:
            bad_range += 1

        mean = float(array.mean())
        std = float(array.std(dtype=np.float64))
        brightness[int(row.image_row)] = mean / 255.0
        contrast[int(row.image_row)] = std / 255.0

        if std < 1.0:
            constant += 1
        if hi == 0:
            all_black += 1
        if lo == 255:
            all_white += 1

        digest_map.setdefault(_digest(image), []).append(
            {
                "image_row": int(row.image_row),
                "image_id": int(row.image_id),
                "split": str(row.split),
                "pool": str(row.pool),
                "species_name": str(row.species_name),
            }
        )

    duplicate_groups = [group for group in digest_map.values() if len(group) > 1]
    cross_split_groups = [
        group for group in duplicate_groups if len({entry["split"] for entry in group}) > 1
    ]

    stats = {
        "n_images": int(n),
        "tensor_files": {
            name: {
                "shape": [int(v) for v in tensor.shape],
                "dtype": str(tensor.dtype),
            }
            for name, tensor in tensors.items()
        },
        "invalid_references": int(invalid_refs),
        "bad_shape": int(bad_shape),
        "bad_dtype": int(bad_dtype),
        "bad_range": int(bad_range),
        "near_constant_images": int(constant),
        "all_black_images": int(all_black),
        "all_white_images": int(all_white),
        "brightness_mean": round(float(brightness.mean()), 4),
        "brightness_std": round(float(brightness.std()), 4),
        "brightness_min": round(float(brightness.min()), 4),
        "brightness_max": round(float(brightness.max()), 4),
        "contrast_mean": round(float(contrast.mean()), 4),
        "contrast_min": round(float(contrast.min()), 4),
        "n_exact_duplicate_groups": int(len(duplicate_groups)),
        "n_cross_split_duplicate_groups": int(len(cross_split_groups)),
        "duplicate_groups": duplicate_groups,
    }
    return stats, {"brightness": brightness.tolist(), "contrast": contrast.tolist()}


def compute_train_normalization(
    images: pd.DataFrame,
    tensors: dict[str, torch.Tensor],
    split: str = "train",
    chunk_size: int = 256,
) -> dict[str, Any]:
    """Calcule moyenne et écart-type par canal sur le split train uniquement."""
    rows = images.loc[images["split"] == split].sort_values("image_row")
    if rows.empty:
        raise ValueError(f"Aucune image pour le split {split}.")

    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sumsq = np.zeros(3, dtype=np.float64)
    count = 0

    indices = rows["tensor_index"].to_numpy(np.int64)
    files = rows["tensor_file"].to_numpy()
    for tensor_file in sorted(set(files.tolist())):
        tensor = tensors[tensor_file]
        subset = indices[files == tensor_file]
        for start in range(0, len(subset), chunk_size):
            batch = tensor[subset[start : start + chunk_size]].numpy().astype(np.float64) / 255.0
            channel_sum += batch.sum(axis=(0, 2, 3))
            channel_sumsq += np.square(batch).sum(axis=(0, 2, 3))
            count += batch.shape[0] * batch.shape[2] * batch.shape[3]

    mean = channel_sum / count
    variance = channel_sumsq / count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0.0))

    return {
        "split_used": split,
        "n_images": int(len(rows)),
        "pixel_scale": "0-1",
        "mean": [round(float(v), 6) for v in mean],
        "std": [round(float(v), 6) for v in std],
    }


def save_image_assets(
    image_stats: dict[str, Any],
    normalization: dict[str, Any],
    brightness: list[float],
    contrast: list[float],
) -> dict[str, str]:
    """Sauvegarde la configuration image et les statistiques par image."""
    PROCESSED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    np.save(PROCESSED_IMAGES_DIR / "image_brightness.npy", np.asarray(brightness, dtype=np.float32))
    np.save(PROCESSED_IMAGES_DIR / "image_contrast.npy", np.asarray(contrast, dtype=np.float32))

    dataset_mean = normalization["mean"]
    dataset_std = normalization["std"]
    transform_config = {
        "source_tensor": "imgs_*_128x128.pth (NCHW, uint8)",
        "image_size": IMAGE_SIZE,
        "normalization_default": "imagenet",
        "imagenet": {
            "mean": [round(float(v), 6) for v in IMAGENET_MEAN],
            "std": [round(float(v), 6) for v in IMAGENET_STD],
        },
        "dataset_train": normalization,
        "transforms": describe_transforms(IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD),
        "note": (
            "ImageNet est utilisé par défaut pour rester compatible avec les "
            "modèles pré-entraînés. Les statistiques du train sont fournies "
            "pour un entraînement from scratch."
        ),
    }
    transform_path = PROCESSED_IMAGES_DIR / "transform_config.json"
    transform_path.write_text(
        json.dumps(transform_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["transform_config"] = str(transform_path)

    norm_path = PROCESSED_IMAGES_DIR / "normalization_stats.json"
    norm_path.write_text(
        json.dumps(
            {
                "dataset_train": normalization,
                "imagenet": {
                    "mean": list(IMAGENET_MEAN),
                    "std": list(IMAGENET_STD),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    paths["normalization_stats"] = str(norm_path)

    validation_path = PROCESSED_IMAGES_DIR / "image_validation.json"
    validation_path.write_text(
        json.dumps(image_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["image_validation"] = str(validation_path)

    return paths
