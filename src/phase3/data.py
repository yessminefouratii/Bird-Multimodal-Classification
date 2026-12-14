"""Accès aux données pour le modèle Image-only de Phase 3.

Règles strictes :
  - seuls `dataset_images.csv`, `class_mapping.csv` et le tenseur
    `imgs_train_val_128x128.pth` sont lus ;
  - le tenseur zero-shot `imgs_test_128x128.pth` n'est jamais ouvert ;
  - aucune description, aucun caption, aucun TF-IDF, aucun GloVe.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import config


@dataclass
class SupervisedData:
    """Conteneur des trois splits supervisés et des noms de classes."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    class_names: list[str]
    images: torch.Tensor


def _require_file(path: Path, label: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} introuvable : {path}")


def load_images_table() -> pd.DataFrame:
    """Charge la table d'images préparée en Phase 2 (lecture seule)."""
    _require_file(config.IMAGES_CSV, "Table d'images")
    frame = pd.read_csv(config.IMAGES_CSV)
    expected_columns = {
        "image_id",
        "tensor_file",
        "tensor_index",
        "species_id",
        "species_name",
        "label",
        "pool",
        "split",
    }
    missing = expected_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {config.IMAGES_CSV} : {sorted(missing)}")
    return frame


def load_class_names() -> list[str]:
    """Retourne les 150 noms d'espèces indexés par label 0–149."""
    _require_file(config.CLASS_MAPPING_CSV, "Mapping des classes")
    mapping = pd.read_csv(config.CLASS_MAPPING_CSV)
    supervised = mapping[mapping["pool"] == "train_val"].sort_values("label")
    labels = supervised["label"].to_numpy(dtype=np.int64)
    if labels.tolist() != list(range(config.NUM_CLASSES)):
        raise ValueError(
            "Le mapping supervisé ne couvre pas exactement les labels 0–149 : "
            f"{labels.min()}–{labels.max()} ({len(labels)} classes)."
        )
    names = supervised["species_name"].astype(str).tolist()
    if len(set(names)) != config.NUM_CLASSES:
        raise ValueError("Noms d'espèces non uniques dans class_mapping.csv.")
    return names


def split_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Extrait train/val/test en vérifiant les effectifs attendus."""
    frames: dict[str, pd.DataFrame] = {}
    for split, expected in config.EXPECTED_SPLIT_COUNTS.items():
        subset = frame[frame["split"] == split].reset_index(drop=True)
        if len(subset) != expected:
            raise ValueError(
                f"Split {split} : {len(subset)} images au lieu de {expected} attendues."
            )
        labels = sorted(subset["label"].unique().tolist())
        if labels != list(range(config.NUM_CLASSES)):
            raise ValueError(
                f"Split {split} : labels {labels[:3]}…{labels[-3:]} "
                f"({len(labels)} classes) au lieu de 0–149."
            )
        frames[split] = subset
    return frames


def load_train_val_tensor(verbose: bool = True) -> torch.Tensor:
    """Charge le seul tenseur autorisé, contenant train/val/test interne.

    Le chemin est comparé à celui du tenseur zero-shot pour empêcher toute
    utilisation accidentelle.
    """
    path = Path(config.TRAIN_VAL_TENSOR).resolve()
    if path == Path(config.ZERO_SHOT_TENSOR).resolve():
        raise RuntimeError("Le tenseur zero-shot ne doit jamais être chargé en Phase 3 Image-only.")
    _require_file(path, "Tenseur train/val/test")
    if verbose:
        print(f"Chargement du tenseur image : {path}")
    images = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Le tenseur attendu est un torch.Tensor, reçu {type(images).__name__}.")
    expected_shape = (config.TRAIN_VAL_TENSOR_LENGTH, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    if tuple(images.shape) != expected_shape:
        raise ValueError(f"Forme du tenseur {tuple(images.shape)} au lieu de {expected_shape}.")
    if images.dtype != torch.uint8:
        raise TypeError(f"Type du tenseur {images.dtype} au lieu de torch.uint8.")
    if verbose:
        print(
            f"  forme {tuple(images.shape)} | dtype {images.dtype} | "
            f"min {int(images.min())} | max {int(images.max())}"
        )
    return images


def load_supervised_data(verbose: bool = True) -> SupervisedData:
    """Charge table, splits, mapping et tenseur en une seule opération."""
    frame = load_images_table()
    frames = split_frames(frame)
    class_names = load_class_names()
    for split, subset in frames.items():
        files = set(subset["tensor_file"].astype(str))
        if files != {config.TRAIN_VAL_TENSOR_FILE}:
            raise ValueError(
                f"Split {split} : tenseurs inattendus {sorted(files)} ; "
                f"seul {config.TRAIN_VAL_TENSOR_FILE} est autorisé."
            )
    images = load_train_val_tensor(verbose=verbose)
    indices = np.concatenate([subset["tensor_index"].to_numpy() for subset in frames.values()])
    if indices.min() < 0 or indices.max() >= len(images):
        raise IndexError("Index de tenseur hors bornes pour au moins un split supervisé.")
    return SupervisedData(
        train=frames["train"],
        val=frames["val"],
        test=frames["test"],
        class_names=class_names,
        images=images,
    )


def split_disjointness(frame: pd.DataFrame) -> dict[str, int]:
    """Compte les intersections d'image_id entre splits supervisés."""
    ids = {
        split: set(frame.loc[frame["split"] == split, "image_id"].astype(int))
        for split in ("train", "val", "test")
    }
    result: dict[str, int] = {}
    names = list(ids)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            result[f"{left}__{right}"] = len(ids[left] & ids[right])
    return result


class BirdImageDataset(Dataset):
    """Dataset image-only : renvoie (image normalisée, label, index de ligne)."""

    def __init__(
        self,
        frame: pd.DataFrame,
        images: torch.Tensor,
        transform,
    ) -> None:
        if transform is None:
            raise ValueError("Une transformation est obligatoire.")
        self.frame = frame.reset_index(drop=True)
        self.images = images
        self.transform = transform
        self.tensor_indices = self.frame["tensor_index"].to_numpy(dtype=np.int64)
        self.labels = self.frame["label"].to_numpy(dtype=np.int64)
        self.image_ids = self.frame["image_id"].to_numpy(dtype=np.int64)
        self.species = self.frame["species_name"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        tensor_index = int(self.tensor_indices[index])
        image = self.images[tensor_index]
        image = self.transform(image)
        return image, int(self.labels[index]), int(index)


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int = config.SEED,
) -> DataLoader:
    """DataLoader CPU-only, sans worker, avec mélange reproductible."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=config.NUM_WORKERS,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )


def subset_dataset(dataset: BirdImageDataset, count: int, seed: int = config.SEED) -> Dataset:
    """Sous-ensemble déterministe pour le smoke test."""
    from torch.utils.data import Subset

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(count, len(dataset)), replace=False)
    return Subset(dataset, sorted(int(i) for i in indices))


def species_names_for_labels(labels: Iterable[int], class_names: list[str]) -> list[str]:
    return [class_names[int(label)] for label in labels]
