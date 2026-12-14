"""Accès aux données Text-only de la Phase 3.

Règles strictes :
  - seuls les splits train / validation / test interne sont lus ;
  - le split zero-shot et le tenseur zero-shot ne sont jamais ouverts ;
  - aucune image n'est chargée : les features sont TF-IDF ou GloVe ;
  - les splits de Phase 2 ne sont jamais recréés ni modifiés.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset

from . import config


def _require_file(path: Path, label: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} introuvable : {path}")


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


def load_full_captions_table() -> pd.DataFrame:
    """Table complète, utilisée uniquement par le préflight et l'audit."""
    _require_file(config.CAPTIONS_CSV, "Table des descriptions")
    columns = [
        "image_row",
        "image_id",
        "species_name",
        "label",
        "pool",
        "split",
        "caption_index",
        "caption_row",
        "description_original",
        "description_clean",
        "description_tfidf",
    ]
    return pd.read_csv(config.CAPTIONS_CSV, usecols=columns)


def load_full_images_table() -> pd.DataFrame:
    """Table complète des images, utilisée uniquement par le préflight."""
    _require_file(config.IMAGES_CSV, "Table des images")
    columns = [
        "image_id",
        "species_name",
        "label",
        "pool",
        "split",
        "n_captions",
        "n_unique_captions",
        "image_row",
    ]
    return pd.read_csv(config.IMAGES_CSV, usecols=columns)


@dataclass
class SplitData:
    """Un split supervisé, avec ses features optionnelles."""

    split: str
    images: pd.DataFrame
    captions: pd.DataFrame
    labels: np.ndarray
    image_ids: np.ndarray
    species: list[str]
    image_rows: np.ndarray
    caption_rows: np.ndarray  # (n_images, 10)
    tfidf: sparse.csr_matrix | None = None
    glove_mean: np.ndarray | None = None

    @property
    def n_images(self) -> int:
        return len(self.images)


@dataclass
class TextData:
    """Conteneur des trois splits supervisés et des ressources partagées."""

    train: SplitData
    val: SplitData
    test: SplitData
    class_names: list[str]
    token_ids: np.ndarray | None = None
    embeddings: np.ndarray | None = None
    image_glove_mean: np.ndarray | None = None

    @property
    def splits(self) -> dict[str, SplitData]:
        return {"train": self.train, "val": self.val, "test": self.test}


def load_split_tables(split: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Charge et vérifie un split image/description de Phase 2."""
    if split not in config.EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"Split supervisé inconnu : {split}")
    _require_file(config.SPLIT_IMAGES_CSV[split], f"Images {split}")
    _require_file(config.SPLIT_CAPTIONS_CSV[split], f"Descriptions {split}")

    images = pd.read_csv(config.SPLIT_IMAGES_CSV[split])
    captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV[split])
    images = images.sort_values("image_row").reset_index(drop=True)
    captions = captions.sort_values(
        ["image_row", "caption_index"]
    ).reset_index(drop=True)

    expected_images = config.EXPECTED_SPLIT_COUNTS[split]
    expected_captions = config.EXPECTED_CAPTION_COUNTS[split]
    if len(images) != expected_images:
        raise ValueError(
            f"Split {split} : {len(images)} images au lieu de {expected_images}."
        )
    if len(captions) != expected_captions:
        raise ValueError(
            f"Split {split} : {len(captions)} descriptions au lieu de {expected_captions}."
        )
    if images["image_id"].duplicated().any():
        raise ValueError(f"Split {split} : image_id dupliqué dans les images.")
    if images["image_row"].duplicated().any():
        raise ValueError(f"Split {split} : image_row dupliqué dans les images.")
    if not images["image_row"].is_monotonic_increasing:
        raise ValueError(f"Split {split} : image_row non trié.")
    if not captions["caption_row"].is_monotonic_increasing:
        raise ValueError(f"Split {split} : caption_row non trié.")
    if set(images["split"].astype(str)) != {split}:
        raise ValueError(f"Split {split} : colonne split incohérente dans les images.")
    if set(captions["split"].astype(str)) != {split}:
        raise ValueError(f"Split {split} : colonne split incohérente dans les descriptions.")

    labels = images["label"].to_numpy(dtype=np.int64)
    if labels.min() < 0 or labels.max() >= config.NUM_CLASSES:
        raise ValueError(f"Split {split} : labels hors 0–149.")
    if sorted(np.unique(labels).tolist()) != list(range(config.NUM_CLASSES)):
        raise ValueError(f"Split {split} : toutes les classes 0–149 ne sont pas présentes.")

    counts = captions.groupby("image_row").size()
    if len(counts) != expected_images or not (counts == config.NUM_CAPTIONS).all():
        raise ValueError(
            f"Split {split} : chaque image doit avoir exactement "
            f"{config.NUM_CAPTIONS} descriptions."
        )

    expected_repeat = np.repeat(images["image_row"].to_numpy(np.int64), config.NUM_CAPTIONS)
    if not np.array_equal(captions["image_row"].to_numpy(np.int64), expected_repeat):
        raise ValueError(f"Split {split} : descriptions non groupées dans l'ordre des images.")
    expected_caption_index = np.tile(np.arange(config.NUM_CAPTIONS), expected_images)
    if not np.array_equal(
        captions["caption_index"].to_numpy(np.int64), expected_caption_index
    ):
        raise ValueError(f"Split {split} : caption_index non contigu 0–9.")

    # Un même image_id apparaît 10 fois (une par description) : ce n'est pas
    # un doublon anormal. On vérifie le nombre d'images distinctes et les labels.
    if len(set(captions["image_id"].astype(int))) != expected_images:
        raise ValueError(f"Split {split} : nombre d'images incohérent dans les descriptions.")
    cap_labels = captions.groupby("image_id")["label"].nunique()
    if int(cap_labels.max()) != 1:
        raise ValueError(f"Split {split} : une image possède plusieurs labels.")
    cap_label_map = captions.groupby("image_id")["label"].first()
    image_label_map = images.set_index("image_id")["label"]
    if not cap_label_map.sort_index().equals(image_label_map.sort_index()):
        raise ValueError(f"Split {split} : labels images/descriptions désalignés.")

    caption_rows = captions["caption_row"].to_numpy(dtype=np.int64).reshape(
        expected_images, config.NUM_CAPTIONS
    )
    return images, captions, caption_rows


def _load_tfidf(split: str, n_images: int) -> sparse.csr_matrix:
    path = config.SPLIT_TFIDF_MATRIX[split]
    _require_file(path, f"Matrice TF-IDF {split}")
    matrix = sparse.load_npz(path).tocsr().astype(np.float32)
    if matrix.shape != (n_images, config.TFIDF_VOCAB_SIZE):
        raise ValueError(
            f"TF-IDF {split} : forme {matrix.shape} au lieu de "
            f"({n_images}, {config.TFIDF_VOCAB_SIZE})."
        )
    if not np.isfinite(matrix.data).all():
        raise ValueError(f"TF-IDF {split} : valeurs non finies.")
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(f"TF-IDF {split} : vecteurs images non normalisés L2.")
    return matrix


def load_text_data(
    load_tfidf: bool = True,
    load_glove_mean: bool = False,
    load_token_ids: bool = False,
    load_embeddings: bool = False,
    verbose: bool = True,
) -> TextData:
    """Charge uniquement les splits supervisés et les ressources demandées."""
    splits: dict[str, SplitData] = {}
    for split in ("train", "val", "test"):
        images, captions, caption_rows = load_split_tables(split)
        labels = images["label"].to_numpy(dtype=np.int64)
        item = SplitData(
            split=split,
            images=images,
            captions=captions,
            labels=labels,
            image_ids=images["image_id"].to_numpy(dtype=np.int64),
            species=images["species_name"].astype(str).tolist(),
            image_rows=images["image_row"].to_numpy(dtype=np.int64),
            caption_rows=caption_rows,
        )
        if load_tfidf:
            item.tfidf = _load_tfidf(split, len(images))
        splits[split] = item
        if verbose:
            print(
                f"  {split:5s} : {len(images):4d} images | "
                f"{len(captions):5d} descriptions | 150 classes"
            )

    class_names = load_class_names()

    token_ids: np.ndarray | None = None
    embeddings: np.ndarray | None = None
    image_mean: np.ndarray | None = None

    if load_token_ids:
        _require_file(config.CAPTION_TOKEN_IDS, "Séquences GloVe")
        token_ids = np.load(config.CAPTION_TOKEN_IDS, mmap_mode=None)
        expected_shape = (config.EXPECTED_TOTAL_CAPTIONS, config.MAX_LEN)
        if token_ids.shape != expected_shape:
            raise ValueError(
                f"caption_token_ids : forme {token_ids.shape} au lieu de {expected_shape}."
            )
        if token_ids.dtype != np.int32:
            raise ValueError(f"caption_token_ids : dtype {token_ids.dtype} au lieu de int32.")
        max_row = max(int(item.caption_rows.max()) for item in splits.values())
        if max_row >= len(token_ids):
            raise IndexError("caption_row hors bornes dans caption_token_ids.")
        if verbose:
            print(f"  GloVe séquences : {token_ids.shape} | dtype {token_ids.dtype}")

    if load_embeddings:
        _require_file(config.GLOVE_EMBEDDINGS, "Embeddings GloVe")
        embeddings = np.load(config.GLOVE_EMBEDDINGS).astype(np.float32)
        expected_shape = (config.GLOVE_VOCAB_SIZE, config.GLOVE_DIM)
        if embeddings.shape != expected_shape:
            raise ValueError(
                f"glove_embeddings : forme {embeddings.shape} au lieu de {expected_shape}."
            )
        if not np.isfinite(embeddings).all():
            raise ValueError("glove_embeddings : valeurs non finies.")
        if not np.allclose(embeddings[0], 0.0):
            raise ValueError("glove_embeddings : la ligne PAD (0) doit être nulle.")
        if verbose:
            print(f"  GloVe embeddings : {embeddings.shape} | dtype {embeddings.dtype}")

    if load_glove_mean:
        _require_file(config.IMAGE_GLOVE_MEAN, "Moyennes GloVe par image")
        full_mean = np.load(config.IMAGE_GLOVE_MEAN).astype(np.float32)
        if full_mean.shape != (config.EXPECTED_TOTAL_IMAGES, config.GLOVE_DIM):
            raise ValueError(
                f"image_glove_mean : forme {full_mean.shape} au lieu de "
                f"({config.EXPECTED_TOTAL_IMAGES}, {config.GLOVE_DIM})."
            )
        if not np.isfinite(full_mean).all():
            raise ValueError("image_glove_mean : valeurs non finies.")
        if not np.all(np.linalg.norm(full_mean, axis=1) > 0):
            raise ValueError("image_glove_mean : au moins une image a un vecteur nul.")
        for split, item in splits.items():
            item.glove_mean = full_mean[item.image_rows].astype(np.float32)
        image_mean = full_mean
        if verbose:
            print(f"  GloVe moyennes image : {full_mean.shape} | dtype {full_mean.dtype}")

    return TextData(
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        class_names=class_names,
        token_ids=token_ids,
        embeddings=embeddings,
        image_glove_mean=image_mean,
    )


def split_disjointness(images: pd.DataFrame) -> dict[str, int]:
    ids = {
        split: set(images.loc[images["split"] == split, "image_id"].astype(int))
        for split in ("train", "val", "test")
    }
    result: dict[str, int] = {}
    names = list(ids)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            result[f"{left}__{right}"] = len(ids[left] & ids[right])
    return result


def compute_duplicate_audit(
    train_captions: pd.DataFrame,
    test_captions: pd.DataFrame,
) -> dict[str, object]:
    """Reproduit l'audit des correspondances textuelles Train → Test.

    La correspondance « stricte » utilise le texte original exact et le même
    label. Elle ne modifie jamais les splits ; elle sert uniquement d'analyse
    secondaire de robustesse.
    """
    train_text = train_captions["description_original"].fillna("").astype(str)
    test_text = test_captions["description_original"].fillna("").astype(str)
    train_labels = train_captions["label"].to_numpy(dtype=np.int64)
    test_labels = test_captions["label"].to_numpy(dtype=np.int64)

    train_texts = set(train_text.tolist())
    train_pairs = set(zip(train_text.tolist(), train_labels.tolist()))

    any_match = np.fromiter(
        (text in train_texts for text in test_text), dtype=bool, count=len(test_text)
    )
    same_label_match = np.fromiter(
        ((text, int(label)) in train_pairs for text, label in zip(test_text, test_labels)),
        dtype=bool,
        count=len(test_text),
    )

    test_image_ids = test_captions["image_id"].to_numpy(dtype=np.int64)
    test_images = set(test_image_ids.tolist())
    images_with_same_label = set(test_image_ids[same_label_match].tolist())
    strict_ids = sorted(test_images - images_with_same_label)
    strict_image_set = set(strict_ids)
    strict_mask = np.fromiter(
        (int(image_id) in strict_image_set for image_id in test_image_ids),
        dtype=bool,
        count=len(test_image_ids),
    )
    strict_labels = sorted(set(test_labels[strict_mask].tolist()))

    return {
        "n_test_images": int(len(test_images)),
        "n_test_rows": int(len(test_captions)),
        "n_train_texts": int(len(train_texts)),
        "n_test_rows_any_train_match": int(any_match.sum()),
        "n_test_rows_same_label_match": int(same_label_match.sum()),
        "n_test_images_with_same_label_match": int(len(images_with_same_label)),
        "n_test_images_without_same_label_match": int(len(strict_ids)),
        "n_test_classes_without_same_label_match": int(len(strict_labels)),
        "strict_image_ids": [int(value) for value in strict_ids],
        "strict_labels": [int(value) for value in strict_labels],
    }


def stratified_subset_indices(
    labels: np.ndarray, count: int, seed: int = config.SEED
) -> np.ndarray:
    """Sous-ensemble déterministe couvrant un maximum de classes."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    if count >= len(labels):
        return np.arange(len(labels), dtype=np.int64)

    if count >= len(classes):
        chosen_classes = classes
    else:
        chosen_classes = rng.choice(classes, size=count, replace=False)

    selected: list[int] = []
    for label in chosen_classes:
        candidates = np.flatnonzero(labels == label)
        selected.append(int(rng.choice(candidates)))

    if len(selected) < count:
        remaining = np.setdiff1d(
            np.arange(len(labels), dtype=np.int64),
            np.asarray(selected, dtype=np.int64),
            assume_unique=False,
        )
        extra = rng.choice(remaining, size=count - len(selected), replace=False)
        selected.extend(int(value) for value in extra)

    return np.asarray(sorted(selected[:count]), dtype=np.int64)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int = config.SEED,
) -> DataLoader:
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


class IndexDataset(Dataset):
    """Pour E2 : renvoie l'indice global, le label et l'indice global."""

    def __init__(self, labels: np.ndarray, indices: np.ndarray):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_index: int):
        global_index = int(self.indices[local_index])
        return global_index, int(self.labels[global_index]), global_index


class DenseFeatureDataset(Dataset):
    """Pour E3 : features denses déjà calculées."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
    ):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_index: int):
        global_index = int(self.indices[local_index])
        return (
            torch.from_numpy(self.features[global_index]),
            int(self.labels[global_index]),
            global_index,
        )


class CaptionSequenceDataset(Dataset):
    """Pour E4 : 10 séquences de tokens par image."""

    def __init__(
        self,
        token_ids: np.ndarray,
        caption_rows: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
    ):
        self.token_ids = token_ids
        self.caption_rows = np.asarray(caption_rows, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, local_index: int):
        global_index = int(self.indices[local_index])
        rows = self.caption_rows[global_index]
        tokens = np.asarray(self.token_ids[rows], dtype=np.int64)
        return (
            torch.from_numpy(tokens),
            int(self.labels[global_index]),
            global_index,
        )


def species_names_for_labels(labels: Iterable[int], class_names: list[str]) -> list[str]:
    return [class_names[int(label)] for label in labels]
