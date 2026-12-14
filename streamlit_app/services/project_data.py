"""Accès aux métadonnées, noms de classes et rapports gelés du projet."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from . import config


class ProjectDataError(RuntimeError):
    """Erreur lisible liée à un artefact du projet absent ou incohérent."""


@dataclass(frozen=True)
class ClassInfo:
    label: int
    species_id: int
    species_name: str

    @property
    def display_name(self) -> str:
        # Seul le formatage d'affichage est modifié ; le nom source reste intact.
        return self.species_name.replace("_", " ")

    @property
    def cub_code(self) -> str:
        return f"{self.species_id:03d}"


@dataclass(frozen=True)
class ModelMetrics:
    name: str
    n: int
    accuracy: float
    f1_macro: float
    f1_weighted: float
    top3: float
    top5: float


@dataclass(frozen=True)
class ProjectMetrics:
    fusion: ModelMetrics
    image_only: ModelMetrics
    text_only: ModelMetrics
    checkpoint_sha256: str
    evaluation_date: str
    n_test_images: int


@dataclass(frozen=True)
class DatasetSummary:
    n_images: int
    n_species: int
    n_captions: int
    n_supervised_images: int
    n_supervised_classes: int
    n_zero_shot_images: int
    n_zero_shot_classes: int
    n_train: int
    n_val: int
    n_test: int
    image_size: int


@lru_cache(maxsize=1)
def load_class_catalog() -> tuple[ClassInfo, ...]:
    """Charge les 150 noms Seen, indexés exactement par label 0..149."""
    if not config.CLASS_MAPPING.is_file():
        raise ProjectDataError(f"Mapping des classes introuvable : {config.CLASS_MAPPING}")

    frame = pd.read_csv(config.CLASS_MAPPING)
    required = {"species_id", "species_name", "label", "pool"}
    if not required.issubset(frame.columns):
        raise ProjectDataError("Le mapping des classes ne contient pas les colonnes attendues.")

    supervised = frame[frame["pool"] == "train_val"].sort_values("label")
    labels = supervised["label"].to_numpy(dtype=int)
    if labels.tolist() != list(range(config.NUM_CLASSES)):
        raise ProjectDataError("Les labels supervisés ne couvrent pas exactement 0–149.")
    if supervised["species_name"].duplicated().any():
        raise ProjectDataError("Deux classes supervisées partagent le même nom.")
    if len(supervised) != config.NUM_CLASSES:
        raise ProjectDataError(
            f"{len(supervised)} classes Seen trouvées au lieu de {config.NUM_CLASSES}."
        )

    return tuple(
        ClassInfo(
            label=int(row.label),
            species_id=int(row.species_id),
            species_name=str(row.species_name),
        )
        for row in supervised.itertuples(index=False)
    )


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ProjectDataError(f"Rapport introuvable : {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectDataError(f"Rapport illisible : {path.name}") from exc


def _metric(name: str, payload: dict[str, Any]) -> ModelMetrics:
    metrics = payload.get("metrics", payload)
    required = ("accuracy", "f1_macro", "f1_weighted", "top3_accuracy", "top5_accuracy", "n")
    missing = [key for key in required if key not in metrics]
    if missing:
        raise ProjectDataError(f"Métriques manquantes pour {name} : {missing}")
    return ModelMetrics(
        name=name,
        n=int(metrics["n"]),
        accuracy=float(metrics["accuracy"]),
        f1_macro=float(metrics["f1_macro"]),
        f1_weighted=float(metrics["f1_weighted"]),
        top3=float(metrics["top3_accuracy"]),
        top5=float(metrics["top5_accuracy"]),
    )


@lru_cache(maxsize=1)
def load_project_metrics() -> ProjectMetrics:
    """Charge les métriques expérimentales exactes, sans recalcul ni invention."""
    fusion_payload = _read_json(config.F2_METRICS)
    image_payload = _read_json(config.IMAGE_METRICS)
    text_payload = _read_json(config.TEXT_METRICS)

    fusion = _metric("F2 · Early Fusion", fusion_payload["test"]["metrics"])
    image = _metric("Image-only", image_payload["metrics"])
    text = _metric("Text-only E2", text_payload["metrics"])

    checkpoint = fusion_payload.get("checkpoint", {})
    checkpoint_sha = str(checkpoint.get("sha256", ""))
    if checkpoint_sha != config.EXPECTED_SHA256["f2"]:
        raise ProjectDataError(
            "Le rapport F2 ne correspond pas au checkpoint seed 44 attendu."
        )

    return ProjectMetrics(
        fusion=fusion,
        image_only=image,
        text_only=text,
        checkpoint_sha256=checkpoint_sha,
        evaluation_date=str(fusion_payload.get("created_at", "")),
        n_test_images=int(fusion.n),
    )


@lru_cache(maxsize=1)
def load_dataset_summary() -> DatasetSummary:
    payload = _read_json(config.PREPROCESSING_SUMMARY)
    dataset = payload["dataset"]
    splits = payload["splits"]
    settings = payload["config"]
    return DatasetSummary(
        n_images=int(dataset["n_images"]),
        n_species=int(dataset["n_species"]),
        n_captions=int(dataset["n_captions"]),
        n_supervised_images=int(dataset["n_supervised_images"]),
        n_supervised_classes=int(settings["n_train_val_classes"]),
        n_zero_shot_images=int(dataset["n_zero_shot_images"]),
        n_zero_shot_classes=int(settings["n_zero_shot_classes"]),
        n_train=int(splits["n_train_images"]),
        n_val=int(splits["n_val_images"]),
        n_test=int(splits["n_test_images"]),
        image_size=int(settings["image_size"]),
    )


def format_percent(value: float, digits: int = 2) -> str:
    """Formate un ratio en pourcentage français, sans arrondi abusif."""
    return f"{100.0 * value:.{digits}f} %".replace(".", ",")


def format_int(value: int) -> str:
    """Sépare les milliers par une espace, convention française."""
    return f"{int(value):,}".replace(",", " ")
