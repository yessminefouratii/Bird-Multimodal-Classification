"""Prédiction individuelle zéro-shot CLIP sur les 50 classes Unseen.

Protocole strictement repris de la Phase 5 :
CLIP ViT-B/32 gelé, prétraitement officiel, 50 noms officiels, sept prompts
figés, prototypes ZS-2 (moyenne des embeddings L2-normalisés re-normalisée),
similarité cosinus et Top-5. Aucun entraînement, aucune lecture de labels
Unseen, aucun artefact expérimental n'est écrit.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from . import config
from .preprocessing import ImagePayload

logger = logging.getLogger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
PHASE5_DIR = PROJECT_ROOT / "scripts" / "phase5_zero_shot"
if str(PHASE5_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE5_DIR))

# Imports Phase 5 réels : ne pas dupliquer les prompts ni les templates.
from clip_model import (  # noqa: E402
    build_class_table,
    build_prompt_table,
    encode_text_prototypes,
    extract_feature_tensor,
    load_clip,
)
from common import CACHE_DIR, CLASS_MAPPING_CSV, MODEL_ID, MODEL_REVISION, PROMPT_TEMPLATES  # noqa: E402

CLIP_PROJECTION_DIM = 512
CLIP_N_CLASSES = 50
CLIP_N_TEMPLATES = len(PROMPT_TEMPLATES)
CLIP_VARIANT = "ZS-2"

CACHED_CLASSES = CACHE_DIR / "unseen_classes.csv"
CACHED_ZS2_PROTOTYPES = CACHE_DIR / "clip_text_zs2.npy"
CACHED_ZS1_PROTOTYPES = CACHE_DIR / "clip_text_zs1.npy"


class ClipZeroShotError(RuntimeError):
    """Erreur interne du pipeline CLIP, sans trace technique exposée."""


@dataclass(frozen=True)
class ClipPredictionItem:
    rank: int
    label: int
    species_id: int
    species_name: str
    display_name: str
    score: float  # similarité cosinus brute, non probabilité


@dataclass(frozen=True)
class ClipZeroShotBundle:
    model: Any
    processor: Any
    classes: tuple[dict[str, Any], ...]
    text_prototypes: np.ndarray
    variant: str
    model_id: str
    revision: str
    n_templates: int


@dataclass(frozen=True)
class ClipZeroShotResult:
    top5: tuple[ClipPredictionItem, ...]
    predicted: ClipPredictionItem
    variant: str
    margin: float


def _l2_normalize(array: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(array, axis=axis, keepdims=True)
    return array / np.clip(norm, 1e-12, None)


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [dict(row) for row in frame.to_dict(orient="records")]


def _load_classes_and_prototypes(model: Any, processor: Any, variant: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Charge les caches Phase 5 en lecture seule, sinon les recalcule en mémoire."""
    cached_prototypes = CACHED_ZS2_PROTOTYPES if variant == "ZS-2" else CACHED_ZS1_PROTOTYPES
    if CACHED_CLASSES.is_file() and cached_prototypes.is_file():
        classes_frame = pd.read_csv(CACHED_CLASSES)
        prototypes = np.load(cached_prototypes, allow_pickle=False)
    else:
        classes_frame = build_class_table()
        prompts = build_prompt_table(classes_frame)
        zs1, zs2, _all7 = encode_text_prototypes(model, processor, classes_frame, prompts)
        prototypes = zs2 if variant == "ZS-2" else zs1

    if len(classes_frame) != CLIP_N_CLASSES:
        raise ClipZeroShotError(f"Le périmètre CLIP doit contenir 50 classes Unseen, reçu {len(classes_frame)}.")
    if prototypes.shape != (CLIP_N_CLASSES, CLIP_PROJECTION_DIM):
        raise ClipZeroShotError(f"Prototypes textuels incompatibles : {prototypes.shape}.")

    classes = _records(classes_frame.sort_values("target").reset_index(drop=True))
    # Les prototypes sont déjà triés par `target` ; on restitue explicitement
    # l'ordre 0..49 pour éviter tout décalage de classes.
    order = classes_frame.sort_values("target").reset_index(drop=True)
    if "target" in order.columns:
        targets = order["target"].astype(int).to_numpy()
        if not np.array_equal(targets, np.arange(CLIP_N_CLASSES)):
            raise ClipZeroShotError("Les targets CLIP ne sont pas contiguës de 0 à 49.")
    prototypes = np.asarray(prototypes, dtype=np.float32)
    prototypes = _l2_normalize(prototypes).astype(np.float32)
    return classes, prototypes


@st.cache_resource(show_spinner=False, max_entries=1)
def get_clip_zero_shot_bundle(variant: str = CLIP_VARIANT) -> ClipZeroShotBundle:
    """Charge CLIP une seule fois, gelé, sans écrire dans les artefacts."""
    if variant not in {"ZS-1", "ZS-2"}:
        raise ClipZeroShotError("Variante CLIP inconnue.")
    try:
        model, processor = load_clip(load_processor=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        classes, prototypes = _load_classes_and_prototypes(model, processor, variant)
    except Exception as exc:
        raise ClipZeroShotError("Le modèle CLIP ou les artefacts de la Phase 5 sont indisponibles.") from exc

    if len(classes) != CLIP_N_CLASSES or prototypes.shape != (CLIP_N_CLASSES, CLIP_PROJECTION_DIM):
        raise ClipZeroShotError("Le périmètre CLIP chargé n'est pas valide.")
    return ClipZeroShotBundle(
        model=model,
        processor=processor,
        classes=tuple(classes),
        text_prototypes=prototypes,
        variant=variant,
        model_id=MODEL_ID,
        revision=MODEL_REVISION,
        n_templates=CLIP_N_TEMPLATES if variant == "ZS-2" else 1,
    )


def _species_name(row: dict[str, Any]) -> str:
    value = row.get("species_name") or row.get("class_name") or row.get("prompt_name") or ""
    return str(value)


def _prompt_name(row: dict[str, Any]) -> str:
    return str(row.get("prompt_name") or _species_name(row).replace("_", " "))


@torch.inference_mode()
def predict_clip_zero_shot(bundle: ClipZeroShotBundle, image: ImagePayload) -> ClipZeroShotResult:
    """Classification individuelle d'une image parmi les 50 classes Unseen."""
    try:
        pil_image = image.image.convert("RGB")
        inputs = bundle.processor(images=pil_image, return_tensors="pt", padding=True)
        image_features = extract_feature_tensor(bundle.model.get_image_features(**inputs))
        image_features = image_features.detach().cpu().float().numpy()
    except Exception as exc:
        raise ClipZeroShotError("Le prétraitement ou l'encodage CLIP de l'image a échoué.") from exc

    if image_features.shape != (1, CLIP_PROJECTION_DIM):
        raise ClipZeroShotError(f"Embedding image incompatible : {image_features.shape}.")
    if not np.isfinite(image_features).all():
        raise ClipZeroShotError("CLIP a produit un embedding image non fini.")

    image_embedding = _l2_normalize(image_features, axis=-1).astype(np.float32)
    scores = (image_embedding @ bundle.text_prototypes.T).ravel()
    if scores.shape != (CLIP_N_CLASSES,) or not np.isfinite(scores).all():
        raise ClipZeroShotError("Les scores de similarité CLIP sont invalides.")

    order = np.argsort(-scores, kind="stable")[:5]
    top5: list[ClipPredictionItem] = []
    for rank, label_raw in enumerate(order, start=1):
        label = int(label_raw)
        row = bundle.classes[label]
        species_name = _species_name(row)
        species_id = int(row.get("species_id", -1))
        top5.append(
            ClipPredictionItem(
                rank=rank,
                label=label,
                species_id=species_id,
                species_name=species_name,
                display_name=species_name.replace("_", " "),
                score=float(scores[label]),
            )
        )

    if len(top5) != 5 or len({item.label for item in top5}) != 5:
        raise ClipZeroShotError("Le classement Top-5 CLIP est incomplet.")
    predicted = top5[0]
    return ClipZeroShotResult(
        top5=tuple(top5),
        predicted=predicted,
        variant=bundle.variant,
        margin=float(top5[0].score - top5[1].score),
    )


def clip_result_frame(result: ClipZeroShotResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Rang": item.rank,
                "Espèce": item.display_name,
                "Nom CUB": item.species_name,
                "Score cosinus": item.score,
                "species_id": item.species_id,
            }
            for item in result.top5
        ]
    )


def provenance() -> dict[str, str]:
    return {"model_id": MODEL_ID, "revision": MODEL_REVISION, "class_mapping": str(CLASS_MAPPING_CSV)}
