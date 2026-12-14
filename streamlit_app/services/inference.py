"""Inférence multimodale réelle avec le modèle F2 seed 44.

Le pipeline reproduit exactement `src/phase4/features.py` :

1. image : MobileNetV3-Small gelé → GAP 576 → Linear(576, 512) → Hardswish ;
2. texte : TF-IDF image normalisé L2 → E2 gelé → Linear(15 073, 256) → ReLU ;
3. fusion : LayerNorm(512) + LayerNorm(256) → concat 768 → F2 → softmax.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import config
from .prediction import ModelBundle
from .preprocessing import ImagePayload, TextPayload
from .project_data import ClassInfo

# Même softmax float64 que l'évaluation Phase 4.
from src.phase4.data import softmax as phase4_softmax


class InferenceError(RuntimeError):
    """Erreur interne pendant l'inférence, sans détail technique exposé."""


@dataclass(frozen=True)
class PredictionItem:
    rank: int
    label: int
    species_id: int
    species_name: str
    display_name: str
    cub_code: str
    score: float


@dataclass(frozen=True)
class PredictionResult:
    top5: tuple[PredictionItem, ...]
    predicted: PredictionItem
    margin: float
    n_descriptions: int
    n_ignored_descriptions: int
    recognized_terms: int
    checkpoint_epoch: int


@torch.inference_mode()
def _image_features(bundle: ModelBundle, image_tensor: torch.Tensor) -> torch.Tensor:
    if image_tensor.ndim != 4 or image_tensor.shape[1:] != (3, config.IMAGE_SIZE, config.IMAGE_SIZE):
        raise InferenceError("Le tenseur image n'a pas la forme attendue.")
    features = bundle.image_model.features(image_tensor)
    gap = bundle.image_model.avgpool(features).flatten(1)
    return bundle.image_model.classifier[2](bundle.image_model.classifier[1](gap))


@torch.inference_mode()
def _text_features(bundle: ModelBundle, text_tensor: torch.Tensor) -> torch.Tensor:
    if text_tensor.ndim != 2 or text_tensor.shape[1] != config.TFIDF_VOCAB_SIZE:
        raise InferenceError("Le tenseur textuel n'a pas la forme attendue.")
    return torch.relu(bundle.text_model.net[0](text_tensor))


def _class_item(
    rank: int,
    label: int,
    score: float,
    classes: tuple[ClassInfo, ...],
) -> PredictionItem:
    if not 0 <= label < len(classes):
        raise InferenceError("Un label prédit est hors du catalogue de classes.")
    info = classes[label]
    return PredictionItem(
        rank=rank,
        label=label,
        species_id=info.species_id,
        species_name=info.species_name,
        display_name=info.display_name,
        cub_code=info.cub_code,
        score=float(score),
    )


@torch.inference_mode()
def predict_bird(
    bundle: ModelBundle,
    image: ImagePayload,
    text: TextPayload,
) -> PredictionResult:
    """Exécute le pipeline F2 complet et retourne le Top-5 réel."""
    image_hidden = _image_features(bundle, image.tensor)
    text_hidden = _text_features(bundle, text.tensor)
    logits = bundle.fusion_model(image_hidden, text_hidden)

    if tuple(logits.shape) != (1, config.NUM_CLASSES):
        raise InferenceError("La sortie du modèle n'a pas la dimension attendue.")
    if not torch.isfinite(logits).all():
        raise InferenceError("Le modèle a produit des scores non finis.")

    scores = phase4_softmax(logits.detach().cpu().numpy().astype(np.float64)).ravel()
    if scores.shape != (config.NUM_CLASSES,) or not np.isfinite(scores).all():
        raise InferenceError("Les scores du modèle sont invalides.")
    if abs(float(scores.sum()) - 1.0) > 1e-6:
        raise InferenceError("Les scores du modèle ne forment pas une distribution valide.")

    order = np.argsort(-scores, kind="stable")[:5]
    if len(order) != 5:
        raise InferenceError("Le classement Top-5 est incomplet.")

    top5 = tuple(
        _class_item(rank, int(label), float(scores[int(label)]), bundle.classes)
        for rank, label in enumerate(order, start=1)
    )
    if len({item.label for item in top5}) != 5:
        raise InferenceError("Le classement Top-5 contient des doublons.")

    margin = float(top5[0].score - top5[1].score)
    return PredictionResult(
        top5=top5,
        predicted=top5[0],
        margin=margin,
        n_descriptions=len(text.descriptions),
        n_ignored_descriptions=len(text.ignored_lines),
        recognized_terms=text.recognized_terms,
        checkpoint_epoch=bundle.checkpoint_epoch,
    )
