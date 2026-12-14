"""Chargement unique et vérifié des artefacts F2, Image-only et E2.

Les classes d'architecture proviennent des modules d'origine (`src.phase3`,
`src.phase3_text`, `src.phase4`). Aucun modèle n'est reconstruit
approximativement et aucun poids n'est modifié.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import torch

from . import config

# `services.config` ajoute la racine du projet à `sys.path` avant ces imports.
from src.phase3.model import build_model as build_image_model
from src.phase3.model import parameter_counts as image_parameter_counts
from src.phase3_text.model import TFIDFMLP
from src.phase4.fusion import EarlyFusion, expected_parameter_count

from .project_data import ClassInfo, load_class_catalog


class ArtifactError(RuntimeError):
    """Artefact absent, corrompu ou incompatible avec le modèle attendu."""


@dataclass(frozen=True)
class ModelBundle:
    fusion_model: EarlyFusion
    image_model: torch.nn.Module
    text_model: TFIDFMLP
    vectorizer: Any
    classes: tuple[ClassInfo, ...]
    checkpoint_epoch: int
    checkpoint_sha256: str
    loaded_at: datetime


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise ArtifactError(f"{label} introuvable : {path}")


def _verify_sha(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ArtifactError(
            f"{label} ne correspond pas à l'empreinte attendue. "
            "L'interface refuse d'utiliser un artefact non vérifié."
        )
    return actual


def _load_torch(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # checkpoint local, message utilisateur synthétique
        raise ArtifactError(f"Impossible de charger {label}.") from exc
    if not isinstance(payload, dict):
        raise ArtifactError(f"Le contenu de {label} n'est pas un checkpoint valide.")
    return payload


def _same_class_names(checkpoint_names: Any, catalog: tuple[ClassInfo, ...], label: str) -> None:
    expected = [item.species_name for item in catalog]
    if not isinstance(checkpoint_names, (list, tuple)) or list(checkpoint_names) != expected:
        raise ArtifactError(
            f"Les noms de classes de {label} ne correspondent pas au mapping 0–149."
        )


@torch.inference_mode()
def _validate_shapes(bundle: ModelBundle) -> None:
    """Vérifie les interfaces sur des tenseurs factices, sans données du projet."""
    image = torch.zeros((1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=torch.float32)
    text = torch.zeros((1, config.TFIDF_VOCAB_SIZE), dtype=torch.float32)

    features = bundle.image_model.features(image)
    gap = bundle.image_model.avgpool(features).flatten(1)
    image_hidden = bundle.image_model.classifier[2](
        bundle.image_model.classifier[1](gap)
    )
    text_hidden = torch.relu(bundle.text_model.net[0](text))
    logits = bundle.fusion_model(image_hidden, text_hidden)

    if tuple(image_hidden.shape) != (1, 512):
        raise ArtifactError("La représentation visuelle F2 n'est pas de dimension 512.")
    if tuple(text_hidden.shape) != (1, config.TEXT_HIDDEN_DIM):
        raise ArtifactError("La représentation textuelle F2 n'est pas de dimension 256.")
    if tuple(logits.shape) != (1, config.NUM_CLASSES):
        raise ArtifactError("La sortie F2 n'a pas 150 dimensions.")
    if not (
        torch.isfinite(image_hidden).all()
        and torch.isfinite(text_hidden).all()
        and torch.isfinite(logits).all()
    ):
        raise ArtifactError("Le modèle a produit des valeurs non finies au chargement.")


def load_models(strict_hashes: bool = True) -> ModelBundle:
    """Charge et vérifie tous les artefacts ; opération destinée au cache Streamlit."""
    for path, label in (
        (config.F2_CHECKPOINT, "Checkpoint F2"),
        (config.IMAGE_CHECKPOINT, "Checkpoint Image-only"),
        (config.TEXT_CHECKPOINT, "Checkpoint Text-only E2"),
        (config.TFIDF_VECTORIZER, "Vectoriseur TF-IDF"),
    ):
        _require_file(path, label)

    if strict_hashes:
        f2_hash = _verify_sha(config.F2_CHECKPOINT, config.EXPECTED_SHA256["f2"], "F2 seed 44")
        _verify_sha(
            config.IMAGE_CHECKPOINT,
            config.EXPECTED_SHA256["image_only"],
            "Image-only",
        )
        _verify_sha(
            config.TEXT_CHECKPOINT,
            config.EXPECTED_SHA256["text_only"],
            "Text-only E2",
        )
    else:
        f2_hash = sha256_file(config.F2_CHECKPOINT)

    catalog = load_class_catalog()
    if len(catalog) != config.NUM_CLASSES:
        raise ArtifactError("Le catalogue de classes n'est pas complet.")

    fusion_checkpoint = _load_torch(config.F2_CHECKPOINT, "F2")
    image_checkpoint = _load_torch(config.IMAGE_CHECKPOINT, "Image-only")
    text_checkpoint = _load_torch(config.TEXT_CHECKPOINT, "Text-only E2")

    fusion_config = fusion_checkpoint.get("config", {})
    if fusion_config.get("fusion") != "F2" or int(fusion_config.get("seed", -1)) != 44:
        raise ArtifactError("Le checkpoint chargé n'est pas F2 seed 44.")
    if bool(fusion_checkpoint.get("test_used_for_selection", True)):
        raise ArtifactError("Le checkpoint F2 a été sélectionné avec le Test : chargement refusé.")
    if fusion_config.get("input_image") != "v512 (512)":
        raise ArtifactError("L'entrée image de F2 n'est pas v512 (512).")
    if fusion_config.get("input_text") != "h256 (256)":
        raise ArtifactError("L'entrée texte de F2 n'est pas h256 (256).")

    _same_class_names(fusion_checkpoint.get("class_names"), catalog, "F2")
    _same_class_names(image_checkpoint.get("class_names"), catalog, "Image-only")
    _same_class_names(text_checkpoint.get("class_names"), catalog, "Text-only E2")

    if str(text_checkpoint.get("experiment")) != "E2":
        raise ArtifactError("Le checkpoint texte n'est pas l'expérience E2 retenue.")

    image_model = build_image_model(pretrained=False, num_classes=config.NUM_CLASSES)
    image_state = image_checkpoint.get("model_state")
    if image_state is None:
        raise ArtifactError("Le checkpoint Image-only ne contient pas model_state.")
    try:
        image_model.load_state_dict(image_state, strict=True)
    except RuntimeError as exc:
        raise ArtifactError("Le checkpoint Image-only est incompatible avec l'architecture.") from exc
    if image_parameter_counts(image_model)["total"] != 1_299_382:
        raise ArtifactError("Le nombre de paramètres Image-only est inattendu.")

    text_config = text_checkpoint.get("config", {})
    text_model = TFIDFMLP(
        input_dim=config.TFIDF_VOCAB_SIZE,
        hidden_dim=config.TEXT_HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        dropout=float(text_config.get("dropout", 0.3)),
    )
    text_state = text_checkpoint.get("model_state")
    if text_state is None:
        raise ArtifactError("Le checkpoint texte ne contient pas model_state.")
    try:
        text_model.load_state_dict(text_state, strict=True)
    except RuntimeError as exc:
        raise ArtifactError("Le checkpoint texte est incompatible avec l'architecture E2.") from exc
    if sum(parameter.numel() for parameter in text_model.parameters()) != 3_897_494:
        raise ArtifactError("Le nombre de paramètres Text-only E2 est inattendu.")

    fusion_model = EarlyFusion(
        image_dim=512,
        text_dim=config.TEXT_HIDDEN_DIM,
        hidden_dim=256,
        num_classes=config.NUM_CLASSES,
        dropout=float(fusion_config.get("dropout", 0.3)),
    )
    fusion_state = fusion_checkpoint.get("model_state")
    if fusion_state is None:
        raise ArtifactError("Le checkpoint F2 ne contient pas model_state.")
    try:
        fusion_model.load_state_dict(fusion_state, strict=True)
    except RuntimeError as exc:
        raise ArtifactError("Le checkpoint F2 est incompatible avec l'architecture EarlyFusion.") from exc
    if sum(parameter.numel() for parameter in fusion_model.parameters()) != expected_parameter_count("F2"):
        raise ArtifactError("Le nombre de paramètres F2 est inattendu.")

    try:
        vectorizer = joblib.load(config.TFIDF_VECTORIZER)
    except Exception as exc:
        raise ArtifactError("Impossible de charger le vectoriseur TF-IDF.") from exc
    if len(vectorizer.vocabulary_) != config.TFIDF_VOCAB_SIZE:
        raise ArtifactError("La taille du vocabulaire TF-IDF est inattendue.")
    if tuple(vectorizer.ngram_range) != (1, 2):
        raise ArtifactError("Le vectoriseur TF-IDF n'utilise pas les n-grammes attendus.")

    for model in (image_model, text_model, fusion_model):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    if config.NUM_THREADS:
        torch.set_num_threads(max(1, min(config.NUM_THREADS, os.cpu_count() or 1)))

    bundle = ModelBundle(
        fusion_model=fusion_model,
        image_model=image_model,
        text_model=text_model,
        vectorizer=vectorizer,
        classes=catalog,
        checkpoint_epoch=int(fusion_checkpoint.get("epoch", -1)),
        checkpoint_sha256=f2_hash,
        loaded_at=datetime.now(),
    )
    _validate_shapes(bundle)
    return bundle
