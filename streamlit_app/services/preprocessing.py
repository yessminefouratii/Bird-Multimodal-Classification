"""Prétraitements d'inférence, alignés sur les pipelines des Phases 2–4.

- Image : transformation d'évaluation officielle (`src.transforms`) à 128×128,
  normalisation ImageNet, aucune augmentation.
- Texte : nettoyage et retrait des stop words de `src.text_preprocessing`, puis
  vectorisation avec le TF-IDF ajusté sur Seen train. Les descriptions sont
  moyennées puis normalisées L2, exactement comme la représentation image de
  la Phase 2.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config

# `services.config` ajoute la racine du projet à `sys.path` avant ces imports.
from src.text_preprocessing import clean_text, text_for_tfidf
from src.transforms import build_eval_transform

_IMAGE_ERRORS = (
    UnidentifiedImageError,
    OSError,
    SyntaxError,
    ValueError,
    Image.DecompressionBombError,
)


class InputError(ValueError):
    """Entrée utilisateur invalide, avec un message destiné à l'interface."""


@dataclass(frozen=True)
class ImagePayload:
    image: Image.Image
    tensor: torch.Tensor
    filename: str
    width: int
    height: int
    size_bytes: int
    warning: str | None = None

    @property
    def size_label(self) -> str:
        if self.size_bytes >= 1024 * 1024:
            return f"{self.size_bytes / (1024 * 1024):.2f} Mo".replace(".", ",")
        return f"{self.size_bytes / 1024:.0f} Ko"


@dataclass(frozen=True)
class TextPayload:
    tensor: torch.Tensor
    descriptions: tuple[str, ...]
    tfidf_texts: tuple[str, ...]
    provided_descriptions: int
    ignored_lines: tuple[int, ...]
    recognized_terms: int


def _eval_transform(size: int = config.IMAGE_SIZE):
    return build_eval_transform(image_size=size)


def _to_rgb_on_cream(image: Image.Image) -> Image.Image:
    """Gère les PNG transparents sans introduire de fond noir."""
    if image.mode in {"RGBA", "LA"}:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (247, 243, 233))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def load_image_bytes(data: bytes, filename: str) -> ImagePayload:
    """Valide un fichier image et applique exactement le prétraitement d'éval."""
    if not data:
        raise InputError("Le fichier image est vide.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InputError(f"L'image dépasse la limite de {config.MAX_UPLOAD_MB} Mo.")

    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix and suffix not in config.ALLOWED_EXTENSIONS:
        raise InputError("Format non pris en charge. Utilisez un fichier JPG, JPEG ou PNG.")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            image_format = (probe.format or "").upper()
            probe.verify()
    except _IMAGE_ERRORS as exc:
        raise InputError("Le fichier n'est pas une image valide ou il est endommagé.") from exc

    if image_format not in {"JPEG", "PNG"}:
        raise InputError("Format non pris en charge. Utilisez un fichier JPG, JPEG ou PNG.")

    try:
        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened)
            image = _to_rgb_on_cream(image)
            image.load()
    except _IMAGE_ERRORS as exc:
        raise InputError("Impossible de décoder cette image.") from exc

    width, height = image.size
    if width < 32 or height < 32:
        raise InputError("L'image est trop petite (minimum 32 × 32 pixels).")
    if width * height > config.MAX_IMAGE_PIXELS:
        raise InputError("L'image est trop grande. Utilisez une image de moins de 30 mégapixels.")

    array = np.array(image, dtype=np.uint8, copy=True)
    if array.ndim != 3 or array.shape[2] != 3:
        raise InputError("L'image doit contenir trois canaux RGB.")
    chw = torch.from_numpy(array).permute(2, 0, 1)
    tensor = _eval_transform()(chw).unsqueeze(0).to(torch.float32)

    if tensor.shape != (1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE):
        raise InputError("Le tenseur image obtenu n'a pas la forme attendue.")

    warning = None
    if float(array.std()) < 1.5:
        warning = "L'image semble très uniforme ; la prédiction peut être peu fiable."

    return ImagePayload(
        image=image,
        tensor=tensor,
        filename=filename,
        width=width,
        height=height,
        size_bytes=len(data),
        warning=warning,
    )


def parse_descriptions(raw_text: str) -> tuple[str, ...]:
    """Découpe une description par ligne, sans inventer ni dupliquer de texte."""
    if raw_text is None or not str(raw_text).strip():
        raise InputError("Ajoutez une description de l'oiseau avant de lancer l'analyse.")

    normalized = str(raw_text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in normalized.split("\n")]
    descriptions = tuple(line for line in lines if line)

    if not descriptions:
        raise InputError("La description est vide.")
    if len(descriptions) > config.MAX_DESCRIPTIONS:
        raise InputError(
            f"Le modèle agrège au maximum {config.MAX_DESCRIPTIONS} descriptions. "
            "Regroupez votre texte ou supprimez des lignes."
        )
    if any(len(text) > 800 for text in descriptions):
        raise InputError("Une description dépasse 800 caractères. Raccourcissez-la.")
    if sum(len(text) for text in descriptions) > 5_000:
        raise InputError("La description est trop longue (5 000 caractères maximum).")
    return descriptions


def preprocess_text(raw_text: str, vectorizer: Any) -> TextPayload:
    """Transforme 1 à 10 descriptions en vecteur TF-IDF image normalisé L2.

    La représentation d'entraînement est la moyenne des 10 vecteurs TF-IDF de
    l'image, suivie d'une normalisation L2. Pour un nombre variable de lignes,
    la moyenne des lignes exploitables puis la normalisation L2 produisent la
    même direction que la somme utilisée pendant la Phase 2. Une ligne ne
    contenant que des stop words est ignorée ; si toutes le sont, une erreur
    explicite est renvoyée.
    """
    descriptions = parse_descriptions(raw_text)

    used_descriptions: list[str] = []
    tfidf_texts: list[str] = []
    ignored_lines: list[int] = []
    for index, text in enumerate(descriptions, start=1):
        tfidf_text = text_for_tfidf(clean_text(text))
        if not tfidf_text.strip():
            ignored_lines.append(index)
            continue
        used_descriptions.append(text)
        tfidf_texts.append(tfidf_text)

    if not tfidf_texts:
        raise InputError(
            "Aucun terme n'est reconnu dans la description. "
            "Décrivez l'oiseau en anglais avec des mots simples (couleurs, bec, ailes, queue)."
        )

    matrix = vectorizer.transform(tfidf_texts)
    if matrix.shape != (len(tfidf_texts), config.TFIDF_VOCAB_SIZE):
        raise InputError("Le vecteur TF-IDF n'a pas la dimension attendue.")
    per_text_nonzero = np.asarray(matrix.getnnz(axis=1)).ravel()
    if int(per_text_nonzero.sum()) == 0:
        raise InputError(
            "Aucun terme n'est reconnu par le vocabulaire TF-IDF. "
            "Décrivez l'oiseau en anglais avec des mots simples (couleurs, bec, ailes, queue)."
        )

    mean_vector = np.asarray(matrix.mean(axis=0), dtype=np.float32).ravel()
    norm = float(np.linalg.norm(mean_vector))
    if not np.isfinite(norm) or norm <= 0.0:
        raise InputError("La représentation textuelle obtenue est vide.")
    mean_vector = mean_vector / norm

    tensor = torch.from_numpy(mean_vector.astype(np.float32)).unsqueeze(0)
    if tensor.shape != (1, config.TFIDF_VOCAB_SIZE):
        raise InputError("Le tenseur textuel n'a pas la forme attendue.")

    return TextPayload(
        tensor=tensor,
        descriptions=tuple(used_descriptions),
        tfidf_texts=tuple(tfidf_texts),
        provided_descriptions=len(descriptions),
        ignored_lines=tuple(ignored_lines),
        recognized_terms=int(matrix.nnz),
    )
