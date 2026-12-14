"""Classification F2 par lot, sans modifier le pipeline individuel.

Toutes les observations valides sont traitées par mini-batches techniques.
Les erreurs sont isolées par observation et les identifiants d'origine sont
conservés. Aucune image, description, checkpoint ou résultat expérimental
n'est ajouté au dépôt.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import torch

from src.phase4.data import softmax as phase4_softmax

from . import config
from .inference import _class_item, _image_features, _text_features
from .prediction import ModelBundle
from .preprocessing import InputError, load_image_bytes, preprocess_text

logger = logging.getLogger(__name__)

BATCH_OUTPUT_COLUMNS = [
    "ID",
    "Image",
    "Description",
    "Espèce prédite",
    "Confiance",
    "Top-3",
    "Top-5",
    "Statut",
    "Erreur",
]

# Colonnes minimales à sélectionner dans l'interface. Les noms réels sont
# détectés ; aucun nom de colonne CUB n'est imposé par le pipeline F2.
REQUIRED_CSV_SEMANTICS = {
    "observation_id": "identifiant de l'observation",
    "image": "nom ou chemin de l'image",
    "description": "description textuelle (1 à 10 lignes, anglais)",
}

ALLOWED_IMAGE_SUFFIXES = {f".{suffix}" for suffix in config.ALLOWED_EXTENSIONS}


class BatchImageError(ValueError):
    """Erreur d'association ou de lecture d'une image pour une observation."""


@dataclass(frozen=True)
class BatchObservation:
    order: int
    identifier: str
    image_reference: str
    description: str


@dataclass
class _ImageSource:
    name: str
    match_name: str
    reader: Callable[[], bytes]


def _norm_path(value: str) -> str:
    """Normalise les séparateurs et les préfixes ./ sans lire le disque."""
    normalized = str(value).strip().replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.strip("/").casefold()


def _basename(value: str) -> str:
    normalized = str(value).strip().replace("\\", "/")
    return PurePosixPath(normalized).name.casefold()


def _safe_identifier(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _blank_output(observation: BatchObservation) -> dict[str, Any]:
    return {
        "ID": observation.identifier,
        "Image": observation.image_reference,
        "Description": observation.description,
        "Espèce prédite": "",
        "Confiance": None,
        "Top-3": "",
        "Top-5": "",
        "Statut": "erreur",
        "Erreur": "",
    }


def _error_output(observation: BatchObservation, message: str) -> dict[str, Any]:
    output = _blank_output(observation)
    output["Erreur"] = message
    return output


def _format_top(items: Iterable[Any]) -> str:
    return " ; ".join(
        f"{item.display_name} ({float(item.score):.4f})" for item in items
    )


def _top_items(bundle: ModelBundle, scores_row: np.ndarray, k: int) -> tuple[Any, ...]:
    order = np.argsort(-scores_row, kind="stable")[:k]
    return tuple(
        _class_item(rank, int(label), float(scores_row[int(label)]), bundle.classes)
        for rank, label in enumerate(order, start=1)
    )


class BatchImageLibrary:
    """Index d'images en mémoire ; aucun chemin local n'est ouvert."""

    def __init__(self) -> None:
        self._full: dict[str, list[_ImageSource]] = defaultdict(list)
        self._basename: dict[str, list[_ImageSource]] = defaultdict(list)
        self._closers: list[Callable[[], None]] = []

    def add(self, name: str, reader: Callable[[], bytes], match_name: str | None = None) -> None:
        source = _ImageSource(name=name, match_name=match_name or name, reader=reader)
        full_key = _norm_path(source.match_name)
        base_key = _basename(source.match_name)
        if full_key:
            self._full[full_key].append(source)
        if base_key:
            self._basename[base_key].append(source)

    def add_zip_bytes(self, payload: bytes) -> None:
        buffer = io.BytesIO(payload)
        try:
            archive = zipfile.ZipFile(buffer, mode="r")
        except zipfile.BadZipFile as exc:
            buffer.close()
            raise BatchImageError("Archive ZIP invalide ou endommagée.") from exc

        def close() -> None:
            archive.close()
            buffer.close()

        self._closers.append(close)
        for info in archive.infolist():
            if info.is_dir():
                continue
            member_name = info.filename
            safe_display_name = member_name.replace("\\", "/").lstrip("./") or member_name
            max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
            declared_size = int(info.file_size or 0)
            member = member_name
            name = safe_display_name

            def read_member(member: str = member, name: str = name, declared_size: int = declared_size) -> bytes:
                if declared_size > max_bytes:
                    raise InputError(f"L'image `{name}` dépasse la limite de {config.MAX_UPLOAD_MB} Mo.")
                data = archive.read(member)
                if len(data) > max_bytes:
                    raise InputError(f"L'image `{name}` dépasse la limite de {config.MAX_UPLOAD_MB} Mo.")
                return data

            self.add(name, read_member, match_name=member_name)
            # Accepter aussi les associations par nom de base si le CSV ne
            # contient pas le chemin interne du ZIP.
            # `add` ajoute déjà le basename ; les noms multiples identiques
            # resteront ambigus plutôt que d'être choisis arbitrairement.

    def add_uploaded_file(self, name: str, reader: Callable[[], bytes]) -> None:
        self.add(name=name, reader=reader, match_name=name)

    def lookup(self, reference: str) -> _ImageSource:
        ref = _norm_path(reference)
        if not ref:
            raise BatchImageError("Chemin ou nom d'image manquant.")
        base = _basename(ref)

        exact = self._full.get(ref, [])
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise BatchImageError(f"Association ambiguë pour `{reference}` : plusieurs sources correspondent.")

        by_base = self._basename.get(base, [])
        if len(by_base) == 1:
            return by_base[0]
        if len(by_base) > 1:
            raise BatchImageError(
                f"Nom d'image ambigu `{reference}` : plusieurs fichiers portent le même nom ; indiquez le chemin complet."
            )
        raise BatchImageError(f"Image introuvable : `{reference}`.")

    def close(self) -> None:
        for closer in reversed(self._closers):
            try:
                closer()
            except Exception:
                logger.exception("Impossible de fermer proprement une archive image")
        self._closers.clear()


def read_csv_table(payload: bytes) -> pd.DataFrame:
    """Lit un CSV UTF-8/Latin-1, virgule ou point-virgule, sans inventer de colonne."""
    if not payload:
        raise ValueError("Le fichier CSV est vide.")
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin1"):
        try:
            frame = pd.read_csv(
                io.BytesIO(payload),
                dtype=str,
                keep_default_na=False,
                sep=None,
                engine="python",
                encoding=encoding,
            )
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("Le fichier CSV ne contient aucune donnée.") from exc
        except Exception as exc:
            # Certains CSV mal formés lèvent une erreur générique après une
            # erreur d'encodage ; on retente avec l'autre encodage.
            if encoding == "latin1":
                raise ValueError(f"CSV illisible : {exc}") from exc
            last_error = exc
    else:
        raise ValueError(f"CSV illisible : {last_error}")

    if frame.empty:
        raise ValueError("Le CSV ne contient aucune observation.")
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError("Le CSV contient des noms de colonnes dupliqués.")
    return frame


def duplicate_identifiers(values: Iterable[str]) -> set[str]:
    normalized = [_safe_identifier(value) for value in values]
    counts = Counter(value for value in normalized if value)
    return {value for value, count in counts.items() if count > 1}


@torch.inference_mode()
def _flush_chunk(
    bundle: ModelBundle,
    outputs: list[dict[str, Any]],
    pending: list[tuple[int, torch.Tensor, torch.Tensor]],
) -> None:
    """Inférence F2 sur une mini-batch ; les poids ne sont jamais modifiés."""
    if not pending:
        return
    order = [item[0] for item in pending]
    image_batch = torch.cat([item[1] for item in pending], dim=0).to(torch.float32)
    text_batch = torch.cat([item[2] for item in pending], dim=0).to(torch.float32)

    image_hidden = _image_features(bundle, image_batch)
    text_hidden = _text_features(bundle, text_batch)
    logits = bundle.fusion_model(image_hidden, text_hidden)
    if tuple(logits.shape) != (len(pending), config.NUM_CLASSES):
        raise InferenceShapeError(f"Sortie F2 inattendue : {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise InferenceShapeError("Le modèle a produit des scores non finis.")

    scores = phase4_softmax(logits.detach().cpu().numpy().astype(np.float64))
    if scores.shape != (len(pending), config.NUM_CLASSES) or not np.isfinite(scores).all():
        raise InferenceShapeError("Les scores du modèle sont invalides.")

    for row_index, output_index in enumerate(order):
        top3 = _top_items(bundle, scores[row_index], 3)
        top5 = _top_items(bundle, scores[row_index], 5)
        predicted = top5[0]
        outputs[output_index].update(
            {
                "Espèce prédite": predicted.display_name,
                "Confiance": float(predicted.score),
                "Top-3": _format_top(top3),
                "Top-5": _format_top(top5),
                "Statut": "succès",
                "Erreur": "",
            }
        )


class InferenceShapeError(RuntimeError):
    """Erreur interne de dimension ou de score."""


def run_batch_prediction(
    bundle: ModelBundle,
    observations: list[BatchObservation],
    images: BatchImageLibrary,
    *,
    batch_size: int = 8,
    duplicate_ids: set[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Traite toutes les observations, isole les erreurs et préserve l'ordre/IDs."""
    total = len(observations)
    outputs: list[dict[str, Any]] = [_blank_output(observation) for observation in observations]
    if total == 0:
        return outputs

    duplicate_ids = duplicate_ids or set()
    batch_size = max(1, min(int(batch_size), 64))
    pending: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    completed = 0

    def progress(message: str) -> None:
        if progress_callback is not None:
            progress_callback(completed, total, message)

    def mark_error(output_index: int, message: str) -> None:
        outputs[output_index].update({"Statut": "erreur", "Erreur": message})

    def flush() -> None:
        nonlocal completed, pending
        if not pending:
            return
        chunk = pending
        pending = []
        n = len(chunk)
        try:
            _flush_chunk(bundle, outputs, chunk)
        except Exception:
            logger.exception("Erreur interne sur une mini-batch F2 ; reprise par observation")
            # Un échec de mini-batch ne doit pas perdre les autres observations.
            for output_index, image_tensor, text_tensor in chunk:
                if outputs[output_index]["Statut"] == "succès":
                    continue
                try:
                    _flush_chunk(bundle, outputs, [(output_index, image_tensor, text_tensor)])
                except Exception:
                    logger.exception("Erreur interne isolée sur une observation F2")
                    mark_error(output_index, "Cette observation n'a pas pu être classée par F2.")
        completed += n
        progress(f"{completed}/{total} observation(s) traitée(s)")

    progress("Démarrage")
    for output_index, observation in enumerate(observations):
        try:
            identifier_for_duplicate = _safe_identifier(observation.identifier)
            if identifier_for_duplicate and identifier_for_duplicate in duplicate_ids:
                raise BatchImageError(f"Identifiant dupliqué : `{observation.identifier}`.")
            if not observation.image_reference.strip():
                raise BatchImageError("Chemin ou nom d'image manquant.")
            if not observation.description.strip():
                raise InputError("Description manquante ; aucune description ne sera inventée.")

            source = images.lookup(observation.image_reference)
            try:
                image_bytes = source.reader()
            except (BatchImageError, InputError):
                raise
            except Exception as exc:
                raise BatchImageError(f"Image illisible ou inaccessible : `{observation.image_reference}`.") from exc
            if not image_bytes:
                raise BatchImageError(f"Image vide : `{observation.image_reference}`.")

            # `source.name` peut être un chemin interne ZIP ; seul son suffixe
            # est utilisé, jamais pour accéder au système de fichiers.
            image_name = PurePosixPath(source.name.replace("\\", "/")).name or observation.image_reference
            image_payload = load_image_bytes(image_bytes, image_name)
            text_payload = preprocess_text(observation.description, bundle.vectorizer)
            image_tensor = image_payload.tensor.to(torch.float32)
            text_tensor = text_payload.tensor.to(torch.float32)

            if tuple(image_tensor.shape[1:]) != (3, config.IMAGE_SIZE, config.IMAGE_SIZE):
                raise BatchImageError("Le tenseur image obtenu n'a pas la forme attendue.")
            if tuple(text_tensor.shape) != (1, config.TFIDF_VOCAB_SIZE):
                raise BatchImageError("Le tenseur textuel obtenu n'a pas la forme attendue.")

            pending.append((output_index, image_tensor, text_tensor))
            if len(pending) >= batch_size:
                flush()
        except InputError as exc:
            mark_error(output_index, str(exc))
            completed += 1
            progress(f"{completed}/{total} observation(s) traitée(s)")
        except BatchImageError as exc:
            mark_error(output_index, str(exc))
            completed += 1
            progress(f"{completed}/{total} observation(s) traitée(s)")
        except Exception:
            logger.exception("Erreur inattendue pour l'observation %s", observation.order)
            mark_error(output_index, "Cette observation n'a pas pu être traitée.")
            completed += 1
            progress(f"{completed}/{total} observation(s) traitée(s)")

    flush()
    progress("Traitement terminé")
    return outputs


def output_csv_bytes(outputs: list[dict[str, Any]]) -> bytes:
    """CSV UTF-8 avec BOM, sans perdre les IDs ni les colonnes d'erreur."""
    frame = pd.DataFrame(outputs, columns=BATCH_OUTPUT_COLUMNS)
    return frame.to_csv(index=False).encode("utf-8-sig")


def source_suffix_accepted(name: str) -> bool:
    return Path(name).suffix.lower() in ALLOWED_IMAGE_SUFFIXES
