"""Extraction et verification des representations gelees Phase 4.

Le script ne lit que les splits train et validation. Il charge les branches
Image-only et Text-only E2 depuis leurs checkpoints Phase 3 en lecture seule,
puis met en cache les representations necessaires aux trois fusions.

Aucun entrainement, aucune augmentation et aucune evaluation sur le split
interne de test ne sont effectues ici.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from scipy import sparse
from tqdm import tqdm

from src.phase3.data import BirdImageDataset, build_dataloader
from src.phase3.model import build_model as build_image_model
from src.phase3_text.model import TFIDFMLP
from src.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    describe_transforms,
)

from . import config
from .data import (
    classification_metrics,
    load_feature_arrays,
    load_ids_labels,
    load_split_frame,
    softmax,
    strict_val_mask,
)
from .utils import (
    available_ram_gb,
    configure_threads,
    ensure_directories,
    load_checkpoint,
    now_string,
    sha256_file,
    write_json,
)


def _save_npy(path: Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, np.ascontiguousarray(array))
    temporary.replace(path)


def _peak_rss_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or info.rss
    return round(float(peak) / 1e6, 1)


def _guard_resources() -> None:
    available = available_ram_gb()
    if available is None:
        raise RuntimeError("RAM disponible illisible ; extraction refusee.")
    if available < config.RAM_MIN_GB:
        raise RuntimeError(
            f"RAM disponible {available:.2f} Go < seuil {config.RAM_MIN_GB:.2f} Go. "
            f"Pic mesure {config.MEASURED_EXTRACTION_PEAK_MB:.0f} Mo."
        )
    if available < config.RAM_WARN_GB:
        print(
            f"Avertissement RAM : {available:.2f} Go disponibles "
            f"(< {config.RAM_WARN_GB:.2f} Go), pic mesure "
            f"{config.MEASURED_EXTRACTION_PEAK_MB:.0f} Mo."
        )


def _load_image_branch() -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = load_checkpoint(config.IMAGE_ONLY_CHECKPOINT)
    model = build_image_model(pretrained=False)
    state = checkpoint.get("model_state")
    if state is None:
        raise KeyError("Checkpoint Image-only sans cle 'model_state'.")
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint


def _load_text_branch() -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = load_checkpoint(config.TEXT_ONLY_CHECKPOINT)
    if str(checkpoint.get("experiment")) != "E2":
        raise ValueError(
            f"Le checkpoint texte selectionne n'est pas E2 : {checkpoint.get('experiment')}."
        )
    model = TFIDFMLP(
        input_dim=config.TFIDF_VOCAB_SIZE,
        hidden_dim=config.TEXT_HIDDEN_DIM,
        num_classes=config.NUM_CLASSES,
        dropout=float(checkpoint["config"]["dropout"]),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def _extract_image_split(
    split: str,
    images: torch.Tensor,
    model: torch.nn.Module,
    transform,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = load_split_frame(split)
    dataset = BirdImageDataset(frame, images, transform)
    loader = build_dataloader(
        dataset,
        config.IMAGE_EVAL_BATCH_SIZE,
        shuffle=False,
        seed=config.SEED,
    )
    count = len(frame)
    v512 = np.empty((count, config.IMAGE_V512_DIM), dtype=np.float32)
    v576 = np.empty((count, config.IMAGE_V576_DIM), dtype=np.float32)
    logits = np.empty((count, config.NUM_CLASSES), dtype=np.float32)
    seen = np.zeros(count, dtype=bool)
    model.eval()
    with torch.inference_mode():
        for batch_images, _, rows in tqdm(
            loader,
            desc=f"Image {split}",
            ncols=100,
            leave=False,
            mininterval=1.0,
        ):
            features = model.features(batch_images)
            gap = model.avgpool(features).flatten(1)
            hidden = model.classifier[2](model.classifier[1](gap))
            output = model.classifier[4](hidden)
            row_index = rows.numpy()
            v512[row_index] = hidden.numpy()
            v576[row_index] = gap.numpy()
            logits[row_index] = output.numpy()
            seen[row_index] = True
    if not bool(seen.all()):
        raise RuntimeError(f"Extraction image {split} incomplete : {int((~seen).sum())} lignes.")
    return v512, v576, logits


def _extract_text_split(split: str, model: torch.nn.Module) -> tuple[np.ndarray, np.ndarray]:
    matrix = sparse.load_npz(config.SPLIT_TFIDF_MATRIX[split]).tocsr().astype(np.float32)
    frame = load_split_frame(split)
    if matrix.shape != (len(frame), config.TFIDF_VOCAB_SIZE):
        raise ValueError(
            f"TF-IDF {split} : forme {matrix.shape} au lieu de "
            f"({len(frame)}, {config.TFIDF_VOCAB_SIZE})."
        )
    count = len(frame)
    hidden_all = np.empty((count, config.TEXT_HIDDEN_DIM), dtype=np.float32)
    logits_all = np.empty((count, config.NUM_CLASSES), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in tqdm(
            range(0, count, config.TEXT_EVAL_BATCH_SIZE),
            desc=f"Texte {split}",
            ncols=100,
            leave=False,
            mininterval=1.0,
        ):
            end = min(start + config.TEXT_EVAL_BATCH_SIZE, count)
            dense = torch.from_numpy(matrix[start:end].toarray()).to(torch.float32)
            hidden = torch.relu(model.net[0](dense))
            logits = model.net[3](hidden)
            hidden_all[start:end] = hidden.numpy()
            logits_all[start:end] = logits.numpy()
    return hidden_all, logits_all


def _manifest_payload(
    started_at: float,
    split_meta: dict[str, Any],
) -> dict[str, Any]:
    feature_entries: dict[str, Any] = {}
    for split in ("train", "val"):
        for key, path in config.FEATURE_FILES[split].items():
            array = np.load(path, mmap_mode="r")
            feature_entries[f"{split}/{key}"] = {
                "path": str(Path(path).relative_to(config.PROJECT_ROOT)),
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": sha256_file(path),
            }
            del array
    return {
        "phase": 4,
        "created_at": now_string(),
        "duration_s": round(time.time() - started_at, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "policy": {
            "splits_read": ["train", "val"],
            "test_sealed": True,
            "zero_shot_used": False,
            "augmentation": False,
        },
        "checkpoints": {
            "image_only": {
                "path": str(config.IMAGE_ONLY_CHECKPOINT.relative_to(config.PROJECT_ROOT)),
                "sha256": sha256_file(config.IMAGE_ONLY_CHECKPOINT),
                "val_f1_macro": float(config.EXPECTED_IMAGE_VAL_F1),
            },
            "text_only_e2": {
                "path": str(config.TEXT_ONLY_CHECKPOINT.relative_to(config.PROJECT_ROOT)),
                "sha256": sha256_file(config.TEXT_ONLY_CHECKPOINT),
                "val_f1_macro": float(config.EXPECTED_TEXT_VAL_F1),
            },
        },
        "transform": describe_transforms(
            config.IMAGE_SIZE,
            IMAGENET_MEAN,
            IMAGENET_STD,
        ),
        "batch_sizes": {
            "image_eval": int(config.IMAGE_EVAL_BATCH_SIZE),
            "text_eval": int(config.TEXT_EVAL_BATCH_SIZE),
        },
        "splits": split_meta,
        "features": feature_entries,
    }


def extract_all() -> dict[str, Any]:
    ensure_directories(config.FEATURE_DIR)
    _guard_resources()
    started_at = time.time()
    split_meta: dict[str, Any] = {}
    for split in ("train", "val"):
        frame = load_split_frame(split)
        _save_npy(
            config.FEATURE_FILES[split]["ids"],
            frame["image_id"].to_numpy(dtype=np.int64),
        )
        _save_npy(
            config.FEATURE_FILES[split]["labels"],
            frame["label"].to_numpy(dtype=np.int64),
        )
        split_meta[split] = {
            "n_images": int(len(frame)),
            "n_classes": int(frame["label"].nunique()),
        }

    print("Extraction des representations texte E2...")
    text_model, _ = _load_text_branch()
    for split in ("train", "val"):
        hidden, logits = _extract_text_split(split, text_model)
        _save_npy(config.FEATURE_FILES[split]["text_h256"], hidden)
        _save_npy(config.FEATURE_FILES[split]["text_logits"], logits)
        print(f"  {split}: h256 {hidden.shape} | logits {logits.shape}")
        del hidden, logits
    del text_model
    gc.collect()

    print("Chargement du tenseur image train/val...")
    images = torch.load(config.TRAIN_VAL_TENSOR, map_location="cpu", weights_only=False)
    expected_shape = (
        config.EXPECTED_TRAIN_VAL_TENSOR_LENGTH,
        3,
        config.IMAGE_SIZE,
        config.IMAGE_SIZE,
    )
    if tuple(images.shape) != expected_shape or images.dtype != torch.uint8:
        raise ValueError(
            f"Tenseur image inattendu : {tuple(images.shape)} / {images.dtype}."
        )
    image_model, _ = _load_image_branch()
    transform = build_eval_transform(config.IMAGE_SIZE)
    print("Extraction des representations image MobileNetV3...")
    for split in ("train", "val"):
        v512, v576, logits = _extract_image_split(split, images, image_model, transform)
        _save_npy(config.FEATURE_FILES[split]["image_v512"], v512)
        _save_npy(config.FEATURE_FILES[split]["image_v576"], v576)
        _save_npy(config.FEATURE_FILES[split]["image_logits"], logits)
        print(
            f"  {split}: v512 {v512.shape} | v576 {v576.shape} | "
            f"logits {logits.shape}"
        )
        del v512, v576, logits
    del images, image_model, transform
    gc.collect()

    payload = _manifest_payload(started_at, split_meta)
    write_json(config.FEATURE_MANIFEST_JSON, payload)
    print(f"Manifeste : {config.FEATURE_MANIFEST_JSON}")
    print(
        f"Extraction terminee en {payload['duration_s']:.1f} s | "
        f"pic RSS {payload['peak_rss_mb']:.0f} Mo."
    )
    return payload


def verify_cached() -> dict[str, Any]:
    """Verifie les formes, l'alignement et la reproduction des metriques."""
    checks: list[dict[str, Any]] = []
    split_summary: dict[str, Any] = {}
    for split in ("train", "val"):
        arrays = load_feature_arrays(split)
        ids, labels = load_ids_labels(split)
        frame = load_split_frame(split)
        count = len(frame)
        expected_shapes = {
            "image_v512": (count, config.IMAGE_V512_DIM),
            "image_v576": (count, config.IMAGE_V576_DIM),
            "image_logits": (count, config.NUM_CLASSES),
            "text_h256": (count, config.TEXT_HIDDEN_DIM),
            "text_logits": (count, config.NUM_CLASSES),
        }
        split_checks: dict[str, Any] = {}
        for key, shape in expected_shapes.items():
            array = arrays[key]
            finite = bool(np.isfinite(array).all())
            ok = tuple(array.shape) == shape and finite
            split_checks[key] = {
                "shape": list(array.shape),
                "expected_shape": list(shape),
                "dtype": str(array.dtype),
                "finite": finite,
                "ok": ok,
            }
        split_checks["ids_labels"] = {
            "n_ids": int(len(ids)),
            "n_labels": int(len(labels)),
            "ok": len(ids) == count and len(labels) == count,
        }
        checks.append(
            {
                "name": f"features_{split}",
                "status": "ok" if all(item["ok"] for item in split_checks.values()) else "failed",
                "details": split_checks,
            }
        )
        split_summary[split] = {
            "n_images": int(count),
            "feature_shapes": {
                key: list(value.shape) for key, value in arrays.items() if key not in {"ids", "labels"}
            },
        }

    bundle = {
        "arrays": load_feature_arrays("val"),
        "ids": load_ids_labels("val")[0],
        "labels": load_ids_labels("val")[1],
    }
    labels = bundle["labels"]
    image_scores = softmax(bundle["arrays"]["image_logits"])
    text_scores = softmax(bundle["arrays"]["text_logits"])
    image_metrics = classification_metrics(labels, image_scores.argmax(axis=1), image_scores)
    text_metrics = classification_metrics(labels, text_scores.argmax(axis=1), text_scores)
    image_diff = abs(float(image_metrics["f1_macro"]) - config.EXPECTED_IMAGE_VAL_F1)
    text_diff = abs(float(text_metrics["f1_macro"]) - config.EXPECTED_TEXT_VAL_F1)
    reproduction_ok = (
        image_diff <= config.METRIC_TOLERANCE and text_diff <= config.METRIC_TOLERANCE
    )
    checks.append(
        {
            "name": "reproduction_metriques_validation",
            "status": "ok" if reproduction_ok else "failed",
            "details": {
                "image_only": {
                    "observed_f1_macro": float(image_metrics["f1_macro"]),
                    "expected_f1_macro": float(config.EXPECTED_IMAGE_VAL_F1),
                    "absolute_diff": float(image_diff),
                    "accuracy": float(image_metrics["accuracy"]),
                },
                "text_only_e2": {
                    "observed_f1_macro": float(text_metrics["f1_macro"]),
                    "expected_f1_macro": float(config.EXPECTED_TEXT_VAL_F1),
                    "absolute_diff": float(text_diff),
                    "accuracy": float(text_metrics["accuracy"]),
                },
                "tolerance": float(config.METRIC_TOLERANCE),
            },
        }
    )

    strict_mask, strict_details = strict_val_mask()
    strict_true = labels[strict_mask]
    strict_image_pred = image_scores[strict_mask].argmax(axis=1)
    strict_text_pred = text_scores[strict_mask].argmax(axis=1)
    strict_image_present = classification_metrics(
        strict_true,
        strict_image_pred,
        image_scores[strict_mask],
        label_set="present",
    )
    strict_text_present = classification_metrics(
        strict_true,
        strict_text_pred,
        text_scores[strict_mask],
        label_set="present",
    )
    strict_image_all = classification_metrics(
        strict_true,
        strict_image_pred,
        image_scores[strict_mask],
        label_set="all",
    )
    strict_text_all = classification_metrics(
        strict_true,
        strict_text_pred,
        text_scores[strict_mask],
        label_set="all",
    )
    checks.append(
        {
            "name": "validation_stricte",
            "status": "ok",
            "details": {
                **strict_details,
                "image_only_macro_present": strict_image_present,
                "text_only_e2_macro_present": strict_text_present,
                "image_only_macro_all_150": strict_image_all,
                "text_only_e2_macro_all_150": strict_text_all,
                "note": (
                    "La sensibilite stricte principale utilise le macro sur les "
                    "classes presentes (convention du diagnostic initial). Le "
                    "macro 150 labels est conserve pour la coherence Phase 3."
                ),
            },
        }
    )

    failed = [item for item in checks if item["status"] != "ok"]
    payload = {
        "phase": 4,
        "model": "multimodal_fusion",
        "timestamp": now_string(),
        "status": "ok" if not failed else "failed",
        "checks": checks,
        "splits": split_summary,
        "validation_metrics": {
            "image_only": image_metrics,
            "text_only_e2": text_metrics,
        },
        "strict_validation_metrics": {
            "n": int(strict_mask.sum()),
            "n_classes": int(strict_details["n_classes"]),
            "image_only_macro_present": strict_image_present,
            "text_only_e2_macro_present": strict_text_present,
            "image_only_macro_all_150": strict_image_all,
            "text_only_e2_macro_all_150": strict_text_all,
        },
    }
    write_json(config.FEATURE_VERIFICATION_JSON, payload)
    print(f"Verification : {payload['status']}")
    print(
        f"  Image-only F1 macro : {100 * float(image_metrics['f1_macro']):.4f} % "
        f"(attendu {100 * config.EXPECTED_IMAGE_VAL_F1:.4f} %, "
        f"ecart {image_diff:.2e})"
    )
    print(
        f"  Text-only E2 F1 macro : {100 * float(text_metrics['f1_macro']):.4f} % "
        f"(attendu {100 * config.EXPECTED_TEXT_VAL_F1:.4f} %, "
        f"ecart {text_diff:.2e})"
    )
    print(
        f"  Validation stricte : n={int(strict_mask.sum())} | "
        f"image F1 present {100 * float(strict_image_present['f1_macro']):.4f} % "
        f"(150 labels {100 * float(strict_image_all['f1_macro']):.4f} %) | "
        f"texte F1 present {100 * float(strict_text_present['f1_macro']):.4f} % "
        f"(150 labels {100 * float(strict_text_all['f1_macro']):.4f} %)"
    )
    print(f"Rapport : {config.FEATURE_VERIFICATION_JSON}")
    if failed:
        raise RuntimeError(f"Verification echouee : {[item['name'] for item in failed]}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extraction et verification des features Phase 4"
    )
    parser.add_argument(
        "command",
        choices=("extract", "verify", "extract-and-verify"),
        help="Action a executer.",
    )
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    args = parser.parse_args()
    configure_threads(args.num_threads)

    if args.command in {"extract", "extract-and-verify"}:
        extract_all()
    if args.command in {"verify", "extract-and-verify"}:
        verify_cached()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
