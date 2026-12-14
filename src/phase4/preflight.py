"""Preflight Phase 4 : verification en lecture seule avant toute feature/training.

Le preflight ne lit jamais les matrices Test ni le tenseur zero-shot. Il verifie
les hashes des checkpoints Phase 3, l'ordre des classes, les splits train/val,
l'alignement des 10 descriptions par image et la disponibilite des ressources.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from . import config
from .utils import (
    available_ram_gb,
    configure_threads,
    ensure_directories,
    environment_info,
    now_string,
    sha256_file,
    write_json,
)


def _check(name: str, ok: bool, details: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "status": "ok" if ok else "failed",
        "details": details,
    }


def _required_files() -> list[Path]:
    return [
        config.IMAGES_CSV,
        config.CLASS_MAPPING_CSV,
        config.TRAIN_VAL_TENSOR,
        config.IMAGE_ONLY_CHECKPOINT,
        config.TEXT_ONLY_CHECKPOINT,
        config.TEXT_E2_CHECKPOINT,
        *config.SPLIT_IMAGES_CSV.values(),
        *config.SPLIT_CAPTIONS_CSV.values(),
        *config.SPLIT_TFIDF_MATRIX.values(),
    ]


def _check_required_files() -> dict[str, Any]:
    missing = [str(path) for path in _required_files() if not Path(path).is_file()]
    return _check("fichiers_requis", not missing, {"n_required": len(_required_files()), "missing": missing})


def _check_hashes() -> dict[str, Any]:
    image_hash = sha256_file(config.IMAGE_ONLY_CHECKPOINT)
    text_hash = sha256_file(config.TEXT_ONLY_CHECKPOINT)
    e2_hash = sha256_file(config.TEXT_E2_CHECKPOINT)
    details = {
        "image_only": image_hash,
        "text_only": text_hash,
        "text_e2": e2_hash,
        "image_only_expected": config.EXPECTED_IMAGE_ONLY_SHA256,
        "text_only_expected": config.EXPECTED_TEXT_ONLY_SHA256,
        "text_e2_expected": config.EXPECTED_TEXT_E2_SHA256,
        "text_best_equals_e2": text_hash == e2_hash,
    }
    ok = (
        image_hash == config.EXPECTED_IMAGE_ONLY_SHA256
        and text_hash == config.EXPECTED_TEXT_ONLY_SHA256
        and e2_hash == config.EXPECTED_TEXT_E2_SHA256
        and text_hash == e2_hash
    )
    return _check("hashes_phase3", ok, details)


def _check_class_order() -> dict[str, Any]:
    mapping = pd.read_csv(config.CLASS_MAPPING_CSV)
    supervised = mapping[mapping["pool"] == "train_val"].sort_values("label")
    labels = supervised["label"].to_numpy(dtype=np.int64)
    names = supervised["species_name"].astype(str).tolist()
    mapping_ok = labels.tolist() == list(range(config.NUM_CLASSES)) and len(set(names)) == config.NUM_CLASSES

    with torch.no_grad():
        image_ckpt = torch.load(config.IMAGE_ONLY_CHECKPOINT, map_location="cpu", weights_only=False)
        text_ckpt = torch.load(config.TEXT_ONLY_CHECKPOINT, map_location="cpu", weights_only=False)
        e2_ckpt = torch.load(config.TEXT_E2_CHECKPOINT, map_location="cpu", weights_only=False)

    image_names = list(image_ckpt.get("class_names", []))
    text_names = list(text_ckpt.get("class_names", []))
    e2_names = list(e2_ckpt.get("class_names", []))
    details = {
        "mapping_classes": len(names),
        "image_checkpoint_classes": len(image_names),
        "text_checkpoint_classes": len(text_names),
        "e2_checkpoint_classes": len(e2_names),
        "image_epoch": int(image_ckpt.get("epoch", -1)),
        "image_global_epoch": int(image_ckpt.get("global_epoch", -1)),
        "image_stage": image_ckpt.get("stage"),
        "text_epoch": int(text_ckpt.get("epoch", -1)),
        "text_val_f1": float(text_ckpt.get("best_val_macro_f1", float("nan"))),
        "image_val_f1": float(image_ckpt.get("best_val_macro_f1", float("nan"))),
    }
    ok = mapping_ok and image_names == names and text_names == names and e2_names == names
    return _check("ordre_classes", ok, details)


def _check_split(split: str) -> dict[str, Any]:
    images = pd.read_csv(config.SPLIT_IMAGES_CSV[split])
    captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV[split])
    expected_images = config.EXPECTED_SPLIT_COUNTS[split]
    expected_captions = config.EXPECTED_CAPTION_COUNTS[split]

    images_sorted = images.sort_values("image_row").reset_index(drop=True)
    captions_sorted = captions.sort_values(["image_row", "caption_index"]).reset_index(drop=True)

    checks = {
        "n_images": int(len(images)),
        "n_captions": int(len(captions)),
        "images_expected": expected_images,
        "captions_expected": expected_captions,
        "image_ids_unique": bool(images["image_id"].is_unique),
        "labels_0_149": sorted(images["label"].unique().tolist()) == list(range(config.NUM_CLASSES)),
        "ten_captions_per_image": bool((captions.groupby("image_row").size() == config.NUM_CAPTIONS).all()),
        "caption_order": bool(
            (captions_sorted["image_row"].to_numpy() == np.repeat(images_sorted["image_row"].to_numpy(), config.NUM_CAPTIONS)).all()
            and (captions_sorted["caption_index"].to_numpy() == np.tile(np.arange(config.NUM_CAPTIONS), len(images_sorted))).all()
        ),
        "caption_image_match": bool(
            (captions_sorted["image_id"].to_numpy() == np.repeat(images_sorted["image_id"].to_numpy(), config.NUM_CAPTIONS)).all()
        ),
        "caption_label_match": bool(
            (captions_sorted["label"].to_numpy() == np.repeat(images_sorted["label"].to_numpy(), config.NUM_CAPTIONS)).all()
        ),
        "tensor_index_unique": bool(images["tensor_index"].is_unique),
        "tensor_index_range_ok": bool(
            int(images["tensor_index"].min()) >= 0
            and int(images["tensor_index"].max()) < config.EXPECTED_TRAIN_VAL_TENSOR_LENGTH
        ),
    }

    matrix = sparse.load_npz(config.SPLIT_TFIDF_MATRIX[split]).tocsr().astype(np.float32)
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    checks.update(
        {
            "tfidf_shape": list(matrix.shape),
            "tfidf_expected_shape": [expected_images, config.TFIDF_VOCAB_SIZE],
            "tfidf_norm_min": float(norms.min()),
            "tfidf_norm_max": float(norms.max()),
            "tfidf_zero_rows": int((norms == 0).sum()),
            "tfidf_finite": bool(np.isfinite(matrix.data).all()),
        }
    )

    ok = (
        len(images) == expected_images
        and len(captions) == expected_captions
        and checks["image_ids_unique"]
        and checks["labels_0_149"]
        and checks["ten_captions_per_image"]
        and checks["caption_order"]
        and checks["caption_image_match"]
        and checks["caption_label_match"]
        and checks["tensor_index_unique"]
        and checks["tensor_index_range_ok"]
        and matrix.shape == (expected_images, config.TFIDF_VOCAB_SIZE)
        and checks["tfidf_zero_rows"] == 0
        and checks["tfidf_finite"]
        and abs(float(norms.min()) - 1.0) < 1e-4
        and abs(float(norms.max()) - 1.0) < 1e-4
    )
    return _check(f"split_{split}", ok, checks)


def _check_overlap() -> dict[str, Any]:
    train_ids = set(pd.read_csv(config.SPLIT_IMAGES_CSV["train"])["image_id"].astype(int))
    val_ids = set(pd.read_csv(config.SPLIT_IMAGES_CSV["val"])["image_id"].astype(int))
    overlap = len(train_ids & val_ids)
    return _check("disjointure_train_val", overlap == 0, {"overlap": overlap, "train": len(train_ids), "val": len(val_ids)})


def _check_image_tensor() -> dict[str, Any]:
    tensor = torch.load(config.TRAIN_VAL_TENSOR, map_location="cpu", weights_only=False)
    shape = tuple(tensor.shape)
    dtype = str(tensor.dtype)
    expected = (config.EXPECTED_TRAIN_VAL_TENSOR_LENGTH, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    ok = shape == expected and tensor.dtype == torch.uint8
    details = {"shape": list(shape), "dtype": dtype, "expected_shape": list(expected)}
    del tensor
    return _check("tenseur_image_train_val", ok, details)


def _check_test_sealed() -> dict[str, Any]:
    markers = [
        config.IMAGE_ONLY_REPORT_DIR / "test_evaluated.json",
        config.TEXT_ONLY_REPORT_DIR / "test_evaluated.json",
    ]
    marker_details = []
    for marker in markers:
        exists = marker.is_file()
        info: dict[str, Any] = {"path": str(marker), "exists": exists}
        if exists:
            payload = json.loads(marker.read_text(encoding="utf-8"))
            metrics = payload.get("metrics", {})
            info["n"] = int(metrics.get("n", -1))
            info["evaluated_at"] = payload.get("evaluated_at")
        marker_details.append(info)

    phase4_test_artifacts = []
    if config.FEATURE_DIR.exists():
        phase4_test_artifacts.extend(
            str(path)
            for path in config.FEATURE_DIR.glob("*")
            if "test" in path.name.lower() and "smoke" not in path.name.lower()
        )
    if config.REPORT_DIR.exists():
        phase4_test_artifacts.extend(
            str(path)
            for path in config.REPORT_DIR.glob("*")
            if "test" in path.name.lower() and "smoke" not in path.name.lower()
        )

    ok = all(item["exists"] for item in marker_details) and not phase4_test_artifacts
    return _check(
        "test_scelle",
        ok,
        {"markers": marker_details, "phase4_test_artifacts": phase4_test_artifacts},
    )


def _check_source_guard() -> dict[str, Any]:
    """Interdit les references Test dans les modules de developpement Phase 4."""
    forbidden = (
        "imgs_test_128x128",
        "image_tfidf_test",
        "test_images.csv",
        "test_captions.csv",
        "test_probabilities",
        "test_true_labels",
    )
    scanned = []
    violations = []
    for path in sorted((config.PROJECT_ROOT / "src" / "phase4").glob("*.py")):
        if path.name in {"preflight.py", "__init__.py"}:
            continue
        scanned.append(path.name)
        text = path.read_text(encoding="utf-8")
        for literal in forbidden:
            if literal in text:
                violations.append({"file": path.name, "literal": literal})
    return _check("garde_fou_code_test", not violations, {"scanned": scanned, "violations": violations})


def _check_outputs(expect_clean: bool) -> dict[str, Any]:
    existing = []
    if config.FEATURE_DIR.exists():
        existing.extend(str(path) for path in config.FEATURE_DIR.rglob("*") if path.is_file())
    if config.MODEL_DIR.exists():
        existing.extend(str(path) for path in config.MODEL_DIR.rglob("*") if path.is_file())
    details = {
        "existing_files": existing[:20],
        "n_existing": len(existing),
        "expect_clean": bool(expect_clean),
        "measured_extraction_peak_mb": config.MEASURED_EXTRACTION_PEAK_MB,
    }
    if expect_clean:
        return _check("sorties_phase4_absentes", not existing, details)
    return _check("emplacements_sorties_phase4", True, details)


def _check_resources() -> dict[str, Any]:
    available = available_ram_gb()
    free_disk_gb = round(shutil.disk_usage(str(config.PROJECT_ROOT)).free / 1e9, 2)
    ok = available is not None and available >= config.RAM_MIN_GB and free_disk_gb >= 2.0
    warning = None
    if available is not None and available < config.RAM_WARN_GB:
        warning = (
            f"RAM disponible {available:.2f} Go < {config.RAM_WARN_GB:.2f} Go ; "
            f"pic mesure {config.MEASURED_EXTRACTION_PEAK_MB:.0f} Mo."
        )
    return _check(
        "ressources",
        ok,
        {
            "available_ram_gb": available,
            "ram_min_gb": config.RAM_MIN_GB,
            "ram_warn_gb": config.RAM_WARN_GB,
            "measured_extraction_peak_mb": config.MEASURED_EXTRACTION_PEAK_MB,
            "free_disk_gb": free_disk_gb,
            "disk_min_gb": 2.0,
            "warning": warning,
        },
    )


def _check_strict_val() -> dict[str, Any]:
    train_captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV["train"])
    val_captions = pd.read_csv(config.SPLIT_CAPTIONS_CSV["val"])
    train_captions["description_original"] = (
        train_captions["description_original"].fillna("").astype(str)
    )
    val_captions["description_original"] = (
        val_captions["description_original"].fillna("").astype(str)
    )
    train_pairs = set(
        zip(
            train_captions["description_original"].tolist(),
            train_captions["label"].to_numpy(dtype=np.int64).tolist(),
        )
    )
    val_pairs = list(
        zip(
            val_captions["description_original"].tolist(),
            val_captions["label"].to_numpy(dtype=np.int64).tolist(),
        )
    )
    matched_rows = np.fromiter(
        (pair in train_pairs for pair in val_pairs),
        dtype=bool,
        count=len(val_pairs),
    )
    val_image_ids = val_captions["image_id"].to_numpy(dtype=np.int64)
    matched_image_ids = set(val_image_ids[matched_rows].tolist())
    all_image_ids = set(val_image_ids.tolist())
    strict_image_ids = sorted(all_image_ids - matched_image_ids)
    strict_image_set = set(strict_image_ids)
    strict_mask = np.fromiter(
        (int(image_id) in strict_image_set for image_id in val_image_ids),
        dtype=bool,
        count=len(val_image_ids),
    )
    strict_labels = sorted(set(val_captions.loc[strict_mask, "label"].astype(int).tolist()))
    details = {
        "definition": (
            "Images de Validation sans aucune description dont le texte original "
            "exact existe dans Train avec le meme label."
        ),
        "n_images": int(len(strict_image_ids)),
        "n_classes": int(len(strict_labels)),
        "expected_images": config.EXPECTED_STRICT_VAL_IMAGES,
        "expected_classes": config.EXPECTED_STRICT_VAL_CLASSES,
        "n_val_rows_with_same_label_match": int(matched_rows.sum()),
        "n_val_images_with_same_label_match": int(len(matched_image_ids)),
    }
    ok = (
        len(strict_image_ids) == config.EXPECTED_STRICT_VAL_IMAGES
        and len(strict_labels) == config.EXPECTED_STRICT_VAL_CLASSES
    )
    return _check("validation_stricte", ok, details)


def run_preflight(expect_clean: bool = False) -> dict[str, Any]:
    ensure_directories(config.REPORT_DIR)
    checks = [
        _check_required_files(),
        _check_hashes(),
        _check_class_order(),
        _check_split("train"),
        _check_split("val"),
        _check_strict_val(),
        _check_overlap(),
        _check_image_tensor(),
        _check_test_sealed(),
        _check_source_guard(),
        _check_outputs(expect_clean),
        _check_resources(),
    ]
    failed = [item for item in checks if item["status"] != "ok"]
    payload = {
        "phase": 4,
        "model": "multimodal_fusion",
        "timestamp": now_string(),
        "status": "ok" if not failed else "failed",
        "checks": checks,
        "environment": environment_info(),
        "policy": {
            "test_sealed": True,
            "zero_shot_used": False,
            "train_only_learning": True,
            "validation_only_selection": True,
        },
    }
    write_json(config.PREFLIGHT_JSON, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight Phase 4 Multimodal")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument(
        "--expect-clean",
        action="store_true",
        help="Exige l'absence de sorties Phase 4 (a utiliser avant l'extraction).",
    )
    args = parser.parse_args()
    configure_threads(args.num_threads)

    payload = run_preflight(expect_clean=args.expect_clean)
    print(f"Preflight : {payload['status']}")
    for item in payload["checks"]:
        print(f"  [{item['status']:6s}] {item['name']}")
        warning = item["details"].get("warning")
        if warning:
            print(f"           avertissement : {warning}")
    print(f"Rapport : {config.PREFLIGHT_JSON}")
    return 0 if payload["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
