"""Shared paths, IO and hashing utilities for Phase 5 zero-shot CLIP.

This module is intentionally independent from the Phase 1-4 code. It never
imports or mutates prior project modules.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS_ROOT = PROJECT_ROOT.parent
ARCHIVE_DIR = DOWNLOADS_ROOT / "archive (2)"

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
METADATA_DIR = PROCESSED_DIR / "metadata"
REPORTS_DIR = DATA_DIR / "reports"
PHASE5_REPORTS_DIR = REPORTS_DIR / "07_zero_shot"
PHASE5_DIR = DATA_DIR / "phase5_zero_shot"
CACHE_DIR = PHASE5_DIR / "cache"
PREDICTIONS_DIR = PHASE5_DIR / "predictions"
SEALED_DIR = PHASE5_DIR / "sealed"
LOGS_DIR = PHASE5_DIR / "logs"
FIGURES_DIR = PHASE5_REPORTS_DIR / "figures"
MODELS_DIR = PHASE5_DIR / "models"

IMAGE_TENSOR_128 = ARCHIVE_DIR / "imgs_test_128x128.pth"
IMAGE_TENSOR_256 = ARCHIVE_DIR / "imgs_test_256x256.pth"
METADATA_PTH = ARCHIVE_DIR / "metadata.pth"
ZERO_SHOT_IMAGES_CSV = SPLITS_DIR / "zero_shot_images.csv"
ZERO_SHOT_CAPTIONS_CSV = SPLITS_DIR / "zero_shot_captions.csv"
ZERO_SHOT_IMAGE_IDS_NPY = SPLITS_DIR / "zero_shot_image_ids.npy"
CLASS_MAPPING_CSV = METADATA_DIR / "class_mapping.csv"
LABEL_ENCODER_JSON = METADATA_DIR / "label_encoder.json"
DATASET_IMAGES_CSV = PROCESSED_DIR / "dataset_images.csv"
DATASET_CAPTIONS_CSV = PROCESSED_DIR / "dataset_captions.csv"

BASELINE_JSON = PHASE5_DIR / "baseline_phase1_4_sha256.json"
CONFIG_JSON = PHASE5_REPORTS_DIR / "zero_shot_config.json"
MANIFEST_JSON = PHASE5_REPORTS_DIR / "zero_shot_manifest.json"
CHECKS_JSON = PHASE5_REPORTS_DIR / "zero_shot_checks.json"

MODEL_ID = "openai/clip-vit-base-patch32"
MODEL_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"

# Seven English templates fixed BEFORE any evaluation. {class_name} is the
# official CUB species name with underscores replaced by spaces.
PROMPT_TEMPLATES = (
    "a photo of a {class_name}.",
    "a photo of the bird species {class_name}.",
    "a bird called {class_name}.",
    "a wildlife photograph of a {class_name}.",
    "a close-up photo of a {class_name}.",
    "a {class_name} perched on a branch.",
    "a natural photograph of a {class_name}.",
)
ZS1_TEMPLATE_INDEX = 0

SEED = 42
IMAGE_BATCH_SIZE = 32
CHUNK_SIZE = 256
N_UNSEEN_IMAGES = 2933
N_UNSEEN_CLASSES = 50


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dirs() -> None:
    for directory in (
        PHASE5_DIR,
        CACHE_DIR,
        PREDICTIONS_DIR,
        SEALED_DIR,
        LOGS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def append_log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"[{utc_now()}] {message}\n")


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def file_record(path: Path, with_hash: bool = True) -> dict[str, Any]:
    stat = path.stat()
    record: dict[str, Any] = {
        "path": relative(path),
        "size_bytes": stat.st_size,
        "mtime_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if with_hash:
        record["sha256"] = sha256_file(path)
    return record


def iter_files(root: Path, patterns: Iterable[str] = ("**/*",)) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        found.extend(p for p in root.glob(pattern) if p.is_file())
    return sorted(set(found))


def environment_info() -> dict[str, Any]:
    import numpy as np
    import sklearn
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "device": "cpu",
    }


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start
