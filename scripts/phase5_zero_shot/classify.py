"""Label-free zero-shot classification among the 50 Unseen classes.

This script never reads `species_id` or any ground-truth label from the image
table. It only needs `image_id` for alignment. Predictions and raw cosine
scores are written and hashed BEFORE labels are unsealed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    CACHE_DIR,
    PREDICTIONS_DIR,
    ZERO_SHOT_IMAGES_CSV,
    ensure_dirs,
    file_record,
    sha256_file,
    utc_now,
    write_json,
)

CLASSES_CSV = CACHE_DIR / "unseen_classes.csv"
ZS1_NPY = CACHE_DIR / "clip_text_zs1.npy"
ZS2_NPY = CACHE_DIR / "clip_text_zs2.npy"
IMAGE_NPY = CACHE_DIR / "clip_image_embeddings_256.npy"
FREEZE_JSON = PREDICTIONS_DIR / "predictions_freeze.json"


def topk_table(scores: np.ndarray, image_ids: np.ndarray, classes: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    order = np.argsort(-scores, axis=1)[:, :k]
    payload = {"image_id": image_ids.astype(np.int64)}
    for rank in range(k):
        targets = order[:, rank]
        payload[f"top{rank + 1}_target"] = targets.astype(np.int64)
        payload[f"top{rank + 1}_species"] = classes["species_name"].to_numpy()[targets]
        payload[f"top{rank + 1}_cosine"] = scores[np.arange(len(image_ids)), targets].astype(np.float32)
    return pd.DataFrame(payload)


def run_variant(name: str, image_embeddings: np.ndarray, text_prototypes: np.ndarray, image_ids: np.ndarray, classes: pd.DataFrame) -> dict:
    if image_embeddings.shape != (len(image_ids), 512):
        raise ValueError(f"Bad image embedding shape: {image_embeddings.shape}")
    if text_prototypes.shape != (len(classes), 512):
        raise ValueError(f"Bad text prototype shape: {text_prototypes.shape}")
    if not np.allclose(np.linalg.norm(image_embeddings, axis=1), 1.0, atol=1e-5):
        raise ValueError("Image embeddings are not L2-normalized")
    if not np.allclose(np.linalg.norm(text_prototypes, axis=1), 1.0, atol=1e-5):
        raise ValueError("Text prototypes are not L2-normalized")

    scores = (image_embeddings @ text_prototypes.T).astype(np.float32)
    if scores.shape != (len(image_ids), len(classes)):
        raise ValueError(f"Bad score shape: {scores.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores")

    scores_path = PREDICTIONS_DIR / f"scores_{name}.npy"
    predictions_path = PREDICTIONS_DIR / f"predictions_{name}_label_free.csv"
    np.save(scores_path, scores)
    table = topk_table(scores, image_ids, classes)
    table.to_csv(predictions_path, index=False, encoding="utf-8")

    # Sanity checks that do not involve labels.
    if len(table) != len(image_ids) or table["image_id"].duplicated().any():
        raise ValueError("Predictions must contain exactly one row per image")
    if not (table["top1_cosine"] >= table["top2_cosine"] - 1e-6).all():
        raise ValueError("Top-1 cosine is lower than Top-2")
    if table["top1_target"].nunique() < 2:
        raise ValueError("Degenerate predictions: only one predicted class")

    return {
        "variant": name,
        "n_images": int(len(table)),
        "n_classes": int(len(classes)),
        "scores": file_record(scores_path),
        "predictions": file_record(predictions_path),
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "score_mean": float(scores.mean()),
        "top1_cosine_mean": float(table["top1_cosine"].mean()),
        "top1_cosine_min": float(table["top1_cosine"].min()),
        "top1_cosine_max": float(table["top1_cosine"].max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["zs1", "zs2", "all"], default="all")
    args = parser.parse_args()
    ensure_dirs()
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    classes = pd.read_csv(CLASSES_CSV)
    image_ids = pd.read_csv(ZERO_SHOT_IMAGES_CSV, usecols=["image_id"])["image_id"].to_numpy(dtype=np.int64)
    image_embeddings = np.load(IMAGE_NPY)
    variants = {}
    if args.variant in ("zs1", "all"):
        variants["zs1"] = run_variant("zs1", image_embeddings, np.load(ZS1_NPY), image_ids, classes)
    if args.variant in ("zs2", "all"):
        variants["zs2"] = run_variant("zs2", image_embeddings, np.load(ZS2_NPY), image_ids, classes)

    freeze = {
        "step": "zero_shot_classification",
        "created_at_utc": utc_now(),
        "protocol": "Predictions frozen before reading any Unseen label.",
        "labels_read": False,
        "ground_truth_used": False,
        "score": "cosine similarity (dot product of L2-normalized embeddings)",
        "softmax_applied": False,
        "classes_order": classes[["target", "species_id", "species_name"]].to_dict(orient="records"),
        "inputs": {
            "image_embeddings": file_record(IMAGE_NPY),
            "zs1_prototypes": file_record(ZS1_NPY),
            "zs2_prototypes": file_record(ZS2_NPY),
            "classes": file_record(CLASSES_CSV),
        },
        "variants": variants,
        "n_images_expected": int(len(image_ids)),
        "n_classes_expected": int(len(classes)),
    }
    write_json(FREEZE_JSON, freeze)
    freeze_sha = sha256_file(FREEZE_JSON)
    print(json.dumps({"freeze_manifest": str(FREEZE_JSON), "sha256": freeze_sha, "variants": list(variants)}, indent=2))
    for name, record in variants.items():
        print(f"{name.upper()}: {record['n_images']} predictions, top1 cosine mean={record['top1_cosine_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
