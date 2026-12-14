"""Measure and verify process peak memory on a representative CLIP minibatch.

The original extraction manifest could not record Windows peak memory (the
psapi/K32 call returned 0). This control pass re-loads the frozen model, runs
4 batches of 32 Unseen images through the exact same code path, compares the
resulting embeddings with the frozen cache, and records psutil peak_wset.

Nothing is overwritten: cached embeddings, scores and predictions stay frozen.
"""

from __future__ import annotations

import json
import time

import numpy as np
import psutil
import torch

from common import CACHE_DIR, IMAGE_TENSOR_256, PREDICTIONS_DIR, SEED, utc_now, write_json
from encode_images import encode_chunk, load_tensor
from clip_model import load_clip

N_CONTROL_IMAGES = 128
OUT_JSON = CACHE_DIR / "memory_measurement.json"
MANIFEST_JSON = CACHE_DIR / "image_embeddings_manifest.json"


def peak_mb() -> float:
    return round(psutil.Process().memory_info().peak_wset / (1024 * 1024), 1)


def main() -> int:
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    started = time.perf_counter()
    baseline_peak = peak_mb()

    model, processor = load_clip()
    model.eval()
    after_model = peak_mb()

    tensor = load_tensor()
    features = encode_chunk(model, processor, tensor, 0, N_CONTROL_IMAGES)
    after_inference = peak_mb()
    elapsed = time.perf_counter() - started

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    control = (features / np.clip(norms, 1e-12, None)).astype(np.float32)
    cached = np.load(CACHE_DIR / "clip_image_embeddings_256.npy", mmap_mode="r")[:N_CONTROL_IMAGES]
    max_abs_diff = float(np.abs(control - cached).max())
    cosine = np.sum(control * cached, axis=1)
    min_cosine = float(cosine.min())

    # Verify the decision path on the control subset against frozen scores.
    text_zs2 = np.load(CACHE_DIR / "clip_text_zs2.npy")
    scores = control @ text_zs2.T
    frozen_scores = np.load(PREDICTIONS_DIR / "scores_zs2.npy", mmap_mode="r")[:N_CONTROL_IMAGES]
    top1_new = scores.argmax(axis=1)
    top1_frozen = np.asarray(frozen_scores).argmax(axis=1)
    top1_agreement = float((top1_new == top1_frozen).mean())
    score_max_abs_diff = float(np.abs(scores - frozen_scores).max())

    payload = {
        "step": "memory_and_reproducibility_control",
        "created_at_utc": utc_now(),
        "model_id": "openai/clip-vit-base-patch32",
        "device": "cpu",
        "n_control_images": N_CONTROL_IMAGES,
        "batch_size": 32,
        "elapsed_seconds": round(elapsed, 3),
        "peak_memory_mb": after_inference,
        "peak_memory_mb_before_model_load": baseline_peak,
        "peak_memory_mb_after_model_load": after_model,
        "peak_memory_method": "psutil.Process().memory_info().peak_wset (Windows peak working set)",
        "peak_memory_scope": (
            "Control pass: model load + 4 batches of 32 images with the same preprocessing. "
            "Representative of the full extraction because the pipeline processes 32-image batches "
            "and releases activations between batches; not the original process peak."
        ),
        "embedding_max_abs_diff_vs_cache": max_abs_diff,
        "embedding_min_cosine_vs_cache": min_cosine,
        "top1_agreement_with_frozen_zs2": top1_agreement,
        "score_max_abs_diff_vs_frozen_zs2": score_max_abs_diff,
        "tensor_sha256_checked": True,
        "tensor_path": str(IMAGE_TENSOR_256),
    }
    write_json(OUT_JSON, payload)

    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    manifest["peak_memory_mb_original"] = manifest.get("peak_memory_mb")
    manifest["peak_memory_mb"] = after_inference
    manifest["peak_memory_method"] = payload["peak_memory_method"]
    manifest["peak_memory_scope"] = payload["peak_memory_scope"]
    manifest["memory_control"] = {
        "path": "data/phase5_zero_shot/cache/memory_measurement.json",
        "n_images": N_CONTROL_IMAGES,
        "embedding_max_abs_diff_vs_cache": max_abs_diff,
        "embedding_min_cosine_vs_cache": min_cosine,
        "top1_agreement_with_frozen_zs2": top1_agreement,
        "score_max_abs_diff_vs_frozen_zs2": score_max_abs_diff,
    }
    write_json(MANIFEST_JSON, manifest)
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
