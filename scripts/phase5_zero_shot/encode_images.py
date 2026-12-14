"""Resumable CLIP image embedding extraction for the 2,933 Unseen images.

Uses the official CLIPProcessor preprocessing and the 256x256 tensor (better
than upsampling the 128x128 tensor). Writes one chunk per 256 images so an
interrupted run can resume without recomputing finished chunks.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from clip_model import extract_feature_tensor, load_clip
from common import (
    CACHE_DIR,
    CHUNK_SIZE,
    IMAGE_BATCH_SIZE,
    IMAGE_TENSOR_256,
    LOGS_DIR,
    N_UNSEEN_IMAGES,
    SEED,
    ZERO_SHOT_IMAGES_CSV,
    append_log,
    ensure_dirs,
    file_record,
    sha256_file,
    utc_now,
    write_json,
)

import pandas as pd

CHUNK_DIR = CACHE_DIR / "image_chunks"
FINAL_NPY = CACHE_DIR / "clip_image_embeddings_256.npy"
META_JSON = CACHE_DIR / "image_embeddings_manifest.json"
LOG_PATH = LOGS_DIR / "encode_images.log"
EXPECTED_DIM = 512


def peak_memory_mb() -> float | None:
    """Return the process peak working set in MiB on Windows, else None."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        return None
    return None


def load_tensor():
    if not IMAGE_TENSOR_256.exists():
        raise FileNotFoundError(f"Missing 256x256 tensor: {IMAGE_TENSOR_256}")
    tensor = torch.load(IMAGE_TENSOR_256, map_location="cpu", weights_only=True)
    if tuple(tensor.shape) != (N_UNSEEN_IMAGES, 3, 256, 256):
        raise ValueError(f"Unexpected tensor shape: {tuple(tensor.shape)}")
    return tensor


def encode_chunk(model, processor, tensor, start: int, end: int) -> np.ndarray:
    features = []
    for batch_start in range(start, end, IMAGE_BATCH_SIZE):
        batch_end = min(batch_start + IMAGE_BATCH_SIZE, end)
        images = [
            Image.fromarray(np.ascontiguousarray(tensor[i].permute(1, 2, 0).numpy()))
            for i in range(batch_start, batch_end)
        ]
        inputs = processor(images=images, return_tensors="pt")
        with torch.inference_mode():
            output = extract_feature_tensor(model.get_image_features(**inputs))
        features.append(output.detach().cpu().float().numpy())
    result = np.concatenate(features, axis=0).astype(np.float32)
    if result.shape != (end - start, EXPECTED_DIM):
        raise ValueError(f"Unexpected chunk shape: {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite values in image embeddings")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Recompute existing chunks")
    args = parser.parse_args()
    ensure_dirs()
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    started_at = utc_now()
    t_start = time.perf_counter()
    append_log(LOG_PATH, "START image embedding extraction (CLIP ViT-B/32, CPU)")

    model, processor = load_clip()
    model.eval()
    tensor = load_tensor()
    tensor_sha = sha256_file(IMAGE_TENSOR_256)
    append_log(LOG_PATH, f"Tensors loaded: {tuple(tensor.shape)} sha256={tensor_sha}")

    chunk_records = []
    n_chunks = (N_UNSEEN_IMAGES + CHUNK_SIZE - 1) // CHUNK_SIZE
    for chunk_index, start in enumerate(range(0, N_UNSEEN_IMAGES, CHUNK_SIZE)):
        end = min(start + CHUNK_SIZE, N_UNSEEN_IMAGES)
        chunk_path = CHUNK_DIR / f"image_chunk_{chunk_index:03d}_{start:05d}_{end:05d}.npy"
        expected_shape = (end - start, EXPECTED_DIM)
        if chunk_path.exists() and not args.force:
            existing = np.load(chunk_path)
            if existing.shape == expected_shape and np.isfinite(existing).all():
                append_log(LOG_PATH, f"SKIP chunk {chunk_index + 1}/{n_chunks} (valid cache)")
                chunk_records.append({"chunk": chunk_index, "start": start, "end": end, "path": str(chunk_path), "status": "cached", "shape": list(existing.shape)})
                continue
            append_log(LOG_PATH, f"INVALID chunk {chunk_index + 1}/{n_chunks}; recomputing")
        t0 = time.perf_counter()
        features = encode_chunk(model, processor, tensor, start, end)
        temporary = chunk_path.with_suffix(".tmp.npy")
        np.save(temporary, features)
        os.replace(temporary, chunk_path)
        elapsed = time.perf_counter() - t0
        append_log(LOG_PATH, f"CHUNK {chunk_index + 1}/{n_chunks} [{start}:{end}] {elapsed:.1f}s ({elapsed / (end - start):.3f}s/img)")
        chunk_records.append({"chunk": chunk_index, "start": start, "end": end, "path": str(chunk_path), "status": "computed", "shape": list(features.shape), "seconds": round(elapsed, 3)})

    # Assemble in strict tensor order.
    arrays = []
    for start in range(0, N_UNSEEN_IMAGES, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, N_UNSEEN_IMAGES)
        chunk_index = start // CHUNK_SIZE
        chunk_path = CHUNK_DIR / f"image_chunk_{chunk_index:03d}_{start:05d}_{end:05d}.npy"
        arrays.append(np.load(chunk_path))
    embeddings = np.concatenate(arrays, axis=0).astype(np.float32)
    if embeddings.shape != (N_UNSEEN_IMAGES, EXPECTED_DIM):
        raise ValueError(f"Unexpected final shape: {embeddings.shape}")

    norms_before = np.linalg.norm(embeddings, axis=1)
    normalized = embeddings / np.clip(norms_before[:, None], 1e-12, None)
    normalized = normalized.astype(np.float32)
    norms_after = np.linalg.norm(normalized, axis=1)
    np.save(FINAL_NPY, normalized)

    images = pd.read_csv(ZERO_SHOT_IMAGES_CSV, usecols=["image_id", "species_id", "tensor_index"])
    if len(images) != N_UNSEEN_IMAGES:
        raise ValueError("Unexpected number of Unseen images")
    norms_path = CACHE_DIR / "clip_image_embeddings_256_norms.csv"
    pd.DataFrame(
        {
            "image_id": images["image_id"].astype(int),
            "species_id": images["species_id"].astype(int),
            "tensor_index": images["tensor_index"].astype(int),
            "raw_norm": norms_before.astype(np.float64),
            "normalized_norm": norms_after.astype(np.float64),
        }
    ).to_csv(norms_path, index=False, encoding="utf-8")

    elapsed_total = time.perf_counter() - t_start
    manifest = {
        "step": "image_embedding_extraction",
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
        "model_id": "openai/clip-vit-base-patch32",
        "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "device": "cpu",
        "tensor_path": str(IMAGE_TENSOR_256),
        "tensor_sha256": tensor_sha,
        "tensor_shape": list(tensor.shape),
        "preprocessing": "CLIPProcessor officiel: resize shortest edge 224, center crop 224, bicubic, CLIP mean/std",
        "batch_size": IMAGE_BATCH_SIZE,
        "chunk_size": CHUNK_SIZE,
        "n_images": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "elapsed_seconds": round(elapsed_total, 2),
        "seconds_per_image": round(elapsed_total / N_UNSEEN_IMAGES, 4),
        "peak_memory_mb": peak_memory_mb(),
        "raw_norm_min": float(norms_before.min()),
        "raw_norm_max": float(norms_before.max()),
        "raw_norm_mean": float(norms_before.mean()),
        "normalized_norm_min": float(norms_after.min()),
        "normalized_norm_max": float(norms_after.max()),
        "chunks": chunk_records,
        "output": file_record(FINAL_NPY),
        "norms_csv": file_record(norms_path),
        "log": str(LOG_PATH),
    }
    write_json(META_JSON, manifest)
    append_log(LOG_PATH, f"DONE {N_UNSEEN_IMAGES} images in {elapsed_total:.1f}s -> {FINAL_NPY}")
    print(f"IMAGE_EMBEDDINGS_OK {embeddings.shape} in {elapsed_total:.1f}s -> {FINAL_NPY}")
    print(f"raw norms [{norms_before.min():.4f}, {norms_before.max():.4f}] mean {norms_before.mean():.4f}")
    print(f"normalized norms [{norms_after.min():.6f}, {norms_after.max():.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
