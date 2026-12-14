"""CLIP ViT-B/32 loading, model provenance and prompt prototypes.

No fine-tuning, no gradient, no Unseen labels. The model is frozen and used in
`eval()` mode only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPProcessor

from common import (
    CACHE_DIR,
    CLASS_MAPPING_CSV,
    MODEL_ID,
    MODEL_REVISION,
    PROMPT_TEMPLATES,
    SEED,
    ZS1_TEMPLATE_INDEX,
    ensure_dirs,
    environment_info,
    file_record,
    sha256_file,
    utc_now,
    write_json,
)

# Official CLIP preprocessing, read directly from the processor at runtime.
EXPECTED_IMAGE_SIZE = 224
EXPECTED_PROJECTION_DIM = 512


def resolve_model_snapshot() -> Path:
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=True,
        )
    except Exception:
        snapshot = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    return Path(snapshot)


def model_provenance() -> dict[str, Any]:
    snapshot = resolve_model_snapshot()
    weight_files = sorted(list(snapshot.glob("*.bin")) + list(snapshot.glob("*.safetensors")))
    if not weight_files:
        raise FileNotFoundError(f"No CLIP weight file found in {snapshot}")
    weights = []
    for path in weight_files:
        weights.append(
            {
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "path": str(path),
            }
        )
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "snapshot_path": str(snapshot),
        "weights": weights,
        "source": "Hugging Face Hub (official OpenAI CLIP checkpoint mirror)",
        "downloaded_at_utc": utc_now(),
    }


def load_clip(load_processor: bool = True):
    torch.manual_seed(SEED)
    model = CLIPModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION) if load_processor else None
    return model, processor


def build_class_table() -> pd.DataFrame:
    mapping = pd.read_csv(CLASS_MAPPING_CSV)
    unseen = mapping[mapping["pool"] == "zero_shot"].copy()
    unseen = unseen.sort_values("species_id").reset_index(drop=True)
    if len(unseen) != 50:
        raise ValueError(f"Expected 50 Unseen classes, got {len(unseen)}")
    unseen["target"] = np.arange(len(unseen), dtype=np.int64)
    # Official CUB names use underscores; only underscores are replaced.
    unseen["prompt_name"] = unseen["species_name"].str.replace("_", " ", regex=False)
    return unseen[["target", "species_id", "species_name", "prompt_name"]]


def build_prompt_table(classes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in classes.itertuples(index=False):
        for template_index, template in enumerate(PROMPT_TEMPLATES):
            rows.append(
                {
                    "target": int(row.target),
                    "species_id": int(row.species_id),
                    "species_name": row.species_name,
                    "template_index": int(template_index),
                    "prompt": template.format(class_name=row.prompt_name),
                }
            )
    return pd.DataFrame(rows)


def extract_feature_tensor(output) -> torch.Tensor:
    """Handle both tensor returns and Transformers 5 pooled output objects."""
    if isinstance(output, torch.Tensor):
        return output
    for attribute in ("pooler_output", "text_embeds", "image_embeds"):
        value = getattr(output, attribute, None)
        if isinstance(value, torch.Tensor):
            return value
    if isinstance(output, dict):
        for attribute in ("pooler_output", "text_embeds", "image_embeds"):
            value = output.get(attribute)
            if isinstance(value, torch.Tensor):
                return value
    raise TypeError(f"Unsupported CLIP feature output: {type(output)!r}")


def encode_text_prototypes(model, processor, classes: pd.DataFrame, prompt_table: pd.DataFrame):
    """Return ZS-1, ZS-2 and per-template projected text embeddings.

    Each embedding is L2-normalized. ZS-2 is the mean of the 7 normalized
    template embeddings, followed by a second L2 normalization.
    """
    texts = prompt_table["prompt"].tolist()
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77)
    with torch.inference_mode():
        features = extract_feature_tensor(model.get_text_features(**inputs))
    features = features.detach().cpu().float().numpy()
    if features.shape != (len(classes) * len(PROMPT_TEMPLATES), EXPECTED_PROJECTION_DIM):
        raise ValueError(f"Unexpected text embedding shape: {features.shape}")
    all7 = features.reshape(len(classes), len(PROMPT_TEMPLATES), EXPECTED_PROJECTION_DIM)

    def l2_normalize(array: np.ndarray, axis: int = -1) -> np.ndarray:
        norm = np.linalg.norm(array, axis=axis, keepdims=True)
        return array / np.clip(norm, 1e-12, None)

    all7_norm = l2_normalize(all7, axis=-1)
    zs1 = all7_norm[:, ZS1_TEMPLATE_INDEX, :].copy()
    zs2 = l2_normalize(all7_norm.mean(axis=1), axis=-1)
    return zs1.astype(np.float32), zs2.astype(np.float32), all7_norm.astype(np.float32)


def save_prompt_artifacts(model, processor) -> dict[str, Any]:
    ensure_dirs()
    classes = build_class_table()
    prompts = build_prompt_table(classes)
    zs1, zs2, all7 = encode_text_prototypes(model, processor, classes, prompts)

    classes_path = CACHE_DIR / "unseen_classes.csv"
    prompts_path = CACHE_DIR / "unseen_prompts.csv"
    zs1_path = CACHE_DIR / "clip_text_zs1.npy"
    zs2_path = CACHE_DIR / "clip_text_zs2.npy"
    all7_path = CACHE_DIR / "clip_text_all7_normalized.npy"

    classes.to_csv(classes_path, index=False, encoding="utf-8")
    prompts.to_csv(prompts_path, index=False, encoding="utf-8")
    np.save(zs1_path, zs1)
    np.save(zs2_path, zs2)
    np.save(all7_path, all7)

    def norm_stats(array: np.ndarray) -> dict[str, float]:
        norms = np.linalg.norm(array.reshape(-1, array.shape[-1]), axis=-1)
        return {
            "min": float(norms.min()),
            "max": float(norms.max()),
            "mean": float(norms.mean()),
        }

    payload = {
        "created_at_utc": utc_now(),
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "n_classes": int(len(classes)),
        "n_templates": len(PROMPT_TEMPLATES),
        "templates": list(PROMPT_TEMPLATES),
        "zs1_template_index": ZS1_TEMPLATE_INDEX,
        "zs1_definition": "Template unique 'a photo of a {class_name}.' par espèce.",
        "zs2_definition": "Moyenne des 7 embeddings de templates L2-normalisés, puis normalisation L2.",
        "projection_dim": int(zs1.shape[1]),
        "zs1_norms": norm_stats(zs1),
        "zs2_norms": norm_stats(zs2),
        "files": {
            "classes": file_record(classes_path),
            "prompts": file_record(prompts_path),
            "zs1": file_record(zs1_path),
            "zs2": file_record(zs2_path),
            "all7": file_record(all7_path),
        },
    }
    write_json(CACHE_DIR / "text_prototypes_manifest.json", payload)
    return payload


def build_model_config() -> dict[str, Any]:
    provenance = model_provenance()
    model, processor = load_clip()
    model.eval()
    n_parameters = sum(p.numel() for p in model.parameters())
    config = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "model": {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "architecture": "CLIP ViT-B/32",
            "vision_hidden_size": int(model.config.vision_config.hidden_size),
            "vision_patch_size": int(model.config.vision_config.patch_size),
            "vision_image_size": int(model.config.vision_config.image_size),
            "text_hidden_size": int(model.config.text_config.hidden_size),
            "projection_dim": int(model.config.projection_dim),
            "n_parameters": int(n_parameters),
            "logit_scale": float(model.logit_scale.exp().detach().cpu()),
            "eval_mode": not model.training,
            "requires_grad": any(p.requires_grad for p in model.parameters()),
            "fine_tuned": False,
            "provenance": provenance,
        },
        "preprocessing": {
            "source": "CLIPProcessor officiel openai/clip-vit-base-patch32",
            "resize_shortest_edge": int(processor.image_processor.size["shortest_edge"]),
            "center_crop": [int(processor.image_processor.crop_size["height"]), int(processor.image_processor.crop_size["width"])],
            "resample": "bicubic (processor officiel)",
            "image_mean": list(processor.image_processor.image_mean),
            "image_std": list(processor.image_processor.image_std),
            "input_tensor": "imgs_test_256x256.pth (RGB uint8)",
        },
        "prompts": {
            "templates": list(PROMPT_TEMPLATES),
            "zs1_template_index": ZS1_TEMPLATE_INDEX,
            "zs2": "mean of 7 L2-normalized template embeddings, then L2",
            "captions_used": False,
            "labels_used": False,
        },
        "inference": {
            "device": "cpu",
            "batch_size": 32,
            "chunk_size": 256,
            "seed": SEED,
            "torch_inference_mode": True,
            "softmax_temperature": None,
            "score": "cosine similarity",
            "calibrated_probabilities": False,
        },
        "environment": environment_info(),
    }
    write_json(CACHE_DIR / "clip_model_config.json", config)
    return config


if __name__ == "__main__":
    ensure_dirs()
    config = build_model_config()
    model, processor = load_clip()
    prompt_payload = save_prompt_artifacts(model, processor)
    print(json.dumps({"model": config["model"]["model_id"], "revision": config["model"]["revision"], "prompt_files": prompt_payload["files"]}, indent=2))
