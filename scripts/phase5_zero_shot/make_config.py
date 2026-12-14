"""Assemble the final Phase 5 configuration into the required report file."""

from __future__ import annotations

import json
from pathlib import Path

from common import (
    CACHE_DIR,
    CHECKS_JSON,
    CONFIG_JSON,
    DATASET_CAPTIONS_CSV,
    DATASET_IMAGES_CSV,
    IMAGE_TENSOR_128,
    IMAGE_TENSOR_256,
    MANIFEST_JSON,
    MODEL_ID,
    MODEL_REVISION,
    N_UNSEEN_CLASSES,
    N_UNSEEN_IMAGES,
    PREDICTIONS_DIR,
    PROMPT_TEMPLATES,
    PHASE5_REPORTS_DIR,
    PROJECT_ROOT,
    SEALED_DIR,
    ZERO_SHOT_CAPTIONS_CSV,
    ZERO_SHOT_IMAGES_CSV,
    ZS1_TEMPLATE_INDEX,
    file_record,
    read_json,
    utc_now,
    write_json,
)


def code_files() -> list[dict]:
    files = []
    for path in sorted((PROJECT_ROOT / "scripts" / "phase5_zero_shot").glob("*.py")):
        files.append(file_record(path))
    return files


def main() -> int:
    model_config = read_json(CACHE_DIR / "clip_model_config.json")
    prompt_manifest = read_json(CACHE_DIR / "text_prototypes_manifest.json")
    image_manifest = read_json(CACHE_DIR / "image_embeddings_manifest.json")
    freeze = read_json(PREDICTIONS_DIR / "predictions_freeze.json")
    sealed = read_json(SEALED_DIR / "sealed_labels_manifest.json")
    evaluation = read_json(PREDICTIONS_DIR / "zero_shot_evaluation.json")
    bootstrap = read_json(PREDICTIONS_DIR / "zero_shot_bootstrap_ci.json")

    config = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "objective": "Reconnaître les 50 espèces CUB Unseen par CLIP ViT-B/32 zero-shot, sans entraînement sur ces classes.",
        "dataset": {
            "name": "CUB-200-2011",
            "split": "zero_shot",
            "n_images": N_UNSEEN_IMAGES,
            "n_classes": N_UNSEEN_CLASSES,
            "n_captions": 29330,
            "captions_used_for_prompts": False,
            "labels_used_before_freeze": False,
            "image_source": str(IMAGE_TENSOR_256),
            "image_source_sha256": image_manifest["tensor_sha256"],
            "low_resolution_tensor": str(IMAGE_TENSOR_128),
            "input_tables": {
                "zero_shot_images": file_record(ZERO_SHOT_IMAGES_CSV),
                "zero_shot_captions": file_record(ZERO_SHOT_CAPTIONS_CSV),
                "dataset_images": file_record(DATASET_IMAGES_CSV),
                "dataset_captions": file_record(DATASET_CAPTIONS_CSV),
            },
        },
        "model": model_config["model"],
        "preprocessing": model_config["preprocessing"],
        "prompts": {
            "definition": "50 noms officiels d'espèces ; underscores remplacés par des espaces ; 7 templates figés avant évaluation.",
            "templates": list(PROMPT_TEMPLATES),
            "zs1": {
                "definition": "Un seul prompt par espèce.",
                "template_index": ZS1_TEMPLATE_INDEX,
                "template": PROMPT_TEMPLATES[ZS1_TEMPLATE_INDEX],
            },
            "zs2": {
                "definition": "Moyenne des 7 embeddings de templates L2-normalisés, puis normalisation L2.",
                "templates": list(PROMPT_TEMPLATES),
            },
            "captions_used": False,
            "labels_used": False,
            "selection_rule": "Aucune sélection entre ZS-1 et ZS-2 sur les labels Unseen ; les deux résultats sont rapportés séparément.",
            "artifacts": prompt_manifest["files"],
        },
        "classification": {
            "score": "cosine similarity",
            "score_matrix_shape": [N_UNSEEN_IMAGES, N_UNSEEN_CLASSES],
            "softmax_applied": False,
            "softmax_temperature": None,
            "calibrated_probabilities": False,
            "topk": [1, 3, 5],
            "prediction_space": "50 classes Unseen uniquement",
            "label_free_predictions_frozen_before_labels": True,
            "predictions_freeze_sha256": sealed["predictions_freeze_sha256"],
            "labels_sha256": sealed["labels_file"]["sha256"],
        },
        "inference": {
            **model_config["inference"],
            "elapsed_seconds": image_manifest["elapsed_seconds"],
            "seconds_per_image": image_manifest["seconds_per_image"],
            "peak_memory_mb": image_manifest["peak_memory_mb"],
            "peak_memory_method": image_manifest.get("peak_memory_method"),
            "peak_memory_scope": image_manifest.get("peak_memory_scope"),
            "memory_control": image_manifest.get("memory_control"),
            "embedding_shape": [image_manifest["n_images"], image_manifest["embedding_dim"]],
        },
        "environment": model_config["environment"],
        "reproducibility": {
            "seed": model_config["inference"]["seed"],
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "weight_sha256": model_config["model"]["provenance"]["weights"][0]["sha256"],
            "code_files": code_files(),
            "config_file": str(CONFIG_JSON),
            "manifest_file": str(MANIFEST_JSON),
            "checks_file": str(CHECKS_JSON),
        },
        "evaluation": {
            "n_images": evaluation["variants"]["zs1"]["metrics"]["n_images"],
            "n_classes": evaluation["variants"]["zs1"]["metrics"]["n_classes"],
            "bootstrap": bootstrap["results"],
            "note": "Le bootstrap est descriptif et n'a pas servi à sélectionner une configuration.",
        },
        "limitations": [
            "CLIP a été pré-entraîné sur des données web externes : une contamination par pré-entraînement ne peut pas être exclue.",
            "Les images disponibles sont des tenseurs carrés 256×256 déjà ré-échantillonnés ; le ratio d'aspect original a pu être modifié.",
            "Le prétraitement CLIP redimensionne puis recadre en 224×224, ce qui peut retirer des bords.",
            "Les résultats dépendent des templates ; ZS-1 et ZS-2 diffèrent légèrement mais l'écart n'est pas significatif au bootstrap.",
            "Les scores sont des similarités cosinus brutes, non calibrées ; ils ne sont pas des probabilités.",
            "Aucun fine-tuning, aucune adaptation de prompt et aucune utilisation des captions Unseen n'ont été réalisés.",
        ],
    }
    write_json(CONFIG_JSON, config)
    print(f"CONFIG_OK -> {CONFIG_JSON}")
    print(json.dumps({"model": config["model"]["model_id"], "n_images": N_UNSEEN_IMAGES, "n_classes": N_UNSEEN_CLASSES, "zs1": config["prompts"]["zs1"]["template"], "softmax": config["classification"]["softmax_applied"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
