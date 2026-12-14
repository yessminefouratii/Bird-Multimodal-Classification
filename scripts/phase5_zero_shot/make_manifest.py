"""Build the Phase 5 manifest: inputs, outputs, hashes, timings and provenance."""

from __future__ import annotations

import json
from pathlib import Path

from common import (
    CACHE_DIR,
    CONFIG_JSON,
    FIGURES_DIR,
    MANIFEST_JSON,
    PHASE5_REPORTS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    SEALED_DIR,
    file_record,
    read_json,
    utc_now,
    write_json,
)

REQUIRED_OUTPUTS = [
    "zero_shot_report.md",
    "zero_shot_metrics.csv",
    "zero_shot_per_species.csv",
    "zero_shot_predictions.csv",
    "zero_shot_confusion_matrix.csv",
    "zero_shot_config.json",
    "zero_shot_checks.json",
]


def main() -> int:
    model_config = read_json(CACHE_DIR / "clip_model_config.json")
    prompt_manifest = read_json(CACHE_DIR / "text_prototypes_manifest.json")
    image_manifest = read_json(CACHE_DIR / "image_embeddings_manifest.json")
    freeze = read_json(PREDICTIONS_DIR / "predictions_freeze.json")
    sealed = read_json(SEALED_DIR / "sealed_labels_manifest.json")
    evaluation = read_json(PREDICTIONS_DIR / "zero_shot_evaluation.json")
    bootstrap = read_json(PREDICTIONS_DIR / "zero_shot_bootstrap_ci.json")

    output_records = {}
    for name in (
        "zero_shot_report.md",
        "zero_shot_config.json",
        "zero_shot_metrics.csv",
        "zero_shot_per_species.csv",
        "zero_shot_predictions.csv",
        "zero_shot_confusion_matrix.csv",
        "zero_shot_confusion_matrix_long.csv",
        "zero_shot_confusion_matrix_zs1.csv",
        "zero_shot_confusion_matrix_zs2.csv",
        "zero_shot_top_confusions.csv",
        "zero_shot_classification_report_zs1.txt",
        "zero_shot_classification_report_zs2.txt",
        "zero_shot_checks.json",
        "zero_shot_audit_phase5.md",
        "zero_shot_audit_phase5.json",
    ):
        path = PHASE5_REPORTS_DIR / name
        if path.exists():
            output_records[name] = file_record(path)

    figure_records = {}
    if FIGURES_DIR.exists():
        for path in sorted(FIGURES_DIR.glob("*.png")):
            figure_records[path.name] = file_record(path)

    manifest = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "status": "complete",
        "objective": "CLIP ViT-B/32 zero-shot sur les 50 classes Unseen de CUB-200-2011.",
        "model": {
            "model_id": model_config["model"]["model_id"],
            "revision": model_config["model"]["revision"],
            "architecture": model_config["model"]["architecture"],
            "n_parameters": model_config["model"]["n_parameters"],
            "weight_sha256": model_config["model"]["provenance"]["weights"][0]["sha256"],
            "weight_size_bytes": model_config["model"]["provenance"]["weights"][0]["size_bytes"],
            "fine_tuned": False,
            "eval_mode": True,
            "requires_grad": False,
        },
        "environment": model_config["environment"],
        "dataset": {
            "n_images": image_manifest["n_images"],
            "n_classes": 50,
            "n_captions": 29330,
            "image_tensor": image_manifest["tensor_path"],
            "image_tensor_sha256": image_manifest["tensor_sha256"],
            "preprocessing": image_manifest["preprocessing"],
        },
        "inference": {
            "device": image_manifest["device"],
            "batch_size": image_manifest["batch_size"],
            "chunk_size": image_manifest["chunk_size"],
            "elapsed_seconds": image_manifest["elapsed_seconds"],
            "seconds_per_image": image_manifest["seconds_per_image"],
            "peak_memory_mb": image_manifest["peak_memory_mb"],
            "peak_memory_method": image_manifest.get("peak_memory_method"),
            "peak_memory_scope": image_manifest.get("peak_memory_scope"),
            "memory_control": image_manifest.get("memory_control"),
            "embedding_shape": [image_manifest["n_images"], image_manifest["embedding_dim"]],
        },
        "prompts": {
            "templates": prompt_manifest["templates"],
            "zs1": prompt_manifest["zs1_definition"],
            "zs2": prompt_manifest["zs2_definition"],
            "n_prompts": len(prompt_manifest["templates"]) * prompt_manifest["n_classes"],
            "files": prompt_manifest["files"],
        },
        "predictions": {
            "freeze_sha256": sealed["predictions_freeze_sha256"],
            "labels_sha256": sealed["labels_file"]["sha256"],
            "labels_unsealed_after_predictions": True,
            "variants": {
                config: {
                    "predictions": freeze["variants"][config]["predictions"],
                    "scores": freeze["variants"][config]["scores"],
                }
                for config in ("zs1", "zs2")
            },
        },
        "evaluation": {
            "metrics": {
                config: evaluation["variants"][config]["metrics"] for config in ("zs1", "zs2")
            },
            "bootstrap": bootstrap["results"],
            "paired_comparison": evaluation["paired_comparison"],
        },
        "outputs": output_records,
        "figures": figure_records,
        "n_figures": len(figure_records),
        "expected_outputs": REQUIRED_OUTPUTS,
        "code": {
            "directory": str(PROJECT_ROOT / "scripts" / "phase5_zero_shot"),
            "files": [
                file_record(path)
                for path in sorted((PROJECT_ROOT / "scripts" / "phase5_zero_shot").glob("*.py"))
            ],
        },
        "notes": [
            "Aucun artefact Phase 1-4 n'a été modifié.",
            "Aucun entraînement supervisé sur les images Unseen.",
            "Aucune caption Unseen utilisée pour les prompts.",
            "Les labels Unseen ont été scellés puis lus uniquement après le gel des prédictions.",
        ],
    }
    write_json(MANIFEST_JSON, manifest)
    print(f"MANIFEST_OK -> {MANIFEST_JSON}")
    print(json.dumps({"n_outputs": len(output_records), "n_figures": len(figure_records), "freeze": sealed["predictions_freeze_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
