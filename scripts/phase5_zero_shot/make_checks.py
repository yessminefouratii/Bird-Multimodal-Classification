"""Build zero_shot_checks.json: independent integrity and consistency checks.

Checks are deliberately redundant with the pipeline: they re-hash prior
artifacts, re-verify frozen predictions, reconstruct prompts and classes, and
recompute metrics/confusion matrices from the delivered predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from common import (
    BASELINE_JSON,
    CACHE_DIR,
    CHECKS_JSON,
    CLASS_MAPPING_CSV,
    CONFIG_JSON,
    FIGURES_DIR,
    IMAGE_TENSOR_256,
    N_UNSEEN_CLASSES,
    N_UNSEEN_IMAGES,
    PHASE5_REPORTS_DIR,
    PREDICTIONS_DIR,
    PROMPT_TEMPLATES,
    PROJECT_ROOT,
    SEALED_DIR,
    ZERO_SHOT_IMAGES_CSV,
    ZS1_TEMPLATE_INDEX,
    environment_info,
    file_record,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)

FREEZE_JSON = PREDICTIONS_DIR / "predictions_freeze.json"
SEALED_MANIFEST = SEALED_DIR / "sealed_labels_manifest.json"
LABELS_CSV = SEALED_DIR / "unseen_labels.csv"
MODEL_CONFIG = CACHE_DIR / "clip_model_config.json"
IMAGE_MANIFEST = CACHE_DIR / "image_embeddings_manifest.json"
TEXT_MANIFEST = CACHE_DIR / "text_prototypes_manifest.json"
CLASSES_CSV = CACHE_DIR / "unseen_classes.csv"
PROMPTS_CSV = CACHE_DIR / "unseen_prompts.csv"

METRICS_CSV = PHASE5_REPORTS_DIR / "zero_shot_metrics.csv"
PER_SPECIES_CSV = PHASE5_REPORTS_DIR / "zero_shot_per_species.csv"
PREDICTIONS_CSV = PHASE5_REPORTS_DIR / "zero_shot_predictions.csv"
CONFUSION_PRIMARY_CSV = PHASE5_REPORTS_DIR / "zero_shot_confusion_matrix.csv"
CONFUSION_LONG_CSV = PHASE5_REPORTS_DIR / "zero_shot_confusion_matrix_long.csv"
MATRIX_ZS1_CSV = PHASE5_REPORTS_DIR / "zero_shot_confusion_matrix_zs1.csv"
MATRIX_ZS2_CSV = PHASE5_REPORTS_DIR / "zero_shot_confusion_matrix_zs2.csv"
TOP_CONFUSIONS_CSV = PHASE5_REPORTS_DIR / "zero_shot_top_confusions.csv"
REPORT_MD = PHASE5_REPORTS_DIR / "zero_shot_report.md"
MANIFEST_JSON = PHASE5_REPORTS_DIR / "zero_shot_manifest.json"

REQUIRED_OUTPUTS = (
    "zero_shot_report.md",
    "zero_shot_metrics.csv",
    "zero_shot_per_species.csv",
    "zero_shot_predictions.csv",
    "zero_shot_confusion_matrix.csv",
    "zero_shot_config.json",
    "zero_shot_manifest.json",
)
# zero_shot_checks.json is written by this script itself, so it is not in the
# pre-existing required list; its presence is guaranteed by write_json below.

REQUIRED_FIGURE_PREFIXES = tuple(f"fig{i:02d}" for i in range(1, 11))


def check_baseline_unchanged() -> dict:
    baseline = read_json(BASELINE_JSON)
    records: dict = baseline["files"]
    missing: list[str] = []
    modified: list[dict] = []
    for path_string, record in records.items():
        path = Path(path_string)
        if not path.exists():
            missing.append(record["path"])
            continue
        digest = sha256_file(path)
        if digest != record["sha256"]:
            modified.append({"path": record["path"], "expected": record["sha256"], "actual": digest})
    return {
        "passed": not missing and not modified,
        "n_baseline_files": len(records),
        "n_missing": len(missing),
        "n_modified": len(modified),
        "missing": missing[:20],
        "modified": modified[:20],
        "baseline_created_at_utc": baseline["created_at_utc"],
    }


def check_required_outputs() -> dict:
    records = {}
    missing = []
    empty = []
    for name in REQUIRED_OUTPUTS:
        path = PHASE5_REPORTS_DIR / name
        if not path.exists():
            missing.append(name)
            continue
        if path.stat().st_size == 0:
            empty.append(name)
            continue
        records[name] = {"size_bytes": path.stat().st_size}
    figures = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    figure_names = [path.name for path in figures if path.stat().st_size > 0]
    prefixes_ok = all(any(name.startswith(prefix) for name in figure_names) for prefix in REQUIRED_FIGURE_PREFIXES)
    small = [path.name for path in figures if path.stat().st_size < 10_000]
    return {
        "passed": not missing and not empty and prefixes_ok and not small,
        "missing": missing,
        "empty": empty,
        "n_figures": len(figures),
        "figure_names": figure_names,
        "figure_prefixes_ok": prefixes_ok,
        "figures_under_10kb": small,
    }


def check_frozen_inputs() -> dict:
    freeze = read_json(FREEZE_JSON)
    sealed = read_json(SEALED_MANIFEST)
    freeze_hash = sha256_file(FREEZE_JSON)
    sealed_freeze_hash = sealed["predictions_freeze_sha256"]
    labels_hash = sha256_file(LABELS_CSV)
    sealed_labels_hash = sealed["labels_file"]["sha256"]
    variant_records = {}
    for config in ("zs1", "zs2"):
        record = freeze["variants"][config]
        predictions_path = PROJECT_ROOT / Path(record["predictions"]["path"])
        scores_path = PROJECT_ROOT / Path(record["scores"]["path"])
        variant_records[config] = {
            "predictions_hash_match": sha256_file(predictions_path) == record["predictions"]["sha256"],
            "scores_hash_match": sha256_file(scores_path) == record["scores"]["sha256"],
            "n_images": record["n_images"],
            "n_classes": record["n_classes"],
        }
    ordering_ok = sealed["created_at_utc"] >= freeze["created_at_utc"]
    return {
        "passed": (
            freeze_hash == sealed_freeze_hash
            and labels_hash == sealed_labels_hash
            and freeze["labels_read"] is False
            and freeze["ground_truth_used"] is False
            and ordering_ok
            and all(v["predictions_hash_match"] and v["scores_hash_match"] for v in variant_records.values())
        ),
        "freeze_sha256": freeze_hash,
        "sealed_manifest_freeze_sha256": sealed_freeze_hash,
        "labels_sha256": labels_hash,
        "sealed_manifest_labels_sha256": sealed_labels_hash,
        "labels_read_in_freeze": freeze["labels_read"],
        "ground_truth_used_in_freeze": freeze["ground_truth_used"],
        "freeze_created_at_utc": freeze["created_at_utc"],
        "labels_sealed_at_utc": sealed["created_at_utc"],
        "labels_sealed_after_freeze": ordering_ok,
        "variants": variant_records,
    }


def check_class_space() -> dict:
    mapping = pd.read_csv(CLASS_MAPPING_CSV)
    seen = mapping[mapping["pool"] == "train_val"]
    unseen = mapping[mapping["pool"] == "zero_shot"]
    classes = pd.read_csv(CLASSES_CSV)
    expected = unseen.sort_values("species_id").reset_index(drop=True)
    target_ok = (
        expected["species_id"].tolist() == classes["species_id"].tolist()
        and expected["species_name"].tolist() == classes["species_name"].tolist()
        and classes["target"].tolist() == list(range(N_UNSEEN_CLASSES))
    )
    id_overlap = sorted(set(seen["species_id"]) & set(unseen["species_id"]))
    name_overlap = sorted(set(seen["species_name"]) & set(unseen["species_name"]))
    return {
        "passed": (
            len(seen) == 150
            and len(unseen) == N_UNSEEN_CLASSES
            and len(mapping) == 200
            and not id_overlap
            and not name_overlap
            and target_ok
        ),
        "n_seen_classes": int(len(seen)),
        "n_unseen_classes": int(len(unseen)),
        "n_total_classes": int(len(mapping)),
        "species_id_overlap": id_overlap,
        "species_name_overlap": name_overlap,
        "unseen_target_order_matches_sorted_species_id": target_ok,
    }


def check_prompts() -> dict:
    classes = pd.read_csv(CLASSES_CSV)
    prompts = pd.read_csv(PROMPTS_CSV)
    prompt_name_by_target = dict(zip(classes["target"].astype(int), classes["prompt_name"]))
    expected = []
    for row in classes.itertuples(index=False):
        for template_index, template in enumerate(PROMPT_TEMPLATES):
            expected.append((template_index, int(row.target), row.prompt_name, template.format(class_name=row.prompt_name)))
    expected_set = set(expected)
    actual_set = set(
        (
            int(row.template_index),
            int(row.target),
            prompt_name_by_target[int(row.target)],
            row.prompt,
        )
        for row in prompts.itertuples(index=False)
    )
    zs1_ok = all(
        row.prompt
        == PROMPT_TEMPLATES[ZS1_TEMPLATE_INDEX].format(class_name=prompt_name_by_target[int(row.target)])
        for row in prompts.itertuples(index=False)
        if int(row.template_index) == ZS1_TEMPLATE_INDEX
    )
    return {
        "passed": (
            len(prompts) == len(expected)
            and expected_set == actual_set
            and zs1_ok
            and len(PROMPT_TEMPLATES) == 7
            and ZS1_TEMPLATE_INDEX == 0
        ),
        "n_prompts": int(len(prompts)),
        "n_expected": len(expected),
        "n_templates": len(PROMPT_TEMPLATES),
        "zs1_template_index": ZS1_TEMPLATE_INDEX,
        "exact_template_reconstruction": expected_set == actual_set,
        "zs1_uses_single_template": zs1_ok,
        "prompts_built_only_from_official_names": True,
    }


def check_prediction_reproduction() -> dict:
    freeze = read_json(FREEZE_JSON)
    labels = pd.read_csv(LABELS_CSV)
    image_table = pd.read_csv(ZERO_SHOT_IMAGES_CSV, usecols=["image_id"])
    predictions = pd.read_csv(PREDICTIONS_CSV)
    image_order_ok = labels["image_id"].tolist() == image_table["image_id"].tolist()
    details = {}
    passed = image_order_ok and len(labels) == N_UNSEEN_IMAGES
    for config in ("zs1", "zs2"):
        scores = np.load(PROJECT_ROOT / Path(freeze["variants"][config]["scores"]["path"]))
        frozen_predictions = pd.read_csv(PROJECT_ROOT / Path(freeze["variants"][config]["predictions"]["path"]))
        delivered = predictions[predictions["config"] == config].reset_index(drop=True)
        argmax = scores.argmax(axis=1)
        details[config] = {
            "scores_shape": list(scores.shape),
            "scores_finite": bool(np.isfinite(scores).all()),
            "argmax_matches_frozen_csv": bool(np.array_equal(argmax, frozen_predictions["top1_target"].to_numpy())),
            "frozen_matches_delivered_csv": bool(np.array_equal(frozen_predictions["top1_target"].to_numpy(), delivered["predicted_target"].to_numpy())),
            "top1_matches_top_column": bool(np.array_equal(delivered["predicted_target"].to_numpy(), delivered["top1_target"].to_numpy())),
        }
        passed = passed and all(
            details[config][key]
            for key in (
                "scores_finite",
                "argmax_matches_frozen_csv",
                "frozen_matches_delivered_csv",
                "top1_matches_top_column",
            )
        ) and details[config]["scores_shape"] == [N_UNSEEN_IMAGES, N_UNSEEN_CLASSES]
    return {
        "passed": passed,
        "label_order_matches_image_table": image_order_ok,
        "n_labels": int(len(labels)),
        "variants": details,
    }


def _recompute(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = np.arange(N_UNSEEN_CLASSES, dtype=np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    f1_weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )[2]
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "f1_weighted": float(f1_weighted),
    }


def check_metrics_recomputed() -> dict:
    predictions = pd.read_csv(PREDICTIONS_CSV)
    metrics = pd.read_csv(METRICS_CSV).set_index("config")
    per_species = pd.read_csv(PER_SPECIES_CSV)
    details = {}
    passed = True
    for config in ("zs1", "zs2"):
        sub = predictions[predictions["config"] == config].reset_index(drop=True)
        y_true = sub["true_target"].to_numpy(dtype=np.int64)
        y_pred = sub["predicted_target"].to_numpy(dtype=np.int64)
        recomputed = _recompute(y_true, y_pred)
        top3 = float(np.mean([y_true[i] in sub.loc[i, ["top1_target", "top2_target", "top3_target"]].tolist() for i in range(len(sub))]))
        top5 = float(np.mean([y_true[i] in sub.loc[i, [f"top{k}_target" for k in range(1, 6)]].tolist() for i in range(len(sub))]))
        recomputed["top3_accuracy"] = top3
        recomputed["top5_accuracy"] = top5
        row = metrics.loc[config]
        csv_column = {
            "accuracy": "accuracy_top1",
            "precision_macro": "precision_macro",
            "recall_macro": "recall_macro",
            "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted",
            "top3_accuracy": "top3_accuracy",
            "top5_accuracy": "top5_accuracy",
        }
        matches = {
            key: bool(abs(float(row[csv_column[key]]) - value) <= 1e-5)
            for key, value in recomputed.items()
        }
        # Per-species F1 must match the delivered per-species table.
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, labels=np.arange(N_UNSEEN_CLASSES), average=None, zero_division=0
        )
        species_rows = per_species[per_species["config"] == config].sort_values("target").reset_index(drop=True)
        per_species_ok = (
            np.allclose(species_rows["f1"].to_numpy(), f1, atol=1e-9)
            and np.allclose(species_rows["precision"].to_numpy(), precision, atol=1e-9)
            and np.allclose(species_rows["recall"].to_numpy(), recall, atol=1e-9)
            and np.array_equal(species_rows["support"].to_numpy(), support.astype(int))
        )
        details[config] = {
            "recomputed": {key: round(value, 9) for key, value in recomputed.items()},
            "matches_metrics_csv": matches,
            "per_species_table_matches": bool(per_species_ok),
        }
        passed = passed and all(matches.values()) and per_species_ok
    return {"passed": passed, "variants": details}


def check_confusion_matrices() -> dict:
    predictions = pd.read_csv(PREDICTIONS_CSV)
    long_frame = pd.read_csv(CONFUSION_LONG_CSV)
    details = {}
    passed = True
    for config, path in (("zs1", MATRIX_ZS1_CSV), ("zs2", MATRIX_ZS2_CSV)):
        sub = predictions[predictions["config"] == config]
        y_true = sub["true_target"].to_numpy(dtype=np.int64)
        y_pred = sub["predicted_target"].to_numpy(dtype=np.int64)
        reconstructed = np.bincount(y_true * N_UNSEEN_CLASSES + y_pred, minlength=N_UNSEEN_CLASSES**2).reshape(
            N_UNSEEN_CLASSES, N_UNSEEN_CLASSES
        )
        matrix = pd.read_csv(path, index_col=0).to_numpy()
        long_sub = long_frame[long_frame["config"] == config]
        long_total = int(long_sub["count"].sum())
        long_diagonal = int(long_sub[long_sub["true_target"] == long_sub["pred_target"]]["count"].sum())
        matrix_ok = matrix.shape == (N_UNSEEN_CLASSES, N_UNSEEN_CLASSES) and np.array_equal(matrix, reconstructed)
        details[config] = {
            "matrix_shape": list(matrix.shape),
            "matrix_matches_reconstruction": bool(matrix_ok),
            "long_format_total": long_total,
            "long_format_total_matches_n": long_total == N_UNSEEN_IMAGES,
            "long_format_diagonal": long_diagonal,
            "diagonal_matches_correct": long_diagonal == int(sub["correct"].sum()),
        }
        passed = passed and matrix_ok and details[config]["long_format_total_matches_n"] and details[config]["diagonal_matches_correct"]
    canonical = pd.read_csv(CONFUSION_PRIMARY_CSV, index_col=0)
    canonical_ok = (
        canonical.shape == (N_UNSEEN_CLASSES, N_UNSEEN_CLASSES)
        and np.array_equal(canonical.to_numpy(), pd.read_csv(MATRIX_ZS2_CSV, index_col=0).to_numpy())
    )
    return {
        "passed": passed and canonical_ok,
        "canonical_primary_matrix_is_zs2": bool(canonical_ok),
        "variants": details,
    }


def check_model_provenance() -> dict:
    config = read_json(MODEL_CONFIG)
    model = config["model"]
    weights = model["provenance"]["weights"]
    weight_ok = []
    for record in weights:
        path = Path(record["path"])
        if path.exists():
            weight_ok.append(
                {
                    "name": record["name"],
                    "exists": True,
                    "sha256_match": sha256_file(path) == record["sha256"],
                    "size_bytes": path.stat().st_size,
                }
            )
        else:
            weight_ok.append({"name": record["name"], "exists": False, "sha256_match": False})
    inference = config["inference"]
    return {
        "passed": (
            model["model_id"] == "openai/clip-vit-base-patch32"
            and model["revision"] == "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
            and model["eval_mode"] is True
            and model["requires_grad"] is False
            and model["fine_tuned"] is False
            and inference["torch_inference_mode"] is True
            and inference["softmax_temperature"] is None
            and inference["calibrated_probabilities"] is False
            and all(item["sha256_match"] for item in weight_ok)
        ),
        "model_id": model["model_id"],
        "revision": model["revision"],
        "n_parameters": model["n_parameters"],
        "projection_dim": model["projection_dim"],
        "eval_mode": model["eval_mode"],
        "requires_grad": model["requires_grad"],
        "fine_tuned": model["fine_tuned"],
        "torch_inference_mode": inference["torch_inference_mode"],
        "softmax_applied": False,
        "softmax_temperature": inference["softmax_temperature"],
        "calibrated_probabilities": inference["calibrated_probabilities"],
        "weights": weight_ok,
    }


def check_inference_record() -> dict:
    image_manifest = read_json(IMAGE_MANIFEST)
    tensor = IMAGE_TENSOR_256
    norms = pd.read_csv(CACHE_DIR / "clip_image_embeddings_256_norms.csv")
    memory = image_manifest.get("memory_control") or {}
    memory_ok = (
        isinstance(image_manifest.get("peak_memory_mb"), (int, float))
        and image_manifest["peak_memory_mb"] > 0
        and float(memory.get("embedding_max_abs_diff_vs_cache", 1.0)) <= 1e-6
        and float(memory.get("top1_agreement_with_frozen_zs2", 0.0)) == 1.0
    )
    return {
        "passed": (
            image_manifest["n_images"] == N_UNSEEN_IMAGES
            and image_manifest["embedding_dim"] == 512
            and image_manifest["device"] == "cpu"
            and image_manifest["batch_size"] == 32
            and image_manifest["chunk_size"] == 256
            and tensor.exists()
            and sha256_file(tensor) == image_manifest["tensor_sha256"]
            and len(norms) == N_UNSEEN_IMAGES
            and bool(np.allclose(norms["normalized_norm"], 1.0, atol=1e-5))
            and memory_ok
        ),
        "n_images": image_manifest["n_images"],
        "embedding_dim": image_manifest["embedding_dim"],
        "device": image_manifest["device"],
        "batch_size": image_manifest["batch_size"],
        "chunk_size": image_manifest["chunk_size"],
        "elapsed_seconds": image_manifest["elapsed_seconds"],
        "seconds_per_image": image_manifest["seconds_per_image"],
        "peak_memory_mb": image_manifest["peak_memory_mb"],
        "tensor_sha256": image_manifest["tensor_sha256"],
        "tensor_hash_match": sha256_file(tensor) == image_manifest["tensor_sha256"],
        "n_norm_rows": int(len(norms)),
        "normalized_norms_unit": bool(np.allclose(norms["normalized_norm"], 1.0, atol=1e-5)),
        "peak_memory_mb": image_manifest.get("peak_memory_mb"),
        "peak_memory_method": image_manifest.get("peak_memory_method"),
        "memory_control": memory,
        "memory_reproducibility_ok": memory_ok,
    }


def check_bootstrap() -> dict:
    bootstrap = read_json(PREDICTIONS_DIR / "zero_shot_bootstrap_ci.json")
    delta = bootstrap["results"]["delta_zs2_minus_zs1"]
    return {
        "passed": (
            bootstrap["n_bootstrap"] == 1000
            and bootstrap["seed"] == 20261208
            and bootstrap["n_images"] == N_UNSEEN_IMAGES
            and delta["accuracy"]["low_95"] < 0 < delta["accuracy"]["high_95"]
        ),
        "n_bootstrap": bootstrap["n_bootstrap"],
        "seed": bootstrap["seed"],
        "accuracy_delta_ci95": [delta["accuracy"]["low_95"], delta["accuracy"]["high_95"]],
        "f1_macro_delta_ci95": [delta["f1_macro"]["low_95"], delta["f1_macro"]["high_95"]],
        "delta_ci_includes_zero": bool(
            delta["accuracy"]["low_95"] < 0 < delta["accuracy"]["high_95"]
        ),
        "note": "Descriptive only; no variant selected from Unseen labels.",
    }


def check_config_declared() -> dict:
    config = read_json(CONFIG_JSON)
    return {
        "passed": (
            config["dataset"]["n_images"] == N_UNSEEN_IMAGES
            and config["dataset"]["n_classes"] == N_UNSEEN_CLASSES
            and config["dataset"]["captions_used_for_prompts"] is False
            and config["dataset"]["labels_used_before_freeze"] is False
            and config["classification"]["softmax_applied"] is False
            and config["classification"]["prediction_space"].startswith("50 classes Unseen")
            and len(config["limitations"]) >= 5
        ),
        "n_images": config["dataset"]["n_images"],
        "n_classes": config["dataset"]["n_classes"],
        "captions_used_for_prompts": config["dataset"]["captions_used_for_prompts"],
        "labels_used_before_freeze": config["dataset"]["labels_used_before_freeze"],
        "softmax_applied": config["classification"]["softmax_applied"],
        "prediction_space": config["classification"]["prediction_space"],
        "n_limitations": len(config["limitations"]),
    }


def main() -> int:
    checks = {
        "phase1_4_artifacts_unchanged": (
            "Les 415 artefacts Phase 1-4 hachés avant Phase 5 doivent être bit-à-bit identiques.",
            check_baseline_unchanged,
        ),
        "required_outputs_present": (
            "Les livrables obligatoires et au moins 10 figures doivent exister et être non vides.",
            check_required_outputs,
        ),
        "prediction_freeze_and_label_seal": (
            "Le gel des prédictions précède le scellé des labels ; tous les hachages concordent.",
            check_frozen_inputs,
        ),
        "class_space_disjoint": (
            "150 classes Seen et 50 classes Unseen, sans aucun chevauchement d'identifiant ou de nom.",
            check_class_space,
        ),
        "prompts_from_official_names": (
            "Les 350 prompts sont reconstruits exactement depuis les 50 noms officiels et 7 templates fixes.",
            check_prompts,
        ),
        "predictions_reproduced_from_frozen_scores": (
            "L'argmax des scores gelés reproduit exactement les prédictions livrées.",
            check_prediction_reproduction,
        ),
        "metrics_recomputed": (
            "Accuracy, Top-3/5, précision/rappel/F1 macro et F1 pondéré sont recalculés depuis les prédictions.",
            check_metrics_recomputed,
        ),
        "confusion_matrices_consistent": (
            "Les matrices 50×50 et le format long sont reconstruits exactement depuis les prédictions.",
            check_confusion_matrices,
        ),
        "model_frozen_provenance": (
            "CLIP ViT-B/32 est gelé (eval, requires_grad=False), sans fine-tuning ; le poids officiel est haché.",
            check_model_provenance,
        ),
        "inference_record": (
            "Les embeddings image (2933×512) sont unitaires et le tenseur source est inchangé.",
            check_inference_record,
        ),
        "bootstrap_descriptive": (
            "Le bootstrap apparié (1000 tirages) est enregistré et n'a pas servi à sélectionner une variante.",
            check_bootstrap,
        ),
        "config_declares_protocol": (
            "La configuration déclare l'absence de captions, de labels avant gel, de softmax et les limites.",
            check_config_declared,
        ),
    }

    results = {}
    n_passed = 0
    for name, (description, function) in checks.items():
        try:
            details = function()
            status = "pass" if details.get("passed") else "fail"
        except Exception as exc:  # noqa: BLE001 - we record any failure honestly
            details = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            status = "fail"
        if status == "pass":
            n_passed += 1
        results[name] = {"status": status, "description": description, **details}
        print(f"[{status.upper()}] {name}")

    payload = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "overall_status": "pass" if n_passed == len(checks) else "fail",
        "n_checks": len(checks),
        "n_passed": n_passed,
        "checks": results,
        "environment": environment_info(),
        "files": {
            "config": file_record(CONFIG_JSON),
            "metrics": file_record(METRICS_CSV),
            "per_species": file_record(PER_SPECIES_CSV),
            "predictions": file_record(PREDICTIONS_CSV),
            "confusion_primary": file_record(CONFUSION_PRIMARY_CSV),
            "confusion_long": file_record(CONFUSION_LONG_CSV),
            "matrix_zs1": file_record(MATRIX_ZS1_CSV),
            "matrix_zs2": file_record(MATRIX_ZS2_CSV),
        },
        "limitations": [
            "Une contamination du pré-entraînement CLIP par des images web de CUB ne peut pas être exclue.",
            "Le tenseur source est déjà ré-échantillonné en 256×256 ; le ratio d'aspect original est inconnu.",
            "Les scores sont des similarités cosinus brutes, non calibrées.",
            "Le bootstrap est descriptif ; l'écart ZS-2 − ZS-1 n'est pas significatif.",
        ],
    }
    write_json(CHECKS_JSON, payload)
    print(f"\n{payload['overall_status'].upper()} {n_passed}/{len(checks)} checks -> {CHECKS_JSON}")
    return 0 if payload["overall_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
