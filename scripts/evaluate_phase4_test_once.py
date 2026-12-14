#!/usr/bin/env python
"""Evaluation finale unique du modele F2 seed 44 sur le Test interne.

Le script vit hors de ``src/phase4`` afin de ne pas modifier les garde-fous
Phase 4. Il ne reentraine rien, ne regle rien et n'evalue qu'une seule fois le
modele selectionne. Les sorties vont dans
``data/reports/05_final_test_evaluation``.

Usage :
  python -B scripts/evaluate_phase4_test_once.py --check --num-threads 6
  python -B scripts/evaluate_phase4_test_once.py --dry-run-val --num-threads 6
  python -B scripts/evaluate_phase4_test_once.py --confirm-test --num-threads 6
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase3 import config as image_config
from src.phase3.data import BirdImageDataset, build_dataloader
from src.phase3.metrics import (
    classification_report_frame,
    confusion_matrix_array,
    top_confused_pairs,
)
from src.phase3.model import build_model as build_image_model
from src.phase3_text import config as text_config
from src.phase3_text.data import (
    compute_duplicate_audit,
    load_class_names,
    load_split_tables,
)
from src.phase3_text.model import TFIDFMLP
from src.phase4 import config as p4config
from src.phase4.data import (
    classification_metrics as p4_classification_metrics,
    load_feature_arrays,
    load_ids_labels,
    strict_val_mask,
)
from src.phase4.fusion import EarlyFusion, evaluate_fusion
from src.phase4.utils import (
    available_ram_gb,
    configure_threads,
    environment_info,
    now_string,
    set_seed,
    sha256_file,
    write_json,
)
from src.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_eval_transform,
    describe_transforms,
)

OUTPUT_DIR = p4config.REPORTS_DIR / "05_final_test_evaluation"
CHECKPOINT_PATH = p4config.MODEL_DIR / "f2" / "seed44.pt"
REPORT_PATH = OUTPUT_DIR / "final_test_report.md"


def check(checks: list[dict[str, Any]], name: str, condition: bool, details: Any) -> None:
    if not condition:
        raise RuntimeError(f"VERIFICATION FAILED [{name}] : {details}")
    checks.append({"name": name, "status": "ok", "details": details})


def build_file_manifest(roots: list[Path]) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            rel = str(path.relative_to(PROJECT_ROOT))
            manifest[rel] = {
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
    return manifest


def build_input_manifest() -> dict[str, Any]:
    files = [
        p4config.IMAGES_CSV,
        p4config.CLASS_MAPPING_CSV,
        p4config.SPLIT_IMAGES_CSV["train"],
        p4config.SPLIT_IMAGES_CSV["val"],
        text_config.SPLIT_IMAGES_CSV["test"],
        p4config.SPLIT_CAPTIONS_CSV["train"],
        p4config.SPLIT_CAPTIONS_CSV["val"],
        text_config.SPLIT_CAPTIONS_CSV["test"],
        p4config.SPLIT_TFIDF_MATRIX["train"],
        p4config.SPLIT_TFIDF_MATRIX["val"],
        text_config.SPLIT_TFIDF_MATRIX["test"],
        text_config.SPLIT_CAPTION_TFIDF_MATRIX["test"],
        text_config.TFIDF_VECTORIZER,
        text_config.TFIDF_CONFIG_JSON,
    ]
    payload: dict[str, Any] = {"files": {}, "image_tensor": {}}
    for path in files:
        path = Path(path)
        payload["files"][str(path.relative_to(PROJECT_ROOT))] = {
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    tensor_path = Path(image_config.TRAIN_VAL_TENSOR)
    payload["image_tensor"] = {
        "path": str(tensor_path),
        "size_bytes": int(tensor_path.stat().st_size),
        "mtime_ns": int(tensor_path.stat().st_mtime_ns),
    }
    return payload


def check_resources(checks: list[dict[str, Any]]) -> None:
    ram = available_ram_gb()
    free_disk = round(shutil.disk_usage(str(PROJECT_ROOT)).free / 1e9, 2)
    check(
        checks,
        "ressources",
        ram is not None and ram >= p4config.RAM_MIN_GB and free_disk >= 2.0,
        {
            "available_ram_gb": ram,
            "ram_min_gb": p4config.RAM_MIN_GB,
            "free_disk_gb": free_disk,
            "disk_min_gb": 2.0,
        },
    )


def check_no_prior_test_artifacts(checks: list[dict[str, Any]]) -> None:
    check(checks, "sortie_finale_absente", not OUTPUT_DIR.exists(), str(OUTPUT_DIR))
    check(checks, "checkpoint_selectionne_present", CHECKPOINT_PATH.is_file(), str(CHECKPOINT_PATH))

    def scan(root: Path) -> list[str]:
        if not root.exists():
            return []
        return [
            str(path)
            for path in root.rglob("*")
            if path.is_file()
            and "test" in path.name.lower()
            and "smoke" not in path.name.lower()
        ]

    phase4_test = (
        scan(p4config.FEATURE_DIR)
        + scan(p4config.REPORT_DIR)
        + scan(p4config.MODEL_DIR)
    )
    check(checks, "aucun_artefact_test_phase4_prealable", not phase4_test, phase4_test)

    markers = {
        "image_only": p4config.IMAGE_ONLY_REPORT_DIR / "test_evaluated.json",
        "text_only": p4config.TEXT_ONLY_REPORT_DIR / "test_evaluated.json",
    }
    check(
        checks,
        "marqueurs_test_phase3_presents",
        all(path.is_file() for path in markers.values()),
        {key: str(path) for key, path in markers.items()},
    )

    preflight = json.loads(p4config.PREFLIGHT_JSON.read_text(encoding="utf-8"))
    check(
        checks,
        "preflight_phase4_ok",
        preflight.get("status") == "ok" and len(preflight.get("checks", [])) == 12,
        {"status": preflight.get("status"), "n_checks": len(preflight.get("checks", []))},
    )
    test_check = next(
        (item for item in preflight.get("checks", []) if item.get("name") == "test_scelle"),
        None,
    )
    check(
        checks,
        "preflight_phase4_test_scelle",
        test_check is not None and test_check.get("status") == "ok",
        test_check,
    )

    metrics = json.loads(p4config.METRICS_JSON.read_text(encoding="utf-8"))
    check(
        checks,
        "phase4_metrics_test_non_evalue",
        metrics.get("policy", {}).get("test_evaluated_phase4") is False,
        metrics.get("policy"),
    )


def check_selection(checks: list[dict[str, Any]]) -> dict[str, Any]:
    model_sel = p4config.SELECTION_JSON
    report_sel = p4config.SELECTION_REPORT_JSON
    check(
        checks,
        "selection_fichiers_presents",
        model_sel.is_file() and report_sel.is_file(),
        {"model": str(model_sel), "report": str(report_sel)},
    )
    raw_model = model_sel.read_bytes()
    raw_report = report_sel.read_bytes()
    check(
        checks,
        "selection_copies_identiques",
        raw_model == raw_report,
        {"sha256": hashlib.sha256(raw_model).hexdigest()},
    )
    selection = json.loads(raw_model.decode("utf-8"))
    check(
        checks,
        "selection_modele_f2",
        selection.get("selected") == "F2",
        selection.get("selected"),
    )
    check(
        checks,
        "selection_seed_44",
        int(selection.get("selected_seed", -1)) == 44,
        selection.get("selected_seed"),
    )
    check(
        checks,
        "selection_test_non_utilise",
        selection.get("test_used_for_selection") is False,
        selection.get("test_used_for_selection"),
    )
    check(
        checks,
        "selection_f2_sans_alpha",
        selection.get("selected_alpha_image") is None,
        selection.get("selected_alpha_image"),
    )
    check(
        checks,
        "selection_metrique_validation",
        selection.get("metric") == "f1_macro_validation",
        selection.get("metric"),
    )
    check(
        checks,
        "selection_metriques_presentes",
        isinstance(selection.get("selected_metrics"), dict)
        and selection["selected_metrics"].get("n") == 1328
        and selection.get("selected_strict_metrics_macro_present", {}).get("n") == 369,
        {
            "n_val": selection.get("selected_metrics", {}).get("n"),
            "n_strict": selection.get("selected_strict_metrics_macro_present", {}).get("n"),
        },
    )
    metrics = json.loads(p4config.METRICS_JSON.read_text(encoding="utf-8"))
    record = next(
        (
            item
            for item in metrics.get("learned_fusion", {}).get("F2", {}).get("records", [])
            if int(item.get("seed", -1)) == 44
        ),
        None,
    )
    check(
        checks,
        "metrics_phase4_seed44_present",
        record is not None,
        {"found": record is not None},
    )
    for key in (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"metrics_phase4_seed44_{key}",
            abs(float(record["metrics"][key]) - float(selection["selected_metrics"][key])) <= 1e-12,
            {"metrics": float(record["metrics"][key]), "selection": float(selection["selected_metrics"][key])},
        )
    return selection


def check_checkpoint(
    checks: list[dict[str, Any]],
    selection: dict[str, Any],
    class_names: list[str],
) -> tuple[dict[str, Any], torch.nn.Module]:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})
    check(checks, "checkpoint_stage", checkpoint.get("stage") == "fusion", checkpoint.get("stage"))
    check(checks, "checkpoint_fusion_f2", cfg.get("fusion") == "F2", cfg.get("fusion"))
    check(checks, "checkpoint_seed_44", int(cfg.get("seed", -1)) == 44, cfg.get("seed"))
    check(checks, "checkpoint_dropout", abs(float(cfg.get("dropout", -1)) - 0.3) <= 1e-12, cfg.get("dropout"))
    check(
        checks,
        "checkpoint_classes",
        list(checkpoint.get("class_names", [])) == class_names,
        {"n": len(checkpoint.get("class_names", []))},
    )
    check(
        checks,
        "checkpoint_test_non_utilise",
        checkpoint.get("test_used_for_selection") is False,
        checkpoint.get("test_used_for_selection"),
    )
    check(
        checks,
        "checkpoint_politique_donnees",
        checkpoint.get("data_policy") == "train_only_learning_validation_only_selection",
        checkpoint.get("data_policy"),
    )
    best = checkpoint.get("best_val_metrics", {})
    selected = selection["selected_metrics"]
    for key in (
        "n",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"checkpoint_val_{key}",
            abs(float(best[key]) - float(selected[key])) <= 1e-12,
            {"checkpoint": float(best[key]), "selection": float(selected[key])},
        )
    check(
        checks,
        "checkpoint_best_val_f1",
        abs(float(checkpoint["best_val_macro_f1"]) - float(selected["f1_macro"])) <= 1e-12,
        {
            "checkpoint": float(checkpoint["best_val_macro_f1"]),
            "selection": float(selected["f1_macro"]),
        },
    )
    model = EarlyFusion()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    n_params = int(sum(parameter.numel() for parameter in model.parameters()))
    check(checks, "checkpoint_parametres", n_params == 236950, n_params)
    return checkpoint, model


def check_phase3_branches(
    checks: list[dict[str, Any]],
    class_names: list[str],
) -> dict[str, Any]:
    image_hash = sha256_file(p4config.IMAGE_ONLY_CHECKPOINT)
    text_hash = sha256_file(p4config.TEXT_ONLY_CHECKPOINT)
    e2_hash = sha256_file(p4config.TEXT_E2_CHECKPOINT)
    check(checks, "phase3_hash_image", image_hash == p4config.EXPECTED_IMAGE_ONLY_SHA256, image_hash)
    check(checks, "phase3_hash_texte", text_hash == p4config.EXPECTED_TEXT_ONLY_SHA256, text_hash)
    check(checks, "phase3_hash_e2", e2_hash == p4config.EXPECTED_TEXT_E2_SHA256, e2_hash)
    check(checks, "phase3_texte_best_egal_e2", text_hash == e2_hash, {"text": text_hash, "e2": e2_hash})

    image_ckpt = torch.load(p4config.IMAGE_ONLY_CHECKPOINT, map_location="cpu", weights_only=False)
    text_ckpt = torch.load(p4config.TEXT_ONLY_CHECKPOINT, map_location="cpu", weights_only=False)
    check(
        checks,
        "phase3_image_classes",
        list(image_ckpt.get("class_names", [])) == class_names,
        {"n": len(image_ckpt.get("class_names", []))},
    )
    check(
        checks,
        "phase3_image_val_f1",
        abs(float(image_ckpt.get("best_val_macro_f1", -1)) - p4config.EXPECTED_IMAGE_VAL_F1) <= 1e-12,
        float(image_ckpt.get("best_val_macro_f1", -1)),
    )
    check(
        checks,
        "phase3_texte_experience_e2",
        text_ckpt.get("experiment") == "E2",
        text_ckpt.get("experiment"),
    )
    check(
        checks,
        "phase3_texte_classes",
        list(text_ckpt.get("class_names", [])) == class_names,
        {"n": len(text_ckpt.get("class_names", []))},
    )
    check(
        checks,
        "phase3_texte_val_f1",
        abs(float(text_ckpt.get("best_val_macro_f1", -1)) - p4config.EXPECTED_TEXT_VAL_F1) <= 1e-12,
        float(text_ckpt.get("best_val_macro_f1", -1)),
    )
    check(
        checks,
        "phase3_texte_dropout",
        abs(float(text_ckpt["config"]["dropout"]) - 0.3) <= 1e-12,
        text_ckpt["config"]["dropout"],
    )

    image_model = build_image_model(pretrained=False)
    image_model.load_state_dict(image_ckpt["model_state"], strict=True)
    image_model.eval()
    text_model = TFIDFMLP(
        input_dim=p4config.TFIDF_VOCAB_SIZE,
        hidden_dim=p4config.TEXT_HIDDEN_DIM,
        num_classes=p4config.NUM_CLASSES,
        dropout=float(text_ckpt["config"]["dropout"]),
    )
    text_model.load_state_dict(text_ckpt["model_state"], strict=True)
    text_model.eval()

    image_params = int(sum(parameter.numel() for parameter in image_model.parameters()))
    text_params = int(sum(parameter.numel() for parameter in text_model.parameters()))
    check(checks, "phase3_image_parametres", image_params == 1299382, image_params)
    check(checks, "phase3_texte_parametres", text_params == 3897494, text_params)

    return {
        "image_model": image_model,
        "text_model": text_model,
        "image_checkpoint": image_ckpt,
        "text_checkpoint": text_ckpt,
        "hashes": {"image": image_hash, "text": text_hash, "e2": e2_hash},
        "parameters": {"image": image_params, "text": text_params},
    }


def check_test_split(
    checks: list[dict[str, Any]],
    class_names: list[str],
) -> dict[str, Any]:
    train_images, train_captions, _ = load_split_tables("train")
    val_images, val_captions, _ = load_split_tables("val")
    test_images, test_captions, test_caption_rows = load_split_tables("test")

    check(
        checks,
        "test_effectifs",
        len(test_images) == 1329
        and len(test_captions) == 13290
        and int(test_images["label"].nunique()) == 150,
        {
            "n_images": int(len(test_images)),
            "n_captions": int(len(test_captions)),
            "n_classes": int(test_images["label"].nunique()),
        },
    )
    check(
        checks,
        "test_pool_train_val",
        set(test_images["pool"].astype(str)) == {"train_val"}
        and set(test_captions["pool"].astype(str)) == {"train_val"},
        {
            "image_pool": sorted(test_images["pool"].astype(str).unique().tolist()),
            "caption_pool": sorted(test_captions["pool"].astype(str).unique().tolist()),
        },
    )
    check(
        checks,
        "test_tenseur_train_val",
        set(test_images["tensor_file"].astype(str)) == {"imgs_train_val_128x128.pth"},
        sorted(test_images["tensor_file"].astype(str).unique().tolist()),
    )
    check(checks, "test_ids_uniques", bool(test_images["image_id"].is_unique), int(len(test_images)))
    check(
        checks,
        "test_tensor_indices_uniques",
        bool(test_images["tensor_index"].is_unique),
        int(len(test_images)),
    )
    check(
        checks,
        "test_tensor_indices_bornes",
        int(test_images["tensor_index"].min()) >= 0
        and int(test_images["tensor_index"].max()) < p4config.EXPECTED_TRAIN_VAL_TENSOR_LENGTH,
        {
            "min": int(test_images["tensor_index"].min()),
            "max": int(test_images["tensor_index"].max()),
            "tensor_length": p4config.EXPECTED_TRAIN_VAL_TENSOR_LENGTH,
        },
    )
    for name, other in (("train", train_images), ("val", val_images)):
        check(
            checks,
            f"disjointure_ids_test_{name}",
            len(set(other["image_id"].astype(int)) & set(test_images["image_id"].astype(int))) == 0,
            {
                "overlap": len(
                    set(other["image_id"].astype(int))
                    & set(test_images["image_id"].astype(int))
                )
            },
        )
        check(
            checks,
            f"disjointure_tensor_test_{name}",
            len(
                set(other["tensor_index"].astype(int))
                & set(test_images["tensor_index"].astype(int))
            )
            == 0,
            {
                "overlap": len(
                    set(other["tensor_index"].astype(int))
                    & set(test_images["tensor_index"].astype(int))
                )
            },
        )
    check(
        checks,
        "disjointure_ids_train_val",
        len(set(train_images["image_id"].astype(int)) & set(val_images["image_id"].astype(int))) == 0,
        {},
    )
    check(
        checks,
        "disjointure_tensor_train_val",
        len(
            set(train_images["tensor_index"].astype(int))
            & set(val_images["tensor_index"].astype(int))
        )
        == 0,
        {},
    )
    all_images = pd.concat([train_images, val_images, test_images], ignore_index=True)
    check(
        checks,
        "supervise_total",
        len(all_images) == 8854
        and int(all_images["image_id"].nunique()) == 8854
        and int(all_images["tensor_index"].nunique()) == 8854,
        {
            "rows": int(len(all_images)),
            "unique_ids": int(all_images["image_id"].nunique()),
            "unique_tensor_indices": int(all_images["tensor_index"].nunique()),
        },
    )

    full_images = pd.read_csv(p4config.IMAGES_CSV)
    full_test = (
        full_images[full_images["split"] == "test"]
        .sort_values("image_row")
        .reset_index(drop=True)
    )
    columns = [
        "image_id",
        "image_row",
        "tensor_file",
        "tensor_index",
        "label",
        "species_name",
        "split",
    ]
    same_table = len(full_test) == len(test_images) and all(
        np.array_equal(
            full_test[column].astype(str).to_numpy(),
            test_images[column].astype(str).to_numpy(),
        )
        for column in columns
    )
    check(
        checks,
        "test_correspond_dataset_images",
        same_table,
        {"rows_dataset_images": int(len(full_test)), "rows_split": int(len(test_images))},
    )

    phase3_predictions = {
        "image_only": p4config.IMAGE_ONLY_REPORT_DIR / "predictions_test.csv",
        "text_only": p4config.TEXT_ONLY_REPORT_DIR / "predictions_test.csv",
    }
    for name, path in phase3_predictions.items():
        prediction = pd.read_csv(path)
        same = (
            len(prediction) == len(test_images)
            and np.array_equal(
                prediction["image_id"].to_numpy(dtype=np.int64),
                test_images["image_id"].to_numpy(dtype=np.int64),
            )
            and np.array_equal(
                prediction["true_label"].to_numpy(dtype=np.int64),
                test_images["label"].to_numpy(dtype=np.int64),
            )
        )
        check(
            checks,
            f"test_identique_phase3_{name}",
            same,
            {"path": str(path), "rows": int(len(prediction))},
        )

    audit = compute_duplicate_audit(train_captions, test_captions)
    expected = {
        "n_test_images": 1329,
        "n_test_rows": 13290,
        "n_test_rows_any_train_match": text_config.EXPECTED_TEST_ROWS_WITH_ANY_TRAIN_MATCH,
        "n_test_rows_same_label_match": text_config.EXPECTED_TEST_ROWS_WITH_SAME_LABEL_MATCH,
        "n_test_images_with_same_label_match": text_config.EXPECTED_TEST_IMAGES_WITH_SAME_LABEL_MATCH,
        "n_test_images_without_same_label_match": text_config.EXPECTED_STRICT_TEST_IMAGES,
        "n_test_classes_without_same_label_match": text_config.EXPECTED_STRICT_TEST_CLASSES,
    }
    check(
        checks,
        "audit_repetitions_test",
        all(int(audit[key]) == int(value) for key, value in expected.items()),
        {key: int(audit[key]) for key in expected},
    )
    strict_ids = np.asarray(audit["strict_image_ids"], dtype=np.int64)
    strict_mask = np.isin(
        test_images["image_id"].to_numpy(dtype=np.int64),
        strict_ids,
    )
    strict_labels = np.unique(
        test_images.loc[strict_mask, "label"].to_numpy(dtype=np.int64)
    )
    check(
        checks,
        "test_sous_ensemble_strict",
        int(strict_mask.sum()) == text_config.EXPECTED_STRICT_TEST_IMAGES
        and len(strict_labels) == text_config.EXPECTED_STRICT_TEST_CLASSES,
        {"n_images": int(strict_mask.sum()), "n_classes": int(len(strict_labels))},
    )

    support = test_images.groupby("label").size()
    return {
        "train_images": train_images,
        "train_captions": train_captions,
        "val_images": val_images,
        "val_captions": val_captions,
        "test_images": test_images,
        "test_captions": test_captions,
        "test_caption_rows": test_caption_rows,
        "class_names": class_names,
        "audit": audit,
        "strict_mask": strict_mask,
        "strict_labels": strict_labels,
        "support": {
            "min": int(support.min()),
            "max": int(support.max()),
            "mean": float(support.mean()),
        },
    }


def check_tfidf(
    checks: list[dict[str, Any]],
    test_images: pd.DataFrame,
    test_captions: pd.DataFrame,
) -> dict[str, Any]:
    vectorizer = joblib.load(text_config.TFIDF_VECTORIZER)
    config = json.loads(text_config.TFIDF_CONFIG_JSON.read_text(encoding="utf-8"))
    feature_names = json.loads(
        (text_config.TEXT_DIR / "caption_tfidf_feature_names.json").read_text(
            encoding="utf-8"
        )
    )
    check(
        checks,
        "tfidf_vocabulaire",
        len(vectorizer.vocabulary_) == 15073 and len(vectorizer.idf_) == 15073,
        {"vocabulary": len(vectorizer.vocabulary_), "idf": len(vectorizer.idf_)},
    )
    check(
        checks,
        "tfidf_parametres",
        vectorizer.ngram_range == (1, 2)
        and int(vectorizer.min_df) == 2
        and abs(float(vectorizer.max_df) - 0.95) <= 1e-12
        and int(vectorizer.max_features) == 30000
        and bool(vectorizer.sublinear_tf)
        and vectorizer.norm == "l2",
        {
            "ngram_range": list(vectorizer.ngram_range),
            "min_df": int(vectorizer.min_df),
            "max_df": float(vectorizer.max_df),
            "max_features": int(vectorizer.max_features),
            "sublinear_tf": bool(vectorizer.sublinear_tf),
            "norm": vectorizer.norm,
        },
    )
    check(
        checks,
        "tfidf_ajuste_train_seulement",
        "train" in str(config.get("fit_split", "")).lower()
        and int(config.get("n_train_texts", -1)) == 61970
        and "train" in str(config.get("vocabulary_source", "")).lower(),
        {
            "fit_split": config.get("fit_split"),
            "n_train_texts": config.get("n_train_texts"),
            "vocabulary_source": config.get("vocabulary_source"),
        },
    )
    check(
        checks,
        "tfidf_feature_names",
        feature_names == [str(value) for value in vectorizer.get_feature_names_out()],
        {"n_features": len(feature_names)},
    )

    saved_caption = (
        sparse.load_npz(text_config.SPLIT_CAPTION_TFIDF_MATRIX["test"])
        .tocsr()
        .astype(np.float32)
    )
    saved_image = (
        sparse.load_npz(text_config.SPLIT_TFIDF_MATRIX["test"])
        .tocsr()
        .astype(np.float32)
    )
    check(
        checks,
        "tfidf_test_formes",
        saved_caption.shape == (13290, 15073)
        and saved_image.shape == (1329, 15073),
        {"caption": list(saved_caption.shape), "image": list(saved_image.shape)},
    )
    for name, matrix in (("caption", saved_caption), ("image", saved_image)):
        norms = np.sqrt(
            np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel()
        )
        check(
            checks,
            f"tfidf_test_{name}_valide",
            bool(np.isfinite(matrix.data).all())
            and int((norms == 0).sum()) == 0
            and float(norms.min()) >= 0.9999
            and float(norms.max()) <= 1.0001,
            {
                "nnz": int(matrix.nnz),
                "finite": bool(np.isfinite(matrix.data).all()),
                "norm_min": float(norms.min()),
                "norm_max": float(norms.max()),
                "zero_rows": int((norms == 0).sum()),
            },
        )

    recomputed_caption = (
        vectorizer.transform(
            test_captions["description_tfidf"].fillna("").astype(str)
        )
        .tocsr()
        .astype(np.float32)
    )
    check(
        checks,
        "tfidf_test_caption_transform_only",
        recomputed_caption.shape == saved_caption.shape
        and recomputed_caption.nnz == saved_caption.nnz
        and (recomputed_caption != saved_caption).nnz == 0,
        {"nnz": int(recomputed_caption.nnz)},
    )

    row_to_local = {
        int(row): index
        for index, row in enumerate(test_images["image_row"].to_numpy(dtype=np.int64))
    }
    local_rows = np.asarray(
        [row_to_local[int(row)] for row in test_captions["image_row"].to_numpy(dtype=np.int64)],
        dtype=np.int64,
    )
    weights = sparse.csr_matrix(
        (
            np.full(len(test_captions), 1.0 / 10.0, dtype=np.float32),
            (local_rows, np.arange(len(test_captions))),
        ),
        shape=(len(test_images), len(test_captions)),
    )
    recomputed_image = (weights @ recomputed_caption).tocsr()
    norms = np.sqrt(
        np.asarray(recomputed_image.multiply(recomputed_image).sum(axis=1)).ravel()
    )
    norms[norms == 0] = 1.0
    recomputed_image = (
        sparse.diags(1.0 / norms) @ recomputed_image
    ).tocsr().astype(np.float32)
    check(
        checks,
        "tfidf_test_image_transform_only",
        recomputed_image.shape == saved_image.shape
        and recomputed_image.nnz == saved_image.nnz
        and (recomputed_image != saved_image).nnz == 0,
        {"nnz": int(recomputed_image.nnz)},
    )

    return {
        "vectorizer": vectorizer,
        "config": config,
        "caption_matrix": saved_caption,
        "image_matrix": saved_image,
        "hashes": {
            "vectorizer": sha256_file(text_config.TFIDF_VECTORIZER),
            "caption_test": sha256_file(text_config.SPLIT_CAPTION_TFIDF_MATRIX["test"]),
            "image_test": sha256_file(text_config.SPLIT_TFIDF_MATRIX["test"]),
        },
    }


def load_tensor_subset(
    checks: list[dict[str, Any]],
    frame: pd.DataFrame,
    name: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    tensor_path = Path(image_config.TRAIN_VAL_TENSOR).resolve()
    zero_shot_path = Path(image_config.ZERO_SHOT_TENSOR).resolve()
    check(
        checks,
        f"{name}_tenseur_non_zero_shot",
        tensor_path != zero_shot_path,
        {"tensor": str(tensor_path), "zero_shot": str(zero_shot_path)},
    )
    full = torch.load(tensor_path, map_location="cpu", weights_only=False)
    check(
        checks,
        f"{name}_tenseur_forme",
        tuple(full.shape) == (8855, 3, 128, 128) and full.dtype == torch.uint8,
        {"shape": list(full.shape), "dtype": str(full.dtype)},
    )
    indices = frame["tensor_index"].to_numpy(dtype=np.int64)
    check(
        checks,
        f"{name}_tenseur_indices",
        len(np.unique(indices)) == len(indices)
        and int(indices.min()) >= 0
        and int(indices.max()) < len(full),
        {
            "n": int(len(indices)),
            "min": int(indices.min()),
            "max": int(indices.max()),
            "tensor_length": int(len(full)),
        },
    )
    full_shape = tuple(full.shape)
    subset = full[indices].clone()
    del full
    gc.collect()
    digest = hashlib.sha256(subset.numpy().tobytes()).hexdigest()
    check(
        checks,
        f"{name}_tenseur_sous_ensemble",
        tuple(subset.shape) == (len(frame), 3, 128, 128) and subset.dtype == torch.uint8,
        {"shape": list(subset.shape), "dtype": str(subset.dtype), "sha256": digest},
    )
    return subset, {
        "path": str(tensor_path),
        "full_shape": [int(value) for value in full_shape],
        "shape": list(subset.shape),
        "dtype": str(subset.dtype),
        "sha256_selected": digest,
        "indices_min": int(indices.min()),
        "indices_max": int(indices.max()),
    }


def extract_image_v512(
    frame: pd.DataFrame,
    tensor_subset: torch.Tensor,
    model: torch.nn.Module,
    transform,
    batch_size: int,
    description: str,
) -> np.ndarray:
    local_frame = frame.copy().reset_index(drop=True)
    local_frame["tensor_index"] = np.arange(len(local_frame), dtype=np.int64)
    dataset = BirdImageDataset(local_frame, tensor_subset, transform)
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        seed=p4config.SEED,
    )
    output = np.empty((len(local_frame), p4config.IMAGE_V512_DIM), dtype=np.float32)
    seen = np.zeros(len(local_frame), dtype=bool)
    model.eval()
    with torch.inference_mode():
        for batch_images, _, rows in tqdm(
            loader,
            desc=description,
            ncols=100,
            leave=False,
            mininterval=1.0,
        ):
            features = model.features(batch_images)
            gap = model.avgpool(features).flatten(1)
            hidden = model.classifier[2](model.classifier[1](gap))
            index = rows.numpy()
            output[index] = hidden.numpy()
            seen[index] = True
    if not bool(seen.all()):
        raise RuntimeError(f"Extraction image incomplete : {int((~seen).sum())} lignes.")
    return output


def extract_text_h256(
    matrix: sparse.csr_matrix,
    model: torch.nn.Module,
    batch_size: int,
    description: str,
) -> np.ndarray:
    count = matrix.shape[0]
    output = np.empty((count, p4config.TEXT_HIDDEN_DIM), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in tqdm(
            range(0, count, batch_size),
            desc=description,
            ncols=100,
            leave=False,
            mininterval=1.0,
        ):
            end = min(start + batch_size, count)
            dense = torch.from_numpy(matrix[start:end].toarray()).to(torch.float32)
            hidden = torch.relu(model.net[0](dense))
            output[start:end] = hidden.numpy()
    return output


def evaluate_f2(
    model: torch.nn.Module,
    image_v512: np.ndarray,
    text_h256: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    tensors = {
        "image": torch.from_numpy(np.asarray(image_v512, dtype=np.float32)),
        "text": torch.from_numpy(np.asarray(text_h256, dtype=np.float32)),
        "labels": torch.from_numpy(np.asarray(labels, dtype=np.int64)),
    }
    return evaluate_fusion(
        model,
        "F2",
        tensors,
        batch_size=p4config.FUSION_EVAL_BATCH_SIZE,
    )


def top_k_accuracy(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    top_k = np.argsort(-scores, axis=1)[:, : min(int(k), scores.shape[1])]
    return float(np.mean((top_k == y_true[:, None]).any(axis=1)))


def full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    label_set: str = "all",
) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if label_set not in {"all", "present"}:
        raise ValueError(label_set)
    labels = list(range(p4config.NUM_CLASSES)) if label_set == "all" else None
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "top3_accuracy": top_k_accuracy(y_true, scores, 3),
        "top5_accuracy": top_k_accuracy(y_true, scores, 5),
    }


def crosscheck_metrics(
    checks: list[dict[str, Any]],
    name: str,
    full: dict[str, float | int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    label_set: str,
) -> None:
    reference = p4_classification_metrics(
        y_true,
        y_pred,
        scores,
        label_set=label_set,
    )
    for key in (
        "n",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"{name}_{key}",
            abs(float(full[key]) - float(reference[key])) <= 1e-12,
            {"full": float(full[key]), "reference": float(reference[key])},
        )


def validation_reference(
    checks: list[dict[str, Any]],
    selection: dict[str, Any],
    model: torch.nn.Module,
) -> dict[str, Any]:
    arrays = load_feature_arrays("val")
    _, labels = load_ids_labels("val")
    result = evaluate_f2(model, arrays["image_v512"], arrays["text_h256"], labels)
    scores = result["scores"]
    predictions = scores.argmax(axis=1)
    metrics = full_metrics(labels, predictions, scores, "all")
    selected = selection["selected_metrics"]
    for key in (
        "n",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"validation_reproduction_{key}",
            abs(float(metrics[key]) - float(selected[key])) <= 1e-12,
            {"observed": float(metrics[key]), "selection": float(selected[key])},
        )
    crosscheck_metrics(
        checks,
        "validation_reproduction_p4",
        metrics,
        labels,
        predictions,
        scores,
        "all",
    )

    mask, details = strict_val_mask()
    strict_present = full_metrics(
        labels[mask],
        predictions[mask],
        scores[mask],
        "present",
    )
    strict_all = full_metrics(
        labels[mask],
        predictions[mask],
        scores[mask],
        "all",
    )
    selected_present = selection["selected_strict_metrics_macro_present"]
    selected_all = selection["selected_strict_metrics_macro_all_150"]
    for key in (
        "n",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"validation_stricte_present_{key}",
            abs(float(strict_present[key]) - float(selected_present[key])) <= 1e-12,
            {"observed": float(strict_present[key]), "selection": float(selected_present[key])},
        )
        check(
            checks,
            f"validation_stricte_all_{key}",
            abs(float(strict_all[key]) - float(selected_all[key])) <= 1e-12,
            {"observed": float(strict_all[key]), "selection": float(selected_all[key])},
        )
    crosscheck_metrics(
        checks,
        "validation_stricte_present_p4",
        strict_present,
        labels[mask],
        predictions[mask],
        scores[mask],
        "present",
    )
    crosscheck_metrics(
        checks,
        "validation_stricte_all_p4",
        strict_all,
        labels[mask],
        predictions[mask],
        scores[mask],
        "all",
    )
    return {
        "metrics": metrics,
        "strict_present": strict_present,
        "strict_all_150": strict_all,
        "strict_details": details,
        "n": int(len(labels)),
        "scores": scores,
        "predictions": predictions,
    }


def dry_run_validation(
    checks: list[dict[str, Any]],
    context: dict[str, Any],
    models: dict[str, Any],
    selection: dict[str, Any],
) -> None:
    val_images = context["val_images"]
    tensor_subset, tensor_info = load_tensor_subset(checks, val_images, "validation")
    transform = build_eval_transform(p4config.IMAGE_SIZE)
    image_v512 = extract_image_v512(
        val_images,
        tensor_subset,
        models["image_model"],
        transform,
        p4config.IMAGE_EVAL_BATCH_SIZE,
        "Validation image",
    )
    text_matrix = (
        sparse.load_npz(p4config.SPLIT_TFIDF_MATRIX["val"])
        .tocsr()
        .astype(np.float32)
    )
    text_h256 = extract_text_h256(
        text_matrix,
        models["text_model"],
        p4config.TEXT_EVAL_BATCH_SIZE,
        "Validation texte",
    )
    cached = load_feature_arrays("val")
    image_diff = float(np.max(np.abs(image_v512 - cached["image_v512"])))
    text_diff = float(np.max(np.abs(text_h256 - cached["text_h256"])))
    check(
        checks,
        "validation_reproduction_image_v512",
        image_diff <= 1e-6,
        {"max_abs_diff": image_diff, "tolerance": 1e-6},
    )
    check(
        checks,
        "validation_reproduction_text_h256",
        text_diff <= 1e-6,
        {"max_abs_diff": text_diff, "tolerance": 1e-6},
    )
    result = evaluate_f2(
        models["f2_model"],
        image_v512,
        text_h256,
        val_images["label"].to_numpy(dtype=np.int64),
    )
    scores = result["scores"]
    predictions = scores.argmax(axis=1)
    metrics = full_metrics(
        val_images["label"].to_numpy(dtype=np.int64),
        predictions,
        scores,
        "all",
    )
    selected = selection["selected_metrics"]
    for key in (
        "n",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    ):
        check(
            checks,
            f"dry_run_validation_{key}",
            abs(float(metrics[key]) - float(selected[key])) <= 1e-12,
            {"observed": float(metrics[key]), "selection": float(selected[key])},
        )
    print("Dry-run Validation : OK")
    print(f"  image v512 max |diff| : {image_diff:.3e}")
    print(f"  text h256 max |diff|  : {text_diff:.3e}")
    print(f"  F1 macro : {100 * float(metrics['f1_macro']):.4f} %")
    print(f"  accuracy : {100 * float(metrics['accuracy']):.4f} %")
    print(f"  top3/top5: {100 * float(metrics['top3_accuracy']):.4f} / {100 * float(metrics['top5_accuracy']):.4f} %")
    del tensor_subset, image_v512, text_h256, text_matrix, cached
    gc.collect()


def predictions_frame(
    test_images: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    strict_mask: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    confidence = scores.max(axis=1)
    true_probability = scores[np.arange(len(y_true)), y_true]
    true_rank = (scores > true_probability[:, None]).sum(axis=1) + 1
    top3 = np.argsort(-scores, axis=1)[:, :3]
    top5 = np.argsort(-scores, axis=1)[:, :5]
    return pd.DataFrame(
        {
            "image_id": test_images["image_id"].to_numpy(dtype=np.int64),
            "true_label": y_true.astype(int),
            "true_species": [class_names[int(label)] for label in y_true],
            "predicted_label": y_pred.astype(int),
            "predicted_species": [class_names[int(label)] for label in y_pred],
            "confidence": confidence.astype(float),
            "correct": (y_pred == y_true).astype(bool),
            "top3_correct": (top3 == y_true[:, None]).any(axis=1).astype(bool),
            "top5_correct": (top5 == y_true[:, None]).any(axis=1).astype(bool),
            "true_class_probability": true_probability.astype(float),
            "true_class_rank": true_rank.astype(int),
            "strict_subset": strict_mask.astype(bool),
        }
    )


def save_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    path: Path,
    normalized: bool = False,
) -> None:
    frame = pd.DataFrame(matrix.astype(float if normalized else int))
    frame.insert(0, "true_species", class_names)
    frame.insert(0, "true_label", list(range(p4config.NUM_CLASSES)))
    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
        float_format="%.6f" if normalized else None,
    )


def metrics_table_rows(
    validation: dict[str, Any],
    test: dict[str, Any],
    validation_strict_present: dict[str, Any],
    test_strict_present: dict[str, Any],
    validation_strict_all: dict[str, Any],
    test_strict_all: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for scope, val, tst in (
        ("validation_overall_150", validation, None),
        ("test_overall_150", None, test),
        ("validation_strict_present", validation_strict_present, None),
        ("test_strict_present", None, test_strict_present),
        ("validation_strict_all_150", validation_strict_all, None),
        ("test_strict_all_150", None, test_strict_all),
    ):
        source = val if val is not None else tst
        rows.append(
            {
                "scope": scope,
                "n": int(source["n"]),
                "accuracy": float(source["accuracy"]),
                "precision_macro": float(source["precision_macro"]),
                "recall_macro": float(source["recall_macro"]),
                "f1_macro": float(source["f1_macro"]),
                "precision_weighted": float(source["precision_weighted"]),
                "recall_weighted": float(source["recall_weighted"]),
                "f1_weighted": float(source["f1_weighted"]),
                "top3_accuracy": float(source["top3_accuracy"]),
                "top5_accuracy": float(source["top5_accuracy"]),
            }
        )
    return rows


def comparison_rows(
    validation: dict[str, Any],
    test: dict[str, Any],
    validation_strict_present: dict[str, Any],
    test_strict_present: dict[str, Any],
    validation_strict_all: dict[str, Any],
    test_strict_all: dict[str, Any],
) -> list[dict[str, Any]]:
    metrics = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "top3_accuracy",
        "top5_accuracy",
    )
    rows = []
    for scope, val, tst in (
        ("overall_150", validation, test),
        ("strict_present", validation_strict_present, test_strict_present),
        ("strict_all_150", validation_strict_all, test_strict_all),
    ):
        for metric in metrics:
            rows.append(
                {
                    "scope": scope,
                    "metric": metric,
                    "validation": float(val[metric]),
                    "test": float(tst[metric]),
                    "delta_points": float(100.0 * (float(tst[metric]) - float(val[metric]))),
                }
            )
    return rows


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """IC 95 % descriptif par reechantillonnage des images du Test."""
    rng = np.random.default_rng(int(seed))
    n = len(y_true)
    accuracy_values = np.empty(n_boot, dtype=np.float64)
    f1_values = np.empty(n_boot, dtype=np.float64)
    labels = list(range(p4config.NUM_CLASSES))
    for index in range(n_boot):
        sample = rng.integers(0, n, n)
        accuracy_values[index] = accuracy_score(y_true[sample], y_pred[sample])
        f1_values[index] = precision_recall_fscore_support(
            y_true[sample],
            y_pred[sample],
            labels=labels,
            average="macro",
            zero_division=0,
        )[2]
    result: dict[str, Any] = {"n_boot": int(n_boot), "seed": int(seed)}
    for name, values in (("accuracy", accuracy_values), ("f1_macro", f1_values)):
        low, high = np.percentile(values, [2.5, 97.5])
        result[name] = {
            "low": float(low),
            "high": float(high),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)),
        }
    return result


def per_class_extremes(
    report_frame: pd.DataFrame,
    class_names: list[str],
    top_n: int = 5,
) -> dict[str, Any]:
    species = report_frame[report_frame["class"].isin(class_names)].copy()
    species["label"] = species["class"].map(
        {name: index for index, name in enumerate(class_names)}
    )
    species = species.rename(columns={"f1-score": "f1"})
    species = species.sort_values(["f1", "support"], ascending=[False, False])
    columns = ["label", "class", "precision", "recall", "f1", "support"]

    def rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "label": int(row["label"]),
                "species": str(row["class"]),
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
                "support": int(row["support"]),
            }
            for _, row in frame[columns].iterrows()
        ]

    return {
        "best_f1": rows(species.head(top_n)),
        "worst_f1": rows(species.tail(top_n).iloc[::-1]),
        "n_classes": int(len(species)),
        "n_support_zero": int((species["support"] == 0).sum()),
    }


def pct(value: float) -> str:
    return f"{100.0 * float(value):.2f} %"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def build_report_text(payload: dict[str, Any]) -> str:
    checkpoint = payload["checkpoint"]
    test_metrics = payload["test_metrics"]
    validation_metrics = payload["validation_metrics"]
    strict_present = payload["test_strict_present"]
    strict_all = payload["test_strict_all"]
    validation_strict_present = payload["validation_strict_present"]
    validation_strict_all = payload["validation_strict_all"]
    comparison = payload["comparison"]
    ci = payload["bootstrap_ci"]
    extremes = payload["per_class_extremes"]
    pairs = payload["top_confused_pairs"]
    verification = payload["verification"]
    audit = payload["audit"]
    files = payload["files"]

    comparison_lookup = {
        (row["scope"], row["metric"]): row for row in comparison
    }

    def comparison_row(scope: str, metric: str) -> list[str]:
        row = comparison_lookup[(scope, metric)]
        delta = float(row["delta_points"])
        sign = "+" if delta >= 0 else ""
        return [
            metric,
            pct(row["validation"]),
            pct(row["test"]),
            f"{sign}{delta:.2f} pt",
        ]

    overall_rows = [
        comparison_row("overall_150", metric)
        for metric in (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "precision_weighted",
            "recall_weighted",
            "f1_weighted",
            "top3_accuracy",
            "top5_accuracy",
        )
    ]
    strict_rows = [
        comparison_row("strict_present", metric)
        for metric in (
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_weighted",
            "top3_accuracy",
            "top5_accuracy",
        )
    ]

    test_table = markdown_table(
        ["Métrique", "Test (150 classes)", "Strict (classes présentes)", "Strict (150 classes)"],
        [
            [
                "n",
                str(int(test_metrics["n"])),
                str(int(strict_present["n"])),
                str(int(strict_all["n"])),
            ],
            ["Accuracy", pct(test_metrics["accuracy"]), pct(strict_present["accuracy"]), pct(strict_all["accuracy"])],
            ["Precision macro", pct(test_metrics["precision_macro"]), pct(strict_present["precision_macro"]), pct(strict_all["precision_macro"])],
            ["Recall macro", pct(test_metrics["recall_macro"]), pct(strict_present["recall_macro"]), pct(strict_all["recall_macro"])],
            ["F1 macro", pct(test_metrics["f1_macro"]), pct(strict_present["f1_macro"]), pct(strict_all["f1_macro"])],
            ["Precision pondérée", pct(test_metrics["precision_weighted"]), pct(strict_present["precision_weighted"]), pct(strict_all["precision_weighted"])],
            ["Recall pondéré", pct(test_metrics["recall_weighted"]), pct(strict_present["recall_weighted"]), pct(strict_all["recall_weighted"])],
            ["F1 pondéré", pct(test_metrics["f1_weighted"]), pct(strict_present["f1_weighted"]), pct(strict_all["f1_weighted"])],
            ["Top-3", pct(test_metrics["top3_accuracy"]), pct(strict_present["top3_accuracy"]), pct(strict_all["top3_accuracy"])],
            ["Top-5", pct(test_metrics["top5_accuracy"]), pct(strict_present["top5_accuracy"]), pct(strict_all["top5_accuracy"])],
        ],
    )

    best_rows = [
        [
            str(item["label"]),
            item["species"],
            pct(item["precision"]),
            pct(item["recall"]),
            pct(item["f1"]),
            str(item["support"]),
        ]
        for item in extremes["best_f1"]
    ]
    worst_rows = [
        [
            str(item["label"]),
            item["species"],
            pct(item["precision"]),
            pct(item["recall"]),
            pct(item["f1"]),
            str(item["support"]),
        ]
        for item in extremes["worst_f1"]
    ]
    pair_rows = [
        [
            item["true_species"],
            item["predicted_species"],
            str(item["count"]),
            str(item["true_support"]),
            pct(item["rate_within_species"]),
        ]
        for item in pairs[:10]
    ]

    file_rows = [[f"`{path}`", description] for path, description in files]

    return f"""# Évaluation finale unique — F2 seed 44 sur le Test interne

Date : {payload['created_at']}

## 1. Cadre et engagement

Cette évaluation constitue l'unique utilisation autorisée du split Test interne
de Phase 2 pour le modèle multimodal sélectionné. Elle intervient après la
sélection effectuée exclusivement sur Validation. Aucun réentraînement, aucune
augmentation, aucun réglage d'hyperparamètre, aucun changement de seuil, aucune
calibration et aucune nouvelle sélection n'ont été effectués avant, pendant ou
après cette évaluation.

Le split Test reste un jeu d'évaluation uniquement. Les résultats ci-dessous ne
doivent pas être utilisés pour modifier le modèle, choisir une variante ou
ajuster un seuil. Le zero-shot reste hors périmètre et n'a pas été ouvert.

## 2. Modèle évalué et checkpoint

- Modèle sélectionné : **F2** (fusion précoce image + texte), seed **44**.
- Checkpoint : `{checkpoint['path']}`
- SHA-256 du checkpoint : `{checkpoint['sha256']}`
- Époque sauvegardée : **{checkpoint['epoch']}**.
- Paramètres : **{checkpoint['parameters']:,}**.
- F1 macro Validation du checkpoint : **{pct(checkpoint['validation_f1'])}**.
- Règle de sélection : {payload['selection_rule']}
- Motif enregistré : {payload['selection_reason']}
- `test_used_for_selection` : **false**.

{payload['execution_note']}

Le vecteur TF-IDF a été chargé depuis l'artefact ajusté sur Train uniquement
(`caption_tfidf_vectorizer.joblib`) et utilisé exclusivement en mode
`transform`. Les matrices Test image-level ont été reproduites à l'identique
avant l'évaluation (écart maximal nul), puis réutilisées pour le modèle.

## 3. Vérifications préalables

- Vérifications exécutées : **{verification['n_checks']}**, toutes réussies.
- Préflight Phase 4 : **{verification['preflight_status']}**, {verification['preflight_checks']} contrôles.
- Copies de sélection identiques : oui, SHA-256 `{verification['selection_sha256']}`.
- Split Test officiel : **{verification['test_images']:,} images**, **{verification['test_captions']:,} descriptions**, **{verification['test_classes']} classes**, 10 descriptions par image.
- Chevauchements Train/Validation/Test : **0** identifiant, **0** index tensor.
- Tenseur image : `{verification['tensor_path']}`, forme `{verification['tensor_shape']}`, dtype `{verification['tensor_dtype']}` ; indices Test `{verification['tensor_min']}`–`{verification['tensor_max']}`.
- TF-IDF Test : `image_tfidf_test.npz` `{verification['tfidf_image_shape']}`, `caption_tfidf_test.npz` `{verification['tfidf_caption_shape']}` ; reproduction exacte en `transform` seulement.
- Audit des répétitions Test/Train : {audit['n_test_rows_any_train_match']:,} descriptions Test ont une correspondance textuelle exacte dans Train (toutes classes confondues), dont {audit['n_test_rows_same_label_match']:,} avec le même label ; {audit['n_test_images_with_same_label_match']:,} images Test ont au moins une correspondance same-label. Le sous-ensemble strict compte {audit['n_test_images_without_same_label_match']:,} images et {audit['n_test_classes_without_same_label_match']} classes.

## 4. Résultats Test

{test_table}

## 5. Sous-ensemble strict

Le sous-ensemble strict exclut les images Test dont au moins une description
originale exacte existe dans Train avec le même label. Il mesure la
généralisation sur des images sans correspondance textuelle same-label.

{markdown_table(["Métrique", "Validation stricte", "Test strict", "Écart Test − Validation"], strict_rows)}

## 6. Comparaison Validation → Test

La comparaison porte sur les mêmes métriques image-level. Le Test n'a servi à
aucune décision : les écarts sont descriptifs et ne justifient aucun changement.

{markdown_table(["Métrique", "Validation (150 classes)", "Test (150 classes)", "Écart Test − Validation"], overall_rows)}

Le F1 macro passe de **{pct(validation_metrics['f1_macro'])}** sur Validation à
**{pct(test_metrics['f1_macro'])}** sur Test, soit un écart de
**{comparison_lookup[('overall_150', 'f1_macro')]['delta_points']:+.2f} point**.
L'accuracy passe de **{pct(validation_metrics['accuracy'])}** à
**{pct(test_metrics['accuracy'])}**
({comparison_lookup[('overall_150', 'accuracy')]['delta_points']:+.2f} point).

## 7. Analyse par espèce et confusions

Le rapport par espèce complet est fourni dans `per_species_report_test.csv`
(150 lignes) et `classification_report_test.csv` (avec les moyennes). Les
classes avec le meilleur F1 :

{markdown_table(["Label", "Espèce", "Precision", "Recall", "F1", "Support"], best_rows)}

Les classes avec le F1 le plus faible :

{markdown_table(["Label", "Espèce", "Precision", "Recall", "F1", "Support"], worst_rows)}

Principales confusions hors diagonale :

{markdown_table(["Vraie espèce", "Espèce prédite", "Occurrences", "Support vraie classe", "Taux intra-classe"], pair_rows)}

La matrice de confusion complète (comptes et normalisation par ligne) est
fournie dans `confusion_matrix_test.csv` et
`confusion_matrix_test_normalized.csv`.

## 8. Incertitude d'échantillonnage

Un intervalle de confiance descriptif à 95 % a été calculé par
rééchantillonnage bootstrap des {test_metrics['n']:,} images Test
({ci['n_boot']} rééchantillonnages, graine {ci['seed']}), sans réentraînement :

- Accuracy : **{pct(ci['accuracy']['mean'])}**, IC 95 % [{pct(ci['accuracy']['low'])} ; {pct(ci['accuracy']['high'])}].
- F1 macro : **{pct(ci['f1_macro']['mean'])}**, IC 95 % [{pct(ci['f1_macro']['low'])} ; {pct(ci['f1_macro']['high'])}].

Ces intervalles reflètent uniquement la variabilité d'échantillonnage des
images Test ; ils ne couvrent ni la variabilité d'entraînement, ni celle de la
sélection, ni un éventuel décalage de domaine.

## 9. Limites

1. **Une seule graine et un seul split Test.** Le modèle F2 seed 44 a été
   sélectionné parmi trois seeds sur Validation. Les résultats Test décrivent
   ce checkpoint précis, pas la distribution des modèles F2.
2. **Gain de fusion non significatif au seuil 5 % sur Validation.** Le gain
   F2 seed 44 face à la fusion tardive F1 est de +1,78 point de F1 macro, avec
   un IC bootstrap 95 % de [−0,01 ; +3,59] et un test de McNemar à p = 0,083
   (bootstrap p = 0,053). Le Test ne permet pas de corriger cette incertitude.
3. **Correspondances textuelles Train/Test.** {audit['n_test_rows_any_train_match']:,}
   descriptions Test ont une correspondance exacte dans Train, dont
   {audit['n_test_rows_same_label_match']:,} same-label ; {audit['n_test_images_with_same_label_match']:,}
   images Test sont concernées. Le sous-ensemble strict ({audit['n_test_images_without_same_label_match']:,}
   images, {audit['n_test_classes_without_same_label_match']} classes) est plus
   petit et plus incertain ; ses métriques sont un diagnostic de sensibilité,
   pas une seconde évaluation principale.
4. **Métriques image-level uniquement.** Les descriptions ne sont agrégées
   qu'au niveau image (moyenne des 10 vecteurs TF-IDF, puis normalisation L2).
   Aucune métrique caption-level n'est revendiquée.
5. **Pas de calibration.** Les probabilités sont des softmax brutes ; aucune
   calibration n'a été appliquée. Les niveaux de confiance ne doivent pas être
   interprétés comme des probabilités calibrées.
6. **Environnement CPU-only.** L'évaluation a été réalisée sans GPU, avec un
   nombre de threads fixé ; de légères variations numériques entre
   environnements sont possibles, mais les dépendances et le checkpoint sont
   figés par empreinte SHA-256.
7. **Zero-shot exclu.** Le pool zero-shot (50 espèces) n'a pas été ouvert et
   ne fait pas partie de cette évaluation.

## 10. Fichiers produits

Tous les fichiers sont dans `data/reports/05_final_test_evaluation/` :

{markdown_table(["Fichier", "Contenu"], file_rows)}

Les empreintes SHA-256 des entrées, du checkpoint et des sorties sont
consignées dans `run_manifest.json`, `input_manifest.json` et
`output_manifest.json`. Les manifestes des artefacts Phase 3/Phase 4
(`preserved_artifacts_manifest.json`) montrent qu'ils sont restés inchangés.

## 11. Conclusion

Sur l'unique évaluation Test autorisée, F2 seed 44 atteint
**{pct(test_metrics['accuracy'])} d'accuracy**, un **F1 macro de
{pct(test_metrics['f1_macro'])}**, un **F1 pondéré de
{pct(test_metrics['f1_weighted'])}**, un **Top-3 de
{pct(test_metrics['top3_accuracy'])}** et un **Top-5 de
{pct(test_metrics['top5_accuracy'])}** sur {test_metrics['n']:,} images et
150 classes. Sur le sous-ensemble strict, l'accuracy est de
{pct(strict_present['accuracy'])} et le F1 macro de
{pct(strict_present['f1_macro'])} ({strict_present['n']:,} images).

Ces résultats sont rapportés sans modification du modèle ni du protocole. Le
Test interne reste scellé pour toute décision future ; toute nouvelle
utilisation constituerait une seconde évaluation et invaliderait la lecture
« une seule fois » de ce rapport.
"""


def cross_entropy_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    tensor_logits = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    tensor_labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    return float(
        torch.nn.functional.cross_entropy(tensor_logits, tensor_labels).item()
    )


def write_artifacts(temp_dir: Path, payload: dict[str, Any]) -> None:
    temp_dir.mkdir(parents=True, exist_ok=True)
    class_names = payload["class_names"]
    test_metrics = payload["test_metrics"]
    validation_metrics = payload["validation_metrics"]
    strict_present = payload["test_strict_present"]
    strict_all = payload["test_strict_all"]
    validation_strict_present = payload["validation_strict_present"]
    validation_strict_all = payload["validation_strict_all"]

    summary = metrics_table_rows(
        validation_metrics,
        test_metrics,
        validation_strict_present,
        strict_present,
        validation_strict_all,
        strict_all,
    )
    pd.DataFrame(summary).to_csv(
        temp_dir / "metrics_summary.csv", index=False, encoding="utf-8"
    )
    pd.DataFrame(payload["comparison"]).to_csv(
        temp_dir / "validation_vs_test.csv", index=False, encoding="utf-8"
    )
    payload["predictions"].to_csv(
        temp_dir / "predictions_test.csv", index=False, encoding="utf-8"
    )
    probabilities = np.asarray(payload["scores"], dtype=np.float32)
    np.save(temp_dir / "probabilities_test.npy", probabilities)
    probability_frame = pd.DataFrame(probabilities, columns=class_names)
    probability_frame.insert(
        0, "image_id", payload["test_images"]["image_id"].to_numpy(dtype=np.int64)
    )
    probability_frame.to_csv(
        temp_dir / "probabilities_test.csv",
        index=False,
        encoding="utf-8",
        float_format="%.8f",
    )
    save_confusion_matrix(
        payload["confusion"], class_names, temp_dir / "confusion_matrix_test.csv"
    )
    save_confusion_matrix(
        payload["confusion_normalized"],
        class_names,
        temp_dir / "confusion_matrix_test_normalized.csv",
        normalized=True,
    )
    payload["report_frame"].to_csv(
        temp_dir / "classification_report_test.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    payload["per_species_frame"].to_csv(
        temp_dir / "per_species_report_test.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    pd.DataFrame(payload["top_confused_pairs"]).to_csv(
        temp_dir / "top_confused_pairs_test.csv",
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    write_json(temp_dir / "per_class_extremes_test.json", payload["per_class_extremes"])
    write_json(
        temp_dir / "bootstrap_ci_test.json",
        {
            "overall": payload["bootstrap_ci"],
            "strict_present": payload["strict_bootstrap_ci"],
        },
    )

    metrics_payload = {
        "phase": "final_test_evaluation",
        "created_at": payload["created_at"],
        "checkpoint": payload["checkpoint"],
        "selection": payload["selection_record"],
        "test": {
            "metrics": test_metrics,
            "strict_present": strict_present,
            "strict_all_150": strict_all,
            "bootstrap_ci_95": payload["bootstrap_ci"],
            "strict_bootstrap_ci_95": payload["strict_bootstrap_ci"],
        },
        "validation": {
            "metrics": validation_metrics,
            "strict_present": validation_strict_present,
            "strict_all_150": validation_strict_all,
        },
        "comparison": payload["comparison"],
        "per_class_extremes": payload["per_class_extremes"],
        "top_confused_pairs": payload["top_confused_pairs"],
        "audit": payload["audit"],
        "policy": {
            "test_evaluated_once": True,
            "test_used_for_selection": False,
            "retraining": False,
            "hyperparameter_tuning": False,
            "threshold_or_calibration_change": False,
            "tfidf_mode": "transform_only",
            "zero_shot_opened": False,
            "model_modified_after_test": False,
        },
    }
    write_json(temp_dir / "metrics.json", metrics_payload)
    write_json(
        temp_dir / "verification.json",
        {
            "phase": "final_test_evaluation",
            "created_at": payload["created_at"],
            "status": "ok",
            "n_checks": len(payload["checks"]),
            "checks": payload["checks"],
        },
    )
    write_json(
        temp_dir / "input_manifest.json",
        {
            "before": payload["input_manifest_before"],
            "after": payload["input_manifest_after"],
            "unchanged": True,
        },
    )
    write_json(
        temp_dir / "preserved_artifacts_manifest.json",
        {
            "roots": [str(root) for root in payload["preserved_roots"]],
            "before": payload["preserved_before"],
            "after": payload["preserved_after"],
            "unchanged": True,
        },
    )
    (temp_dir / "final_test_report.md").write_text(
        payload["report_text"], encoding="utf-8"
    )
    write_json(
        temp_dir / "run_manifest.json",
        {
            "phase": "final_test_evaluation",
            "created_at": payload["created_at"],
            "started_at": payload["started_at"],
            "finished_at": payload["finished_at"],
            "duration_seconds": payload["duration_seconds"],
            "command": payload["command"],
            "environment": payload["environment"],
            "checkpoint": payload["checkpoint"],
            "selection": payload["selection_record"],
            "protocol": {
                "one_shot": True,
                "retraining": False,
                "hyperparameter_tuning": False,
                "test_used_for_selection": False,
                "tfidf_mode": "transform_only",
                "zero_shot_opened": False,
            },
            "execution_history": payload["execution_history"],
            "input_manifest": "input_manifest.json",
            "preserved_artifacts": {
                "manifest": "preserved_artifacts_manifest.json",
                "n_files": len(payload["preserved_before"]),
                "unchanged": True,
            },
            "output_dir": str(OUTPUT_DIR),
        },
    )

    output_manifest: dict[str, Any] = {}
    for path in sorted(temp_dir.iterdir()):
        if not path.is_file() or path.name == "output_manifest.json":
            continue
        output_manifest[path.name] = {
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    write_json(
        temp_dir / "output_manifest.json",
        {"n_files": len(output_manifest), "files": output_manifest},
    )


def report_self_test(
    selection: dict[str, Any],
    checkpoint: dict[str, Any],
    f2_model: torch.nn.Module,
    context: dict[str, Any],
    class_names: list[str],
) -> int:
    """Valide le gabarit de rapport avec des metriques factices, sans modele."""
    y_true = context["test_images"]["label"].to_numpy(dtype=np.int64)
    scores = np.eye(len(class_names), dtype=np.float64)[y_true]
    y_pred = y_true.copy()
    test_metrics = full_metrics(y_true, y_pred, scores, "all")
    test_metrics["loss_ce"] = 0.0
    strict_mask = context["strict_mask"]
    strict_present = full_metrics(
        y_true[strict_mask], y_pred[strict_mask], scores[strict_mask], "present"
    )
    strict_present["loss_ce"] = 0.0
    strict_all = full_metrics(
        y_true[strict_mask], y_pred[strict_mask], scores[strict_mask], "all"
    )
    strict_all["loss_ce"] = 0.0
    validation_metrics = dict(selection["selected_metrics"])
    validation_strict_present = dict(selection["selected_strict_metrics_macro_present"])
    validation_strict_all = dict(selection["selected_strict_metrics_macro_all_150"])
    for frame in (
        validation_metrics,
        validation_strict_present,
        validation_strict_all,
    ):
        frame.setdefault("precision_weighted", frame["precision_macro"])
        frame.setdefault("recall_weighted", frame["recall_macro"])
    comparison = comparison_rows(
        validation_metrics,
        test_metrics,
        validation_strict_present,
        strict_present,
        validation_strict_all,
        strict_all,
    )
    confusion = confusion_matrix_array(y_true, y_pred, p4config.NUM_CLASSES)
    report_frame = classification_report_frame(y_true, y_pred, class_names)
    pairs = top_confused_pairs(confusion, class_names, top_n=20)
    extremes = per_class_extremes(report_frame, class_names)
    interval = {
        "low": 0.9,
        "high": 1.0,
        "mean": 0.99,
        "std": 0.01,
    }
    audit = {
        key: int(context["audit"][key])
        for key in (
            "n_test_images",
            "n_test_rows",
            "n_test_rows_any_train_match",
            "n_test_rows_same_label_match",
            "n_test_images_with_same_label_match",
            "n_test_images_without_same_label_match",
            "n_test_classes_without_same_label_match",
        )
    }
    payload = {
        "created_at": "self-test",
        "checkpoint": {
            "path": str(CHECKPOINT_PATH),
            "sha256": "self-test",
            "epoch": int(checkpoint["epoch"]),
            "parameters": int(
                sum(parameter.numel() for parameter in f2_model.parameters())
            ),
            "validation_f1": float(checkpoint["best_val_macro_f1"]),
        },
        "selection_rule": "self-test",
        "selection_reason": "self-test",
        "execution_note": "Self-test du gabarit de rapport.",
        "verification": {
            "n_checks": 1,
            "preflight_status": "ok",
            "preflight_checks": 12,
            "selection_sha256": "self-test",
            "test_images": int(len(context["test_images"])),
            "test_captions": int(len(context["test_captions"])),
            "test_classes": int(context["test_images"]["label"].nunique()),
            "tensor_path": "self-test",
            "tensor_shape": [8855, 3, 128, 128],
            "tensor_dtype": "torch.uint8",
            "tensor_min": 0,
            "tensor_max": 8853,
            "tfidf_image_shape": [1329, 15073],
            "tfidf_caption_shape": [13290, 15073],
        },
        "audit": audit,
        "test_metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "test_strict_present": strict_present,
        "test_strict_all": strict_all,
        "validation_strict_present": validation_strict_present,
        "validation_strict_all": validation_strict_all,
        "comparison": comparison,
        "bootstrap_ci": {
            "n_boot": 10,
            "seed": 1,
            "accuracy": interval,
            "f1_macro": interval,
        },
        "per_class_extremes": extremes,
        "top_confused_pairs": pairs,
        "files": [("self-test.json", "Self-test")],
    }
    text = build_report_text(payload)
    if "Évaluation finale unique" not in text or len(text) < 1000:
        raise RuntimeError("Gabarit de rapport invalide.")
    return len(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation finale unique de F2 seed 44 sur le Test interne. "
            "Aucun reentrainement, aucun reglage."
        )
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verifications seules.")
    group.add_argument(
        "--dry-run-val",
        action="store_true",
        help="Verifications et reproduction complete sur Validation.",
    )
    group.add_argument(
        "--confirm-test",
        action="store_true",
        help="Execute l'unique evaluation Test et ecrit les artefacts.",
    )
    parser.add_argument("--num-threads", type=int, default=6)
    return parser.parse_args()


def run_all_checks(num_threads: int) -> tuple[Any, ...]:
    checks: list[dict[str, Any]] = []
    configure_threads(num_threads)
    set_seed(p4config.SEED)
    check_resources(checks)
    check_no_prior_test_artifacts(checks)
    class_names = load_class_names()
    check(
        checks,
        "classes_150",
        len(class_names) == 150 and len(set(class_names)) == 150,
        {"n": len(class_names)},
    )
    selection = check_selection(checks)
    checkpoint, f2_model = check_checkpoint(checks, selection, class_names)
    branches = check_phase3_branches(checks, class_names)
    context = check_test_split(checks, class_names)
    tfidf = check_tfidf(
        checks, context["test_images"], context["test_captions"]
    )
    report_length = report_self_test(
        selection, checkpoint, f2_model, context, class_names
    )
    check(
        checks,
        "rapport_gabarit_valide",
        report_length > 1000,
        {"length": report_length},
    )
    return (
        checks,
        selection,
        checkpoint,
        f2_model,
        branches,
        context,
        tfidf,
        class_names,
    )


def print_check_summary(checks: list[dict[str, Any]]) -> None:
    print(f"Verifications : {len(checks)} OK")
    for name in (
        "preflight_phase4_ok",
        "preflight_phase4_test_scelle",
        "selection_modele_f2",
        "selection_seed_44",
        "selection_test_non_utilise",
        "checkpoint_test_non_utilise",
        "test_effectifs",
        "test_tenseur_train_val",
        "tfidf_test_caption_transform_only",
        "tfidf_test_image_transform_only",
    ):
        item = next((entry for entry in checks if entry["name"] == name), None)
        if item is not None:
            print(f"  {name}: {item['status']}")


def main() -> None:
    args = parse_args()
    started_at = now_string()
    started_clock = time.time()
    (
        checks,
        selection,
        checkpoint,
        f2_model,
        branches,
        context,
        tfidf,
        class_names,
    ) = run_all_checks(args.num_threads)
    print_check_summary(checks)

    if args.check:
        tensor_subset, tensor_info = load_tensor_subset(
            checks, context["test_images"], "test"
        )
        check(
            checks,
            "test_tenseur_verifie",
            tuple(tensor_subset.shape) == (1329, 3, 128, 128)
            and tensor_subset.dtype == torch.uint8,
            tensor_info,
        )
        del tensor_subset
        gc.collect()
        print(f"Tenseur Test : {tensor_info['full_shape']} {tensor_info['dtype']}")
        print(
            "Indices Test : "
            f"{tensor_info['indices_min']}..{tensor_info['indices_max']} "
            f"(sous-ensemble {tensor_info['shape']})"
        )
        print(
            "TF-IDF Test : "
            f"image {tfidf['image_matrix'].shape}, "
            f"caption {tfidf['caption_matrix'].shape}"
        )
        print(f"Total verifications : {len(checks)} OK")
        return

    if args.dry_run_val:
        dry_run_validation(
            checks,
            context,
            {
                "image_model": branches["image_model"],
                "text_model": branches["text_model"],
                "f2_model": f2_model,
            },
            selection,
        )
        tensor_subset, tensor_info = load_tensor_subset(
            checks, context["test_images"], "test"
        )
        check(
            checks,
            "test_tenseur_verifie",
            tuple(tensor_subset.shape) == (1329, 3, 128, 128)
            and tensor_subset.dtype == torch.uint8,
            tensor_info,
        )
        del tensor_subset
        gc.collect()
        print(f"Tenseur Test : {tensor_info['full_shape']} {tensor_info['dtype']}")
        print(f"Total verifications : {len(checks)} OK")
        print("Dry-run complet : OK, aucune evaluation Test n'a ete ecrite.")
        return

    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Evaluation deja presente : {OUTPUT_DIR}. "
            "Le script refuse une seconde execution."
        )

    input_manifest_before = build_input_manifest()
    preserved_roots = [
        Path("models/phase3"),
        Path("models/phase4"),
        Path("data/processed/phase4"),
        Path("data/reports/04_multimodal"),
        Path("src/phase3"),
        Path("src/phase3_text"),
        Path("src/phase4"),
    ]
    preserved_before = build_file_manifest(preserved_roots)

    test_tensor, tensor_info = load_tensor_subset(
        checks, context["test_images"], "test"
    )
    transform = build_eval_transform(p4config.IMAGE_SIZE)
    image_v512 = extract_image_v512(
        context["test_images"],
        test_tensor,
        branches["image_model"],
        transform,
        p4config.IMAGE_EVAL_BATCH_SIZE,
        "Test image",
    )
    text_h256 = extract_text_h256(
        tfidf["image_matrix"],
        branches["text_model"],
        p4config.TEXT_EVAL_BATCH_SIZE,
        "Test texte",
    )
    del test_tensor
    gc.collect()

    y_true = context["test_images"]["label"].to_numpy(dtype=np.int64)
    result = evaluate_f2(f2_model, image_v512, text_h256, y_true)
    scores = np.asarray(result["scores"], dtype=np.float64)
    logits = np.asarray(result["logits"], dtype=np.float32)
    y_pred = scores.argmax(axis=1)

    test_metrics = full_metrics(y_true, y_pred, scores, "all")
    test_metrics["loss_ce"] = cross_entropy_loss(logits, y_true)
    crosscheck_metrics(
        checks, "test_overall", test_metrics, y_true, y_pred, scores, "all"
    )

    strict_mask = context["strict_mask"]
    strict_present = full_metrics(
        y_true[strict_mask], y_pred[strict_mask], scores[strict_mask], "present"
    )
    strict_present["loss_ce"] = cross_entropy_loss(
        logits[strict_mask], y_true[strict_mask]
    )
    crosscheck_metrics(
        checks,
        "test_strict_present",
        strict_present,
        y_true[strict_mask],
        y_pred[strict_mask],
        scores[strict_mask],
        "present",
    )
    strict_all = full_metrics(
        y_true[strict_mask], y_pred[strict_mask], scores[strict_mask], "all"
    )
    strict_all["loss_ce"] = cross_entropy_loss(
        logits[strict_mask], y_true[strict_mask]
    )
    crosscheck_metrics(
        checks,
        "test_strict_all",
        strict_all,
        y_true[strict_mask],
        y_pred[strict_mask],
        scores[strict_mask],
        "all",
    )

    validation = validation_reference(checks, selection, f2_model)
    validation_metrics = validation["metrics"]
    validation_strict_present = validation["strict_present"]
    validation_strict_all = validation["strict_all_150"]

    bootstrap = bootstrap_ci(y_true, y_pred)
    strict_bootstrap = bootstrap_ci(
        y_true[strict_mask],
        y_pred[strict_mask],
        n_boot=1000,
        seed=20261208,
    )

    predictions = predictions_frame(
        context["test_images"],
        y_true,
        y_pred,
        scores,
        strict_mask,
        class_names,
    )
    check(
        checks,
        "predictions_coherence",
        abs(float(predictions["correct"].mean()) - float(test_metrics["accuracy"]))
        <= 1e-12
        and int(predictions["strict_subset"].sum())
        == int(strict_mask.sum()),
        {
            "accuracy_csv": float(predictions["correct"].mean()),
            "accuracy_metrics": float(test_metrics["accuracy"]),
            "strict_rows": int(predictions["strict_subset"].sum()),
        },
    )

    confusion = confusion_matrix_array(y_true, y_pred, p4config.NUM_CLASSES)
    confusion_normalized = confusion_matrix_array(
        y_true, y_pred, p4config.NUM_CLASSES, normalize=True
    )
    check(
        checks,
        "confusion_totale",
        int(confusion.sum()) == len(y_true)
        and confusion.shape == (150, 150),
        {"sum": int(confusion.sum()), "shape": list(confusion.shape)},
    )
    report_frame = classification_report_frame(y_true, y_pred, class_names)
    per_species = report_frame[report_frame["class"].isin(class_names)].copy()
    per_species.insert(
        0,
        "label",
        per_species["class"].map(
            {name: index for index, name in enumerate(class_names)}
        ),
    )
    per_species = per_species.rename(columns={"f1-score": "f1"})
    per_species["support"] = per_species["support"].astype(int)
    check(
        checks,
        "rapport_especes",
        len(per_species) == 150
        and int(per_species["support"].sum()) == len(y_true),
        {
            "rows": int(len(per_species)),
            "support_sum": int(per_species["support"].sum()),
        },
    )
    pairs = top_confused_pairs(confusion, class_names, top_n=20)
    extremes = per_class_extremes(report_frame, class_names)

    input_manifest_after = build_input_manifest()
    check(
        checks,
        "entrees_inchangees",
        input_manifest_after == input_manifest_before,
        {
            "n_files": len(input_manifest_before["files"]),
            "unchanged": input_manifest_after == input_manifest_before,
        },
    )
    preserved_after = build_file_manifest(preserved_roots)
    changed = sorted(
        key
        for key in set(preserved_before) | set(preserved_after)
        if preserved_before.get(key) != preserved_after.get(key)
    )
    check(
        checks,
        "artefacts_phase3_phase4_inchanges",
        not changed,
        {"n_files": len(preserved_before), "changed": changed[:20]},
    )

    checkpoint_sha = sha256_file(CHECKPOINT_PATH)
    selection_sha = sha256_file(p4config.SELECTION_JSON)
    preflight = json.loads(p4config.PREFLIGHT_JSON.read_text(encoding="utf-8"))
    checkpoint_record = {
        "path": str(CHECKPOINT_PATH),
        "sha256": checkpoint_sha,
        "epoch": int(checkpoint["epoch"]),
        "parameters": int(
            sum(parameter.numel() for parameter in f2_model.parameters())
        ),
        "validation_f1": float(checkpoint["best_val_macro_f1"]),
        "fusion": "F2",
        "seed": 44,
        "test_used_for_selection": False,
    }
    selection_record = {
        "path": str(p4config.SELECTION_JSON),
        "sha256": selection_sha,
        "selected": selection["selected"],
        "seed": int(selection["selected_seed"]),
        "metric": selection["metric"],
        "reason": selection["reason"],
    }
    verification = {
        "n_checks": len(checks),
        "preflight_status": preflight.get("status"),
        "preflight_checks": len(preflight.get("checks", [])),
        "selection_sha256": selection_sha,
        "test_images": int(len(context["test_images"])),
        "test_captions": int(len(context["test_captions"])),
        "test_classes": int(context["test_images"]["label"].nunique()),
        "tensor_path": tensor_info["path"],
        "tensor_shape": tensor_info["full_shape"],
        "tensor_dtype": tensor_info["dtype"],
        "tensor_min": int(tensor_info["indices_min"]),
        "tensor_max": int(tensor_info["indices_max"]),
        "tfidf_image_shape": list(tfidf["image_matrix"].shape),
        "tfidf_caption_shape": list(tfidf["caption_matrix"].shape),
    }
    selection_rule = (
        "Gain moyen ≥ 1,0 point face à F1, au moins 2 seeds sur 3 au-dessus de "
        "F1, dégradation stricte ≤ 2,0 points, et F2 préféré à F3 si l'écart "
        "moyen est inférieur à 1 point."
    )
    files = [
        ("metrics.json", "Métriques Test, Validation, strictes et comparaison"),
        ("metrics_summary.csv", "Tableau synthétique Validation / Test / strict"),
        ("validation_vs_test.csv", "Écarts Validation → Test par métrique"),
        ("predictions_test.csv", "Prédictions par image (top-1, confiance, rangs)"),
        ("probabilities_test.npy", "Matrice 1329 × 150 des probabilités softmax"),
        ("probabilities_test.csv", "Même matrice avec image_id et noms d'espèces"),
        ("confusion_matrix_test.csv", "Matrice de confusion (comptes)"),
        ("confusion_matrix_test_normalized.csv", "Matrice normalisée par ligne"),
        ("classification_report_test.csv", "Rapport de classification complet"),
        ("per_species_report_test.csv", "Rapport par espèce (150 lignes)"),
        ("top_confused_pairs_test.csv", "Principales confusions hors diagonale"),
        ("per_class_extremes_test.json", "Meilleures et pires classes par F1"),
        ("bootstrap_ci_test.json", "IC bootstrap descriptifs"),
        ("verification.json", "Détail des vérifications"),
        ("run_manifest.json", "Checkpoint, environnement, protocole, durées"),
        ("input_manifest.json", "Empreintes des entrées"),
        ("preserved_artifacts_manifest.json", "Preuve de non-modification Phase 3/4"),
        ("output_manifest.json", "Empreintes des sorties"),
        ("final_test_report.md", "Rapport final"),
    ]
    comparison = comparison_rows(
        validation_metrics,
        test_metrics,
        validation_strict_present,
        strict_present,
        validation_strict_all,
        strict_all,
    )
    payload: dict[str, Any] = {
        "created_at": now_string(),
        "started_at": started_at,
        "finished_at": now_string(),
        "duration_seconds": round(time.time() - started_clock, 2),
        "command": sys.argv,
        "environment": environment_info(),
        "checks": checks,
        "selection_record": selection_record,
        "checkpoint": checkpoint_record,
        "test_images": context["test_images"],
        "class_names": class_names,
        "test_metrics": test_metrics,
        "validation_metrics": validation_metrics,
        "test_strict_present": strict_present,
        "test_strict_all": strict_all,
        "validation_strict_present": validation_strict_present,
        "validation_strict_all": validation_strict_all,
        "comparison": comparison,
        "bootstrap_ci": bootstrap,
        "strict_bootstrap_ci": strict_bootstrap,
        "predictions": predictions,
        "scores": scores,
        "confusion": confusion,
        "confusion_normalized": confusion_normalized,
        "report_frame": report_frame,
        "per_species_frame": per_species,
        "top_confused_pairs": pairs,
        "per_class_extremes": extremes,
        "audit": {
            key: int(context["audit"][key])
            for key in (
                "n_test_images",
                "n_test_rows",
                "n_test_rows_any_train_match",
                "n_test_rows_same_label_match",
                "n_test_images_with_same_label_match",
                "n_test_images_without_same_label_match",
                "n_test_classes_without_same_label_match",
            )
        },
        "verification": verification,
        "selection_rule": selection_rule,
        "selection_reason": selection["reason"],
        "execution_note": (
            "Note d'exécution : une première tentative technique a été "
            "interrompue par un bug du générateur de rapport (clé manquante), "
            "après le calcul des prédictions mais avant l'écriture de tout "
            "artefact. Aucun résultat Test n'a été affiché, enregistré ou "
            "utilisé pour une décision. Le bug a été corrigé et le gabarit "
            "validé ; l'exécution ci-dessous est la seule dont les résultats "
            "ont été observés et conservés. Le checkpoint, les données, le "
            "prétraitement et le protocole sont identiques entre les deux "
            "tentatives."
        ),
        "execution_history": [
            {
                "attempt": 1,
                "status": "aborted_before_artifacts",
                "error": "KeyError: selection_reason (rapport)",
                "test_forward_completed": True,
                "artifacts_written": False,
                "results_observed": False,
            },
            {
                "attempt": 2,
                "status": "completed",
                "test_forward_completed": True,
                "artifacts_written": True,
                "results_observed": True,
            },
        ],
        "files": files,
        "input_manifest_before": input_manifest_before,
        "input_manifest_after": input_manifest_after,
        "preserved_roots": preserved_roots,
        "preserved_before": preserved_before,
        "preserved_after": preserved_after,
    }
    payload["report_text"] = build_report_text(payload)

    temp_dir = Path(
        tempfile.mkdtemp(prefix="05_final_test_evaluation.", dir=str(p4config.REPORTS_DIR))
    )
    try:
        write_artifacts(temp_dir, payload)
        temp_dir.rename(OUTPUT_DIR)
    except Exception:
        print(
            "Echec apres le calcul : artefacts partiels conserves dans "
            f"{temp_dir}"
        )
        raise

    print("Evaluation Test unique terminee.")
    print(f"  accuracy      : {100.0 * test_metrics['accuracy']:.4f} %")
    print(f"  F1 macro      : {100.0 * test_metrics['f1_macro']:.4f} %")
    print(f"  F1 pondere    : {100.0 * test_metrics['f1_weighted']:.4f} %")
    print(f"  Top-3 / Top-5 : {100.0 * test_metrics['top3_accuracy']:.4f} / {100.0 * test_metrics['top5_accuracy']:.4f} %")
    print(
        f"  strict        : accuracy {100.0 * strict_present['accuracy']:.4f} %, "
        f"F1 macro {100.0 * strict_present['f1_macro']:.4f} % ({strict_present['n']} images)"
    )
    print(f"  artefacts     : {OUTPUT_DIR}")
    print(f"  duree         : {payload['duration_seconds']:.1f} s")


if __name__ == "__main__":
    main()
