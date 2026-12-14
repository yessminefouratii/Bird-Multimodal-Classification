"""Préflight obligatoire avant l'entraînement Image-only.

Le script ne modifie aucune donnée. Il écrit uniquement
`data/reports/03_model_training/image_only/preflight.json` et quitte avec un
code non nul si un contrôle échoue.
"""

from __future__ import annotations

import ast
import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch

from . import config
from .data import (
    load_class_names,
    load_images_table,
    load_supervised_data,
    split_disjointness,
)
from .model import (
    build_model,
    configure_stage,
    final_output_dimension,
    model_summary,
    parameter_counts,
)
from .utils import (
    configure_threads,
    ensure_directories,
    environment_info,
    set_seed,
    write_json,
)

FORBIDDEN_IMPORT_TOKENS = ("tfidf", "glove", "caption", "src.text", "text_features")
FORBIDDEN_LITERALS = (
    "dataset_captions.csv",
    "glove_relevant_embeddings.pth",
    "tfidf",
    "glove",
    "imgs_test_128x128.pth",
)


class Preflight:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.started = time.time()

    def check(self, name: str, function: Callable[[], Any], critical: bool = False) -> Any:
        try:
            detail = function()
            self.checks.append(
                {"name": name, "status": "ok", "critical": critical, "detail": detail}
            )
            print(f"[OK]   {name}")
            return detail
        except Exception as exc:  # noqa: BLE001 - toute erreur doit être consignée
            self.checks.append(
                {
                    "name": name,
                    "status": "failed",
                    "critical": critical,
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"[FAIL] {name} — {type(exc).__name__}: {exc}")
            return None

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [check for check in self.checks if check["status"] != "ok"]

    def payload(self) -> dict[str, Any]:
        return {
            "phase": 3,
            "model": "image_only",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration_seconds": round(time.time() - self.started, 2),
            "status": "ok" if not self.failures else "failed",
            "n_checks": len(self.checks),
            "n_failed": len(self.failures),
            "checks": self.checks,
            "environment": environment_info(),
            "disk_free_gb": round(shutil.disk_usage(config.PROJECT_ROOT).free / 1e9, 2),
        }


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    ids.add(id(body[0].value))
    return ids


def audit_source_imports() -> dict[str, Any]:
    """Analyse statiquement les modules Phase 3 (hors ce fichier)."""
    package_dir = Path(__file__).resolve().parent
    violations: list[str] = []
    scanned: list[str] = []
    for path in sorted(package_dir.glob("*.py")):
        if path.name == "preflight.py":
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstrings = _docstring_node_ids(tree)
        scanned.append(path.name)
        scan_literals = path.name != "report_image_only.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    lowered = alias.name.lower()
                    if any(token in lowered for token in FORBIDDEN_IMPORT_TOKENS):
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = (node.module or "").lower()
                if any(token in module for token in FORBIDDEN_IMPORT_TOKENS):
                    violations.append(f"{path.name}: from {node.module} import ...")
            elif scan_literals and isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                # config.py documente le chemin zero-shot sans jamais l'ouvrir.
                if path.name == "config.py":
                    continue
                lowered = node.value.lower()
                for literal in FORBIDDEN_LITERALS:
                    if literal in lowered:
                        violations.append(f"{path.name}: chaîne interdite '{literal}'")
    if violations:
        raise RuntimeError("; ".join(sorted(set(violations))))
    return {"files_scanned": scanned, "violations": [], "docstrings_ignored": True}


def runtime_module_audit() -> dict[str, Any]:
    """Vérifie qu'aucun module texte n'a été importé à l'exécution."""
    forbidden: list[str] = []
    for name in sys.modules:
        lowered = name.lower()
        if any(token in lowered for token in ("tfidf", "glove", "caption")):
            forbidden.append(name)
        if lowered == "src.text" or lowered.startswith("src.text."):
            forbidden.append(name)
    if forbidden:
        raise RuntimeError(f"Modules texte chargés : {sorted(set(forbidden))}")
    return {"forbidden_modules_loaded": []}


def check_paths() -> dict[str, Any]:
    required = {
        "train_val_tensor": config.TRAIN_VAL_TENSOR,
        "images_csv": config.IMAGES_CSV,
        "class_mapping": config.CLASS_MAPPING_CSV,
        "transforms": config.PROJECT_ROOT / "src" / "transforms.py",
    }
    missing = {name: str(path) for name, path in required.items() if not Path(path).exists()}
    if missing:
        raise FileNotFoundError(f"Chemins absents : {missing}")
    return {name: str(path) for name, path in required.items()}


def check_table(frame: pd.DataFrame) -> dict[str, Any]:
    expected_columns = {
        "image_id",
        "tensor_file",
        "tensor_index",
        "species_id",
        "species_name",
        "label",
        "pool",
        "split",
    }
    missing = expected_columns - set(frame.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    if len(frame) != 11787:
        raise ValueError(f"{len(frame)} lignes au lieu de 11 787.")
    return {"rows": int(len(frame)), "columns": list(frame.columns)}


def check_splits(frame: pd.DataFrame) -> dict[str, int]:
    expected = {**config.EXPECTED_SPLIT_COUNTS, "zero_shot": 2933}
    counts = {split: int((frame["split"] == split).sum()) for split in expected}
    if counts != expected:
        raise ValueError(f"Effectifs {counts} au lieu de {expected}.")
    return counts


def check_supervised_labels(frame: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        labels = sorted(frame.loc[frame["split"] == split, "label"].unique().tolist())
        if labels != list(range(config.NUM_CLASSES)):
            raise ValueError(f"Split {split} : labels non conformes ({len(labels)} classes).")
        result[split] = {"min": 0, "max": config.NUM_CLASSES - 1, "n_classes": len(labels)}
    return result


def check_zero_shot_isolation(frame: pd.DataFrame) -> dict[str, Any]:
    subset = frame[frame["split"] == "zero_shot"]
    labels = sorted(int(value) for value in subset["label"].unique().tolist())
    tensor_files = sorted(subset["tensor_file"].astype(str).unique().tolist())
    if len(subset) != 2933 or labels != [-1]:
        raise ValueError(f"Zero-shot non conforme : {len(subset)} lignes, labels {labels}.")
    if tensor_files != ["imgs_test_128x128.pth"]:
        raise ValueError(f"Tenseur zero-shot inattendu : {tensor_files}.")
    return {"rows": len(subset), "labels": labels, "tensor_files": tensor_files}


def check_disjointness(frame: pd.DataFrame) -> dict[str, int]:
    intersections = split_disjointness(frame)
    if any(value != 0 for value in intersections.values()):
        raise ValueError(f"Intersections d'image_id : {intersections}")
    return intersections


def check_tensor_column(frame: pd.DataFrame) -> dict[str, list[str]]:
    supervised = sorted(
        frame.loc[frame["split"].isin(["train", "val", "test"]), "tensor_file"]
        .astype(str)
        .unique()
        .tolist()
    )
    if supervised != [config.TRAIN_VAL_TENSOR_FILE]:
        raise ValueError(f"Tenseurs supervisés inattendus : {supervised}")
    return {"supervised": supervised}


def check_mapping(images: pd.DataFrame, class_names: list[str]) -> dict[str, Any]:
    mapping = pd.read_csv(config.CLASS_MAPPING_CSV)
    supervised = mapping[mapping["pool"] == "train_val"].set_index("label").sort_index()
    if supervised.index.tolist() != list(range(config.NUM_CLASSES)):
        raise ValueError("Le mapping supervisé ne couvre pas exactement 0–149.")
    if supervised["species_name"].astype(str).tolist() != class_names:
        raise ValueError("L'ordre des noms d'espèces ne correspond pas aux labels.")
    pairs = (
        images[images["pool"] == "train_val"][["label", "species_id", "species_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    if len(pairs) != config.NUM_CLASSES:
        raise ValueError(f"{len(pairs)} couples label/espèce au lieu de 150.")
    merged = pairs.merge(
        supervised.reset_index()[["label", "species_id", "species_name"]],
        on="label",
        suffixes=("_images", "_mapping"),
    )
    id_mismatch = int((merged["species_id_images"] != merged["species_id_mapping"]).sum())
    name_mismatch = int((merged["species_name_images"] != merged["species_name_mapping"]).sum())
    if id_mismatch or name_mismatch:
        raise ValueError(
            f"Incohérences : species_id={id_mismatch}, species_name={name_mismatch}."
        )
    return {
        "supervised_classes": config.NUM_CLASSES,
        "species_id_mismatches": id_mismatch,
        "species_name_mismatches": name_mismatch,
        "first_class": class_names[0],
        "last_class": class_names[-1],
    }


def check_tensor(images: torch.Tensor) -> dict[str, Any]:
    expected_shape = (
        config.TRAIN_VAL_TENSOR_LENGTH,
        3,
        config.IMAGE_SIZE,
        config.IMAGE_SIZE,
    )
    if tuple(images.shape) != expected_shape:
        raise ValueError(f"Forme {tuple(images.shape)} au lieu de {expected_shape}.")
    if images.dtype != torch.uint8:
        raise TypeError(f"dtype {images.dtype} au lieu de torch.uint8.")
    minimum, maximum = int(images.min()), int(images.max())
    if minimum < 0 or maximum > 255:
        raise ValueError(f"Valeurs hors [0, 255] : {minimum}–{maximum}.")
    if config.TRAIN_VAL_TENSOR.resolve() == config.ZERO_SHOT_TENSOR.resolve():
        raise RuntimeError("Le tenseur chargé est le tenseur zero-shot.")
    return {
        "shape": list(images.shape),
        "dtype": str(images.dtype),
        "min": minimum,
        "max": maximum,
        "tensor_file": config.TRAIN_VAL_TENSOR.name,
        "zero_shot_tensor_never_loaded": True,
    }


def check_index_bounds(data) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for split in ("train", "val", "test"):
        indices = getattr(data, split)["tensor_index"].to_numpy()
        if indices.min() < 0 or indices.max() >= len(data.images):
            raise IndexError(f"Split {split} : index hors bornes.")
        result[split] = {"min": int(indices.min()), "max": int(indices.max())}
    return result


def check_transforms(images: torch.Tensor) -> dict[str, Any]:
    from src.transforms import build_eval_transform, build_train_transform

    image = images[int(images.shape[0] // 2)]
    train_tensor = build_train_transform(config.IMAGE_SIZE)(image)
    eval_tensor = build_eval_transform(config.IMAGE_SIZE)(image)
    for name, tensor in (("train", train_tensor), ("eval", eval_tensor)):
        if tuple(tensor.shape) != (3, config.IMAGE_SIZE, config.IMAGE_SIZE):
            raise ValueError(f"Transform {name} : forme {tuple(tensor.shape)} inattendue.")
        if tensor.dtype != torch.float32:
            raise TypeError(f"Transform {name} : dtype {tensor.dtype} au lieu de float32.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Transform {name} : valeurs non finies.")
        if float(tensor.std()) < 0.1:
            raise ValueError(f"Transform {name} : écart-type trop faible.")
    return {
        "train_shape": list(train_tensor.shape),
        "train_dtype": str(train_tensor.dtype),
        "train_mean": round(float(train_tensor.mean()), 4),
        "train_std": round(float(train_tensor.std()), 4),
        "eval_shape": list(eval_tensor.shape),
        "eval_dtype": str(eval_tensor.dtype),
        "normalization": "ImageNet mean/std",
    }


def check_model(holder: dict[str, Any]) -> dict[str, Any]:
    model = build_model(pretrained=True)
    holder["model"] = model
    output_dim = final_output_dimension(model)
    if output_dim != config.NUM_CLASSES:
        raise ValueError(f"{output_dim} sorties au lieu de {config.NUM_CLASSES}.")
    counts = parameter_counts(model)
    if counts["total"] != 1_299_382:
        raise ValueError(f"{counts['total']} paramètres au lieu de 1 299 382.")
    return {
        "output_dimension": output_dim,
        "total_parameters": counts["total"],
        "classifier": str(model.classifier).replace("\n", " "),
    }


def check_warmup(model: torch.nn.Module) -> dict[str, Any]:
    configure_stage(model, "warmup")
    counts = parameter_counts(model)
    if counts["trainable"] != 372_374:
        raise ValueError(f"{counts['trainable']} paramètres entraînables au lieu de 372 374.")
    return {"trainable_parameters": counts["trainable"], "backbone_frozen": True}


def check_finetune(model: torch.nn.Module) -> dict[str, Any]:
    configure_stage(model, "finetune")
    counts = parameter_counts(model)
    if counts["trainable"] != 960_566:
        raise ValueError(f"{counts['trainable']} paramètres entraînables au lieu de 960 566.")
    features_12_frozen = not any(
        parameter.requires_grad for parameter in model.features[12].parameters()
    )
    if not features_12_frozen:
        raise RuntimeError("features[12] est entraînable alors qu'il doit rester gelé.")
    return {
        "trainable_parameters": counts["trainable"],
        "unfrozen_blocks": list(config.UNFREEZE_FEATURE_INDICES),
        "features_12_frozen": features_12_frozen,
    }


def main() -> int:
    configure_threads(config.NUM_THREADS)
    set_seed(config.SEED)
    ensure_directories(config.REPORT_DIR, config.MODEL_DIR, config.FIGURE_DIR)

    print("=" * 78)
    print("PRÉFLIGHT — Modèle Image-only (MobileNetV3-Small, 150 classes)")
    print("=" * 78)

    preflight = Preflight()
    preflight.check("chemins_essentiels", check_paths, critical=True)

    frame_holder: dict[str, pd.DataFrame] = {}
    frame_value = preflight.check(
        "table_images",
        lambda: frame_holder.setdefault("frame", load_images_table()),
        critical=True,
    )
    if frame_value is not None:
        frame = frame_holder["frame"]
        preflight.check("colonnes_et_lignes", lambda: check_table(frame), critical=True)
        preflight.check("splits_effectifs", lambda: check_splits(frame), critical=True)
        preflight.check("labels_supervises", lambda: check_supervised_labels(frame), critical=True)
        preflight.check("zero_shot_isole", lambda: check_zero_shot_isolation(frame), critical=True)
        preflight.check("splits_disjoints", lambda: check_disjointness(frame), critical=True)
        preflight.check("tenseurs_par_split", lambda: check_tensor_column(frame), critical=True)

    data_holder: dict[str, Any] = {}
    data_value = preflight.check(
        "chargement_donnees",
        lambda: data_holder.setdefault("data", load_supervised_data(verbose=True)),
        critical=True,
    )

    data = data_holder.get("data")
    if data is not None:
        preflight.check(
            "mapping_classes",
            lambda: check_mapping(frame_holder["frame"], load_class_names()),
            critical=True,
        )
        preflight.check("tenseur_image", lambda: check_tensor(data.images), critical=True)
        preflight.check("bornes_index", lambda: check_index_bounds(data), critical=True)
        preflight.check("transformations", lambda: check_transforms(data.images), critical=True)

    model_holder: dict[str, Any] = {}
    model_value = preflight.check(
        "architecture_150_sorties",
        lambda: check_model(model_holder),
        critical=True,
    )
    if model_value is not None:
        model = model_holder["model"]
        preflight.check("gel_warmup", lambda: check_warmup(model), critical=True)
        preflight.check("degel_finetuning", lambda: check_finetune(model), critical=True)
        class_names = data.class_names if data is not None else load_class_names()
        preflight.check("resume_modele", lambda: model_summary(model, class_names))

    preflight.check("audit_imports_textuels", audit_source_imports, critical=True)
    preflight.check("audit_modules_runtime", runtime_module_audit, critical=True)

    payload = preflight.payload()
    write_json(config.PREFLIGHT_JSON, payload)

    print("-" * 78)
    print(f"Contrôles : {payload['n_checks']} | échecs : {payload['n_failed']}")
    print(f"Rapport : {config.PREFLIGHT_JSON}")
    if payload["status"] != "ok":
        print("PRÉFLIGHT ÉCHOUÉ — entraînement bloqué.")
        for failure in preflight.failures:
            print(f"  - {failure['name']}: {failure['detail']}")
        return 1
    print("PRÉFLIGHT RÉUSSI — l'entraînement peut être lancé.")
    del data_holder, model_holder
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
