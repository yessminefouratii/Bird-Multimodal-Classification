"""Évaluation finale, unique, du modèle Image-only sur le Test interne.

Le script exige le drapeau explicite `--confirm-test`. Il refuse de réévaluer
si un marqueur d'évaluation existe déjà, sauf avec `--overwrite`.

Le Test interne provient du split `test` de `imgs_train_val_128x128.pth`.
Le tenseur zero-shot n'est jamais ouvert.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.transforms import build_eval_transform

from . import config
from .data import BirdImageDataset, build_dataloader, load_supervised_data
from .metrics import (
    classification_report_frame,
    compute_metrics,
    confusion_matrix_array,
    top_confused_pairs,
)
from .model import build_model
from .utils import (
    configure_threads,
    environment_info,
    load_checkpoint,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évaluation finale Image-only sur le Test interne")
    parser.add_argument("--confirm-test", action="store_true", help="Confirme l'évaluation unique du Test interne")
    parser.add_argument("--overwrite", action="store_true", help="Autorise une réévaluation explicite")
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def _validation_best_row(warmup: pd.DataFrame, finetune: pd.DataFrame) -> dict[str, Any] | None:
    frames = [frame for frame in (warmup, finetune) if not frame.empty]
    if not frames:
        return None
    combined = pd.concat(frames, ignore_index=True)
    index = combined["val_f1_macro"].astype(float).idxmax()
    return combined.loc[index].to_dict()


def _inference(
    model: nn.Module,
    loader,
    criterion: nn.Module,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    y_true: list[np.ndarray] = []
    y_score: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    total_loss = 0.0
    seen = 0
    with torch.inference_mode():
        for images, labels, rows in tqdm(
            loader,
            desc="Test interne",
            ncols=100,
            mininterval=1.0,
        ):
            logits = model(images)
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            seen += batch_size
            y_true.append(labels.cpu().numpy())
            y_score.append(probabilities.cpu().numpy().astype(np.float32))
            row_indices.append(rows.cpu().numpy())
    true_array = np.concatenate(y_true)
    score_array = np.concatenate(y_score)
    predicted_array = score_array.argmax(axis=1)
    return (
        true_array,
        predicted_array,
        score_array,
        np.concatenate(row_indices),
        float(total_loss / max(seen, 1)),
    )


def main() -> int:
    args = parse_args()
    if not args.confirm_test:
        print(
            "Évaluation du Test interne bloquée : ajoutez explicitement --confirm-test.\n"
            "Le Test interne ne doit être évalué qu'une seule fois, après sélection du "
            "meilleur checkpoint sur Validation."
        )
        return 2
    if config.TEST_EVALUATED_JSON.exists() and not args.overwrite:
        print(
            f"Une évaluation du Test interne existe déjà : {config.TEST_EVALUATED_JSON}\n"
            "Utilisez --overwrite uniquement si vous assumez une réévaluation explicite."
        )
        return 2

    configure_threads(args.num_threads)
    set_seed(args.seed)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PHASE 3 — ÉVALUATION FINALE IMAGE-ONLY SUR LE TEST INTERNE")
    print("=" * 78)

    if not config.CHECKPOINT_BEST.exists():
        print(f"Checkpoint introuvable : {config.CHECKPOINT_BEST}")
        return 2

    data = load_supervised_data(verbose=True)
    class_names = data.class_names
    checkpoint = load_checkpoint(config.CHECKPOINT_BEST)
    checkpoint_classes = list(checkpoint.get("class_names", []))
    if checkpoint_classes and checkpoint_classes != class_names:
        print("Les noms de classes du checkpoint ne correspondent pas au mapping actuel.")
        return 2

    print(
        f"Checkpoint : {config.CHECKPOINT_BEST}\n"
        f"  stage {checkpoint.get('stage')} | époque {checkpoint.get('epoch')} | "
        f"meilleur F1 macro Validation {float(checkpoint.get('best_val_macro_f1', 0.0)):.4f}"
    )

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    eval_transform = build_eval_transform(config.IMAGE_SIZE)
    test_dataset = BirdImageDataset(data.test, data.images, eval_transform)
    test_loader = build_dataloader(
        test_dataset,
        args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    criterion = nn.CrossEntropyLoss()
    true_labels, predicted_labels, probabilities, row_indices, test_loss = _inference(
        model, test_loader, criterion
    )

    metrics = compute_metrics(true_labels, predicted_labels, y_score=probabilities)
    metrics["loss_ce"] = float(test_loss)
    report_frame = classification_report_frame(true_labels, predicted_labels, class_names)
    matrix = confusion_matrix_array(true_labels, predicted_labels, normalize=False)
    matrix_normalized = confusion_matrix_array(true_labels, predicted_labels, normalize=True)
    confused_pairs = top_confused_pairs(matrix, class_names, top_n=30)

    # Prédictions détaillées, au format demandé.
    test_frame = data.test.reset_index(drop=True)
    rows = row_indices.astype(int)
    image_ids = test_frame.loc[rows, "image_id"].to_numpy()
    true_species = [class_names[int(label)] for label in true_labels]
    predicted_species = [class_names[int(label)] for label in predicted_labels]
    confidence = probabilities.max(axis=1)
    true_probability = probabilities[np.arange(len(true_labels)), true_labels]
    true_rank = (probabilities > true_probability[:, None]).sum(axis=1) + 1
    top3 = np.argsort(-probabilities, axis=1)[:, :3]
    top5 = np.argsort(-probabilities, axis=1)[:, :5]
    top3_correct = (top3 == true_labels[:, None]).any(axis=1)
    top5_correct = (top5 == true_labels[:, None]).any(axis=1)

    predictions = pd.DataFrame(
        {
            "image_id": image_ids,
            "true_label": true_labels.astype(int),
            "true_species": true_species,
            "predicted_label": predicted_labels.astype(int),
            "predicted_species": predicted_species,
            "confidence": confidence.astype(float),
            "correct": (predicted_labels == true_labels).astype(bool),
            "top3_correct": top3_correct.astype(bool),
            "top5_correct": top5_correct.astype(bool),
            "true_class_probability": true_probability.astype(float),
            "true_class_rank": true_rank.astype(int),
        }
    )
    predictions.to_csv(config.PREDICTIONS_TEST_CSV, index=False, encoding="utf-8", float_format="%.6f")
    np.save(config.TEST_PROBABILITIES_NPY, probabilities)
    np.save(config.TEST_TRUE_LABELS_NPY, true_labels.astype(np.int64))
    report_frame.to_csv(config.CLASSIFICATION_REPORT_CSV, index=False, encoding="utf-8", float_format="%.6f")

    matrix_frame = pd.DataFrame(matrix.astype(int))
    matrix_frame.insert(0, "true_species", class_names)
    matrix_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    matrix_frame.to_csv(config.CONFUSION_MATRIX_CSV, index=False, encoding="utf-8")

    normalized_frame = pd.DataFrame(matrix_normalized.astype(float))
    normalized_frame.insert(0, "true_species", class_names)
    normalized_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    normalized_frame.to_csv(
        config.CONFUSION_MATRIX_NORMALIZED_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    pd.DataFrame(
        confused_pairs,
        columns=[
            "true_label",
            "true_species",
            "predicted_label",
            "predicted_species",
            "count",
            "true_support",
            "rate_within_species",
        ],
    ).to_csv(
        config.TOP_CONFUSED_CSV, index=False, encoding="utf-8", float_format="%.6f"
    )

    warmup_history = pd.read_csv(config.HISTORY_WARMUP_CSV) if config.HISTORY_WARMUP_CSV.exists() else pd.DataFrame()
    finetune_history = pd.read_csv(config.HISTORY_FINETUNE_CSV) if config.HISTORY_FINETUNE_CSV.exists() else pd.DataFrame()
    validation_best = _validation_best_row(warmup_history, finetune_history)

    table_rows: list[dict[str, Any]] = []
    if validation_best is not None:
        table_rows.append(
            {
                "split": "validation_best",
                "n": int(validation_best.get("val_n", config.EXPECTED_SPLIT_COUNTS["val"])),
                "loss": float(validation_best.get("val_loss", float("nan"))),
                "accuracy": float(validation_best.get("val_accuracy", float("nan"))),
                "precision_macro": float(validation_best.get("val_precision_macro", float("nan"))),
                "recall_macro": float(validation_best.get("val_recall_macro", float("nan"))),
                "f1_macro": float(validation_best.get("val_f1_macro", float("nan"))),
                "f1_weighted": float(validation_best.get("val_f1_weighted", float("nan"))),
                "top3_accuracy": float(validation_best.get("val_top3_accuracy", float("nan"))),
                "top5_accuracy": float(validation_best.get("val_top5_accuracy", float("nan"))),
            }
        )
    table_rows.append(
        {
            "split": "test_internal",
            "n": int(metrics["n"]),
            "loss": float(metrics["loss_ce"]),
            "accuracy": float(metrics["accuracy"]),
            "precision_macro": float(metrics["precision_macro"]),
            "recall_macro": float(metrics["recall_macro"]),
            "f1_macro": float(metrics["f1_macro"]),
            "f1_weighted": float(metrics["f1_weighted"]),
            "top3_accuracy": float(metrics["top3_accuracy"]),
            "top5_accuracy": float(metrics["top5_accuracy"]),
        }
    )
    pd.DataFrame(table_rows).to_csv(
        config.METRICS_TABLE_CSV, index=False, encoding="utf-8", float_format="%.6f"
    )

    metrics_payload = {
        "phase": 3,
        "model": "image_only",
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split": "test_internal",
        "n": int(metrics["n"]),
        "checkpoint": {
            "path": str(config.CHECKPOINT_BEST),
            "stage": checkpoint.get("stage"),
            "epoch": checkpoint.get("epoch"),
            "global_epoch": checkpoint.get("global_epoch"),
            "best_val_macro_f1": float(checkpoint.get("best_val_macro_f1", 0.0)),
        },
        "metrics": metrics,
        "validation_best": validation_best,
        "selection": {
            "metric": "validation_macro_f1",
            "test_used_for_selection": False,
            "test_evaluated_once": True,
        },
        "environment": environment_info(),
    }
    write_json(config.METRICS_JSON, metrics_payload)
    write_json(
        config.TEST_EVALUATED_JSON,
        {
            "evaluated_at": metrics_payload["evaluated_at"],
            "checkpoint": metrics_payload["checkpoint"],
            "metrics": metrics,
            "note": "Évaluation unique du Test interne. Aucune sélection de modèle sur ce split.",
        },
    )

    print("-" * 78)
    print(
        f"Test interne ({metrics['n']} images) | "
        f"Accuracy {metrics['accuracy']:.4f} | Precision macro {metrics['precision_macro']:.4f} | "
        f"Recall macro {metrics['recall_macro']:.4f}"
    )
    print(
        f"F1 macro {metrics['f1_macro']:.4f} | F1 weighted {metrics['f1_weighted']:.4f} | "
        f"Top-3 {metrics['top3_accuracy']:.4f} | Top-5 {metrics['top5_accuracy']:.4f} | "
        f"Loss CE {metrics['loss_ce']:.4f}"
    )
    print(f"Prédictions : {config.PREDICTIONS_TEST_CSV}")
    print(f"Métriques   : {config.METRICS_JSON}")
    print("ÉVALUATION TERMINÉE — Test interne consommé une seule fois.")

    del data, model, probabilities
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
