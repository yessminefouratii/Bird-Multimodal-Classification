"""Entraînement du modèle Image-only : warm-up puis fine-tuning.

Usage :
    python -m src.phase3.train_image_only --smoke-test
    python -m src.phase3.train_image_only --stage all
    python -m src.phase3.train_image_only --stage all --resume

Le Test interne n'est jamais utilisé ici. La sélection du checkpoint repose
exclusivement sur le Macro F1 de Validation.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.transforms import build_eval_transform, build_train_transform

from . import config
from .data import (
    BirdImageDataset,
    build_dataloader,
    load_supervised_data,
    subset_dataset,
)
from .metrics import compute_metrics
from .model import (
    build_model,
    build_optimizer,
    configure_stage,
    model_summary,
    parameter_counts,
)
from .utils import (
    configure_threads,
    ensure_directories,
    environment_info,
    format_seconds,
    read_history_csv,
    save_checkpoint,
    set_seed,
    write_history_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement Image-only Phase 3")
    parser.add_argument("--stage", choices=("warmup", "finetune", "all"), default="all")
    parser.add_argument("--smoke-test", action="store_true", help="Test court sur quelques batches")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--warmup-epochs", type=int, default=config.WARMUP_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    parser.add_argument("--warmup-lr", type=float, default=config.WARMUP_LR)
    parser.add_argument("--backbone-lr", type=float, default=config.BACKBONE_LR)
    parser.add_argument("--head-lr", type=float, default=config.HEAD_LR)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--resume", action="store_true", help="Reprend depuis last.pt")
    parser.add_argument("--overwrite", action="store_true", help="Efface les artefacts d'entraînement existants")
    return parser.parse_args()


def _history_records(path: Path) -> list[dict[str, Any]]:
    frame = read_history_csv(path)
    if frame.empty:
        return []
    rows: list[dict[str, Any]] = []
    for raw in frame.to_dict(orient="records"):
        row: dict[str, Any] = {}
        for key, value in raw.items():
            if isinstance(value, (np.floating, float)):
                row[key] = float(value)
            elif isinstance(value, (np.integer, int)):
                row[key] = int(value)
            else:
                row[key] = value
        rows.append(row)
    return rows


def _best_f1(history: list[dict[str, Any]]) -> float:
    if not history:
        return 0.0
    return max(float(row.get("val_f1_macro", 0.0)) for row in history)


def _patience_state(history: list[dict[str, Any]]) -> tuple[float, int]:
    best = 0.0
    patience = 0
    for row in history:
        current = float(row.get("val_f1_macro", 0.0))
        if current > best:
            best = current
            patience = 0
        else:
            patience += 1
    return best, patience


def _learning_rate(optimizer: torch.optim.Optimizer, name: str) -> float:
    for group in optimizer.param_groups:
        if group.get("name") == name:
            return float(group["lr"])
    return 0.0


def _make_config_payload(
    args: argparse.Namespace,
    data,
    class_names: list[str],
    model: nn.Module,
) -> dict[str, Any]:
    return {
        "phase": 3,
        "model": "image_only",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": int(args.seed),
        "image_size": config.IMAGE_SIZE,
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(args.eval_batch_size),
        "num_workers": config.NUM_WORKERS,
        "num_threads": int(args.num_threads),
        "num_classes": config.NUM_CLASSES,
        "class_names": class_names,
        "splits": {
            "train": int(len(data.train)),
            "val": int(len(data.val)),
            "test": int(len(data.test)),
        },
        "tensor": {
            "file": config.TRAIN_VAL_TENSOR.name,
            "shape": list(data.images.shape),
            "dtype": str(data.images.dtype),
        },
        "architecture": {
            "backbone": "MobileNetV3-Small",
            "pretrained_weights": "IMAGENET1K_V1",
            "gap_dimension": 576,
            "head": "Dropout(0.2) -> Linear(576,512) -> Hardswish -> Dropout(0.3) -> Linear(512,150)",
            "total_parameters": parameter_counts(model)["total"],
        },
        "warmup": {
            "epochs": int(args.warmup_epochs),
            "optimizer": "AdamW",
            "learning_rate": float(args.warmup_lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": config.LABEL_SMOOTHING,
            "backbone": "gelé",
        },
        "finetune": {
            "epochs_max": int(args.finetune_epochs),
            "optimizer": "AdamW",
            "backbone_learning_rate": float(args.backbone_lr),
            "head_learning_rate": float(args.head_lr),
            "weight_decay": float(args.weight_decay),
            "label_smoothing": config.LABEL_SMOOTHING,
            "unfrozen_feature_indices": list(config.UNFREEZE_FEATURE_INDICES),
            "features_12_frozen": True,
            "early_stopping_patience": int(args.patience),
        },
        "selection": {
            "metric": "validation_macro_f1",
            "test_used_for_selection": False,
            "test_evaluated_once": True,
        },
        "environment": environment_info(),
    }


def _write_model_summary_file(model: nn.Module, class_names: list[str], config_payload: dict[str, Any]) -> None:
    configure_stage(model, "warmup")
    warmup_counts = parameter_counts(model)
    configure_stage(model, "finetune")
    finetune_counts = parameter_counts(model)
    text = model_summary(model, class_names)
    text += (
        f"Paramètres entraînables — warm-up    : {warmup_counts['trainable']:,}\n"
        f"Paramètres entraînables — fine-tuning: {finetune_counts['trainable']:,}\n"
        f"Graine : {config_payload['seed']} | batch : {config_payload['batch_size']} | "
        f"threads : {config_payload['num_threads']}\n"
    )
    config.MODEL_SUMMARY_TXT.parent.mkdir(parents=True, exist_ok=True)
    config.MODEL_SUMMARY_TXT.write_text(text, encoding="utf-8")


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epoch: int,
    total_epochs: int,
    global_epoch: int,
    stage: str,
) -> dict[str, Any]:
    model.train()
    started = time.perf_counter()
    running_loss = 0.0
    seen = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []

    progress = tqdm(
        loader,
        desc=f"[{stage}] époque {epoch:02d}/{total_epochs:02d}",
        ncols=110,
        leave=False,
        mininterval=1.0,
    )
    for images, labels, _ in progress:
        images = images.to(torch.device("cpu"), non_blocking=False)
        labels = labels.to(torch.device("cpu"), non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss non finie à l'époque {epoch}, stage {stage}.")
        loss.backward()
        optimizer.step()

        batch_size = int(labels.size(0))
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
        predictions = logits.argmax(dim=1)
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(predictions.detach().cpu().numpy())
        progress.set_postfix(
            loss=f"{float(loss.item()):.3f}",
            acc=f"{float((predictions == labels).float().mean().item()):.3f}",
        )
    progress.close()

    true_array = np.concatenate(y_true)
    pred_array = np.concatenate(y_pred)
    metrics = compute_metrics(true_array, pred_array)
    metrics["loss"] = float(running_loss / max(seen, 1))
    metrics["seconds"] = float(time.perf_counter() - started)
    return metrics


@torch.inference_mode()
def evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    collect_scores: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    model.eval()
    started = time.perf_counter()
    running_loss = 0.0
    seen = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []

    for images, labels, rows in tqdm(
        loader,
        desc="Validation",
        ncols=110,
        leave=False,
        mininterval=1.0,
    ):
        images = images.to(torch.device("cpu"), non_blocking=False)
        labels = labels.to(torch.device("cpu"), non_blocking=False)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss de validation non finie.")
        batch_size = int(labels.size(0))
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
        probabilities = torch.softmax(logits, dim=1)
        y_true.append(labels.cpu().numpy())
        y_pred.append(probabilities.argmax(dim=1).cpu().numpy())
        row_indices.append(rows.cpu().numpy())
        if collect_scores:
            scores.append(probabilities.cpu().numpy().astype(np.float32))

    true_array = np.concatenate(y_true)
    pred_array = np.concatenate(y_pred)
    score_array = np.concatenate(scores) if collect_scores else None
    metrics = compute_metrics(true_array, pred_array, y_score=score_array)
    metrics["loss"] = float(running_loss / max(seen, 1))
    metrics["seconds"] = float(time.perf_counter() - started)
    return (
        metrics,
        true_array,
        pred_array,
        score_array,
        np.concatenate(row_indices),
    )


def _checkpoint_extra(global_epoch: int, stage_epoch: int, global_best: float, val_f1: float) -> dict[str, Any]:
    return {
        "global_epoch": int(global_epoch),
        "epoch_stage": int(stage_epoch),
        "global_best_val_macro_f1": float(global_best),
        "val_f1_macro": float(val_f1),
    }


def run_warmup(
    model: nn.Module,
    train_dataset: BirdImageDataset,
    val_dataset: BirdImageDataset,
    class_names: list[str],
    config_payload: dict[str, Any],
    args: argparse.Namespace,
    history: list[dict[str, Any]],
    start_epoch: int,
    optimizer_state: dict[str, Any] | None,
    global_best: float,
) -> tuple[list[dict[str, Any]], float, float]:
    configure_stage(model, "warmup")
    optimizer = build_optimizer(
        model,
        backbone_lr=0.0,
        head_lr=args.warmup_lr,
        weight_decay=args.weight_decay,
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    val_loader = build_dataloader(val_dataset, args.eval_batch_size, shuffle=False, seed=args.seed)
    best_warmup = _best_f1(history)
    print(
        f"\n=== WARM-UP === backbone gelé | {args.warmup_epochs} époques | "
        f"lr tête {args.warmup_lr:g} | AdamW | label smoothing {config.LABEL_SMOOTHING:g}"
    )

    for epoch in range(start_epoch, args.warmup_epochs + 1):
        train_loader = build_dataloader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            seed=args.seed + epoch,
        )
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch,
            args.warmup_epochs,
            epoch,
            "warmup",
        )
        val_metrics, _, _, _, _ = evaluate_loader(model, val_loader, criterion, collect_scores=True)
        val_f1 = float(val_metrics["f1_macro"])
        row = {
            "stage": "warmup",
            "epoch": int(epoch),
            "global_epoch": int(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "train_f1_macro": float(train_metrics["f1_macro"]),
            "train_f1_weighted": float(train_metrics["f1_weighted"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision_macro": float(val_metrics["precision_macro"]),
            "val_recall_macro": float(val_metrics["recall_macro"]),
            "val_f1_macro": val_f1,
            "val_f1_weighted": float(val_metrics["f1_weighted"]),
            "val_top3_accuracy": float(val_metrics["top3_accuracy"]),
            "val_top5_accuracy": float(val_metrics["top5_accuracy"]),
            "lr_backbone": _learning_rate(optimizer, "backbone"),
            "lr_head": _learning_rate(optimizer, "head"),
            "epoch_seconds": float(train_metrics["seconds"] + val_metrics["seconds"]),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        history.append(row)

        if val_f1 > best_warmup:
            best_warmup = val_f1
            save_checkpoint(
                config.CHECKPOINT_WARMUP,
                model,
                optimizer,
                epoch,
                "warmup",
                best_warmup,
                history,
                config_payload,
                class_names,
                extra=_checkpoint_extra(epoch, epoch, global_best, val_f1),
            )
        if val_f1 > global_best:
            global_best = val_f1
            save_checkpoint(
                config.CHECKPOINT_BEST,
                model,
                optimizer,
                epoch,
                "warmup",
                global_best,
                history,
                config_payload,
                class_names,
                extra=_checkpoint_extra(epoch, epoch, global_best, val_f1),
            )
        save_checkpoint(
            config.CHECKPOINT_LAST,
            model,
            optimizer,
            epoch,
            "warmup",
            global_best,
            history,
            config_payload,
            class_names,
            extra=_checkpoint_extra(epoch, epoch, global_best, val_f1),
        )
        write_history_csv(config.HISTORY_WARMUP_CSV, history)
        _print_epoch_row(row)
        gc.collect()

    print(
        f"Warm-up terminé | meilleur F1 macro validation : {best_warmup:.4f} | "
        f"meilleur global : {global_best:.4f}"
    )
    return history, global_best, best_warmup


def run_finetune(
    model: nn.Module,
    train_dataset: BirdImageDataset,
    val_dataset: BirdImageDataset,
    class_names: list[str],
    config_payload: dict[str, Any],
    args: argparse.Namespace,
    history: list[dict[str, Any]],
    warmup_history: list[dict[str, Any]],
    start_epoch: int,
    optimizer_state: dict[str, Any] | None,
    global_best: float,
) -> tuple[list[dict[str, Any]], float, float, int]:
    configure_stage(model, "finetune")
    optimizer = build_optimizer(
        model,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    val_loader = build_dataloader(val_dataset, args.eval_batch_size, shuffle=False, seed=args.seed)
    stage_best, patience = _patience_state(history)
    print(
        f"\n=== FINE-TUNING === blocs {list(config.UNFREEZE_FEATURE_INDICES)} dégelés | "
        f"features[12] gelé | backbone lr {args.backbone_lr:g} | tête lr {args.head_lr:g} | "
        f"{args.finetune_epochs} époques max | patience {args.patience}"
    )
    if patience >= args.patience:
        print("Early stopping déjà atteint dans l'historique ; aucune époque supplémentaire.")
        return history, global_best, stage_best, int(start_epoch - 1)

    stopped_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.finetune_epochs + 1):
        global_epoch = len(warmup_history) + epoch
        train_loader = build_dataloader(
            train_dataset,
            args.batch_size,
            shuffle=True,
            seed=args.seed + 1000 + epoch,
        )
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            epoch,
            args.finetune_epochs,
            global_epoch,
            "finetune",
        )
        val_metrics, _, _, _, _ = evaluate_loader(model, val_loader, criterion, collect_scores=True)
        val_f1 = float(val_metrics["f1_macro"])
        row = {
            "stage": "finetune",
            "epoch": int(epoch),
            "global_epoch": int(global_epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "train_f1_macro": float(train_metrics["f1_macro"]),
            "train_f1_weighted": float(train_metrics["f1_weighted"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_precision_macro": float(val_metrics["precision_macro"]),
            "val_recall_macro": float(val_metrics["recall_macro"]),
            "val_f1_macro": val_f1,
            "val_f1_weighted": float(val_metrics["f1_weighted"]),
            "val_top3_accuracy": float(val_metrics["top3_accuracy"]),
            "val_top5_accuracy": float(val_metrics["top5_accuracy"]),
            "lr_backbone": _learning_rate(optimizer, "backbone"),
            "lr_head": _learning_rate(optimizer, "head"),
            "epoch_seconds": float(train_metrics["seconds"] + val_metrics["seconds"]),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        history.append(row)
        stopped_epoch = epoch

        if val_f1 > stage_best:
            stage_best = val_f1
            patience = 0
            save_checkpoint(
                config.CHECKPOINT_FINETUNE,
                model,
                optimizer,
                epoch,
                "finetune",
                stage_best,
                history,
                config_payload,
                class_names,
                extra=_checkpoint_extra(global_epoch, epoch, global_best, val_f1),
            )
        else:
            patience += 1

        if val_f1 > global_best:
            global_best = val_f1
            save_checkpoint(
                config.CHECKPOINT_BEST,
                model,
                optimizer,
                epoch,
                "finetune",
                global_best,
                history,
                config_payload,
                class_names,
                extra=_checkpoint_extra(global_epoch, epoch, global_best, val_f1),
            )

        save_checkpoint(
            config.CHECKPOINT_LAST,
            model,
            optimizer,
            epoch,
            "finetune",
            global_best,
            history,
            config_payload,
            class_names,
            extra=_checkpoint_extra(global_epoch, epoch, global_best, val_f1),
        )
        write_history_csv(config.HISTORY_FINETUNE_CSV, history)
        _print_epoch_row(row)
        gc.collect()

        if patience >= args.patience:
            print(
                f"Early stopping à l'époque {epoch} : aucun gain de F1 macro validation "
                f"depuis {patience} époques."
            )
            break

    print(
        f"Fine-tuning terminé | meilleur F1 macro validation (fine-tuning) : {stage_best:.4f} | "
        f"meilleur global : {global_best:.4f} | dernière époque : {stopped_epoch}"
    )
    return history, global_best, stage_best, stopped_epoch


def _print_epoch_row(row: dict[str, Any]) -> None:
    print(
        f"[{row['stage']:<8}] époque {row['epoch']:02d} (globale {row['global_epoch']:02d}) | "
        f"train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} F1 {row['train_f1_macro']:.4f} | "
        f"val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f} "
        f"F1 {row['val_f1_macro']:.4f} top3 {row['val_top3_accuracy']:.4f} | "
        f"{format_seconds(row['epoch_seconds'])}"
    )


def _grad_stats(module: nn.Module) -> dict[str, float | int]:
    gradients = [
        parameter.grad.detach()
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    if not gradients:
        return {"n_grad_tensors": 0, "sum_abs": 0.0, "max_abs": 0.0}
    return {
        "n_grad_tensors": int(len(gradients)),
        "sum_abs": float(sum(float(gradient.abs().sum()) for gradient in gradients)),
        "max_abs": float(max(float(gradient.abs().max()) for gradient in gradients)),
    }


def _all_parameters_finite(model: nn.Module) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())


def _run_smoke_batches(model, loader, optimizer, criterion, max_batches: int) -> dict[str, Any]:
    model.train()
    losses: list[float] = []
    logits_shape: list[int] | None = None
    for batch_index, (images, labels, _) in enumerate(loader):
        if batch_index >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        logits_shape = list(logits.shape)
    if not losses:
        raise RuntimeError("Aucun batch de smoke test exécuté.")
    if logits_shape is None or logits_shape[1] != config.NUM_CLASSES:
        raise ValueError(f"Logits {logits_shape} au lieu de (B, {config.NUM_CLASSES}).")
    return {
        "losses": losses,
        "logits_shape": logits_shape,
        "loss_finite": all(np.isfinite(value) for value in losses),
    }


def run_smoke_test(model: nn.Module, data, args: argparse.Namespace) -> int:
    print("\n=== SMOKE TEST ===")
    train_transform = build_train_transform(config.IMAGE_SIZE)
    eval_transform = build_eval_transform(config.IMAGE_SIZE)
    train_dataset = BirdImageDataset(data.train, data.images, train_transform)
    val_dataset = BirdImageDataset(data.val, data.images, eval_transform)
    train_subset = subset_dataset(train_dataset, count=max(2 * args.batch_size, 32), seed=args.seed)
    val_subset = subset_dataset(val_dataset, count=args.eval_batch_size, seed=args.seed + 1)
    train_loader = build_dataloader(train_subset, args.batch_size, shuffle=False, seed=args.seed)
    val_loader = build_dataloader(val_subset, args.eval_batch_size, shuffle=False, seed=args.seed + 2)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)

    checks: dict[str, bool] = {}
    report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "batch_size": int(args.batch_size),
        "num_workers": config.NUM_WORKERS,
        "environment": environment_info(),
    }

    print("Warm-up : 2 batches train + 1 batch validation…")
    configure_stage(model, "warmup")
    optimizer = build_optimizer(model, 0.0, args.warmup_lr, args.weight_decay)
    warmup_train = _run_smoke_batches(model, train_loader, optimizer, criterion, max_batches=2)
    head_stats = _grad_stats(model.classifier)
    backbone_stats = _grad_stats(model.features)
    val_metrics, _, _, _, _ = evaluate_loader(model, val_loader, criterion, collect_scores=True)
    model.eval()
    with torch.inference_mode():
        val_images, val_labels, _ = next(iter(val_loader))
        val_logits = model(val_images)
    checks["warmup_loss_finite"] = bool(warmup_train["loss_finite"])
    checks["warmup_logits_150"] = bool(warmup_train["logits_shape"] and warmup_train["logits_shape"][1] == config.NUM_CLASSES)
    checks["warmup_head_gradients"] = head_stats["n_grad_tensors"] > 0 and head_stats["sum_abs"] > 0
    checks["warmup_backbone_frozen"] = backbone_stats["n_grad_tensors"] == 0
    checks["warmup_val_logits_150"] = bool(val_logits.shape[1] == config.NUM_CLASSES)
    checks["warmup_val_metrics_finite"] = bool(np.isfinite(val_metrics["f1_macro"]) and np.isfinite(val_metrics["loss"]))
    report["warmup"] = {
        "train": warmup_train,
        "head_gradients": head_stats,
        "backbone_gradients": backbone_stats,
        "val_logits_shape": list(val_logits.shape),
        "val_loss": float(val_metrics["loss"]),
        "val_f1_macro": float(val_metrics["f1_macro"]),
    }

    print("Fine-tuning : 2 batches train + 1 batch validation…")
    configure_stage(model, "finetune")
    optimizer = build_optimizer(model, args.backbone_lr, args.head_lr, args.weight_decay)
    model.zero_grad(set_to_none=True)
    finetune_train = _run_smoke_batches(model, train_loader, optimizer, criterion, max_batches=2)
    head_stats = _grad_stats(model.classifier)
    block_stats = {
        index: _grad_stats(block) for index, block in enumerate(model.features)
    }
    val_metrics, _, _, _, _ = evaluate_loader(model, val_loader, criterion, collect_scores=True)
    model.eval()
    with torch.inference_mode():
        val_images, val_labels, _ = next(iter(val_loader))
        val_logits = model(val_images)
    checks["finetune_loss_finite"] = bool(finetune_train["loss_finite"])
    checks["finetune_logits_150"] = bool(finetune_train["logits_shape"] and finetune_train["logits_shape"][1] == config.NUM_CLASSES)
    checks["finetune_head_gradients"] = head_stats["n_grad_tensors"] > 0 and head_stats["sum_abs"] > 0
    checks["finetune_features_10_gradients"] = bool(block_stats[10]["sum_abs"] > 0)
    checks["finetune_features_11_gradients"] = bool(block_stats[11]["sum_abs"] > 0)
    checks["finetune_features_12_frozen"] = block_stats[12]["n_grad_tensors"] == 0
    checks["finetune_other_blocks_frozen"] = all(
        block_stats[index]["n_grad_tensors"] == 0
        for index in range(len(model.features))
        if index not in config.UNFREEZE_FEATURE_INDICES
    )
    checks["finetune_val_logits_150"] = bool(val_logits.shape[1] == config.NUM_CLASSES)
    checks["finetune_val_metrics_finite"] = bool(np.isfinite(val_metrics["f1_macro"]) and np.isfinite(val_metrics["loss"]))
    checks["parameters_finite"] = _all_parameters_finite(model)
    report["finetune"] = {
        "train": finetune_train,
        "head_gradients": head_stats,
        "block_gradients": {str(index): stats for index, stats in block_stats.items()},
        "val_logits_shape": list(val_logits.shape),
        "val_loss": float(val_metrics["loss"]),
        "val_f1_macro": float(val_metrics["f1_macro"]),
    }

    try:
        import psutil

        report["memory"] = {
            "rss_mb": round(psutil.Process().memory_info().rss / 1e6, 1),
            "ram_available_gb": round(psutil.virtual_memory().available / 1e9, 2),
        }
    except Exception:
        pass

    report["checks"] = checks
    report["status"] = "ok" if all(checks.values()) else "failed"
    write_json(config.SMOKE_TEST_JSON, report)

    print("-" * 78)
    for name, passed in checks.items():
        print(f"[{'OK' if passed else 'FAIL'}] {name}")
    print(f"Rapport smoke test : {config.SMOKE_TEST_JSON}")
    if report["status"] != "ok":
        print("SMOKE TEST ÉCHOUÉ — entraînement bloqué.")
        return 1
    print("SMOKE TEST RÉUSSI — prêt pour l'entraînement complet.")
    return 0


def _remove_training_artifacts() -> None:
    for path in (
        config.CHECKPOINT_WARMUP,
        config.CHECKPOINT_FINETUNE,
        config.CHECKPOINT_BEST,
        config.CHECKPOINT_LAST,
        config.HISTORY_WARMUP_CSV,
        config.HISTORY_FINETUNE_CSV,
    ):
        if Path(path).exists():
            Path(path).unlink()


def _load_checkpoint_metadata(path: Path) -> dict[str, Any] | None:
    if not Path(path).exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def main() -> int:
    args = parse_args()
    configure_threads(args.num_threads)
    set_seed(args.seed)
    ensure_directories(config.MODEL_DIR, config.REPORT_DIR, config.FIGURE_DIR)

    print("=" * 78)
    print("PHASE 3 — ENTRAÎNEMENT IMAGE-ONLY (MobileNetV3-Small, 150 classes)")
    print("=" * 78)
    print(
        f"Seed {args.seed} | batch {args.batch_size} | eval batch {args.eval_batch_size} | "
        f"workers {config.NUM_WORKERS} | threads {args.num_threads} | device CPU"
    )

    data = load_supervised_data(verbose=True)
    class_names = data.class_names
    model = build_model(pretrained=True)
    print(
        f"Train {len(data.train)} | Val {len(data.val)} | Test interne {len(data.test)} | "
        f"classes {len(class_names)}"
    )

    if args.smoke_test:
        return run_smoke_test(model, data, args)

    artifacts_exist = any(
        Path(path).exists()
        for path in (
            config.CHECKPOINT_BEST,
            config.CHECKPOINT_LAST,
            config.CHECKPOINT_WARMUP,
            config.CHECKPOINT_FINETUNE,
            config.HISTORY_WARMUP_CSV,
            config.HISTORY_FINETUNE_CSV,
        )
    )
    if artifacts_exist and not args.resume and not args.overwrite:
        print(
            "Des artefacts d'entraînement existent déjà. Utilisez --resume pour reprendre "
            "ou --overwrite pour repartir de zéro."
        )
        return 2
    if args.overwrite:
        _remove_training_artifacts()
        print("Artefacts d'entraînement précédents supprimés (--overwrite).")

    config_payload = _make_config_payload(args, data, class_names, model)
    write_json(config.CONFIG_JSON, config_payload)
    _write_model_summary_file(model, class_names, config_payload)

    train_transform = build_train_transform(config.IMAGE_SIZE)
    eval_transform = build_eval_transform(config.IMAGE_SIZE)
    train_dataset = BirdImageDataset(data.train, data.images, train_transform)
    val_dataset = BirdImageDataset(data.val, data.images, eval_transform)

    last_checkpoint = None
    if args.resume and config.CHECKPOINT_LAST.exists():
        last_checkpoint = _load_checkpoint_metadata(config.CHECKPOINT_LAST)
        print(
            f"Reprise depuis last.pt : stage {last_checkpoint['stage']}, "
            f"époque {last_checkpoint['epoch']}"
        )

    warmup_history = _history_records(config.HISTORY_WARMUP_CSV) if args.resume else []
    finetune_history = _history_records(config.HISTORY_FINETUNE_CSV) if args.resume else []
    global_best = 0.0
    best_metadata = _load_checkpoint_metadata(config.CHECKPOINT_BEST)
    if best_metadata is not None:
        global_best = max(global_best, float(best_metadata.get("best_val_macro_f1", 0.0)))
    global_best = max(global_best, _best_f1(warmup_history), _best_f1(finetune_history))

    if args.stage == "warmup" and last_checkpoint is not None and last_checkpoint["stage"] == "finetune":
        print("Impossible de relancer uniquement le warm-up après un fine-tuning.")
        return 2

    warmup_done = False
    if args.stage in ("all", "warmup"):
        resume_warmup = (
            args.resume
            and last_checkpoint is not None
            and last_checkpoint["stage"] == "warmup"
            and int(last_checkpoint["epoch"]) < args.warmup_epochs
        )
        if resume_warmup:
            model.load_state_dict(last_checkpoint["model_state"])
            warmup_history = list(last_checkpoint.get("history", warmup_history))
            global_best = max(global_best, float(last_checkpoint.get("best_val_macro_f1", 0.0)))
            optimizer_state = last_checkpoint.get("optimizer_state")
            start_epoch = int(last_checkpoint["epoch"]) + 1
            print(f"Warm-up repris à l'époque {start_epoch}.")
        elif (
            args.resume
            and last_checkpoint is not None
            and last_checkpoint["stage"] == "warmup"
            and int(last_checkpoint["epoch"]) >= args.warmup_epochs
        ):
            warmup_done = True
            warmup_history = list(last_checkpoint.get("history", warmup_history))
            global_best = max(global_best, float(last_checkpoint.get("best_val_macro_f1", 0.0)))
            print("Warm-up déjà terminé (checkpoint final de warm-up détecté).")
        elif args.resume and last_checkpoint is not None and last_checkpoint["stage"] == "finetune":
            warmup_done = True
            if not warmup_history:
                warmup_history = _history_records(config.HISTORY_WARMUP_CSV)
            print("Warm-up déjà terminé (checkpoint de fine-tuning détecté).")
        else:
            warmup_history = []
            start_epoch = 1
            optimizer_state = None
            print("Warm-up depuis le début.")

        if not warmup_done:
            warmup_history, global_best, _ = run_warmup(
                model,
                train_dataset,
                val_dataset,
                class_names,
                config_payload,
                args,
                warmup_history,
                start_epoch,
                optimizer_state,
                global_best,
            )
            write_history_csv(config.HISTORY_WARMUP_CSV, warmup_history)

    if args.stage in ("all", "finetune"):
        resume_finetune = (
            args.resume
            and last_checkpoint is not None
            and last_checkpoint["stage"] == "finetune"
        )
        if resume_finetune:
            model.load_state_dict(last_checkpoint["model_state"])
            finetune_history = list(last_checkpoint.get("history", finetune_history))
            global_best = max(global_best, float(last_checkpoint.get("best_val_macro_f1", 0.0)))
            optimizer_state = last_checkpoint.get("optimizer_state")
            start_epoch = int(last_checkpoint["epoch"]) + 1
            if not warmup_history:
                warmup_history = _history_records(config.HISTORY_WARMUP_CSV)
            print(f"Fine-tuning repris à l'époque {start_epoch}.")
        else:
            if not config.CHECKPOINT_WARMUP.exists():
                print(
                    "warmup_best.pt est absent : lancez d'abord le warm-up "
                    "ou utilisez --stage all."
                )
                return 2
            warmup_checkpoint = _load_checkpoint_metadata(config.CHECKPOINT_WARMUP)
            if warmup_checkpoint is None:
                print("Impossible de lire warmup_best.pt.")
                return 2
            model.load_state_dict(warmup_checkpoint["model_state"])
            if not warmup_history:
                warmup_history = list(warmup_checkpoint.get("history", []))
            global_best = max(global_best, float(warmup_checkpoint.get("best_val_macro_f1", 0.0)))
            if not config.CHECKPOINT_BEST.exists():
                save_checkpoint(
                    config.CHECKPOINT_BEST,
                    model,
                    None,
                    int(warmup_checkpoint.get("epoch", 0)),
                    "warmup",
                    global_best,
                    warmup_history,
                    config_payload,
                    class_names,
                    extra={
                        "global_epoch": int(warmup_checkpoint.get("epoch", 0)),
                        "epoch_stage": int(warmup_checkpoint.get("epoch", 0)),
                        "global_best_val_macro_f1": float(global_best),
                    },
                )
            finetune_history = []
            optimizer_state = None
            start_epoch = 1
            print("Fine-tuning depuis warmup_best.pt.")

        finetune_history, global_best, stage_best, stopped_epoch = run_finetune(
            model,
            train_dataset,
            val_dataset,
            class_names,
            config_payload,
            args,
            finetune_history,
            warmup_history,
            start_epoch,
            optimizer_state,
            global_best,
        )
        write_history_csv(config.HISTORY_FINETUNE_CSV, finetune_history)

    summary = {
        "status": "ok",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage": args.stage,
        "global_best_val_macro_f1": float(global_best),
        "best_checkpoint_stage": (
            _load_checkpoint_metadata(config.CHECKPOINT_BEST) or {}
        ).get("stage"),
        "best_checkpoint_epoch": (
            _load_checkpoint_metadata(config.CHECKPOINT_BEST) or {}
        ).get("epoch"),
        "warmup_epochs_completed": len(warmup_history),
        "finetune_epochs_completed": len(finetune_history),
        "checkpoints": {
            "best": str(config.CHECKPOINT_BEST),
            "last": str(config.CHECKPOINT_LAST),
            "warmup_best": str(config.CHECKPOINT_WARMUP),
            "finetune_best": str(config.CHECKPOINT_FINETUNE),
        },
        "histories": {
            "warmup": str(config.HISTORY_WARMUP_CSV),
            "finetune": str(config.HISTORY_FINETUNE_CSV),
        },
        "test_evaluated": False,
        "note": "Le Test interne n'est pas évalué par ce script. Utilisez evaluate_image_only.py --confirm-test.",
    }
    write_json(config.TRAINING_SUMMARY_JSON, summary)

    print("\n" + "=" * 78)
    print(f"ENTRAÎNEMENT TERMINÉ | meilleur F1 macro Validation : {global_best:.4f}")
    print(f"Meilleur checkpoint : {config.CHECKPOINT_BEST}")
    print(f"Historiques        : {config.HISTORY_WARMUP_CSV} | {config.HISTORY_FINETUNE_CSV}")
    print("Le Test interne n'a pas été utilisé. Évaluation finale :")
    print("  python -m src.phase3.evaluate_image_only --confirm-test")
    print("=" * 78)
    del data, model
    gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
