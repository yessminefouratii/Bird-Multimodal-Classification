"""Entraînement et smoke test des expériences Text-only E1–E4.

Le Test interne n'est jamais utilisé ici. La sélection repose uniquement sur
le F1 macro de Validation. Le smoke test n'écrit aucun checkpoint final.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.svm import LinearSVC
from tqdm import tqdm

from . import config
from .data import (
    CaptionSequenceDataset,
    DenseFeatureDataset,
    IndexDataset,
    load_text_data,
    make_loader,
    stratified_subset_indices,
)
from .metrics import compute_metrics, pseudo_probabilities_from_decision
from .model import (
    build_model,
    caption_dropout_mask,
    model_summary,
)
from .utils import (
    configure_threads,
    count_parameters,
    ensure_directories,
    environment_info,
    format_seconds,
    now_string,
    rss_mb,
    save_checkpoint,
    set_seed,
    write_history_csv,
    write_json,
    available_ram_gb,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement Text-only E1–E4")
    parser.add_argument(
        "--experiment",
        choices=("E1", "E2", "E3", "E4", "all"),
        default="all",
        help="Expérience à entraîner (ou all).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Exécute uniquement le smoke test, sans sauvegarder de checkpoint final.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Autorise l'écrasement des résultats d'une expérience déjà entraînée.",
    )
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def _load_data_for_kind(kind: str, verbose: bool = True):
    return load_text_data(
        load_tfidf=kind in {"linear_svm", "tfidf_mlp"},
        load_glove_mean=kind == "glove_mean_mlp",
        load_token_ids=kind == "textcnn_attention",
        load_embeddings=kind == "textcnn_attention",
        verbose=verbose,
    )


def _grad_stats(model: nn.Module) -> dict[str, float | int]:
    gradients = [
        parameter.grad.detach()
        for parameter in model.parameters()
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


def _torch_metrics_row(prefix: str, metrics: dict[str, Any], loss: float) -> dict[str, Any]:
    row: dict[str, Any] = {f"{prefix}_loss": float(loss)}
    for key, value in metrics.items():
        if key == "loss_ce":
            continue
        row[f"{prefix}_{key}"] = value
    return row


def _decision_scores(model: LinearSVC, matrix) -> np.ndarray:
    decision = model.decision_function(matrix)
    if decision.ndim != 2:
        raise ValueError("decision_function doit renvoyer une matrice 2D.")
    return pseudo_probabilities_from_decision(decision)


def train_linear_svm(
    data,
    cfg: dict[str, Any],
    c_grid: tuple[float, ...],
    *,
    smoke: bool = False,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """E1 : LinearSVC avec recherche de C sur Validation uniquement."""
    if smoke:
        train_indices = stratified_subset_indices(
            data.train.labels, config.SMOKE_TEST_E1_TRAIN_IMAGES, seed=seed
        )
        val_indices = stratified_subset_indices(
            data.val.labels, config.SMOKE_TEST_E1_VAL_IMAGES, seed=seed + 1
        )
    else:
        train_indices = np.arange(data.train.n_images, dtype=np.int64)
        val_indices = np.arange(data.val.n_images, dtype=np.int64)

    x_train = data.train.tfidf[train_indices]
    x_val = data.val.tfidf[val_indices]
    y_train = data.train.labels[train_indices]
    y_val = data.val.labels[val_indices]

    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    started = time.perf_counter()

    for c_value in c_grid:
        fit_started = time.perf_counter()
        model = LinearSVC(
            C=float(c_value),
            dual=bool(cfg.get("dual", True)),
            tol=float(cfg.get("tol", 1e-3)),
            max_iter=int(cfg.get("max_iter", 5000)),
            random_state=int(seed),
            verbose=0,
        )
        model.fit(x_train, y_train)
        fit_seconds = time.perf_counter() - fit_started
        scores = _decision_scores(model, x_val)
        predictions = model.predict(x_val)
        metrics = compute_metrics(y_val, predictions, y_score=scores)
        row = {
            "C": float(c_value),
            "val_f1_macro": float(metrics["f1_macro"]),
            "val_accuracy": float(metrics["accuracy"]),
            "val_precision_macro": float(metrics["precision_macro"]),
            "val_recall_macro": float(metrics["recall_macro"]),
            "val_f1_weighted": float(metrics["f1_weighted"]),
            "val_top3_accuracy": float(metrics["top3_accuracy"]),
            "val_top5_accuracy": float(metrics["top5_accuracy"]),
            "fit_seconds": float(fit_seconds),
        }
        history.append(row)
        if best is None or row["val_f1_macro"] > best["val_f1_macro"] + 1e-12:
            best = {
                **row,
                "model": model,
                "metrics": metrics,
                "decision_shape": tuple(scores.shape),
            }
        print(
            f"  C={c_value:g} | val F1 macro={row['val_f1_macro']:.4f} | "
            f"{format_seconds(fit_seconds)}"
        )

    if best is None:
        raise RuntimeError("Aucun modèle LinearSVC n'a été entraîné.")
    total_seconds = time.perf_counter() - started
    n_parameters = int(best["model"].coef_.size + best["model"].intercept_.size)
    return {
        "best_model": best["model"],
        "best_C": float(best["C"]),
        "best_val_f1_macro": float(best["val_f1_macro"]),
        "best_val_metrics": best["metrics"],
        "decision_shape": best["decision_shape"],
        "history": history,
        "total_seconds": float(total_seconds),
        "n_parameters": n_parameters,
        "train_indices": train_indices,
        "val_indices": val_indices,
    }


def _batch_logits(
    model: nn.Module,
    experiment_key: str,
    batch,
    split_data,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Calcule les logits d'un batch d'entraînement ou d'évaluation."""
    features, labels, rows = batch
    rows = rows.to(torch.int64)
    if experiment_key == "E2":
        dense = torch.from_numpy(
            split_data.tfidf[rows.cpu().numpy()].toarray()
        ).to(torch.float32)
        return model(dense), labels.to(torch.int64), rows
    if experiment_key == "E3":
        return model(features.to(torch.float32)), labels.to(torch.int64), rows
    if experiment_key == "E4":
        tokens = features.to(torch.int64)
        token_mask = tokens != 0
        return model(tokens, token_mask=token_mask), labels.to(torch.int64), rows
    raise ValueError(f"Expérience PyTorch inconnue : {experiment_key}")


def _train_logits(
    model: nn.Module,
    experiment_key: str,
    batch,
    split_data,
    *,
    caption_dropout: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features, labels, rows = batch
    rows = rows.to(torch.int64)
    if experiment_key == "E2":
        dense = torch.from_numpy(
            split_data.tfidf[rows.cpu().numpy()].toarray()
        ).to(torch.float32)
        return model(dense), labels.to(torch.int64), rows
    if experiment_key == "E3":
        return model(features.to(torch.float32)), labels.to(torch.int64), rows
    if experiment_key == "E4":
        tokens = features.to(torch.int64)
        token_mask = tokens != 0
        mask = caption_dropout_mask(
            batch_size=tokens.size(0),
            num_captions=config.NUM_CAPTIONS,
            probability=caption_dropout,
            device=tokens.device,
        )
        return model(tokens, caption_mask=mask, token_mask=token_mask), labels.to(torch.int64), rows
    raise ValueError(f"Expérience PyTorch inconnue : {experiment_key}")


def _evaluate_torch(
    model: nn.Module,
    experiment_key: str,
    loader,
    split_data,
    *,
    max_batches: int | None = None,
    desc: str = "Validation",
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    rows_collected: list[np.ndarray] = []
    total_loss = 0.0
    seen = 0

    with torch.inference_mode():
        for batch_index, batch in enumerate(
            tqdm(loader, desc=desc, ncols=100, leave=False, mininterval=1.0)
        ):
            if max_batches is not None and batch_index >= max_batches:
                break
            logits, labels, rows = _batch_logits(
                model, experiment_key, batch, split_data
            )
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss de validation non finie.")
            probabilities = torch.softmax(logits, dim=1)
            batch_size = int(labels.size(0))
            total_loss += float(loss.item()) * batch_size
            seen += batch_size
            y_true.append(labels.cpu().numpy())
            y_pred.append(probabilities.argmax(dim=1).cpu().numpy())
            scores.append(probabilities.cpu().numpy().astype(np.float32))
            rows_collected.append(rows.cpu().numpy())

    true_array = np.concatenate(y_true)
    pred_array = np.concatenate(y_pred)
    score_array = np.concatenate(scores)
    row_array = np.concatenate(rows_collected)
    metrics = compute_metrics(
        true_array,
        pred_array,
        y_score=score_array,
        loss=float(total_loss / max(seen, 1)),
    )
    return metrics, true_array, pred_array, score_array, row_array, float(total_loss / max(seen, 1))


def _make_datasets(
    experiment_key: str,
    data,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
):
    if experiment_key == "E2":
        train_dataset = IndexDataset(data.train.labels, train_indices)
        val_dataset = IndexDataset(data.val.labels, val_indices)
    elif experiment_key == "E3":
        train_dataset = DenseFeatureDataset(
            data.train.glove_mean, data.train.labels, train_indices
        )
        val_dataset = DenseFeatureDataset(
            data.val.glove_mean, data.val.labels, val_indices
        )
    elif experiment_key == "E4":
        train_dataset = CaptionSequenceDataset(
            data.token_ids,
            data.train.caption_rows,
            data.train.labels,
            train_indices,
        )
        val_dataset = CaptionSequenceDataset(
            data.token_ids,
            data.val.caption_rows,
            data.val.labels,
            val_indices,
        )
    else:
        raise ValueError(f"Expérience PyTorch inconnue : {experiment_key}")
    return train_dataset, val_dataset


def _save_torch_artifacts(
    experiment_key: str,
    exp_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    history: list[dict[str, Any]],
    best_metrics: dict[str, Any],
    best_epoch: int,
    best_val_f1: float,
    class_names: list[str],
    cfg: dict[str, Any],
    counts: dict[str, int],
    total_seconds: float,
) -> None:
    ensure_directories(exp_dir)
    config_payload = {
        "phase": 3,
        "model": "text_only",
        "experiment": experiment_key,
        "display_name": cfg["display_name"],
        "kind": cfg["kind"],
        "config": cfg,
        "common": config.COMMON_TORCH,
        "seed": config.SEED,
        "num_classes": config.NUM_CLASSES,
        "num_captions": config.NUM_CAPTIONS,
        "max_len": config.MAX_LEN,
        "split_counts": config.EXPECTED_SPLIT_COUNTS,
        "test_used_for_selection": False,
        "test_evaluated": False,
        "parameters": counts,
    }
    write_json(exp_dir / "config.json", config_payload)
    (exp_dir / "model_summary.txt").write_text(
        model_summary(model, cfg["display_name"]), encoding="utf-8"
    )
    write_json(
        exp_dir / "metrics_val.json",
        {
            "phase": 3,
            "model": "text_only",
            "experiment": experiment_key,
            "display_name": cfg["display_name"],
            "kind": cfg["kind"],
            "selection_metric": "val_f1_macro",
            "best_val_f1_macro": float(best_val_f1),
            "best_epoch": int(best_epoch),
            "val_metrics": best_metrics,
            "parameters": counts,
            "training_seconds": float(total_seconds),
            "history": history,
            "test_used_for_selection": False,
            "test_evaluated": False,
        },
    )


def train_torch_experiment(
    experiment_key: str,
    data,
    *,
    smoke: bool = False,
    seed: int = config.SEED,
) -> dict[str, Any]:
    cfg = config.EXPERIMENTS[experiment_key]
    set_seed(seed)
    model = build_model(
        experiment_key,
        glove_embeddings=data.embeddings if experiment_key == "E4" else None,
    )
    model.to(torch.device("cpu"))
    counts = count_parameters(model)

    if smoke:
        train_indices = stratified_subset_indices(
            data.train.labels, config.SMOKE_TEST_TORCH_TRAIN_IMAGES, seed=seed
        )
        val_indices = stratified_subset_indices(
            data.val.labels, config.SMOKE_TEST_TORCH_VAL_IMAGES, seed=seed + 1
        )
        epochs = 1
    else:
        train_indices = np.arange(data.train.n_images, dtype=np.int64)
        val_indices = np.arange(data.val.n_images, dtype=np.int64)
        epochs = int(cfg["epochs"])

    train_dataset, val_dataset = _make_datasets(
        experiment_key, data, train_indices, val_indices
    )
    train_loader = make_loader(
        train_dataset,
        int(cfg["batch_size"]),
        shuffle=True,
        seed=seed,
    )
    val_loader = make_loader(
        val_dataset,
        int(cfg.get("eval_batch_size", 64)),
        shuffle=False,
        seed=seed,
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(cfg["lr"]),
        weight_decay=float(config.COMMON_TORCH["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(config.COMMON_TORCH["label_smoothing"])
    )
    grad_clip = float(config.COMMON_TORCH["grad_clip"])
    patience = int(config.COMMON_TORCH["early_stopping_patience"])

    exp_dir = config.experiment_dir(experiment_key)
    if not smoke:
        ensure_directories(exp_dir)
        write_json(
            exp_dir / "config.json",
            {
                "phase": 3,
                "model": "text_only",
                "experiment": experiment_key,
                "display_name": cfg["display_name"],
                "kind": cfg["kind"],
                "config": cfg,
                "common": config.COMMON_TORCH,
                "seed": seed,
                "parameters": counts,
                "test_used_for_selection": False,
            },
        )
        (exp_dir / "model_summary.txt").write_text(
            model_summary(model, cfg["display_name"]), encoding="utf-8"
        )

    history: list[dict[str, Any]] = []
    best_val_f1 = -float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] = {}
    epochs_without_improvement = 0
    started = time.perf_counter()
    grad_stats_last: dict[str, float | int] = {}

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        grad_stats_last = {}
        for batch_index, batch in enumerate(
            tqdm(train_loader, desc=f"{experiment_key} train", ncols=100, leave=False)
        ):
            if smoke and batch_index >= config.SMOKE_TEST_BATCHES:
                break
            optimizer.zero_grad(set_to_none=True)
            logits, labels, _ = _train_logits(
                model,
                experiment_key,
                batch,
                data.train,
                caption_dropout=float(cfg.get("caption_dropout", 0.0)),
            )
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss d'entraînement non finie.")
            loss.backward()
            grad_stats_last = _grad_stats(model)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            optimizer.step()
            batch_size = int(labels.size(0))
            running_loss += float(loss.item()) * batch_size
            seen += batch_size

        train_loss = float(running_loss / max(seen, 1))
        train_seconds = time.perf_counter() - epoch_started

        val_metrics, _, _, _, _, val_loss = _evaluate_torch(
            model,
            experiment_key,
            val_loader,
            data.val,
            max_batches=config.SMOKE_TEST_BATCHES if smoke else None,
        )
        row = {
            "epoch": int(epoch),
            "train_loss": train_loss,
            "train_seconds": float(train_seconds),
            "grad_n_tensors": int(grad_stats_last.get("n_grad_tensors", 0)),
            "grad_sum_abs": float(grad_stats_last.get("sum_abs", 0.0)),
            "grad_max_abs": float(grad_stats_last.get("max_abs", 0.0)),
        }
        row.update(_torch_metrics_row("val", val_metrics, val_loss))
        history.append(row)

        improved = float(val_metrics["f1_macro"]) > best_val_f1 + 1e-12
        if improved:
            best_val_f1 = float(val_metrics["f1_macro"])
            best_epoch = int(epoch)
            best_metrics = dict(val_metrics)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if not smoke:
            write_history_csv(exp_dir / "history.csv", history)
            extra = {
                "experiment": experiment_key,
                "display_name": cfg["display_name"],
                "kind": cfg["kind"],
                "parameters": counts,
                "test_used_for_selection": False,
            }
            save_checkpoint(
                exp_dir / "last.pt",
                model,
                optimizer,
                epoch=epoch,
                stage="train",
                best_val_f1=best_val_f1,
                history=history,
                config=cfg,
                class_names=data.class_names,
                extra=extra,
            )
            if improved:
                save_checkpoint(
                    exp_dir / "best.pt",
                    model,
                    optimizer,
                    epoch=epoch,
                    stage="train",
                    best_val_f1=best_val_f1,
                    history=history,
                    config=cfg,
                    class_names=data.class_names,
                    extra=extra,
                )

        print(
            f"  époque {epoch:02d}/{epochs:02d} | train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | val F1 macro {float(val_metrics['f1_macro']):.4f}"
            + (" *" if improved else "")
            + f" | {format_seconds(train_seconds)}"
        )

        if smoke:
            break
        if epochs_without_improvement >= patience:
            print(f"  Early stopping après {patience} époques sans amélioration.")
            break

    total_seconds = time.perf_counter() - started
    if not smoke:
        _save_torch_artifacts(
            experiment_key,
            exp_dir,
            model,
            optimizer,
            history,
            best_metrics,
            best_epoch,
            best_val_f1,
            data.class_names,
            cfg,
            counts,
            total_seconds,
        )

    return {
        "model": model,
        "history": history,
        "best_val_f1_macro": float(best_val_f1),
        "best_metrics": best_metrics,
        "best_epoch": int(best_epoch),
        "parameters": counts,
        "total_seconds": float(total_seconds),
        "train_indices": train_indices,
        "val_indices": val_indices,
        "grad_stats_last": grad_stats_last,
    }


def run_full_experiment(experiment_key: str, *, overwrite: bool = False) -> dict[str, Any]:
    cfg = config.EXPERIMENTS[experiment_key]
    exp_dir = config.experiment_dir(experiment_key)
    metrics_path = exp_dir / "metrics_val.json"
    if metrics_path.exists() and not overwrite:
        raise FileExistsError(
            f"Résultats déjà présents pour {experiment_key} : {metrics_path}. "
            "Utilisez --overwrite pour recommencer explicitement."
        )

    print("=" * 78)
    print(f"PHASE 3 TEXT-ONLY — EXPÉRIENCE {experiment_key} : {cfg['display_name']}")
    print("=" * 78)
    data = _load_data_for_kind(cfg["kind"], verbose=True)

    if cfg["kind"] == "linear_svm":
        result = train_linear_svm(
            data,
            cfg,
            tuple(cfg["C_GRID"]),
            smoke=False,
            seed=config.SEED,
        )
        ensure_directories(exp_dir)
        joblib.dump(result["best_model"], exp_dir / "model.joblib")
        write_history_csv(exp_dir / "history.csv", result["history"])
        write_json(
            exp_dir / "config.json",
            {
                "phase": 3,
                "model": "text_only",
                "experiment": experiment_key,
                "display_name": cfg["display_name"],
                "kind": cfg["kind"],
                "config": cfg,
                "seed": config.SEED,
                "parameters": {"total": result["n_parameters"]},
                "test_used_for_selection": False,
            },
        )
        (exp_dir / "model_summary.txt").write_text(
            "\n".join(
                [
                    "Modèle : TF-IDF image + LinearSVC",
                    f"Paramètres : {result['n_parameters']:,}",
                    f"Meilleur C : {result['best_C']}",
                    f"Features : {config.TFIDF_VOCAB_SIZE}",
                    f"Classes : {config.NUM_CLASSES}",
                ]
            ),
            encoding="utf-8",
        )
        write_json(
            exp_dir / "metrics_val.json",
            {
                "phase": 3,
                "model": "text_only",
                "experiment": experiment_key,
                "display_name": cfg["display_name"],
                "kind": cfg["kind"],
                "selection_metric": "val_f1_macro",
                "best_val_f1_macro": result["best_val_f1_macro"],
                "best_hyperparameters": {"C": result["best_C"]},
                "val_metrics": result["best_val_metrics"],
                "parameters": {"total": result["n_parameters"]},
                "training_seconds": result["total_seconds"],
                "history": result["history"],
                "test_used_for_selection": False,
                "test_evaluated": False,
            },
        )
        print(
            f"Meilleur C={result['best_C']} | val F1 macro="
            f"{result['best_val_f1_macro']:.4f} | {format_seconds(result['total_seconds'])}"
        )
        return {
            "experiment": experiment_key,
            "best_val_f1_macro": result["best_val_f1_macro"],
            "best_hyperparameters": {"C": result["best_C"]},
            "parameters": {"total": result["n_parameters"]},
            "training_seconds": result["total_seconds"],
        }

    result = train_torch_experiment(
        experiment_key,
        data,
        smoke=False,
        seed=config.SEED,
    )
    print(
        f"Meilleure époque {result['best_epoch']} | val F1 macro="
        f"{result['best_val_f1_macro']:.4f} | {format_seconds(result['total_seconds'])}"
    )
    return {
        "experiment": experiment_key,
        "best_val_f1_macro": result["best_val_f1_macro"],
        "best_epoch": result["best_epoch"],
        "parameters": result["parameters"],
        "training_seconds": result["total_seconds"],
    }


def _smoke_torch(experiment_key: str, data, seed: int) -> tuple[dict[str, Any], dict[str, bool]]:
    cfg = config.EXPERIMENTS[experiment_key]
    set_seed(seed)
    model = build_model(
        experiment_key,
        glove_embeddings=data.embeddings if experiment_key == "E4" else None,
    )
    counts = count_parameters(model)
    train_indices = stratified_subset_indices(
        data.train.labels, config.SMOKE_TEST_TORCH_TRAIN_IMAGES, seed=seed
    )
    val_indices = stratified_subset_indices(
        data.val.labels, config.SMOKE_TEST_TORCH_VAL_IMAGES, seed=seed + 1
    )
    train_dataset, val_dataset = _make_datasets(
        experiment_key, data, train_indices, val_indices
    )
    train_loader = make_loader(
        train_dataset, int(cfg["batch_size"]), shuffle=True, seed=seed
    )
    val_loader = make_loader(
        val_dataset, int(cfg.get("eval_batch_size", 64)), shuffle=False, seed=seed
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(cfg["lr"]),
        weight_decay=float(config.COMMON_TORCH["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(config.COMMON_TORCH["label_smoothing"])
    )

    model.train()
    losses: list[float] = []
    logits_shape: tuple[int, ...] | None = None
    grad_stats: dict[str, float | int] = {}
    memory_before = rss_mb()
    for batch_index, batch in enumerate(train_loader):
        if batch_index >= config.SMOKE_TEST_BATCHES:
            break
        optimizer.zero_grad(set_to_none=True)
        logits, labels, _ = _train_logits(
            model,
            experiment_key,
            batch,
            data.train,
            caption_dropout=float(cfg.get("caption_dropout", 0.0)),
        )
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss de smoke test non finie.")
        loss.backward()
        grad_stats = _grad_stats(model)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            float(config.COMMON_TORCH["grad_clip"]),
        )
        optimizer.step()
        losses.append(float(loss.item()))
        logits_shape = tuple(logits.shape)

    val_metrics, _, _, _, _, val_loss = _evaluate_torch(
        model,
        experiment_key,
        val_loader,
        data.val,
        max_batches=config.SMOKE_TEST_BATCHES,
    )
    memory_after = rss_mb()

    checks = {
        "loss_finite": bool(all(np.isfinite(losses))),
        "logits_shape_150": bool(
            logits_shape is not None
            and logits_shape[0] > 0
            and logits_shape[1] == config.NUM_CLASSES
        ),
        "gradients_present": bool(
            int(grad_stats.get("n_grad_tensors", 0)) > 0
            and float(grad_stats.get("sum_abs", 0.0)) > 0
        ),
        "parameters_finite": bool(_all_parameters_finite(model)),
        "val_metrics_finite": bool(
            np.isfinite(float(val_metrics["f1_macro"]))
            and np.isfinite(float(val_metrics["accuracy"]))
        ),
        "val_logits_150": bool(val_metrics["n"] > 0),
    }
    if experiment_key == "E4":
        embedding_grad = model.encoder.embedding.weight.grad
        checks["embedding_frozen"] = bool(
            not model.encoder.embedding.weight.requires_grad and embedding_grad is None
        )
        checks["pad_row_zero"] = bool(
            torch.allclose(
                model.encoder.embedding.weight[0], torch.zeros(config.GLOVE_DIM)
            )
        )

    result = {
        "display_name": cfg["display_name"],
        "parameters": counts,
        "train_images": int(len(train_indices)),
        "val_images": int(len(val_indices)),
        "batch_size": int(cfg["batch_size"]),
        "losses": losses,
        "logits_shape": list(logits_shape) if logits_shape is not None else None,
        "grad_stats": grad_stats,
        "val_loss": float(val_loss),
        "val_metrics": val_metrics,
        "rss_before_mb": float(memory_before),
        "rss_after_mb": float(memory_after),
    }
    return result, checks


def run_smoke_test(seed: int = config.SEED) -> int:
    print("=" * 78)
    print("PHASE 3 TEXT-ONLY — SMOKE TEST E1–E4")
    print("=" * 78)
    started = time.perf_counter()
    data = load_text_data(
        load_tfidf=True,
        load_glove_mean=True,
        load_token_ids=True,
        load_embeddings=True,
        verbose=True,
    )

    experiments: dict[str, Any] = {}
    checks: dict[str, bool] = {}

    print("\n[E1] TF-IDF + LinearSVC")
    e1 = train_linear_svm(
        data,
        config.EXPERIMENTS["E1"],
        config.SMOKE_TEST_E1_C_GRID,
        smoke=True,
        seed=seed,
    )
    experiments["E1"] = {
        "display_name": config.EXPERIMENTS["E1"]["display_name"],
        "train_images": int(len(e1["train_indices"])),
        "val_images": int(len(e1["val_indices"])),
        "best_C": e1["best_C"],
        "decision_shape": list(e1["decision_shape"]),
        "val_metrics": e1["best_val_metrics"],
        "parameters": {"total": e1["n_parameters"]},
        "fit_seconds": e1["total_seconds"],
    }
    checks["E1_fit"] = bool(e1["best_model"] is not None)
    checks["E1_decision_shape_150"] = bool(e1["decision_shape"][1] == config.NUM_CLASSES)
    checks["E1_val_f1_finite"] = bool(np.isfinite(e1["best_val_f1_macro"]))

    for key in ("E2", "E3", "E4"):
        print(f"\n[{key}] {config.EXPERIMENTS[key]['display_name']}")
        result, key_checks = _smoke_torch(key, data, seed)
        experiments[key] = result
        checks.update({f"{key}_{name}": value for name, value in key_checks.items()})

    elapsed = time.perf_counter() - started
    memory = {
        "rss_mb": rss_mb(),
        "ram_available_gb": available_ram_gb(),
    }
    status = "ok" if all(checks.values()) else "failed"
    payload = {
        "timestamp": now_string(),
        "phase": 3,
        "model": "text_only",
        "status": status,
        "seed": int(seed),
        "environment": environment_info(),
        "data": {
            "split_counts": config.EXPECTED_SPLIT_COUNTS,
            "caption_counts": config.EXPECTED_CAPTION_COUNTS,
        },
        "experiments": experiments,
        "checks": checks,
        "memory": memory,
        "duration_seconds": float(elapsed),
        "note": (
            "Smoke test uniquement : aucun checkpoint final, aucune sélection, "
            "aucune évaluation du Test interne."
        ),
    }
    write_json(config.SMOKE_TEST_JSON, payload)

    print("-" * 78)
    for name, value in checks.items():
        print(f"  {'OK ' if value else 'ÉCHEC'} {name}")
    print(f"Mémoire RSS : {memory['rss_mb']} Mo | RAM libre : {memory['ram_available_gb']} Go")
    print(f"Durée : {format_seconds(elapsed)}")
    if status == "ok":
        print("SMOKE TEST RÉUSSI.")
        print(f"Rapport : {config.SMOKE_TEST_JSON}")
        return 0
    print("SMOKE TEST ÉCHOUÉ.")
    print(f"Rapport : {config.SMOKE_TEST_JSON}")
    return 1


def main() -> int:
    args = parse_args()
    configure_threads(args.num_threads)
    set_seed(args.seed)
    ensure_directories(config.REPORT_DIR)

    if args.smoke_test:
        return run_smoke_test(seed=args.seed)

    keys = config.EXPERIMENT_ORDER if args.experiment == "all" else (args.experiment,)
    summaries: list[dict[str, Any]] = []
    for key in keys:
        summary = run_full_experiment(key, overwrite=args.overwrite)
        summaries.append(summary)
        gc.collect()
    write_json(
        config.TRAINING_SUMMARY_JSON,
        {
            "timestamp": now_string(),
            "experiments": summaries,
            "test_used_for_selection": False,
        },
    )
    print("-" * 78)
    print("Entraînements terminés. Le Test interne n'a pas été utilisé.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
