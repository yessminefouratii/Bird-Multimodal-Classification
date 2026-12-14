"""Modeles de fusion et boucle d'entrainement Phase 4.

Les branches image et texte sont gelees : seules les tetes de fusion
apprennent, sur les representations Train mises en cache. La selection et
l'arret anticipe utilisent uniquement Validation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import config
from .data import (
    classification_metrics,
    load_feature_arrays,
    load_ids_labels,
    softmax,
    strict_val_mask,
)
from .utils import (
    configure_threads,
    count_parameters,
    ensure_directories,
    save_checkpoint,
    set_seed,
    write_history_csv,
    write_json,
)


class EarlyFusion(nn.Module):
    """F2 : concatene les representations image et texte normalisees."""

    def __init__(
        self,
        image_dim: int = config.IMAGE_V512_DIM,
        text_dim: int = config.TEXT_HIDDEN_DIM,
        hidden_dim: int = 256,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.FUSION_DROPOUT,
    ) -> None:
        super().__init__()
        self.image_norm = nn.LayerNorm(image_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.net = nn.Sequential(
            nn.Linear(image_dim + text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        merged = torch.cat(
            [self.image_norm(image_features), self.text_norm(text_features)],
            dim=1,
        )
        return self.net(merged)


class GatedFusion(nn.Module):
    """F3 : porte scalaire par image entre les deux projections modalite."""

    def __init__(
        self,
        image_dim: int = config.IMAGE_V512_DIM,
        text_dim: int = config.TEXT_HIDDEN_DIM,
        hidden_dim: int = 256,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.FUSION_DROPOUT,
    ) -> None:
        super().__init__()
        self.image_norm = nn.LayerNorm(image_dim)
        self.text_norm = nn.LayerNorm(text_dim)
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        *,
        return_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        image_hidden = F.gelu(self.image_projection(self.image_norm(image_features)))
        text_hidden = F.gelu(self.text_projection(self.text_norm(text_features)))
        gate = torch.sigmoid(self.gate(torch.cat([image_hidden, text_hidden], dim=1)))
        merged = gate * image_hidden + (1.0 - gate) * text_hidden
        logits = self.classifier(self.dropout(merged))
        if return_gate:
            return logits, gate
        return logits


def build_fusion_model(key: str, seed: int | None = None) -> nn.Module:
    if seed is not None:
        set_seed(seed)
    if key == "F2":
        return EarlyFusion()
    if key == "F3":
        return GatedFusion()
    raise ValueError(f"Fusion apprise inconnue : {key}")


def expected_parameter_count(key: str) -> int:
    counts = {"F2": 236_950, "F3": 237_719}
    if key not in counts:
        raise ValueError(f"Fusion inconnue : {key}")
    return counts[key]


class FusionDataset(Dataset):
    def __init__(self, image: torch.Tensor, text: torch.Tensor, labels: torch.Tensor) -> None:
        if not (len(image) == len(text) == len(labels)):
            raise ValueError("Features image/texte/labels de longueurs differentes.")
        self.image = image
        self.text = text
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.image[index], self.text[index], self.labels[index]


def load_training_tensors(split: str) -> dict[str, torch.Tensor]:
    arrays = load_feature_arrays(split)
    _, labels = load_ids_labels(split)
    return {
        "image": torch.from_numpy(arrays["image_v512"]).to(torch.float32),
        "text": torch.from_numpy(arrays["text_h256"]).to(torch.float32),
        "labels": torch.from_numpy(labels).to(torch.int64),
        "image_logits": torch.from_numpy(arrays["image_logits"]).to(torch.float32),
        "text_logits": torch.from_numpy(arrays["text_logits"]).to(torch.float32),
    }


def _forward(
    model: nn.Module,
    key: str,
    image: torch.Tensor,
    text: torch.Tensor,
    *,
    return_gate: bool = False,
):
    if key == "F3":
        return model(image, text, return_gate=return_gate)
    return model(image, text)


def evaluate_fusion(
    model: nn.Module,
    key: str,
    tensors: dict[str, torch.Tensor],
    *,
    batch_size: int = config.FUSION_EVAL_BATCH_SIZE,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    model.eval()
    labels = tensors["labels"].numpy().astype(np.int64)
    logits_parts: list[np.ndarray] = []
    gate_parts: list[np.ndarray] = []
    total_loss = 0.0
    seen = 0
    with torch.inference_mode():
        for start in range(0, len(labels), batch_size):
            end = min(start + batch_size, len(labels))
            image = tensors["image"][start:end]
            text = tensors["text"][start:end]
            batch_labels = tensors["labels"][start:end]
            output = _forward(model, key, image, text, return_gate=key == "F3")
            if key == "F3":
                logits, gate = output
                gate_parts.append(gate.numpy())
            else:
                logits = output
            if criterion is not None:
                loss = criterion(logits, batch_labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Loss de validation non finie ({key}).")
                total_loss += float(loss.item()) * len(batch_labels)
            logits_parts.append(logits.numpy())
            seen += len(batch_labels)
    logits_array = np.concatenate(logits_parts, axis=0)
    scores = softmax(logits_array)
    metrics = classification_metrics(labels, scores.argmax(axis=1), scores)
    result: dict[str, Any] = {
        "metrics": metrics,
        "scores": scores,
        "logits": logits_array,
        "loss_ce": float(total_loss / seen) if criterion is not None and seen else None,
    }
    if gate_parts:
        gates = np.concatenate(gate_parts, axis=0).ravel()
        result["gate"] = {
            "mean": float(gates.mean()),
            "std": float(gates.std()),
            "min": float(gates.min()),
            "max": float(gates.max()),
            "fraction_image_gt_half": float((gates > 0.5).mean()),
        }
    return result


def train_fusion(
    key: str,
    seed: int,
    train_tensors: dict[str, torch.Tensor],
    val_tensors: dict[str, torch.Tensor],
    class_names: list[str],
    *,
    max_epochs: int = config.FUSION_MAX_EPOCHS,
    max_batches: int | None = None,
    patience: int = config.FUSION_PATIENCE,
    checkpoint_path: Path | None = None,
    history_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    set_seed(seed)
    model = build_fusion_model(key, seed=seed)
    counts = count_parameters(model)
    expected = expected_parameter_count(key)
    if counts["total"] != expected:
        raise ValueError(
            f"{key} : {counts['total']} parametres au lieu de {expected} attendus."
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.FUSION_LR,
        weight_decay=config.FUSION_WEIGHT_DECAY,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=config.FUSION_LABEL_SMOOTHING)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    dataset = FusionDataset(
        train_tensors["image"],
        train_tensors["text"],
        train_tensors["labels"],
    )
    loader = DataLoader(
        dataset,
        batch_size=config.FUSION_BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=False,
        drop_last=False,
        generator=generator,
    )
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_f1 = -1.0
    best_epoch = -1
    best_metrics: dict[str, Any] | None = None
    best_val_loss = float("nan")
    stale_epochs = 0

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_index, (image, text, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, key, image, text, return_gate=False)
            logits = output
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss d'entrainement non finie ({key}, seed {seed}).")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.FUSION_GRAD_CLIP)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            seen += len(labels)
        train_loss = float(total_loss / seen)
        val_result = evaluate_fusion(model, key, val_tensors, criterion=criterion)
        val_metrics = val_result["metrics"]
        row: dict[str, Any] = {
            "epoch": int(epoch),
            "train_loss": train_loss,
            "val_loss": float(val_result["loss_ce"]),
            "val_f1_macro": float(val_metrics["f1_macro"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_top3_accuracy": float(val_metrics["top3_accuracy"]),
            "val_top5_accuracy": float(val_metrics["top5_accuracy"]),
        }
        if "gate" in val_result:
            row.update(
                {
                    "gate_mean": val_result["gate"]["mean"],
                    "gate_std": val_result["gate"]["std"],
                    "gate_min": val_result["gate"]["min"],
                    "gate_max": val_result["gate"]["max"],
                    "gate_fraction_image_gt_half": val_result["gate"]["fraction_image_gt_half"],
                }
            )
        history.append(row)
        improved = float(val_metrics["f1_macro"]) > best_f1 + 1e-12
        if improved:
            best_f1 = float(val_metrics["f1_macro"])
            best_epoch = int(epoch)
            best_metrics = copy.deepcopy(val_metrics)
            best_val_loss = float(val_result["loss_ce"])
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if verbose:
            gate_text = ""
            if "gate" in val_result:
                gate_text = f" | gate {val_result['gate']['mean']:.3f}"
            print(
                f"  {key} seed {seed} epoch {epoch:02d} | "
                f"train {train_loss:.4f} | val {float(val_result['loss_ce']):.4f} | "
                f"F1 {100 * best_f1:.2f} %{gate_text}"
            )
        if stale_epochs >= int(patience):
            break

    if best_state is None or best_metrics is None:
        raise RuntimeError(f"Aucun modele {key} valide pour la seed {seed}.")
    model.load_state_dict(best_state)
    model.eval()
    if history_path is not None:
        ensure_directories(Path(history_path).parent)
        write_history_csv(history_path, history)
    if checkpoint_path is not None:
        ensure_directories(Path(checkpoint_path).parent)
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch=best_epoch,
            stage="fusion",
            best_val_f1=best_f1,
            history=history,
            config={
                "phase": 4,
                "fusion": key,
                "seed": int(seed),
                "input_image": f"v512 ({config.IMAGE_V512_DIM})",
                "input_text": f"h256 ({config.TEXT_HIDDEN_DIM})",
                "batch_size": int(config.FUSION_BATCH_SIZE),
                "eval_batch_size": int(config.FUSION_EVAL_BATCH_SIZE),
                "max_epochs": int(max_epochs),
                "max_batches": max_batches,
                "learning_rate": float(config.FUSION_LR),
                "weight_decay": float(config.FUSION_WEIGHT_DECAY),
                "label_smoothing": float(config.FUSION_LABEL_SMOOTHING),
                "grad_clip": float(config.FUSION_GRAD_CLIP),
                "patience": int(patience),
                "dropout": float(config.FUSION_DROPOUT),
            },
            class_names=class_names,
            extra={
                "parameters": counts,
                "best_epoch": int(best_epoch),
                "best_val_metrics": best_metrics,
                "best_val_loss": best_val_loss,
                "test_used_for_selection": False,
                "data_policy": "train_only_learning_validation_only_selection",
            },
        )
    return {
        "key": key,
        "seed": int(seed),
        "model": model,
        "parameters": counts,
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_f1_macro": float(best_f1),
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_metrics,
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "history_path": str(history_path) if history_path is not None else None,
    }


def late_fusion_grid(
    val_tensors: dict[str, torch.Tensor],
    strict_mask: np.ndarray,
    *,
    alpha_grid: tuple[float, ...] = config.ALPHA_GRID,
) -> dict[str, Any]:
    labels = val_tensors["labels"].numpy().astype(np.int64)
    image_scores = softmax(val_tensors["image_logits"].numpy())
    text_scores = softmax(val_tensors["text_logits"].numpy())
    rows: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        scores = float(alpha) * image_scores + (1.0 - float(alpha)) * text_scores
        metrics = classification_metrics(labels, scores.argmax(axis=1), scores)
        strict_present = classification_metrics(
            labels[strict_mask],
            scores[strict_mask].argmax(axis=1),
            scores[strict_mask],
            label_set="present",
        )
        strict_all = classification_metrics(
            labels[strict_mask],
            scores[strict_mask].argmax(axis=1),
            scores[strict_mask],
            label_set="all",
        )
        rows.append(
            {
                "alpha_image": float(alpha),
                "alpha_text": float(1.0 - float(alpha)),
                "metrics": metrics,
                "strict_metrics_macro_present": strict_present,
                "strict_metrics_macro_all_150": strict_all,
            }
        )
    # En cas d'egalite exacte, le poids image le plus faible gagne.
    best = max(rows, key=lambda row: (row["metrics"]["f1_macro"], -row["alpha_image"]))
    return {"best": best, "grid": rows}


def gate_statistics(model: nn.Module, tensors: dict[str, torch.Tensor]) -> dict[str, float]:
    if not isinstance(model, GatedFusion):
        raise TypeError("gate_statistics attend un modele GatedFusion.")
    result = evaluate_fusion(model, "F3", tensors)
    if "gate" not in result:
        raise RuntimeError("Statistiques de porte indisponibles.")
    return result["gate"]


def main() -> int:
    print("Module fusion Phase 4 : utiliser train_fusion / late_fusion_grid.")
    print(f"Parametres attendus : F2={expected_parameter_count('F2'):,} | F3={expected_parameter_count('F3'):,}")
    return 0


if __name__ == "__main__":
    configure_threads(config.NUM_THREADS)
    raise SystemExit(main())
