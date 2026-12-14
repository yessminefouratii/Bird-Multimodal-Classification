"""Utilitaires communs à la Phase 3 Image-only."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fixe les générateurs Python, NumPy et PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Évite les comportements non déterministes quand c'est possible.
    # warn_only=True évite qu'une opération CPU non déterministe fasse échouer
    # l'entraînement ; les seeds restent la garantie principale.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def configure_threads(num_threads: int = 6) -> None:
    """Limite le nombre de threads CPU pour éviter la sursouscription."""
    torch.set_num_threads(int(num_threads))


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.device):
        return str(value)
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}


def environment_info() -> dict[str, Any]:
    """Informations utiles pour la reproductibilité du rapport."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
    }
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception:
        info["torchvision"] = "unknown"
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1e9, 2)
        info["ram_available_gb"] = round(vm.available / 1e9, 2)
    except Exception:
        pass
    return info


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {sec:02d}s"
    if minutes:
        return f"{minutes}m {sec:02d}s"
    return f"{sec}s"


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    stage: str,
    best_val_f1: float,
    history: list[dict[str, Any]],
    config: dict[str, Any],
    class_names: Iterable[str],
    extra: dict[str, Any] | None = None,
) -> None:
    """Sauvegarde un checkpoint complet, y compris l'état de l'optimiseur."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "stage": str(stage),
        "best_val_macro_f1": float(best_val_f1),
        "history": history,
        "config": config,
        "class_names": list(class_names),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Charge un checkpoint produit par ce module."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if model is not None:
        model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def write_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Écrit l'historique complet après chaque époque."""
    path = Path(path)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_history_csv(path: Path):
    import pandas as pd

    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)
