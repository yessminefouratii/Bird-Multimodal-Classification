"""Utilitaires communs à la Phase 3 Text-only."""

from __future__ import annotations

import csv
import hashlib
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
    if isinstance(value, torch.dtype):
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
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(total - trainable),
    }


def rss_mb() -> float:
    """Mémoire résidente du processus, en mégaoctets."""
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return float("nan")


def available_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().available / 1e9, 2)
    except Exception:
        return None


def environment_info() -> dict[str, Any]:
    """Informations utiles pour la reproductibilité du rapport."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "rss_mb": rss_mb(),
    }
    try:
        import sklearn

        info["sklearn"] = sklearn.__version__
    except Exception:
        info["sklearn"] = "unknown"
    try:
        import scipy

        info["scipy"] = scipy.__version__
    except Exception:
        info["scipy"] = "unknown"
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gb"] = round(vm.total / 1e9, 2)
        info["ram_available_gb"] = round(vm.available / 1e9, 2)
    except Exception:
        pass
    return info


def now_string() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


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
        "saved_at": now_string(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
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
    if not rows:
        return
    path = Path(path)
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


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def artifact_manifest(directory: Path, hash_files: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Manifeste lecture seule d'un dossier (taille, mtime, hash optionnel)."""
    directory = Path(directory)
    if not directory.exists():
        return []
    hashed = set(hash_files)
    entries: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        entry: dict[str, Any] = {
            "path": str(path.relative_to(directory)),
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
        if path.name in hashed:
            entry["sha256"] = sha256_file(path)
        entries.append(entry)
    return entries
