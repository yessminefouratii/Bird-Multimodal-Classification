"""Create a SHA-256 baseline of every Phase 1-4 artifact before Phase 5 runs.

The baseline is written once and never overwritten unless explicitly forced.
It is used at the end of Phase 5 to prove that no prior artifact was modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    BASELINE_JSON,
    DATA_DIR,
    MODELS_DIR as PHASE5_MODELS_DIR,
    PHASE5_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    file_record,
    iter_files,
    utc_now,
    write_json,
)

EXCLUDED_TOP_LEVEL_REPORTS = {"07_zero_shot"}


def collect() -> list[Path]:
    files: list[Path] = []
    # Models (all checkpoints, configs, feature caches).
    models_root = PROJECT_ROOT / "models"
    if models_root.exists():
        files.extend(iter_files(models_root))
    # Processed metadata, splits and dataset tables.
    if PROCESSED_DIR.exists():
        files.extend(iter_files(PROCESSED_DIR))
    # Reports of Phases 1-4 (exclude the Phase 5 directory).
    if REPORTS_DIR.exists():
        for path in iter_files(REPORTS_DIR):
            try:
                rel_parts = path.relative_to(REPORTS_DIR).parts
            except ValueError:
                continue
            if rel_parts and rel_parts[0] in EXCLUDED_TOP_LEVEL_REPORTS:
                continue
            files.append(path)
    # Phase 1-4 source code and prior scripts (exclude Phase 5 scripts).
    for name in ("src", "scripts"):
        root = PROJECT_ROOT / name
        if not root.exists():
            continue
        for path in iter_files(root):
            if "phase5_zero_shot" in path.parts:
                continue
            files.append(path)
    # Frozen application and presentation are part of the defended project.
    for name in ("streamlit_app", "presentation"):
        root = PROJECT_ROOT / name
        if root.exists():
            files.extend(p for p in iter_files(root) if p.suffix in {".py", ".json", ".md", ".pptx", ".pdf", ".png"})
    # Root-level documentation/configuration.
    for pattern in ("*.md", "*.txt", "*.toml", "*.yaml", "*.yml", "*.json"):
        files.extend(p for p in PROJECT_ROOT.glob(pattern) if p.is_file())
    return sorted(set(files))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    if BASELINE_JSON.exists() and not args.force:
        print(f"Baseline already exists: {BASELINE_JSON}")
        return 0
    files = collect()
    records = {}
    for index, path in enumerate(files, start=1):
        records[str(path)] = file_record(path)
        if index % 50 == 0:
            print(f"Hashed {index}/{len(files)} files...", flush=True)
    payload = {
        "phase": "phase5_zero_shot",
        "purpose": "Proof that Phase 1-4 artifacts are unchanged by Phase 5.",
        "created_at_utc": utc_now(),
        "root": str(PROJECT_ROOT),
        "n_files": len(records),
        "files": records,
    }
    write_json(BASELINE_JSON, payload)
    print(f"BASELINE_OK {len(records)} files -> {BASELINE_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
