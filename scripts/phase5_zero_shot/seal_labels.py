"""Seal the Unseen ground-truth labels AFTER predictions are frozen.

The sealed package contains image_id, species_id, species_name and target
0..49. Its SHA-256 is recorded together with the prediction freeze hash.
"""

from __future__ import annotations

import json

import pandas as pd

from common import (
    CACHE_DIR,
    PREDICTIONS_DIR,
    SEALED_DIR,
    ZERO_SHOT_IMAGES_CSV,
    ensure_dirs,
    file_record,
    sha256_file,
    utc_now,
    write_json,
)

FREEZE_JSON = PREDICTIONS_DIR / "predictions_freeze.json"
CLASSES_CSV = CACHE_DIR / "unseen_classes.csv"
LABELS_CSV = SEALED_DIR / "unseen_labels.csv"
MANIFEST_JSON = SEALED_DIR / "sealed_labels_manifest.json"


def main() -> int:
    ensure_dirs()
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    freeze = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    if freeze.get("labels_read") is not False:
        raise RuntimeError("Refusing to seal labels: prediction freeze is missing or labels were already read")
    freeze_hash = sha256_file(FREEZE_JSON)

    classes = pd.read_csv(CLASSES_CSV)
    images = pd.read_csv(ZERO_SHOT_IMAGES_CSV, usecols=["image_id", "species_id", "species_name"])
    mapping = classes.set_index("species_id")["target"]
    labels = images.copy()
    labels["target"] = labels["species_id"].map(mapping).astype(int)
    if labels["target"].isna().any():
        raise ValueError("Some Unseen images have no target mapping")
    if len(labels) != 2933 or labels["image_id"].nunique() != 2933:
        raise ValueError("Unexpected label table size")
    if sorted(labels["target"].unique().tolist()) != list(range(50)):
        raise ValueError("Targets must cover 0..49")
    labels = labels[["image_id", "species_id", "species_name", "target"]]
    labels.to_csv(LABELS_CSV, index=False, encoding="utf-8")

    manifest = {
        "step": "seal_unseen_labels",
        "created_at_utc": utc_now(),
        "policy": "Labels unsealed only after predictions were written and hashed.",
        "predictions_freeze_sha256": freeze_hash,
        "predictions_freeze_file": str(FREEZE_JSON),
        "labels_file": file_record(LABELS_CSV),
        "n_images": int(len(labels)),
        "n_classes": int(labels["target"].nunique()),
        "targets": "0..49 sorted by species_id",
        "class_map": classes[["target", "species_id", "species_name"]].to_dict(orient="records"),
    }
    write_json(MANIFEST_JSON, manifest)
    print(json.dumps({"labels": str(LABELS_CSV), "labels_sha256": manifest["labels_file"]["sha256"], "freeze_sha256": freeze_hash, "n_images": len(labels)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
