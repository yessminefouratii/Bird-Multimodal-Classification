"""Final independent verification of the delivered Phase 5 package.

Run AFTER the final make_manifest.py. It re-hashes every file recorded in the
manifest (outputs, figures, code), re-verifies the Phase 1-4 baseline, and
checks the report structure. It writes only data/phase5_zero_shot/final_verification.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from common import (
    BASELINE_JSON,
    PHASE5_DIR,
    PHASE5_REPORTS_DIR,
    PROJECT_ROOT,
    read_json,
    sha256_file,
    utc_now,
    write_json,
)

MANIFEST_JSON = PHASE5_REPORTS_DIR / "zero_shot_manifest.json"
CHECKS_JSON = PHASE5_REPORTS_DIR / "zero_shot_checks.json"
REPORT_MD = PHASE5_REPORTS_DIR / "zero_shot_report.md"
OUT_JSON = PHASE5_DIR / "final_verification.json"


def verify_records(records: dict, label: str) -> dict:
    missing, size_mismatch, hash_mismatch = [], [], []
    for name, record in records.items():
        path = PROJECT_ROOT / Path(record["path"])
        if not path.exists():
            missing.append(name)
            continue
        if path.stat().st_size != record["size_bytes"]:
            size_mismatch.append(name)
        if sha256_file(path) != record["sha256"]:
            hash_mismatch.append(name)
    return {
        "label": label,
        "n_files": len(records),
        "missing": missing,
        "size_mismatch": size_mismatch,
        "hash_mismatch": hash_mismatch,
        "passed": not missing and not size_mismatch and not hash_mismatch,
    }


def verify_baseline() -> dict:
    baseline = read_json(BASELINE_JSON)
    missing, modified = [], []
    for path_string, record in baseline["files"].items():
        path = Path(path_string)
        if not path.exists():
            missing.append(record["path"])
        elif sha256_file(path) != record["sha256"]:
            modified.append(record["path"])
    return {
        "n_files": baseline["n_files"],
        "missing": missing,
        "modified": modified,
        "passed": not missing and not modified,
    }


def verify_report() -> dict:
    text = REPORT_MD.read_text(encoding="utf-8")
    numbered = re.findall(r"^## (\d+)\.", text, flags=re.MULTILINE)
    return {
        "exists": True,
        "n_sections": len(numbered),
        "sections": [int(n) for n in numbered],
        "has_13_sections": [int(n) for n in numbered] == list(range(1, 14)),
        "mentions_zs1": "68,91" in text,
        "mentions_zs2": "69,11" in text,
        "mentions_contamination": "contamination" in text.lower(),
        "mentions_softmax": "softmax" in text.lower(),
        "mentions_bootstrap": "bootstrap" in text.lower(),
    }


def main() -> int:
    manifest = read_json(MANIFEST_JSON)
    checks = read_json(CHECKS_JSON)
    outputs = verify_records(manifest["outputs"], "outputs")
    figures = verify_records(manifest["figures"], "figures")
    code = verify_records({Path(item["path"]).name: item for item in manifest["code"]["files"]}, "code")
    baseline = verify_baseline()
    report = verify_report()

    required = [
        "zero_shot_report.md",
        "zero_shot_metrics.csv",
        "zero_shot_per_species.csv",
        "zero_shot_predictions.csv",
        "zero_shot_confusion_matrix.csv",
        "zero_shot_config.json",
        "zero_shot_manifest.json",
        "zero_shot_checks.json",
    ]
    missing_required = [name for name in required if not (PHASE5_REPORTS_DIR / name).exists()]
    metrics = pd.read_csv(PHASE5_REPORTS_DIR / "zero_shot_metrics.csv")
    predictions = pd.read_csv(PHASE5_REPORTS_DIR / "zero_shot_predictions.csv", usecols=["config", "image_id"])
    checks_ok = (
        checks.get("overall_status") == "pass"
        and checks.get("n_passed") == checks.get("n_checks") == 12
    )
    structure_ok = (
        len(metrics) == 2
        and set(metrics["config"]) == {"zs1", "zs2"}
        and len(predictions) == 2 * 2933
        and len(manifest["figures"]) == 11
    )

    payload = {
        "phase": "phase5_zero_shot",
        "created_at_utc": utc_now(),
        "manifest_sha256": sha256_file(MANIFEST_JSON),
        "checks_sha256": sha256_file(CHECKS_JSON),
        "overall_status": (
            "pass"
            if all(
                (
                    outputs["passed"],
                    figures["passed"],
                    code["passed"],
                    baseline["passed"],
                    report["has_13_sections"],
                    report["mentions_zs1"],
                    report["mentions_zs2"],
                    report["mentions_contamination"],
                    not missing_required,
                    checks_ok,
                    structure_ok,
                )
            )
            else "fail"
        ),
        "outputs": outputs,
        "figures": figures,
        "code": code,
        "baseline_phase1_4": baseline,
        "report": report,
        "required_outputs": {"missing": missing_required, "n_required": len(required)},
        "checks": {"overall_status": checks.get("overall_status"), "n_passed": checks.get("n_passed"), "n_checks": checks.get("n_checks")},
        "structure": {
            "metrics_rows": int(len(metrics)),
            "prediction_rows": int(len(predictions)),
            "n_figures": len(manifest["figures"]),
            "ok": bool(structure_ok),
        },
    }
    write_json(OUT_JSON, payload)
    print(json.dumps(payload, indent=2)[:6000])
    print(f"\n{payload['overall_status'].upper()} -> {OUT_JSON}")
    return 0 if payload["overall_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
