"""Orchestrateur optionnel de la Phase 3 Text-only.

Chaque étape reste disponible séparément :

    python -m src.phase3_text.run_text_only preflight
    python -m src.phase3_text.run_text_only smoke
    python -m src.phase3_text.run_text_only train --experiments all
    python -m src.phase3_text.run_text_only select
    python -m src.phase3_text.run_text_only evaluate --confirm-test
    python -m src.phase3_text.run_text_only report
    python -m src.phase3_text.run_text_only notebook

L'évaluation du Test n'est jamais lancée automatiquement.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Orchestrateur Text-only")
    parser.add_argument(
        "step",
        choices=("preflight", "smoke", "train", "select", "evaluate", "report", "notebook"),
    )
    parser.add_argument(
        "--experiments",
        default="all",
        help="Pour train : all, E1, E2, E3 ou E4.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--confirm-test", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> int:
    print("+", " ".join(command))
    completed = subprocess.run(command, cwd=config.PROJECT_ROOT)
    return int(completed.returncode)


def main() -> int:
    args = parse_args()
    base = [sys.executable, "-m"]
    if args.step == "preflight":
        return _run(base + ["src.phase3_text.preflight"])
    if args.step == "smoke":
        return _run(base + ["src.phase3_text.train_text_only", "--smoke-test"])
    if args.step == "train":
        command = base + [
            "src.phase3_text.train_text_only",
            "--experiment",
            str(args.experiments),
        ]
        if args.overwrite:
            command.append("--overwrite")
        return _run(command)
    if args.step == "select":
        return _run(base + ["src.phase3_text.select_text_model"])
    if args.step == "evaluate":
        if not args.confirm_test:
            print("L'évaluation du Test exige --confirm-test.")
            return 2
        return _run(base + ["src.phase3_text.evaluate_text_only", "--confirm-test"])
    if args.step == "report":
        return _run(base + ["src.phase3_text.report_text_only"])
    if args.step == "notebook":
        return _run(base + ["src.phase3_text.build_notebook"])
    raise ValueError(args.step)


if __name__ == "__main__":
    raise SystemExit(main())
