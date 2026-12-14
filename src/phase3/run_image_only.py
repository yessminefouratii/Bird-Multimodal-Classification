"""Orchestrateur optionnel de la Phase 3 Image-only.

Exécute dans l'ordre : préflight, smoke test, entraînement, évaluation finale
(si `--confirm-test`) et rapport. Chaque étape s'arrête si la précédente échoue.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline complet Image-only Phase 3")
    parser.add_argument("--confirm-test", action="store_true", help="Autorise l'évaluation unique du Test interne")
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    return parser.parse_args()


def run_step(label: str, module: str, extra: list[str]) -> None:
    command = [sys.executable, "-u", "-m", module, *extra]
    print("\n" + "=" * 78)
    print(f"ÉTAPE : {label}")
    print("Commande : " + " ".join(command))
    print("=" * 78, flush=True)
    environment = dict(os.environ)
    environment["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(command, cwd=config.PROJECT_ROOT, env=environment)
    if result.returncode != 0:
        raise SystemExit(f"Échec de l'étape « {label} » (code {result.returncode}).")


def main() -> int:
    args = parse_args()
    threads = ["--num-threads", str(args.num_threads)]

    if not args.skip_preflight:
        run_step("Préflight", "src.phase3.preflight", [])
    if not args.skip_smoke:
        run_step("Smoke test", "src.phase3.train_image_only", ["--smoke-test", *threads])

    train_extra = ["--stage", "all", *threads]
    if args.resume:
        train_extra.append("--resume")
    if args.overwrite:
        train_extra.append("--overwrite")
    run_step("Entraînement complet", "src.phase3.train_image_only", train_extra)

    if not args.confirm_test:
        print(
            "\nEntraînement terminé. Le Test interne n'a pas été évalué.\n"
            "Pour évaluer une seule fois :\n"
            "  python -m src.phase3.evaluate_image_only --confirm-test\n"
            "  python -m src.phase3.report_image_only"
        )
        return 0

    run_step(
        "Évaluation unique du Test interne",
        "src.phase3.evaluate_image_only",
        ["--confirm-test", *threads],
    )
    run_step("Rapport final", "src.phase3.report_image_only", threads)
    print("\nPipeline complet terminé : entraînement, évaluation unique et rapport.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
