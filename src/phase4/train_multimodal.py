"""Entrainement et selection des fusions Phase 4.

Deroulement :
  1. verification des caches et reproduction des branches gelees ;
  2. grille de fusion tardive F1 sur Validation ;
  3. F2 et F3 sur les seeds 42/43/44, apprentissage sur Train ;
  4. application de la regle de selection sur Validation ;
  5. ecriture des predictions image-level et des tableaux.

Le split interne de test n'est jamais lu ni evalue.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.phase3_text.data import load_class_names
from src.phase3_text.metrics import (
    classification_report_frame,
    confusion_matrix_array,
    per_class_extremes,
    top_confused_pairs,
)

from . import config
from .data import (
    classification_metrics,
    load_ids_labels,
    load_split_frame,
    softmax,
    strict_val_mask,
)
from .features import verify_cached
from .fusion import (
    evaluate_fusion,
    late_fusion_grid,
    load_training_tensors,
    train_fusion,
)
from .utils import (
    configure_threads,
    ensure_directories,
    environment_info,
    now_string,
    read_json,
    write_json,
)


def _strict_pair(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    present = classification_metrics(
        labels[mask],
        scores[mask].argmax(axis=1),
        scores[mask],
        label_set="present",
    )
    all_labels = classification_metrics(
        labels[mask],
        scores[mask].argmax(axis=1),
        scores[mask],
        label_set="all",
    )
    return present, all_labels


def _seed_record(
    key: str,
    result: dict[str, Any],
    val_tensors: dict[str, torch.Tensor],
    strict_mask: np.ndarray,
) -> dict[str, Any]:
    evaluation = evaluate_fusion(result["model"], key, val_tensors)
    labels = val_tensors["labels"].numpy().astype(np.int64)
    if abs(float(evaluation["metrics"]["f1_macro"]) - float(result["best_val_f1_macro"])) > 1e-12:
        raise RuntimeError(
            f"{key} seed {result['seed']} : metrique rechargee differente de la selection."
        )
    strict_present, strict_all = _strict_pair(evaluation["scores"], labels, strict_mask)
    record: dict[str, Any] = {
        "seed": int(result["seed"]),
        "best_epoch": int(result["best_epoch"]),
        "best_val_f1_macro": float(result["best_val_f1_macro"]),
        "best_val_loss": float(result["best_val_loss"]),
        "metrics": evaluation["metrics"],
        "strict_metrics_macro_present": strict_present,
        "strict_metrics_macro_all_150": strict_all,
        "parameters": result["parameters"],
        "checkpoint": str(result["checkpoint"]),
        "history_path": str(result["history_path"]),
    }
    if "gate" in evaluation:
        record["gate"] = evaluation["gate"]
    return record


def _summarize_records(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    def _stats(values: list[float]) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "min": float(array.min()),
            "max": float(array.max()),
            "values": [float(value) for value in array],
        }

    f1_values = [float(record["best_val_f1_macro"]) for record in records]
    best_index = int(np.argmax(f1_values))
    summary: dict[str, Any] = {
        "key": key,
        "n_seeds": int(len(records)),
        "seeds": [int(record["seed"]) for record in records],
        "val_f1_macro": _stats(f1_values),
        "val_accuracy": _stats([float(record["metrics"]["accuracy"]) for record in records]),
        "val_top3_accuracy": _stats(
            [float(record["metrics"]["top3_accuracy"]) for record in records]
        ),
        "val_top5_accuracy": _stats(
            [float(record["metrics"]["top5_accuracy"]) for record in records]
        ),
        "strict_macro_present": _stats(
            [float(record["strict_metrics_macro_present"]["f1_macro"]) for record in records]
        ),
        "strict_macro_all_150": _stats(
            [float(record["strict_metrics_macro_all_150"]["f1_macro"]) for record in records]
        ),
        "best_seed": int(records[best_index]["seed"]),
        "best_seed_f1_macro": float(f1_values[best_index]),
    }
    if "gate" in records[0]:
        summary["gate_mean"] = _stats([float(record["gate"]["mean"]) for record in records])
        summary["gate_std"] = _stats([float(record["gate"]["std"]) for record in records])
        summary["gate_fraction_image_gt_half"] = _stats(
            [float(record["gate"]["fraction_image_gt_half"]) for record in records]
        )
    return summary


def _selection_decision(
    grid_best: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    f1_metrics = grid_best["metrics"]
    f1_strict = grid_best["strict_metrics_macro_present"]
    reference_f1 = float(f1_metrics["f1_macro"])
    reference_strict = float(f1_strict["f1_macro"])
    checks: dict[str, Any] = {}
    for key in ("F2", "F3"):
        summary = summaries[key]
        mean_f1 = float(summary["val_f1_macro"]["mean"])
        gain = mean_f1 - reference_f1
        seeds_above = int(
            sum(float(value) > reference_f1 for value in summary["val_f1_macro"]["values"])
        )
        strict_drop = reference_strict - float(summary["strict_macro_present"]["mean"])
        gate_ok = True
        gate_details: dict[str, Any] | None = None
        if key == "F3":
            gate_mean = float(summary["gate_mean"]["mean"])
            gate_std = float(summary["gate_std"]["mean"])
            gate_ok = 0.05 <= gate_mean <= 0.95 and gate_std >= 0.01
            gate_details = {
                "mean_gate_mean": gate_mean,
                "mean_gate_std": gate_std,
                "stable": bool(gate_ok),
            }
        passes = bool(
            gain >= config.SELECTION_TIE_MARGIN
            and seeds_above >= 2
            and strict_drop <= config.STRICT_DEGRADATION_TOLERANCE
            and gate_ok
        )
        checks[key] = {
            "mean_val_f1_macro": mean_f1,
            "gain_vs_F1": float(gain),
            "gain_points": float(100.0 * gain),
            "seeds_above_F1": seeds_above,
            "n_seeds": int(summary["n_seeds"]),
            "strict_macro_present_mean": float(summary["strict_macro_present"]["mean"]),
            "strict_drop_vs_F1": float(strict_drop),
            "strict_drop_points": float(100.0 * strict_drop),
            "gate": gate_details,
            "passes": passes,
        }

    passing = [key for key in ("F2", "F3") if checks[key]["passes"]]
    selected = "F1"
    selected_seed: int | None = None
    selected_alpha: float | None = float(grid_best["alpha_image"])
    reason_parts: list[str] = []
    if not passing:
        reason_parts.append(
            "Aucun challenger ne satisfait le gain minimum de 1 point, la "
            "stabilite 2/3 seeds et la tolerance stricte de 2 points."
        )
    else:
        passing.sort(
            key=lambda key: float(summaries[key]["val_f1_macro"]["mean"]),
            reverse=True,
        )
        selected = passing[0]
        if len(passing) > 1:
            second = passing[1]
            gap = float(
                summaries[selected]["val_f1_macro"]["mean"]
                - summaries[second]["val_f1_macro"]["mean"]
            )
            if gap < config.SELECTION_TIE_MARGIN and "F2" in passing:
                selected = "F2"
                reason_parts.append(
                    "F2 et F3 sont a moins d'un point ; la fusion la plus simple "
                    "(F2, 236 950 parametres) est retenue."
                )
            else:
                reason_parts.append(
                    f"{selected} conserve le meilleur F1 moyen parmi les challengers "
                    f"admissibles (ecart {100 * gap:.2f} points avec le second)."
                )
        else:
            reason_parts.append(
                f"{selected} est le seul challenger admissible et depasse F1 de "
                f"{checks[selected]['gain_points']:.2f} points en moyenne."
            )
        selected_seed = int(summaries[selected]["best_seed"])
        selected_alpha = None

    if selected == "F1":
        selected_metrics = grid_best["metrics"]
        selected_strict = grid_best["strict_metrics_macro_present"]
        selected_strict_all = grid_best["strict_metrics_macro_all_150"]
        selected_record = None
    else:
        selected_summary = summaries[selected]
        selected_seed = int(selected_summary["best_seed"])
        selected_record = next(
            record
            for record in summaries[selected]["records"]
            if int(record["seed"]) == selected_seed
        )
        selected_metrics = selected_record["metrics"]
        selected_strict = selected_record["strict_metrics_macro_present"]
        selected_strict_all = selected_record["strict_metrics_macro_all_150"]

    return {
        "metric": "f1_macro_validation",
        "rule": {
            "gain_minimum_points": float(100.0 * config.SELECTION_TIE_MARGIN),
            "seeds_above_required": 2,
            "n_seeds": 3,
            "strict_degradation_max_points": float(
                100.0 * config.STRICT_DEGRADATION_TOLERANCE
            ),
            "strict_metric": "f1_macro_present_classes",
            "simplicity": "F2 prefere a F3 si l'ecart moyen est inferieur a 1 point",
        },
        "reference_F1": {
            "alpha_image": float(grid_best["alpha_image"]),
            "alpha_text": float(grid_best["alpha_text"]),
            "metrics": f1_metrics,
            "strict_metrics_macro_present": f1_strict,
        },
        "challengers": checks,
        "selected": selected,
        "selected_seed": selected_seed,
        "selected_alpha_image": selected_alpha,
        "selected_metrics": selected_metrics,
        "selected_strict_metrics_macro_present": selected_strict,
        "selected_strict_metrics_macro_all_150": selected_strict_all,
        "reason": " ".join(reason_parts),
        "test_used_for_selection": False,
    }


def _selected_scores(
    selection: dict[str, Any],
    val_tensors: dict[str, torch.Tensor],
    models: dict[tuple[str, int], torch.nn.Module],
) -> tuple[np.ndarray, str, float | None, int | None]:
    selected = str(selection["selected"])
    if selected == "F1":
        alpha = float(selection["selected_alpha_image"])
        image_scores = softmax(val_tensors["image_logits"].numpy())
        text_scores = softmax(val_tensors["text_logits"].numpy())
        return alpha * image_scores + (1.0 - alpha) * text_scores, selected, alpha, None
    seed = int(selection["selected_seed"])
    model = models[(selected, seed)]
    evaluation = evaluate_fusion(model, selected, val_tensors)
    return evaluation["scores"], selected, None, seed


def _write_prediction_artifacts(
    selection: dict[str, Any],
    scores: np.ndarray,
    selected_label: str,
    selected_alpha: float | None,
    selected_seed: int | None,
) -> None:
    frame = load_split_frame("val")
    labels = frame["label"].to_numpy(dtype=np.int64)
    class_names = load_class_names()
    strict_mask, strict_details = strict_val_mask()
    predictions = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    true_probability = scores[np.arange(len(labels)), labels]
    true_rank = (scores > true_probability[:, None]).sum(axis=1) + 1
    top3 = np.argsort(-scores, axis=1)[:, :3]
    top5 = np.argsort(-scores, axis=1)[:, :5]
    top3_correct = (top3 == labels[:, None]).any(axis=1)
    top5_correct = (top5 == labels[:, None]).any(axis=1)
    predictions_frame = pd.DataFrame(
        {
            "image_id": frame["image_id"].to_numpy(dtype=np.int64),
            "image_row": frame["image_row"].to_numpy(dtype=np.int64),
            "true_label": labels,
            "true_species": [class_names[int(label)] for label in labels],
            "predicted_label": predictions,
            "predicted_species": [class_names[int(label)] for label in predictions],
            "confidence": confidence.astype(float),
            "true_class_probability": true_probability.astype(float),
            "true_class_rank": true_rank.astype(int),
            "correct": (predictions == labels),
            "top3_correct": top3_correct,
            "top5_correct": top5_correct,
            "strict_subset": strict_mask.astype(bool),
            "selected_model": selected_label,
            "alpha_image": np.nan if selected_alpha is None else float(selected_alpha),
            "seed": np.nan if selected_seed is None else int(selected_seed),
        }
    )
    predictions_frame.to_csv(
        config.PREDICTIONS_VAL_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    predictions_frame.loc[strict_mask].to_csv(
        config.STRICT_PREDICTIONS_VAL_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    report_frame = classification_report_frame(labels, predictions, class_names)
    report_frame.to_csv(
        config.CLASSIFICATION_REPORT_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    strict_report = classification_report_frame(
        labels[strict_mask],
        predictions[strict_mask],
        class_names,
    )
    strict_report.to_csv(
        config.STRICT_CLASSIFICATION_REPORT_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    matrix = confusion_matrix_array(labels, predictions, normalize=False)
    matrix_normalized = confusion_matrix_array(labels, predictions, normalize=True)
    for path, values in (
        (config.CONFUSION_MATRIX_CSV, matrix),
        (config.CONFUSION_MATRIX_NORMALIZED_CSV, matrix_normalized),
    ):
        matrix_frame = pd.DataFrame(values)
        matrix_frame.insert(0, "true_species", class_names)
        matrix_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
        matrix_frame.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")
    strict_matrix = confusion_matrix_array(
        labels[strict_mask],
        predictions[strict_mask],
        normalize=False,
    )
    strict_matrix_frame = pd.DataFrame(strict_matrix)
    strict_matrix_frame.insert(0, "true_species", class_names)
    strict_matrix_frame.insert(0, "true_label", list(range(config.NUM_CLASSES)))
    strict_matrix_frame.to_csv(
        config.STRICT_CONFUSION_MATRIX_CSV,
        index=False,
        encoding="utf-8",
    )
    confused = pd.DataFrame(top_confused_pairs(matrix, class_names, top_n=30))
    confused.to_csv(
        config.TOP_CONFUSED_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    extremes = per_class_extremes(report_frame, class_names, top_n=10)
    selections = {
        "n_images": int(len(labels)),
        "n_strict_images": int(strict_mask.sum()),
        "strict_details": strict_details,
        "best_classes": extremes["best"],
        "worst_classes": extremes["worst"],
        "selected_model": selected_label,
        "selected_alpha_image": selected_alpha,
        "selected_seed": selected_seed,
    }
    write_json(config.REPORT_DIR / "selected_class_extremes.json", selections)


def _metrics_table(
    verification: dict[str, Any],
    grid_best: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    selection: dict[str, Any],
) -> pd.DataFrame:
    image = verification["validation_metrics"]["image_only"]
    text = verification["validation_metrics"]["text_only_e2"]
    image_strict = verification["strict_validation_metrics"]["image_only_macro_present"]
    text_strict = verification["strict_validation_metrics"]["text_only_e2_macro_present"]
    rows: list[dict[str, Any]] = [
        {
            "model": "Image-only MobileNetV3-Small",
            "family": "frozen baseline",
            "trainable_parameters": 1_299_382,
            "val_f1_macro": image["f1_macro"],
            "val_f1_std": 0.0,
            "val_accuracy": image["accuracy"],
            "val_top3": image["top3_accuracy"],
            "val_top5": image["top5_accuracy"],
            "strict_f1_macro_present": image_strict["f1_macro"],
            "notes": "branche gelee Phase 3",
        },
        {
            "model": "Text-only E2 TF-IDF MLP",
            "family": "frozen baseline",
            "trainable_parameters": 3_897_494,
            "val_f1_macro": text["f1_macro"],
            "val_f1_std": 0.0,
            "val_accuracy": text["accuracy"],
            "val_top3": text["top3_accuracy"],
            "val_top5": text["top5_accuracy"],
            "strict_f1_macro_present": text_strict["f1_macro"],
            "notes": "branche gelee Phase 3",
        },
        {
            "model": "F1 late fusion",
            "family": "late",
            "trainable_parameters": 1,
            "val_f1_macro": grid_best["metrics"]["f1_macro"],
            "val_f1_std": 0.0,
            "val_accuracy": grid_best["metrics"]["accuracy"],
            "val_top3": grid_best["metrics"]["top3_accuracy"],
            "val_top5": grid_best["metrics"]["top5_accuracy"],
            "strict_f1_macro_present": grid_best["strict_metrics_macro_present"]["f1_macro"],
            "notes": f"alpha_image={grid_best['alpha_image']:.2f}",
        },
    ]
    for key in ("F2", "F3"):
        summary = summaries[key]
        rows.append(
            {
                "model": f"{key} {'early fusion' if key == 'F2' else 'gated fusion'}",
                "family": "early" if key == "F2" else "gated",
                "trainable_parameters": int(
                    summary["records"][0]["parameters"]["total"]
                ),
                "val_f1_macro": summary["val_f1_macro"]["mean"],
                "val_f1_std": summary["val_f1_macro"]["std"],
                "val_accuracy": summary["val_accuracy"]["mean"],
                "val_top3": summary["val_top3_accuracy"]["mean"],
                "val_top5": summary["val_top5_accuracy"]["mean"],
                "strict_f1_macro_present": summary["strict_macro_present"]["mean"],
                "notes": f"n=3 seeds ; best seed {summary['best_seed']}",
            }
        )
    selected = selection["selected"]
    if selected == "F1":
        selected_parameters = 1
    else:
        selected_parameters = int(
            next(
                record["parameters"]["total"]
                for record in summaries[selected]["records"]
                if int(record["seed"]) == int(selection["selected_seed"])
            )
        )
    rows.append(
        {
            "model": f"Selected: {selected}",
            "family": "selection",
            "trainable_parameters": selected_parameters,
            "val_f1_macro": selection["selected_metrics"]["f1_macro"],
            "val_f1_std": 0.0,
            "val_accuracy": selection["selected_metrics"]["accuracy"],
            "val_top3": selection["selected_metrics"]["top3_accuracy"],
            "val_top5": selection["selected_metrics"]["top5_accuracy"],
            "strict_f1_macro_present": selection[
                "selected_strict_metrics_macro_present"
            ]["f1_macro"],
            "notes": selection["reason"],
        }
    )
    return pd.DataFrame(rows)


def _seed_table(summaries: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for key in ("F2", "F3"):
        for record in summaries[key]["records"]:
            row: dict[str, Any] = {
                "fusion": key,
                "seed": int(record["seed"]),
                "best_epoch": int(record["best_epoch"]),
                "parameters": int(record["parameters"]["total"]),
                "val_f1_macro": record["best_val_f1_macro"],
                "val_accuracy": record["metrics"]["accuracy"],
                "val_top3": record["metrics"]["top3_accuracy"],
                "val_top5": record["metrics"]["top5_accuracy"],
                "strict_f1_macro_present": record["strict_metrics_macro_present"]["f1_macro"],
                "strict_f1_macro_all_150": record["strict_metrics_macro_all_150"]["f1_macro"],
                "checkpoint": record["checkpoint"],
            }
            if "gate" in record:
                row.update(
                    {
                        "gate_mean": record["gate"]["mean"],
                        "gate_std": record["gate"]["std"],
                        "gate_min": record["gate"]["min"],
                        "gate_max": record["gate"]["max"],
                        "gate_fraction_image_gt_half": record["gate"][
                            "fraction_image_gt_half"
                        ],
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _late_grid_table(grid: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for row in grid["grid"]:
        rows.append(
            {
                "alpha_image": row["alpha_image"],
                "alpha_text": row["alpha_text"],
                "val_f1_macro": row["metrics"]["f1_macro"],
                "val_accuracy": row["metrics"]["accuracy"],
                "val_top3": row["metrics"]["top3_accuracy"],
                "val_top5": row["metrics"]["top5_accuracy"],
                "strict_f1_macro_present": row["strict_metrics_macro_present"]["f1_macro"],
                "strict_f1_macro_all_150": row["strict_metrics_macro_all_150"]["f1_macro"],
            }
        )
    return pd.DataFrame(rows)


def _historical_test_metrics() -> dict[str, Any]:
    image = read_json(config.IMAGE_ONLY_REPORT_DIR / "metrics.json")
    text = read_json(config.TEXT_ONLY_REPORT_DIR / "metrics.json")
    return {
        "note": (
            "Chiffres Phase 3 historiques, deja evalues une seule fois. "
            "Le Test n'a pas ete rouvert ni utilise pour la Phase 4."
        ),
        "image_only": image["metrics"],
        "text_only_e2": text["metrics"],
        "selection_used_test": False,
    }


def run_training(
    seeds: tuple[int, ...],
    max_epochs: int,
    patience: int,
) -> dict[str, Any]:
    ensure_directories(config.MODEL_DIR, config.REPORT_DIR, config.FIGURE_DIR)
    started_at = time.time()
    verification = verify_cached()
    train_tensors = load_training_tensors("train")
    val_tensors = load_training_tensors("val")
    class_names = load_class_names()
    strict_mask, strict_details = strict_val_mask()

    grid = late_fusion_grid(val_tensors, strict_mask)
    _late_grid_table(grid).to_csv(
        config.LATE_GRID_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    print(
        f"F1 tardive : alpha_image={grid['best']['alpha_image']:.2f} | "
        f"F1 macro {100 * float(grid['best']['metrics']['f1_macro']):.2f} %"
    )

    records: dict[str, list[dict[str, Any]]] = {"F2": [], "F3": []}
    models: dict[tuple[str, int], torch.nn.Module] = {}
    for key in ("F2", "F3"):
        output_dir = config.experiment_dir(key)
        ensure_directories(output_dir)
        for seed in seeds:
            checkpoint = output_dir / f"seed{int(seed)}.pt"
            history_path = output_dir / f"history_seed{int(seed)}.csv"
            result = train_fusion(
                key,
                int(seed),
                train_tensors,
                val_tensors,
                class_names,
                max_epochs=int(max_epochs),
                patience=int(patience),
                checkpoint_path=checkpoint,
                history_path=history_path,
                verbose=True,
            )
            record = _seed_record(key, result, val_tensors, strict_mask)
            records[key].append(record)
            models[(key, int(seed))] = result["model"]
            print(
                f"  {key} seed {seed} : best epoch {record['best_epoch']} | "
                f"F1 {100 * record['best_val_f1_macro']:.2f} % | "
                f"strict {100 * record['strict_metrics_macro_present']['f1_macro']:.2f} %"
            )

    summaries: dict[str, dict[str, Any]] = {}
    for key in ("F2", "F3"):
        summary = _summarize_records(records[key], key)
        summary["records"] = records[key]
        summaries[key] = summary

    selection = _selection_decision(grid["best"], summaries)
    write_json(config.SELECTION_JSON, selection)
    write_json(config.SELECTION_REPORT_JSON, selection)

    scores, selected_label, selected_alpha, selected_seed = _selected_scores(
        selection,
        val_tensors,
        models,
    )
    _write_prediction_artifacts(
        selection,
        scores,
        selected_label,
        selected_alpha,
        selected_seed,
    )

    metrics_table = _metrics_table(verification, grid["best"], summaries, selection)
    metrics_table.to_csv(
        config.METRICS_TABLE_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )
    seed_table = _seed_table(summaries)
    seed_table.to_csv(
        config.SEED_METRICS_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.6f",
    )

    training_summary = {
        "phase": 4,
        "created_at": now_string(),
        "duration_s": round(time.time() - started_at, 2),
        "seeds": [int(seed) for seed in seeds],
        "strict_validation": {
            "n_images": int(strict_mask.sum()),
            "n_classes": int(strict_details["n_classes"]),
            "definition": strict_details["definition"],
            "selection_used_strict": False,
        },
        "late_fusion": grid,
        "learned_fusion": {
            key: {
                "summary": {name: value for name, value in summary.items() if name != "records"},
                "records": summary["records"],
            }
            for key, summary in summaries.items()
        },
        "selection": selection,
        "environment": environment_info(),
    }
    write_json(config.TRAINING_SUMMARY_JSON, training_summary)

    metrics_payload = {
        "phase": 4,
        "model": "multimodal_fusion",
        "created_at": now_string(),
        "split": "validation",
        "policy": {
            "train_only_learning": True,
            "validation_only_selection": True,
            "test_sealed": True,
            "test_evaluated_phase4": False,
            "image_level_only": True,
            "caption_level_metrics": False,
        },
        "baselines": {
            "image_only": {
                "metrics": verification["validation_metrics"]["image_only"],
                "strict_macro_present": verification["strict_validation_metrics"][
                    "image_only_macro_present"
                ],
                "checkpoint": str(config.IMAGE_ONLY_CHECKPOINT),
            },
            "text_only_e2": {
                "metrics": verification["validation_metrics"]["text_only_e2"],
                "strict_macro_present": verification["strict_validation_metrics"][
                    "text_only_e2_macro_present"
                ],
                "checkpoint": str(config.TEXT_ONLY_CHECKPOINT),
            },
        },
        "late_fusion": grid,
        "learned_fusion": {
            key: {
                "summary": {name: value for name, value in summary.items() if name != "records"},
                "records": summary["records"],
            }
            for key, summary in summaries.items()
        },
        "selection": selection,
        "selected_validation_metrics": selection["selected_metrics"],
        "selected_strict_macro_present": selection[
            "selected_strict_metrics_macro_present"
        ],
        "selected_strict_macro_all_150": selection[
            "selected_strict_metrics_macro_all_150"
        ],
        "historical_phase3_test": _historical_test_metrics(),
        "environment": environment_info(),
    }
    write_json(config.METRICS_JSON, metrics_payload)

    summary_payload = {
        "phase": 4,
        "selected_model": selected_label,
        "selected_seed": selected_seed,
        "selected_alpha_image": selected_alpha,
        "val_f1_macro": selection["selected_metrics"]["f1_macro"],
        "val_accuracy": selection["selected_metrics"]["accuracy"],
        "val_top3_accuracy": selection["selected_metrics"]["top3_accuracy"],
        "val_top5_accuracy": selection["selected_metrics"]["top5_accuracy"],
        "strict_n": int(strict_mask.sum()),
        "strict_macro_present_f1": selection[
            "selected_strict_metrics_macro_present"
        ]["f1_macro"],
        "baseline_image_val_f1_macro": verification["validation_metrics"][
            "image_only"
        ]["f1_macro"],
        "baseline_text_val_f1_macro": verification["validation_metrics"][
            "text_only_e2"
        ]["f1_macro"],
        "late_fusion_val_f1_macro": grid["best"]["metrics"]["f1_macro"],
        "gain_vs_text_points": 100.0
        * (
            float(selection["selected_metrics"]["f1_macro"])
            - float(verification["validation_metrics"]["text_only_e2"]["f1_macro"])
        ),
        "gain_vs_image_points": 100.0
        * (
            float(selection["selected_metrics"]["f1_macro"])
            - float(verification["validation_metrics"]["image_only"]["f1_macro"])
        ),
        "test_evaluated_phase4": False,
        "test_used_for_selection": False,
        "duration_s": training_summary["duration_s"],
        "artifacts": {
            "metrics_json": str(config.METRICS_JSON),
            "metrics_table": str(config.METRICS_TABLE_CSV),
            "selection": str(config.SELECTION_JSON),
            "predictions": str(config.PREDICTIONS_VAL_CSV),
            "report": str(config.REPORT_MD),
            "notebook": str(config.NOTEBOOK_PATH),
        },
    }
    write_json(config.SUMMARY_JSON, summary_payload)
    print(
        f"Selection : {selected_label} | F1 macro {100 * summary_payload['val_f1_macro']:.2f} % | "
        f"strict {100 * summary_payload['strict_macro_present_f1']:.2f} %"
    )
    print(f"Rapport : {config.METRICS_JSON}")
    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrainement des fusions Phase 4")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--max-epochs", type=int, default=config.FUSION_MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=config.FUSION_PATIENCE)
    args = parser.parse_args()
    configure_threads(args.num_threads)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    if len(seeds) != 3:
        raise ValueError("Le protocole Phase 4 exige exactement 3 seeds.")
    run_training(seeds, args.max_epochs, args.patience)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
