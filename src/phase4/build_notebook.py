"""Génère le notebook explicatif `05_multimodal.ipynb` (sans entraînement).

Le notebook ne lit que les artefacts Train/Validation de la Phase 4 et les
checkpoints Phase 3 gelés. Il ne référence aucun fichier du split interne de
test et ne relance ni extraction ni apprentissage.
"""

from __future__ import annotations

import nbformat as nbf

from . import config
from .utils import ensure_directories


def _cells() -> list:
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Phase 4 — Fusion multimodale Image + Texte

Ce notebook accompagne le rapport de la Phase 4. Il lit uniquement les
artefacts produits sur **Train** et **Validation** : métriques, prédictions,
historiques, portes et analyses. Il ne relance aucun entraînement.

Trois fusions sont comparées à partir des branches **Image-only** et
**Text-only E2**, gelées en Phase 3 :

| ID | Fusion | Principe |
|---|---|---|
| F1 | Tardive | Mélange des probabilités image et texte avec un poids `α` |
| F2 | Précoce | Concaténation des représentations `v512` et `h256`, puis MLP |
| F3 | Portes | Poids image appris par image, puis MLP de fusion |

La sélection utilise **uniquement le F1 macro de Validation**. Le Test interne
reste **scellé** : aucune métrique Phase 4 n'est calculée dessus, et le
zero-shot n'est jamais ouvert."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import hashlib
import json

import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
REPORT = ROOT / "data" / "reports" / "04_multimodal"
FEATURES = ROOT / "data" / "processed" / "phase4" / "features"
MODEL = ROOT / "models" / "phase4" / "fusion"
FIGURES = REPORT / "figures"


def pct(value, digits=2):
    return f"{100.0 * float(value):.{digits}f} %"


def fmt_p(value):
    value = float(value)
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


artifacts = {
    "metrics.json": REPORT / "metrics.json",
    "selection.json": MODEL / "selection.json",
    "predictions_val.csv": REPORT / "predictions_val.csv",
    "statistical_analysis.json": REPORT / "statistical_analysis.json",
    "figures": FIGURES,
}
display(pd.DataFrame([
    {
        "artefact": name,
        "présent": path.exists(),
        "chemin": str(path.relative_to(ROOT)),
    }
    for name, path in artifacts.items()
]))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Protocole et branches gelées

Les splits sont ceux de la Phase 2 : 6 197 images pour Train et 1 328 pour
Validation, avec 150 classes supervisées. Chaque image possède dix
descriptions. Le TF-IDF a été ajusté sur Train uniquement et n'est pas
réestimé.

Les caractéristiques sont extraites une seule fois depuis les checkpoints
Phase 3 gelés :

- `v512` : pénultième couche de MobileNetV3-Small ;
- `v576` : représentation optionnelle, non utilisée par le modèle retenu ;
- `h256` : couche cachée du MLP TF-IDF E2 ;
- les logits 150 des deux branches.

L'extraction et l'entraînement n'utilisent que Train et Validation. Le
sous-ensemble strict de Validation sert uniquement de diagnostic de
robustesse ; il ne participe jamais à la sélection."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """manifest = json.loads(
    (FEATURES / "features_manifest.json").read_text(encoding="utf-8")
)
verification = json.loads(
    (FEATURES / "verification.json").read_text(encoding="utf-8")
)

display(pd.DataFrame([
    {
        "split": "Train",
        "images": manifest["splits"]["train"]["n_images"],
        "classes": manifest["splits"]["train"]["n_classes"],
        "usage": "Apprentissage des fusions",
    },
    {
        "split": "Validation",
        "images": manifest["splits"]["val"]["n_images"],
        "classes": manifest["splits"]["val"]["n_classes"],
        "usage": "Early stopping, sélection, analyses",
    },
]))
print("Politique :", manifest["policy"])
print(
    f"Extraction : {manifest['duration_s']:.1f} s | "
    f"pic RSS : {manifest['peak_rss_mb']:.0f} Mo"
)
print("Vérification des features :", verification["status"])

display(pd.DataFrame([
    {"feature": name, "forme": tuple(info["shape"]), "dtype": info["dtype"]}
    for name, info in manifest["features"].items()
    if any(
        token in name
        for token in ("image_v512", "text_h256", "image_logits", "text_logits")
    )
]))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """branches = []
for key, label in (("image_only", "Image-only"), ("text_only_e2", "Text-only E2")):
    info = manifest["checkpoints"][key]
    branches.append({
        "branche": label,
        "F1 Validation": pct(info["val_f1_macro"]),
        "SHA-256": info["sha256"][:16] + "…",
        "checkpoint": Path(info["path"]).name,
    })
display(pd.DataFrame(branches))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Architectures de fusion

| ID | Entrées | Architecture | Paramètres |
|---|---|---|---|
| F1 | logits image 150 + logits texte 150 | `α · p_image + (1 − α) · p_texte` | 1 |
| F2 | `v512` + `h256` | LayerNorm, concaténation 768 → 256, GELU, dropout 0,3 → 150 | 236 950 |
| F3 | `v512` + `h256` | projections 256, porte sigmoïde 512 → 1, fusion, dropout → 150 | 237 719 |

F2 et F3 utilisent AdamW, un learning rate de `1e-3`, un weight decay de
`1e-4`, un batch de 64, un label smoothing de 0,1, un gradient clipping de 5,0,
40 époques maximum et une patience de 8. Les seeds sont 42, 43 et 44.

F1 est une grille sans apprentissage : `α` varie de 0,00 à 0,50 par pas de
0,05. Le meilleur `α` est choisi sur Validation."""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Fusion tardive F1

La grille ci-dessous montre le compromis entre image et texte. Le texte
domine, mais un poids image non nul améliore le F1 macro."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """grid = pd.read_csv(REPORT / "late_fusion_grid.csv")
view = grid.copy()
for column in (
    "val_f1_macro",
    "val_accuracy",
    "val_top3",
    "val_top5",
    "strict_f1_macro_present",
    "strict_f1_macro_all_150",
):
    view[column] = view[column].map(pct)
view = view.rename(columns={
    "alpha_image": "α image",
    "alpha_text": "α texte",
    "val_f1_macro": "F1 macro",
    "val_accuracy": "Accuracy",
    "val_top3": "Top-3",
    "val_top5": "Top-5",
    "strict_f1_macro_present": "Strict 136",
    "strict_f1_macro_all_150": "Strict 150",
})
display(view)

best = grid.loc[grid["val_f1_macro"].idxmax()]
print(
    f"Meilleur α image : {float(best['alpha_image']):.2f} | "
    f"F1 macro : {pct(best['val_f1_macro'])} | "
    f"accuracy : {pct(best['val_accuracy'])}"
)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(FIGURES / "fig_late_fusion_grid.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Résultats de Validation des fusions apprises

Les scores ci-dessous sont image-level et portent sur les 1 328 images de
Validation. Les colonnes strictes utilisent le sous-ensemble de 369 images
sans correspondance textuelle exacte avec Train."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """metrics = json.loads((REPORT / "metrics.json").read_text(encoding="utf-8"))
selected = json.loads((MODEL / "selection.json").read_text(encoding="utf-8"))

rows = []
for fusion in ("F2", "F3"):
    for record in metrics["learned_fusion"][fusion]["records"]:
        rows.append({
            "fusion": fusion,
            "seed": record["seed"],
            "époque": record["best_epoch"],
            "F1 macro": pct(record["metrics"]["f1_macro"]),
            "accuracy": pct(record["metrics"]["accuracy"]),
            "Top-3": pct(record["metrics"]["top3_accuracy"]),
            "Top-5": pct(record["metrics"]["top5_accuracy"]),
            "strict 136": pct(record["strict_metrics_macro_present"]["f1_macro"]),
            "strict 150": pct(record["strict_metrics_macro_all_150"]["f1_macro"]),
            "porte moy.": (
                "—" if "gate" not in record else f"{record['gate']['mean']:.4f}"
            ),
        })
display(pd.DataFrame(rows))

for fusion in ("F2", "F3"):
    summary = metrics["learned_fusion"][fusion]["summary"]
    print(
        f"{fusion} : {pct(summary['val_f1_macro']['mean'])} "
        f"± {100.0 * summary['val_f1_macro']['std']:.2f} pts "
        f"sur {summary['n_seeds']} seeds"
    )"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(FIGURES / "fig_val_comparison.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(FIGURES / "fig_training_curves.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Application de la règle de sélection

La règle approuvée avant l'entraînement est appliquée mécaniquement :

1. F1 tardive est la référence.
2. Un challenger doit gagner au moins **1,00 point** de F1 macro moyen.
3. Au moins **2 seeds sur 3** doivent dépasser F1.
4. La baisse moyenne sur le sous-ensemble strict 136 classes doit rester
   inférieure ou égale à **2,00 points**.
5. Pour F3, la porte doit être stable : moyenne entre 0,05 et 0,95 et
   écart-type moyen d'au moins 0,01.

La simplicité départage F2 et F3 si leur écart moyen est inférieur à un point."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """checks = []
for key in ("F2", "F3"):
    check = selected["challengers"][key]
    checks.append({
        "challenger": key,
        "F1 moyen": pct(check["mean_val_f1_macro"]),
        "gain vs F1 (pts)": f"{check['gain_points']:+.2f}",
        "seeds > F1": f"{check['seeds_above_F1']}/{check['n_seeds']}",
        "strict 136": pct(check["strict_macro_present_mean"]),
        "baisse stricte (pts)": f"{check['strict_drop_points']:.2f}",
        "admissible": "oui" if check["passes"] else "non",
    })
display(pd.DataFrame(checks))
print(
    "Décision :", selected["selected"],
    "— seed", selected["selected_seed"],
)
print(
    "Référence F1 :", pct(selected["reference_F1"]["metrics"]["f1_macro"]),
    "| α image :", selected["reference_F1"]["alpha_image"],
)"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """**Décision : F2, seed 44.** F2 est le seul challenger admissible :
gain moyen de +1,21 point, trois seeds sur trois au-dessus de F1 et baisse
stricte moyenne de 0,78 point. La seed 44 maximise le F1 macro de Validation ;
le score de cette seed doit être lu comme légèrement optimiste par rapport à la
moyenne des trois seeds.

F3 est rejeté : gain négatif, aucune seed au-dessus de F1 et porte effondrée
vers le texte."""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Sensibilité au sous-ensemble strict

Le sous-ensemble strict conserve les images de Validation dont aucune
description n'a de texte original exact dans Train avec le même label. Il
contient 369 images et 136 classes. La convention `136 classes présentes`
est la plus interprétable ; la convention `150 labels` compte les 14 classes
absentes comme F1 nul."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """strict = verification["strict_validation_metrics"]
image = metrics["baselines"]["image_only"]["metrics"]
text = metrics["baselines"]["text_only_e2"]["metrics"]
late = metrics["late_fusion"]["best"]
f2_summary = metrics["learned_fusion"]["F2"]["summary"]
f3_summary = metrics["learned_fusion"]["F3"]["summary"]
f2_record = next(
    record for record in metrics["learned_fusion"]["F2"]["records"]
    if record["seed"] == selected["selected_seed"]
)
f3_record = max(
    metrics["learned_fusion"]["F3"]["records"],
    key=lambda record: record["metrics"]["f1_macro"],
)

rows = [
    {
        "modèle": "Image-only",
        "complète": pct(image["f1_macro"]),
        "stricte 136": pct(strict["image_only_macro_present"]["f1_macro"]),
        "stricte 150": pct(strict["image_only_macro_all_150"]["f1_macro"]),
        "Δ (pts)": f"{100.0 * (strict['image_only_macro_present']['f1_macro'] - image['f1_macro']):+.2f}",
    },
    {
        "modèle": "Text-only E2",
        "complète": pct(text["f1_macro"]),
        "stricte 136": pct(strict["text_only_e2_macro_present"]["f1_macro"]),
        "stricte 150": pct(strict["text_only_e2_macro_all_150"]["f1_macro"]),
        "Δ (pts)": f"{100.0 * (strict['text_only_e2_macro_present']['f1_macro'] - text['f1_macro']):+.2f}",
    },
    {
        "modèle": "F1 tardive",
        "complète": pct(late["metrics"]["f1_macro"]),
        "stricte 136": pct(late["strict_metrics_macro_present"]["f1_macro"]),
        "stricte 150": pct(late["strict_metrics_macro_all_150"]["f1_macro"]),
        "Δ (pts)": f"{100.0 * (late['strict_metrics_macro_present']['f1_macro'] - late['metrics']['f1_macro']):+.2f}",
    },
    {
        "modèle": "F2 moyenne",
        "complète": pct(f2_summary["val_f1_macro"]["mean"]),
        "stricte 136": pct(f2_summary["strict_macro_present"]["mean"]),
        "stricte 150": pct(f2_summary["strict_macro_all_150"]["mean"]),
        "Δ (pts)": f"{100.0 * (f2_summary['strict_macro_present']['mean'] - f2_summary['val_f1_macro']['mean']):+.2f}",
    },
    {
        "modèle": f"F2 seed {selected['selected_seed']}",
        "complète": pct(f2_record["metrics"]["f1_macro"]),
        "stricte 136": pct(f2_record["strict_metrics_macro_present"]["f1_macro"]),
        "stricte 150": pct(f2_record["strict_metrics_macro_all_150"]["f1_macro"]),
        "Δ (pts)": f"{100.0 * (f2_record['strict_metrics_macro_present']['f1_macro'] - f2_record['metrics']['f1_macro']):+.2f}",
    },
    {
        "modèle": "F3 moyenne",
        "complète": pct(f3_summary["val_f1_macro"]["mean"]),
        "stricte 136": pct(f3_summary["strict_macro_present"]["mean"]),
        "stricte 150": pct(f3_summary["strict_macro_all_150"]["mean"]),
        "Δ (pts)": f"{100.0 * (f3_summary['strict_macro_present']['mean'] - f3_summary['val_f1_macro']['mean']):+.2f}",
    },
]
display(pd.DataFrame(rows))
print(
    "Images strictes :", strict["n"],
    "| classes :", strict["n_classes"],
)
print(
    "Δ F2 moyen vs F1 (136 classes) :",
    f"{100.0 * (f2_summary['strict_macro_present']['mean'] - late['strict_metrics_macro_present']['f1_macro']):+.2f} pts",
)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(Image(filename=str(FIGURES / "fig_strict_sensitivity.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Analyse des erreurs — F2 seed 44

Les prédictions enregistrées dans `predictions_val.csv` sont recalculées avec
les mêmes conventions que le rapport. Les erreurs à forte confiance et les
confusions principales sont ensuite affichées."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from sklearn.metrics import accuracy_score, f1_score

predictions = pd.read_csv(REPORT / "predictions_val.csv")
labels = list(range(150))
print("Images :", len(predictions))
print(
    "F1 macro 150 labels :",
    pct(f1_score(
        predictions["true_label"],
        predictions["predicted_label"],
        labels=labels,
        average="macro",
        zero_division=0,
    )),
)
print(
    "Accuracy :",
    pct(accuracy_score(
        predictions["true_label"],
        predictions["predicted_label"],
    )),
)
strict_predictions = predictions[predictions["strict_subset"]]
present = sorted(strict_predictions["true_label"].unique())
print(
    "F1 strict 136 classes :",
    pct(f1_score(
        strict_predictions["true_label"],
        strict_predictions["predicted_label"],
        labels=present,
        average="macro",
        zero_division=0,
    )),
)

errors = predictions[~predictions["correct"]].sort_values(
    "confidence", ascending=False
).head(10).copy()
errors["confidence"] = errors["confidence"].map(pct)
display(errors[[
    "image_id",
    "true_species",
    "predicted_species",
    "confidence",
    "true_class_rank",
    "strict_subset",
]])"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """confusions = pd.read_csv(REPORT / "top_confused_pairs.csv")
display(confusions.head(12))

per_class = pd.read_csv(REPORT / "per_class_f1_comparison.csv")
supported = per_class[per_class["support"] >= 5]
gains = supported.nlargest(5, "delta_early_late").assign(type="Gain")
losses = supported.nsmallest(5, "delta_early_late").assign(type="Perte")
comparison = pd.concat([gains, losses])
comparison["delta_early_late"] = comparison["delta_early_late"].map(
    lambda value: f"{100.0 * value:+.2f}"
)
display(comparison[[
    "type",
    "species",
    "support",
    "f1_late",
    "f1_early",
    "delta_early_late",
]])"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """for name in (
    "fig_confusion_matrix.png",
    "fig_top_confusions.png",
    "fig_per_class_f1.png",
):
    display(Image(filename=str(FIGURES / name)))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 8. Calibration et Top-k

La confiance du modèle sélectionné n'est pas calibrée. L'ECE mesure l'écart
moyen entre confiance et accuracy ; le Top-k mesure le rang de la vraie classe."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """analysis = json.loads(
    (REPORT / "statistical_analysis.json").read_text(encoding="utf-8")
)
calibration = analysis["calibration"]
print(
    f"ECE : {pct(calibration['ece'])} | "
    f"confiance moyenne : {pct(calibration['mean_confidence'])} | "
    f"accuracy : {pct(calibration['accuracy'])}"
)
bins = pd.DataFrame(calibration["bins"]).copy()
bins["mean_confidence"] = bins["mean_confidence"].map(pct)
bins["accuracy"] = bins["accuracy"].map(pct)
display(bins)

topk = pd.DataFrame(analysis["topk"]).T
display(topk[["1", "3", "5", "10"]].map(pct))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """for name in ("fig_calibration.png", "fig_topk_curve.png"):
    display(Image(filename=str(FIGURES / name)))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 9. Portes F3

La porte `σ` est le poids accordé à l'image. Une porte stable devrait rester
éloignée de 0 et de 1. Ici, elle s'effondre vers le texte, ce qui explique le
sous-ensemble F3."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """gate_stats = pd.read_csv(REPORT / "gate_stats.csv").copy()
for column in ("mean", "std", "median"):
    gate_stats[column] = gate_stats[column].map(lambda value: f"{value:.4f}")
for column in ("fraction_gt_half", "fraction_lt_0_01"):
    gate_stats[column] = gate_stats[column].map(pct)
display(gate_stats)

gate_values = pd.read_csv(REPORT / "gate_values_val.csv")
print("Colonnes :", gate_values.columns.tolist())
display(gate_values.head())"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """for name in ("fig_gate_curves.png", "fig_gate_distribution.png"):
    display(Image(filename=str(FIGURES / name)))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 10. Analyse statistique descriptive

Les tests suivants sont descriptifs et n'ont pas servi à la sélection. Le
bootstrap est stratifié par classe (3 000 rééchantillonnages, graine 42) et
porte sur le F1 macro à 150 labels. McNemar porte sur l'accuracy image-level.
Les valeurs de F2 concernent la seed 44 retenue."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """rows = []
for name, comparison in analysis["comparisons"].items():
    bootstrap = comparison["macro_f1"]["bootstrap"]
    mcnemar = comparison["accuracy"]["mcnemar"]
    rows.append({
        "comparaison": name.replace("_vs_", " vs "),
        "Δ F1 (pts)": f"{100.0 * comparison['macro_f1']['difference']:+.2f}",
        "IC bas": f"{100.0 * bootstrap['ci_low']:+.2f}",
        "IC haut": f"{100.0 * bootstrap['ci_high']:+.2f}",
        "p bootstrap": fmt_p(bootstrap["p_bootstrap"]),
        "p Holm F1": fmt_p(comparison["macro_f1"]["holm_adjusted_p"]),
        "McNemar b": mcnemar["a_correct_b_wrong"],
        "McNemar c": mcnemar["a_wrong_b_correct"],
        "p McNemar": fmt_p(mcnemar["p_exact"]),
        "p Holm McNemar": fmt_p(mcnemar["holm_adjusted_p"]),
    })
display(pd.DataFrame(rows))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """Le gain F2 vs F1 est proche de l'incertitude : différence observée
de +1,78 point pour la seed 44, IC 95 % [−0,01 ; +3,59], p bootstrap 0,053
et McNemar p = 0,083. Le gain F2 vs Text-only est en revanche très net
(+6,07 points, IC 95 % [+4,07 ; +8,08]). Le gain vs F1 reste donc modéré,
même si la règle a priori sélectionne F2."""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 11. Contrôles d'intégrité

Les hashes des checkpoints Phase 3 sont recalculés et comparés aux valeurs
attendues. Le préflight vérifie également que les sorties Phase 4 ne
contiennent aucun artefact du split scellé."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


rows = []
for key, label in (("image_only", "Image-only"), ("text_only_e2", "Text-only E2")):
    info = manifest["checkpoints"][key]
    path = ROOT / Path(info["path"])
    actual = sha256_file(path)
    rows.append({
        "branche": label,
        "attendu": info["sha256"][:16] + "…",
        "calculé": actual[:16] + "…",
        "identique": actual == info["sha256"],
    })
display(pd.DataFrame(rows))

preflight = json.loads(
    (REPORT / "preflight.json").read_text(encoding="utf-8")
)
print("Statut préflight :", preflight["status"])
display(pd.DataFrame([
    {"contrôle": check["name"], "statut": check["status"]}
    for check in preflight["checks"]
]))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 12. Limites et conclusion

- **Test scellé** : aucune estimation de généralisation Phase 4 n'est
  disponible ; une évaluation future exigerait une autorisation explicite et
  le gel préalable du modèle.
- **Validation unique de 1 328 images** : environ 8,9 images par classe, ce
  qui rend le F1 macro sensible aux classes à faible support.
- **Sélection de seed** : la seed 44 est la meilleure des trois ; la moyenne
  F2 (74,90 % ± 0,73) reste l'estimation robuste.
- **Arrêt précoce** : les meilleures époques F2 sont 2, 4 et 2 ; le modèle est
  peu entraîné et mal calibré (ECE 23,9 points).
- **Gain F2 vs F1 proche du seuil** : +1,21 point en moyenne, avec un IC
  bootstrap proche de zéro pour la seed retenue.
- **F3 négatif** : la porte s'effondre vers le texte ; la paramétrisation
  actuelle n'exploite pas l'image.
- **Représentations gelées** : la fusion ne peut pas corriger les erreurs des
  branches. Un fine-tuning multimodal complet n'a pas été réalisé.
- **`v576` non utilisée** : l'ablation optionnelle n'a pas été exécutée ;
  `v512` était la représentation principale approuvée.

La fusion **F2 seed 44** est retenue. Elle atteint 75,48 % de F1 macro et
75,53 % d'accuracy sur Validation, avec un F1 strict de 68,40 % sur les 136
classes présentes. Son avantage sur F1 tardive est modéré et proche du seuil
de un point ; l'analyse statistique invite à ne pas surinterpréter ce gain.
Le Test interne n'a pas été évalué."""
        )
    )

    return cells


def main() -> int:
    ensure_directories(config.NOTEBOOK_PATH.parent)
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = _cells()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    nbf.write(notebook, config.NOTEBOOK_PATH)
    print(f"Notebook écrit : {config.NOTEBOOK_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
