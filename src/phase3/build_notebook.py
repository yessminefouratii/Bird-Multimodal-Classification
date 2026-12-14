"""Construit le notebook explicatif `notebooks/03_image_only.ipynb`.

Le notebook ne lance aucun entraînement à l'ouverture : il lit les artefacts
réels produits par le pipeline et affiche les résultats, les courbes et les
figures. Il peut être exécuté après l'évaluation finale.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

from . import config


def build() -> Path:
    notebook = nbf.v4.new_notebook()
    cells = []

    def markdown(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    markdown(
        """
# Phase 3 — Modèle Image-only

Ce notebook explique et vérifie le premier modèle du projet multimodal :
un classifieur **image-only** qui prédit l'espèce d'un oiseau parmi 150 classes
à partir de sa photographie.

**Ce notebook ne réentraîne rien.** Il lit les artefacts réellement produits :

- `models/phase3/image_only/` : checkpoints, historiques, configuration ;
- `data/reports/03_model_training/image_only/` : métriques, prédictions, figures, rapport.

Le modèle n'utilise **aucune** description textuelle, aucun caption, aucun
TF-IDF et aucun GloVe. Le split zero-shot n'est jamais chargé.
"""
    )

    code(
        """
%matplotlib inline
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image

PROJECT_ROOT = Path.cwd().resolve()
if not (PROJECT_ROOT / "src" / "phase3").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent

REPORTS = PROJECT_ROOT / "data" / "reports" / "03_model_training" / "image_only"
MODELS = PROJECT_ROOT / "models" / "phase3" / "image_only"
FIGURES = REPORTS / "figures"
PROCESSED = PROJECT_ROOT / "data" / "processed"

print("Projet :", PROJECT_ROOT)
print("Rapports :", REPORTS)
print("Modèles  :", MODELS)
"""
    )

    markdown(
        """
## 1. Données et splits

Les splits sont ceux de la Phase 2 : ils ne sont ni recalculés, ni mélangés.
Le Test interne fait partie du tenseur `imgs_train_val_128x128.pth`. Le tenseur
`imgs_test_128x128.pth` ne contient que les 2 933 images zero-shot et n'est pas
utilisé par ce modèle.
"""
    )

    code(
        """
images = pd.read_csv(PROCESSED / "dataset_images.csv")
classes = pd.read_csv(PROCESSED / "metadata" / "class_mapping.csv")

summary = (
    images.groupby("split")
    .agg(images=("image_id", "size"), classes=("label", "nunique"))
    .reindex(["train", "val", "test", "zero_shot"])
)
display(summary)

split_ids = {
    split: set(images.loc[images["split"] == split, "image_id"])
    for split in ["train", "val", "test"]
}
intersections = {
    f"{left}__{right}": len(split_ids[left] & split_ids[right])
    for i, left in enumerate(split_ids)
    for right in list(split_ids)[i + 1:]
}
print("Intersections d'image_id :", intersections)
print("Classes supervisées :", classes[classes.pool == "train_val"].shape[0])
display(classes[classes.pool == "train_val"].head())
"""
    )

    markdown(
        """
## 2. Préflight et smoke test

Le préflight vérifie les chemins, les effectifs, les labels, les intersections,
le mapping, la forme du tenseur, les transformations, les 150 sorties du modèle,
le gel du backbone et le dégel strict de `features[10]` et `features[11]`.
Le smoke test exécute quelques batches réels et vérifie les gradients.
"""
    )

    code(
        """
for name, path in [
    ("Préflight", REPORTS / "preflight.json"),
    ("Smoke test", REPORTS / "smoke_test.json"),
]:
    print("\\n===", name, "===")
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        print("Statut :", payload.get("status"))
        if "checks" in payload:
            checks = payload["checks"]
            if isinstance(checks, dict):
                checks = [{"name": key, "status": "ok" if value else "failed"} for key, value in checks.items()]
            display(pd.DataFrame(checks)[["name", "status"]])
    else:
        print("Artefact absent :", path)
"""
    )

    markdown(
        """
## 3. Architecture

MobileNetV3-Small pré-entraîné sur ImageNet, Global Average Pooling 576,
Dropout 0,2, Linear 576→512, Hardswish, Dropout 0,3, Linear 512→150.
"""
    )

    code(
        """
summary_path = MODELS / "model_summary.txt"
if summary_path.exists():
    print(summary_path.read_text(encoding="utf-8"))
else:
    print("Résumé du modèle absent :", summary_path)
"""
    )

    markdown(
        """
## 4. Protocole d'entraînement

Deux étapes : warm-up avec backbone gelé, puis fine-tuning des deux derniers
blocs InvertedResidual. La sélection du checkpoint repose uniquement sur le
F1-score macro de Validation.
"""
    )

    code(
        """
config_path = MODELS / "config.json"
if config_path.exists():
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    print("Graine :", run_config["seed"])
    print("Batch :", run_config["batch_size"], "| workers :", run_config["num_workers"])
    print("Splits :", run_config["splits"])
    rows = []
    for stage in ["warmup", "finetune"]:
        section = run_config[stage]
        for key, value in section.items():
            rows.append({"étape": stage, "paramètre": key, "valeur": value})
    display(pd.DataFrame(rows))
else:
    print("Configuration absente :", config_path)
"""
    )

    markdown(
        """
## 5. Courbes d'apprentissage

Les courbes sont reconstruites depuis `history_warmup.csv` et
`history_finetune.csv`. La frontière verticale indique le début du fine-tuning.
"""
    )

    code(
        """
warmup_path = MODELS / "history_warmup.csv"
finetune_path = MODELS / "history_finetune.csv"
frames = []
if warmup_path.exists():
    frames.append(pd.read_csv(warmup_path))
if finetune_path.exists():
    frames.append(pd.read_csv(finetune_path))

if frames:
    history = pd.concat(frames, ignore_index=True).sort_values("global_epoch")
    display(history[["stage", "global_epoch", "train_loss", "val_loss", "train_f1_macro", "val_f1_macro"]].tail(8))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    axes[0].plot(history["global_epoch"], history["train_loss"], marker="o", label="Train")
    axes[0].plot(history["global_epoch"], history["val_loss"], marker="s", label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Époque globale")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["global_epoch"], history["train_f1_macro"], marker="o", label="Train")
    axes[1].plot(history["global_epoch"], history["val_f1_macro"], marker="s", label="Validation")
    axes[1].set_title("F1-score macro")
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Époque globale")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.show()
else:
    print("Historiques absents.")
"""
    )

    markdown(
        """
## 6. Résultats de Validation et du Test interne

Le Test interne n'a été évalué qu'une seule fois, après la sélection du
meilleur checkpoint sur Validation.
"""
    )

    code(
        """
metrics_path = REPORTS / "metrics.json"
if metrics_path.exists():
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    test_metrics = metrics_payload["metrics"]
    display(pd.DataFrame([test_metrics]))
    table_path = REPORTS / "metrics_table.csv"
    if table_path.exists():
        display(pd.read_csv(table_path))
    print("Checkpoint :", metrics_payload["checkpoint"])
else:
    print("Métriques absentes :", metrics_path)
"""
    )

    markdown(
        """
## 7. Analyse par espèce

Le rapport de classification donne precision, recall, F1 et support pour
chacune des 150 espèces.
"""
    )

    code(
        """
report_path = REPORTS / "classification_report.csv"
if report_path.exists():
    report = pd.read_csv(report_path)
    class_names = run_config["class_names"] if "run_config" in globals() else []
    species = report[report["class"].isin(class_names)].copy() if class_names else report[
        ~report["class"].isin(["accuracy", "macro avg", "weighted avg"])
    ].copy()
    species["f1-score"] = species["f1-score"].astype(float)
    print("Espèces avec F1 >= 0,90 :", int((species["f1-score"] >= 0.90).sum()))
    print("Espèces avec F1 >= 0,75 :", int((species["f1-score"] >= 0.75).sum()))
    print("Espèces avec F1 < 0,50  :", int((species["f1-score"] < 0.50).sum()))

    print("\\nMeilleures espèces :")
    display(species.sort_values(["f1-score", "support"], ascending=False).head(10))
    print("\\nEspèces les plus difficiles :")
    display(species.sort_values(["f1-score", "support"], ascending=[True, False]).head(10))
else:
    print("Rapport de classification absent :", report_path)
"""
    )

    markdown(
        """
## 8. Confusions fréquentes

Les paires hors diagonale les plus fréquentes permettent d'identifier les
espèces visuellement proches.
"""
    )

    code(
        """
pairs_path = REPORTS / "top_confused_pairs.csv"
if pairs_path.exists():
    pairs = pd.read_csv(pairs_path)
    display(pairs.head(15))
    figure = FIGURES / "top_confused_pairs.png"
    if figure.exists():
        display(Image(filename=str(figure), width=950))
else:
    print("Paires confondues absentes :", pairs_path)
"""
    )

    markdown(
        """
## 9. Exemples de prédictions

Les exemples corrects et incorrects sont générés à partir du Test interne.
Les erreurs affichées sont les plus confiantes.
"""
    )

    code(
        """
for name, filename in [
    ("Prédictions correctes", "correct_predictions.png"),
    ("Prédictions incorrectes", "incorrect_predictions.png"),
]:
    path = FIGURES / filename
    print("\\n===", name, "===")
    if path.exists():
        display(Image(filename=str(path), width=1000))
    else:
        print("Figure absente :", path)

for filename in ["confusion_matrix.png", "confusion_matrix_normalized.png"]:
    path = FIGURES / filename
    if path.exists():
        display(Image(filename=str(path), width=1000))
"""
    )

    markdown(
        """
## 10. Prédictions détaillées

Le fichier `predictions_test.csv` contient au minimum `image_id`, `true_label`,
`true_species`, `predicted_label`, `predicted_species`, `confidence` et
`correct`, ainsi que des informations Top-3/Top-5.
"""
    )

    code(
        """
predictions_path = REPORTS / "predictions_test.csv"
if predictions_path.exists():
    predictions = pd.read_csv(predictions_path)
    print("Nombre de prédictions :", len(predictions))
    print("Accuracy :", round(float(predictions["correct"].mean()), 4))
    print("Confiance moyenne :", round(float(predictions["confidence"].mean()), 4))
    display(predictions.head(10))
    display(predictions.sort_values("confidence", ascending=False).head(10))
else:
    print("Prédictions absentes :", predictions_path)
"""
    )

    markdown(
        """
## 11. Rapport final

Le rapport complet en français est généré dans
`data/reports/03_model_training/image_only/03_image_only_report.md`.
"""
    )

    code(
        """
report_md = REPORTS / "03_image_only_report.md"
if report_md.exists():
    text = report_md.read_text(encoding="utf-8")
    print(text[:3500])
    print("\\n[...] Rapport complet :", report_md)
else:
    print("Rapport absent :", report_md)
"""
    )

    markdown(
        """
## 12. Interprétation et limites

Le modèle est **image-only** : il ne peut utiliser que les pixels. Il est donc
limité par la résolution 128×128, par une seule vue par image, par les
ressemblances visuelles entre espèces, par les poses et arrière-plans, et par
la taille limitée du jeu d'entraînement (environ 41 images par espèce).

Le fine-tuning ne dégèle que `features[10]` et `features[11]` ; `features[12]`
reste gelé. Cette adaptation partielle est un compromis entre coût CPU,
préservation des poids ImageNet et spécialisation aux oiseaux.

Le Test interne n'a servi qu'à l'évaluation finale. Il ne faut pas l'utiliser
pour choisir un modèle, un seuil ou un hyperparamètre.
"""
    )

    markdown(
        """
## 13. Reproductibilité

Les commandes ci-dessous permettent de rejouer le pipeline. Le notebook
lui-même ne les exécute pas automatiquement.
"""
    )

    code(
        """
commands = [
    "python -m src.phase3.preflight",
    "python -m src.phase3.train_image_only --smoke-test",
    "python -m src.phase3.train_image_only --stage all",
    "python -m src.phase3.evaluate_image_only --confirm-test",
    "python -m src.phase3.report_image_only",
]
for command in commands:
    print(command)

print("\\nArtefacts :")
for path in [
    MODELS / "best.pt",
    MODELS / "warmup_best.pt",
    MODELS / "finetune_best.pt",
    MODELS / "last.pt",
    MODELS / "history_warmup.csv",
    MODELS / "history_finetune.csv",
    REPORTS / "metrics.json",
    REPORTS / "predictions_test.csv",
    REPORTS / "03_image_only_report.md",
]:
    print(("[OK] " if path.exists() else "[MANQUANT] ") + str(path))
"""
    )

    markdown(
        """
---

**Conclusion.** Ce notebook accompagne un modèle réellement entraîné et évalué.
Les chiffres affichés proviennent des artefacts produits par le pipeline, et
non de valeurs théoriques. La phase Text-only et la phase Multimodale restent
hors du périmètre de ce notebook.
"""
    )

    notebook["cells"] = cells
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.11"},
    }
    config.NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, str(config.NOTEBOOK_PATH))
    return config.NOTEBOOK_PATH


if __name__ == "__main__":
    path = build()
    print(f"Notebook écrit : {path}")
