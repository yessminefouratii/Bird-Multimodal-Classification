# 01 — Vue d'ensemble du projet BirdVision AI

**Projet :** classification multimodale d'espèces d'oiseaux (images + descriptions)
**Dataset :** CUB-200-2011
**Modèle de production :** F2 (fusion précoce image + texte), seed 44
**Document :** synthèse générale, inventaire des fichiers analysés, périmètre et contradictions
**Date de rédaction :** 2026-12-10
**Nature :** documentation produite en lecture seule ; aucun artefact du projet n'a été modifié

---

## 1. Résumé exécutif

BirdVision AI est un projet académique de classification d'oiseaux sur **200 espèces**
du dataset CUB-200-2011, découpé en :

- **150 classes supervisées** (« Seen ») : 8 854 images utilisées pour entraîner et
  évaluer les modèles ;
- **50 classes non supervisées** (« Unseen ») : 2 933 images réservées à l'évaluation
  zéro-shot, jamais utilisées pour apprendre les classes Seen.

Le projet suit un fil conducteur expérimental en cinq étapes :

1. **Phase 1 — Audit** : vérifier que le dataset est réellement multimodal, que les
   identifiants, tenseurs et descriptions sont alignés, et détecter les doublons.
2. **Phase 2 — Prétraitement** : construire les tables finales, les splits étanches,
   le TF-IDF et les représentations GloVe, sans entraîner de modèle.
3. **Phase 3 — Modèles unimodaux** : entraîner un modèle image (MobileNetV3-Small)
   et comparer quatre modèles texte (E1–E4).
4. **Phase 4 — Fusion multimodale** : comparer trois fusions (F1 tardive, F2 précoce,
   F3 à portes) et sélectionner le modèle final sur la validation uniquement.
5. **Phase 5 — Zéro-shot CLIP** : évaluer CLIP ViT-B/32, gelé, sur les 50 classes
   Unseen, avec un protocole de scellement des labels.

Le résultat central est le suivant :

| Modèle | Jeu | Accuracy | F1 macro | Top-5 |
|---|---|---:|---:|---:|
| Image-only (MobileNetV3-Small) | Test interne, 1 329 images | 44,70 % | 44,40 % | 72,69 % |
| Text-only E2 (TF-IDF + MLP) | Test interne, 1 329 images | 68,70 % | 67,98 % | 90,37 % |
| **Fusion F2 seed 44** | **Test interne, 1 329 images** | **71,48 %** | **70,71 %** | **91,95 %** |
| CLIP ViT-B/32 zéro-shot (ZS-2) | 50 classes Unseen, 2 933 images | 69,11 % | 67,41 % | 95,33 % |

> **Lecture honnête.** Toutes les performances supervisées sont mesurées sur un
> **Test interne** de 1 329 images, jamais sur un benchmark externe. Le zéro-shot
> CLIP porte sur un **autre jeu** (50 classes Unseen) : les 69,11 % ne sont pas
> directement comparables aux 71,48 % de F2.

---

## 2. Question scientifique et hypothèses

### 2.1 Question principale

> La combinaison d'une image et d'une description textuelle améliore-t-elle la
> classification fine d'espèces d'oiseaux par rapport à chaque modalité seule ?

### 2.2 Hypothèses testées

| Hypothèse | Formulation | Résultat observé |
|---|---|---|
| H1 | L'image seule contient un signal suffisant pour dépasser le hasard | Confirmée : 44,70 % vs 0,67 % (1/150) |
| H2 | Le texte seul est plus informatif que l'image seule sur CUB | Confirmée : 68,70 % vs 44,70 % |
| H3 | Une fusion apprise des deux modalités dépasse la meilleure branche seule | Confirmée sur la validation (+1,21 pt moyen) et sur le Test (+2,78 pt vs texte) |
| H4 | Une fusion à portes (F3) apprend à préférer la bonne modalité | Rejetée : effondrement des portes, F1 67,25 % |
| H5 | CLIP zéro-shot reconnaît des espèces jamais vues | Confirmée : 69,11 % vs 2,00 % de hasard sur 50 classes |

---

## 3. Architecture générale du projet

```mermaid
flowchart LR
    A[archive (2)<br/>tenseurs .pth + metadata] --> B[Phase 1<br/>Audit]
    B --> C[Phase 2<br/>Prétraitement]
    C --> C1[dataset_images.csv<br/>dataset_captions.csv]
    C --> C2[splits train/val/test/zero_shot]
    C --> C3[TF-IDF 15 073<br/>GloVe 50d]
    C1 --> D[Phase 3<br/>Image-only MobileNetV3-Small]
    C3 --> E[Phase 3<br/>Text-only E1-E4]
    D --> F[Phase 4<br/>F1 / F2 / F3]
    E --> F
    F --> G[Modèle final<br/>F2 seed 44]
    C2 --> H[Phase 5<br/>CLIP zéro-shot 50 Unseen]
    G --> I[Test interne<br/>évalué une seule fois]
    G --> J[Application Streamlit<br/>Phase 6]
    H --> K[ZS-1 / ZS-2<br/>labels scellés]
```

---

## 4. Chronologie réelle des artefacts

Les dates ci-dessous proviennent des fichiers `metrics.json`, `preprocessing_summary.json`,
`audit_summary.json` et des rapports générés. Elles montrent l'ordre effectif d'exécution.

| Date / heure | Étape | Artefact de preuve |
|---|---|---|
| 2026-12-05 17:24 | Audit Phase 1 terminé | `data/reports/audit_summary.json`, `01_audit_report.md` |
| 2026-12-05 18:16 | Prétraitement Phase 2 terminé (70,11 s) | `data/reports/preprocessing_summary.json` |
| 2026-12-05 22:46 | Évaluation Test Image-only | `03_model_training/image_only/metrics.json` |
| 2026-12-06 13:21 | Rapport Text-only finalisé | `03_model_training/text_only/04_text_only_report.md` |
| 2026-12-06 21:51 | Rapport Phase 4 finalisé | `04_multimodal/05_multimodal_report.md` |
| 2026-12-06 23:14 | Évaluation finale Test F2 | `05_final_test_evaluation/metrics.json` |
| 2026-12-07 00:25 | Analyse d'erreurs Test | `06_error_analysis/error_analysis_report.md` |
| 2026-12-08 16:42 | Configuration zéro-shot | `07_zero_shot/zero_shot_config.json` |

---

## 5. Inventaire des fichiers analysés

L'audit documentaire a porté sur **tous les fichiers de code, de configuration,
de résultats et de figures** du dépôt, à l'exception des caches `__pycache__`,
des fichiers `.pyc` et des gros tenseurs binaires non lisibles directement.
Les tenseurs ont été vérifiés via leurs métadonnées et les rapports de Phase 1–2.

### 5.1 Volumétrie par dossier

| Dossier | Fichiers | Taille | Rôle |
|---|---:|---:|---|
| `src/` | 45 | 0,7 Mo | Code des phases 1–4 |
| `scripts/` | 18 | 0,3 Mo | Évaluation finale, analyse d'erreurs, pipeline Phase 5 |
| `notebooks/` | 6 | 24,3 Mo | Notebooks pédagogiques 01–05 et 07, tous exécutés |
| `streamlit_app/` | 21 | 0,5 Mo | Application de démonstration |
| `data/reports/` | 208 | 54,5 Mo | Rapports, métriques, figures |
| `models/` | 51 | 232,9 Mo | Checkpoints des phases 3 et 4 |

### 5.2 Fichiers de code source structurants

| Fichier | Phase | Fonction principale |
|---|---|---|
| `src/config.py` | 1–2 | Chemins, seed 42, ratios 70/15/15, doublon connu |
| `src/dataset_audit.py` | 1 | Audit metadata, tenseurs, associations, doublons |
| `src/preprocess.py` | 2 | Orchestration du prétraitement et des splits |
| `src/image_preprocessing.py` | 2 | Contrôle qualité images, statistiques, doublons |
| `src/text_preprocessing.py` | 2 | Nettoyage texte, TF-IDF, séquences GloVe |
| `src/transforms.py` | 2+ | Transformations train/val/test, normalisation |
| `src/data_loader.py` | 2 | Chargement des tenseurs et des tables |
| `src/eda.py` | 2 | Figures d'analyse exploratoire |
| `src/phase3/model.py` | 3 | MobileNetV3-Small + tête 150 classes |
| `src/phase3/train_image_only.py` | 3 | Warm-up 5 époques + fine-tuning 15 époques |
| `src/phase3/evaluate_image_only.py` | 3 | Évaluation unique du Test interne |
| `src/phase3_text/model.py` | 3 | Modèles E2, E3, E4 et masque PAD |
| `src/phase3_text/train_text_only.py` | 3 | Entraînement des quatre expériences texte |
| `src/phase3_text/select_text_model.py` | 3 | Sélection E1–E4 sur F1 macro Validation |
| `src/phase4/features.py` | 4 | Extraction des représentations gelées |
| `src/phase4/fusion.py` | 4 | F1, F2, F3, entraînement et grille tardive |
| `src/phase4/train_multimodal.py` | 4 | Comparaison des fusions et sélection |
| `scripts/evaluate_phase4_test_once.py` | 4→5 | Évaluation Test scellée, une seule fois |
| `scripts/analyze_phase4_test_errors.py` | 6 | Analyse descriptive post hoc |
| `scripts/phase5_zero_shot/*.py` | 5 | Audit, gel, scellement, évaluation, vérification |

### 5.3 Notebooks pédagogiques (tous avec sorties exécutées)

| Notebook | Cellules code | Sorties | Contenu |
|---|---:|---:|---|
| `01_dataset_audit.ipynb` | 5 | 5/5 | Audit, vocabulaire, figures |
| `02_preprocessing.ipynb` | 10 | 10/10 | Tables, splits, TF-IDF/GloVe, EDA |
| `03_image_only.ipynb` | 13 | 13/13 | Architecture, courbes, résultats image |
| `04_text_only.ipynb` | 10 | 10/10 | Comparaison E1–E4, résultats texte |
| `05_multimodal.ipynb` | 20 | 20/20 | F1/F2/F3, sélection, analyse |
| `07_phase5_zero_shot.ipynb` | 10 | 10/10 | Protocole et résultats CLIP |

> **Note de numérotation.** Il n'existe pas de notebook `06_*.ipynb` : la phase 6
> (application Streamlit) n'a pas de notebook, et la phase 5 porte le numéro 07
> dans les noms de fichiers. Cette numérotation est une convention de projet,
> pas une erreur de calcul.

### 5.4 Résultats et figures

| Dossier | Contenu |
|---|---|
| `data/reports/figures/` | 17 figures d'audit et d'EDA (`audit_*`, `eda_*`) |
| `03_model_training/image_only/` | 17 fichiers + 9 figures |
| `03_model_training/text_only/` | 25 fichiers + 6 figures |
| `04_multimodal/` | 24 fichiers + 11 figures |
| `05_final_test_evaluation/` | 19 fichiers (métriques, prédictions, manifests) |
| `06_error_analysis/` | 31 fichiers + 13 figures |
| `07_zero_shot/` | 18 fichiers + 11 figures |

---

## 6. Environnement d'exécution réel

| Élément | Valeur constatée | Source |
|---|---|---|
| Système | Windows 10 (10.0.26300) | `metrics.json` Phase 3 |
| Python | 3.11.0 | `preprocessing_summary.json` |
| PyTorch | 2.15.0+cpu | `metrics.json`, `environment_info()` |
| Torchvision | 0.29.2+cpu | `metrics.json` Phase 3 |
| scikit-learn | 1.9.1 | `preprocessing_summary.json` |
| NumPy | 2.4.6 | idem |
| pandas | 3.1.1 | idem |
| SciPy | 1.17.1 | idem |
| Transformers | 5.27.0 | `zero_shot_config.json` |
| Streamlit | 1.68.0 | environnement courant |
| Matériel | CPU uniquement, 12 threads, 14,88 Go RAM | `metrics.json` |
| Device | `cpu` | partout |

### 6.1 Écart entre `requirements.txt` et l'environnement réel

`requirements.txt` déclare des bornes minimales (`torch>=2.0`, `scikit-learn>=1.4`,
`streamlit>=1.68`, etc.) qui sont **compatibles** avec les versions installées, mais :

- il **ne déclare pas** `transformers`, `huggingface_hub` ni `psutil`, pourtant
  requis par la Phase 5 et l'extraction de features ;
- il ne fixe aucune version exacte, donc une réinstallation peut produire un
  environnement différent de celui des résultats.

**Ce que le code confirme :** les résultats ont été produits avec les versions du
tableau ci-dessus. **Ce qui reste à vérifier :** la reproductibilité exacte sur une
autre machine, faute de verrouillage (`pip freeze` absent du dépôt).

---

## 7. Table des modèles et de leurs paramètres

| Modèle | Type | Paramètres | Entrée | Sortie |
|---|---|---:|---|---|
| Image-only | MobileNetV3-Small + tête | **1 299 382** (960 566 entraînables au fine-tuning) | 3×128×128 | 150 logits |
| E1 | TF-IDF + LinearSVC | 2 261 100 | 15 073 | 150 scores |
| E2 | TF-IDF + MLP | **3 897 494** | 15 073 | 150 logits |
| E3 | GloVe moyen + MLP | 51 606 | 50 | 150 logits |
| E4 | GloVe + TextCNN + attention | 168 867 | 10×32 | 150 logits |
| F1 | Fusion tardive (grille α) | **0** (aucun apprentissage) | 2×150 probabilités | 150 probabilités |
| **F2** | **Fusion précoce apprise** | **236 950** | 512 + 256 | 150 logits |
| F3 | Fusion à portes | 237 719 | 512 + 256 | 150 logits |
| CLIP ViT-B/32 | Vision-langage gelé | **151 277 313** | 224×224 + texte | Similarité 512d |

---

## 8. Résultats globaux (rappel)

| Étape | Métrique de sélection | Valeur Validation | Valeur Test |
|---|---|---:|---:|
| Image-only | F1 macro | 44,41 % | 44,40 % |
| Text-only E2 | F1 macro | 69,41 % | 67,98 % |
| F1 tardive | F1 macro | 73,69 % | non évaluée |
| **F2 seed 44** | **F1 macro** | **75,48 %** | **70,71 %** |
| F3 (moyenne 3 seeds) | F1 macro | 67,25 % | non évaluée |
| CLIP ZS-2 | Top-1 | — | 69,11 % (50 Unseen) |

---

## 9. Contradictions et points de vigilance

| # | Constat | Où | Ce que l'implémentation confirme |
|---|---|---|---|
| C1 | Le README présente les phases 3 à 7 comme « à venir » | `README.md`, §10 | Les phases 3, 4, 5 et l'application existent réellement et sont documentées |
| C2 | Le README indique la Phase 2 « en attente de validation » | `README.md`, §10 | Aucun procès-verbal de validation n'existe ; les phases aval ont consommé les artefacts, ce qui vaut validation implicite, pas formelle |
| C3 | `requirements.txt` ne liste pas `transformers`, `huggingface_hub`, `psutil` | `requirements.txt` | La Phase 5 et l'extraction de features en dépendent |
| C4 | Le tenseur `imgs_train_val_128x128.pth` contient 8 855 lignes | `preprocessing_summary.json` | Seules 8 854 sont utilisées : le doublon 40339 est exclu des tables |
| C5 | Le notebook 06 est absent et la Phase 5 est numérotée 07 | `notebooks/` | Convention de nommage, pas de perte de code |
| C6 | La précision du Test F2 (71,48 %) est proche du zéro-shot CLIP (69,11 %) | rapports 05 et 07 | Les jeux et les tâches diffèrent : 150 Seen vs 50 Unseen, entraîné vs zéro-shot |

> **Règle de lecture appliquée dans toute cette documentation :** en cas de
> divergence entre un ancien rapport et le code, c'est le **code exécuté et les
> artefacts de résultats** qui font foi. Les divergences sont signalées, jamais
> corrigées en silence.

---

## 10. Ce qui a été exécuté, ce qui est seulement documenté

| Élément | Statut |
|---|---|
| Audit, prétraitement, splits, TF-IDF, GloVe | Exécuté et sauvegardé |
| Entraînement Image-only | Exécuté (checkpoint `best.pt`) |
| Entraînement E1–E4 | Exécuté (checkpoints et métriques) |
| Extraction des features gelées | Exécuté (caches `.npy` + manifest) |
| Entraînement F1/F2/F3 | Exécuté (3 seeds pour F2/F3) |
| Évaluation Test F2 | Exécutée une seule fois, après sélection |
| Analyse d'erreurs | Exécutée, sans rechargement de modèle |
| CLIP zéro-shot | Exécuté avec labels scellés puis déscellés |
| Application Streamlit | Code présent, démarrage non relancé pendant cette mission |
| Réentraînement pendant cette documentation | **Aucun** |

---

## 11. Limites générales du projet

1. **Test interne uniquement** : 1 329 images, pas de validation externe.
2. **Une seule graine de production** : F2 seed 44 ; les seeds 42 et 43 servent à
   la robustesse, pas à l'évaluation finale.
3. **CPU et 128×128** : résolution volontairement basse pour tenir en mémoire.
4. **Texte en anglais** : les descriptions CUB sont anglaises ; l'application
   accepte du texte anglais.
5. **Confiance non calibrée** : ECE de 0,239 en validation, erreurs confiantes
   possibles.
6. **Résultats zéro-shot non comparables** aux résultats supervisés.
7. **Pas de verrouillage des dépendances** : reproductibilité exacte non garantie.

---

## 12. Documents du dossier

| Fichier | Contenu |
|---|---|
| `00_MASTER_PROJECT_DOCUMENTATION.md` | Document maître, index et synthèse |
| `01_project_overview.md` | Le présent document |
| `02_dataset_and_preprocessing.md` | Dataset, audit, splits, TF-IDF, GloVe |
| `03_phase3_unimodal.md` | Modèles image et texte |
| `04_phase4_multimodal.md` | F1/F2/F3 et sélection |
| `05_final_test_and_error_analysis.md` | Test final et analyse d'erreurs |
| `06_phase5_zero_shot_clip.md` | CLIP zéro-shot |
| `07_streamlit_application.md` | Application de démonstration |
| `08_global_results_and_limitations.md` | Synthèse critique |
| `09_oral_defense_and_questions.md` | Soutenance orale et 50+ questions |
| `10_glossary_and_derja_explanations.md` | Glossaire et explications en derja |
