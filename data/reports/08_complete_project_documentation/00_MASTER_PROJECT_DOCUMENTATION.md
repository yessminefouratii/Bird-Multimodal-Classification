# 00 — Documentation maîtresse du projet BirdVision AI

**Projet :** classification multimodale d'espèces d'oiseaux (image + texte)
**Dataset :** CUB-200-2011
**Modèle final supervisé :** F2 (fusion précoce), seed 44
**Modèle zéro-shot :** CLIP ViT-B/32, gelé
**Date de rédaction :** 2026-12-10
**Nature :** documentation **rétrospective et en lecture seule**. Aucun
entraînement, aucune réévaluation, aucune prédiction, aucun artefact du projet
n'a été créé, modifié ou supprimé pendant cette mission.

---

## 1. Objet de ce document

Ce document est le **point d'entrée** de la documentation complète. Il répond à
quatre questions :

1. **Que contient le projet ?** Inventaire des fichiers réellement analysés.
2. **Où est le code important ?** Table des fonctions et de leur emplacement.
3. **Quels modèles et quels chiffres ?** Table des paramètres et table de toutes
   les métriques.
4. **Qu'est-ce qui reste incertain ?** Liste des points à vérifier, des
   contradictions et des éléments non vérifiables.

Il ne remplace pas les chapitres thématiques : il les **cartographie**.

---

## 2. Carte des documents

| # | Document | Contenu | Quand le lire |
|---|---|---|---|
| **00** | `00_MASTER_PROJECT_DOCUMENTATION.md` | Synthèse, inventaire, tables globales, points à vérifier | En premier, puis en dernier |
| **01** | `01_project_overview.md` | Contexte, problématique, hypothèses, architecture générale | Avant la soutenance |
| **02** | `02_dataset_and_preprocessing.md` | CUB-200-2011, audit, splits, images, TF-IDF, GloVe | Pour les questions dataset |
| **03** | `03_phase3_unimodal.md` | MobileNetV3-Small, E1–E4, résultats unimodaux | Pour les questions image/texte |
| **04** | `04_phase4_multimodal.md` | F1/F2/F3, sélection, McNemar, calibration | Pour les questions fusion |
| **05** | `05_final_test_and_error_analysis.md` | Test final, IC, strict, espèces, confusions, erreurs | Pour les résultats finaux |
| **06** | `06_phase5_zero_shot_clip.md` | CLIP, prompts, cosinus, scellement, résultats Unseen | Pour les questions zéro-shot |
| **07** | `07_streamlit_application.md` | Application, pipeline réel, validation, limites | Pour la démo |
| **08** | `08_global_results_and_limitations.md` | Comparaisons, significativité, limites, travaux futurs | Pour la discussion |
| **09** | `09_oral_defense_and_questions.md` | Script oral, 76 questions/réponses, glossaire, derja | Pour réviser |
| **10** | `10_glossary_and_derja_explanations.md` | Glossaire détaillé et fiches derja | Pour reformuler simplement |

> **Ordre de lecture conseillé pour le jury :** 01 → 02 → 03 → 04 → 05 → 06 →
> 07 → 08. Les documents 09 et 10 sont des outils de préparation, pas des
> chapitres de résultats.

---

## 3. Identité du projet en une page

### 3.1 Chiffres structurants

| Élément | Valeur | Source |
|---|---:|---|
| Images brutes | 11 788 | `01_dataset_audit_report.md` |
| Images après retrait du doublon | **11 787** | `preprocessing_summary.json` |
| Descriptions brutes | 117 880 | audit |
| Descriptions après nettoyage | **117 870** | `preprocessing_summary.json` |
| Espèces | 200 | CUB-200-2011 |
| Classes Seen | **150** | split officiel |
| Classes Unseen | **50** | split officiel |
| Images Seen exploitables | 8 854 | tables finales |
| Train / Validation / Test | **6 197 / 1 328 / 1 329** | `preprocessing_summary.json` |
| Images zéro-shot | **2 933** | tenseur Unseen |
| Descriptions d'entraînement | 61 970 | TF-IDF |
| Vocabulaire TF-IDF | 15 073 | `tfidf_config.json` |

### 3.2 Chaîne expérimentale

```mermaid
flowchart LR
    A[Archive CUB<br/>tenseurs + metadata] --> B[Phase 1<br/>Audit]
    B --> C[Phase 2<br/>Prétraitement]
    C --> D[Phase 3<br/>Image-only]
    C --> E[Phase 3<br/>Text-only E1-E4]
    D --> F[Phase 4<br/>F1 / F2 / F3]
    E --> F
    F --> G[Phase 5<br/>Test scellé]
    G --> H[Analyse d'erreurs]
    C --> I[Phase 5<br/>CLIP zéro-shot]
    I --> J[Application Streamlit]
    H --> J
```

### 3.3 Résultats en quatre lignes

| Modèle | Jeu | Accuracy | F1 macro | Top-5 |
|---|---|---:|---:|---:|
| Image-only | Test interne, 1 329 | 44,70 % | 44,40 % | 72,69 % |
| Text-only E2 | Test interne, 1 329 | 68,70 % | 67,98 % | 90,37 % |
| **Fusion F2 seed 44** | **Test interne, 1 329** | **71,48 %** | **70,71 %** | **91,95 %** |
| CLIP ZS-2 | 50 Unseen, 2 933 | 69,11 % | 67,41 % | 95,33 % |

> Les 69,11 % du zéro-shot ne sont **pas** comparables aux 71,48 % de F2 :
> 50 classes contre 150, autre split, autre protocole.

---

## 4. Inventaire des fichiers analysés

### 4.1 Vue par répertoire

| Répertoire | Fichiers | Dont code | Rôle |
|---|---:|---:|---|
| `src/` | 89 | 45 `.py` | Audit, prétraitement, phases 3 et 4 |
| `scripts/` | 24 | 18 `.py` | Test final, analyse d'erreurs, Phase 5 |
| `notebooks/` | 6 | 6 `.ipynb` | Un notebook par phase exécutée |
| `streamlit_app/` | 33 | 15 `.py` | Application de démonstration |
| `app/` | 2 | — | Ancienne structure d'application |
| `models/` | 51 | 19 `.pt` | Checkpoints des expériences |
| `data/processed/` | 72 | — | Tables, tenseurs dérivés, TF-IDF, GloVe |
| `data/reports/` | 6 sous-dossiers + `figures/` | — | Rapports, JSON, CSV, 67 PNG |

### 4.2 Détail des rapports

| Dossier | Fichiers | Dont figures | Contenu principal |
|---|---:|---:|---|
| `data/reports/figures/` | 17 | 17 | EDA et figures transversales |
| `data/reports/03_model_training/` | 57 | 15 | Image-only (17 + 9 fig.) et text-only (25 + 6 fig.) |
| `data/reports/04_multimodal/` | 35 | 11 | Sélection, seeds, grid, gates, calibration |
| `data/reports/05_final_test_evaluation/` | 19 | 0 | Métriques Test, IC, strict, manifestes |
| `data/reports/06_error_analysis/` | 44 | 13 | Confusions, confiance, deltas, risk-coverage |
| `data/reports/07_zero_shot/` | 29 | 11 | Audit, config, métriques, hashes, figures |

### 4.3 Fichiers pivots (les plus importants)

| Fichier | Pourquoi il fait foi |
|---|---|
| `data/reports/preprocessing_summary.json` | Vérité des splits, du nettoyage, du TF-IDF |
| `data/processed/text/tfidf_config.json` | Paramètres exacts du vectoriseur |
| `data/processed/text/glove_config.json` | Longueur, couverture, vocabulaire |
| `src/phase3/config.py` | Hyperparamètres image |
| `src/phase3_text/config.py` | Hyperparamètres texte |
| `src/phase4/config.py` | Hyperparamètres fusion |
| `data/reports/03_model_training/image_only/metrics.json` | Métriques image Val/Test |
| `data/reports/03_model_training/text_only/selection.json` | Classement E1–E4 |
| `data/reports/04_multimodal/selection.json` | Sélection F2, seed 44 |
| `data/reports/04_multimodal/statistical_analysis.json` | McNemar, bootstrap, Holm |
| `data/reports/05_final_test_evaluation/metrics.json` | **Métriques finales officielles** |
| `data/reports/06_error_analysis/error_analysis_report.md` | Typologie des erreurs |
| `data/reports/07_zero_shot/zero_shot_report.md` | Résultats zéro-shot |
| `data/reports/07_zero_shot/zero_shot_checks.json` | 12 contrôles d'intégrité |
| `models/phase4/fusion/f2/seed44.pt` | Checkpoint final (hash vérifié) |

### 4.4 Notebooks

| Notebook | Cellules code | Sorties | Statut |
|---|---:|---|---|
| `01_dataset_audit.ipynb` | 5 | Présentes | Exécuté |
| `02_preprocessing.ipynb` | 10 | Présentes | Exécuté |
| `03_image_only.ipynb` | 13 | Présentes | Exécuté |
| `04_text_only.ipynb` | 10 | Présentes | Exécuté |
| `05_multimodal.ipynb` | 20 | Présentes | Exécuté |
| `07_phase5_zero_shot.ipynb` | 10 | Présentes | Exécuté |

> Il n'existe **pas** de `06_*.ipynb`. La Phase 5 est numérotée 07, et
> l'application Streamlit n'a pas de notebook dédié. C'est une convention de
> nommage, pas un oubli de code.

---

## 5. Fonctions importantes et emplacements

### 5.1 Phase 1–2 : audit et prétraitement

| Fonction | Fichier | Rôle |
|---|---|---|
| `load_torch_file` | `src/dataset_audit.py` | Chargement sécurisé des tenseurs |
| `find_duplicate_groups` | `src/dataset_audit.py` | Détection des doublons exacts |
| `audit_images` | `src/dataset_audit.py` | Vérification 64/128/256 |
| `audit_text_file` | `src/dataset_audit.py` | Alignement ligne à ligne |
| `build_image_base` | `src/data_loader.py` | Table image de référence |
| `remove_duplicate_image` | `src/data_loader.py` | Retrait de 40339 |
| `stratified_split` | `src/data_loader.py` | Split stratifié seed 42 |
| `build_caption_table` | `src/data_loader.py` | Jointure image ↔ 10 descriptions |
| `verify_splits` | `src/data_loader.py` | Contrôle d'étanchéité |
| `build_train_transform` | `src/transforms.py` | Augmentation Train |
| `build_eval_transform` | `src/transforms.py` | Prétraitement Val/Test |
| `compute_train_normalization` | `src/image_preprocessing.py` | Statistiques CUB |
| `clean_text` | `src/text_preprocessing.py` | Nettoyage texte |
| `text_for_tfidf` | `src/text_preprocessing.py` | Retrait des stop words |
| `fit_tfidf_caption` | `src/text_preprocessing.py` | TF-IDF ajusté sur Train |
| `aggregate_caption_tfidf_by_image` | `src/text_preprocessing.py` | Moyenne + L2 |
| `build_glove_arrays` | `src/text_preprocessing.py` | Séquences 10 × 32 |

### 5.2 Phase 3 : modèles unimodaux

| Fonction / classe | Fichier | Rôle |
|---|---|---|
| `build_model` | `src/phase3/model.py` | MobileNetV3 + tête 150 |
| `freeze_backbone` | `src/phase3/model.py` | Gel du backbone |
| `unfreeze_last_blocks` | `src/phase3/model.py` | Dégel blocs 10–11 |
| `assert_trainable_state` | `src/phase3/model.py` | Contrôle du gel |
| `parameter_counts` | `src/phase3/model.py` | 1 299 382 / 960 566 |
| `run_warmup` | `src/phase3/train_image_only.py` | 5 époques tête seule |
| `run_finetune` | `src/phase3/train_image_only.py` | 15 époques blocs 10–11 |
| `evaluate_loader` | `src/phase3/train_image_only.py` | Métriques Val/Test |
| `TrainLinearSVM` (logique) | `src/phase3_text/train_text_only.py` | E1 |
| `TFIDFMLP` | `src/phase3_text/model.py` | E2 |
| `GloVeMeanMLP` | `src/phase3_text/model.py` | E3 |
| `TextCNNEncoder` / `TextCNNClassifier` | `src/phase3_text/model.py` | E4 |
| `masked_global_max_pool` | `src/phase3_text/model.py` | Pooling masqué |
| `caption_dropout_mask` | `src/phase3_text/model.py` | Dropout de descriptions |
| `select_text_model` (logique) | `src/phase3_text/select_text_model.py` | Sélection E1–E4 |

### 5.3 Phase 4 : fusion

| Fonction / classe | Fichier | Rôle |
|---|---|---|
| `EarlyFusion` | `src/phase4/fusion.py` | F2, 236 950 paramètres |
| `GatedFusion` | `src/phase4/fusion.py` | F3, 237 719 paramètres |
| `build_fusion_model` | `src/phase4/fusion.py` | Construction par clé |
| `expected_parameter_count` | `src/phase4/fusion.py` | Contrôle de taille |
| `late_fusion_grid` | `src/phase4/fusion.py` | F1, α 0–0,50 |
| `train_fusion` | `src/phase4/fusion.py` | Boucle d'entraînement |
| `evaluate_fusion` | `src/phase4/fusion.py` | Évaluation Val |
| `gate_statistics` | `src/phase4/fusion.py` | Moyenne, std, min, max |
| `extract_all` | `src/phase4/features.py` | Extraction `v512` / `h256` |
| `verify_cached` | `src/phase4/features.py` | Contrôle des features |
| `strict_val_mask` | `src/phase4/data.py` | Sous-ensemble strict Validation |
| `_mcnemar` | `src/phase4/report_multimodal.py` | Test apparié |
| `_stratified_bootstrap` | `src/phase4/report_multimodal.py` | IC 3 000 tirages |
| `_calibration` | `src/phase4/report_multimodal.py` | ECE |
| `_selection_decision` | `src/phase4/train_multimodal.py` | Règle prédéfinie |

### 5.4 Phase 5 et application

| Fonction / classe | Fichier | Rôle |
|---|---|---|
| `load_clip` | `scripts/phase5_zero_shot/clip_model.py` | Chargement gelé |
| `encode_text_prototypes` | `scripts/phase5_zero_shot/clip_model.py` | ZS-1 / ZS-2 |
| `encode_chunk` | `scripts/phase5_zero_shot/encode_images.py` | Embeddings image |
| `run_variant` | `scripts/phase5_zero_shot/classify.py` | Scores cosinus |
| `seal_labels` (logique) | `scripts/phase5_zero_shot/seal_labels.py` | Scellement |
| `verify_final` | `scripts/phase5_zero_shot/verify_final.py` | 12 contrôles |
| `predict_bird` | `streamlit_app/services/inference.py` | Pipeline F2 réel |
| `load_models` | `streamlit_app/services/prediction.py` | Hashes + architectures |
| `preprocess_text` | `streamlit_app/services/preprocessing.py` | TF-IDF + `h256` |
| `load_image_bytes` | `streamlit_app/services/preprocessing.py` | Validation image |

---

## 6. Table des paramètres des modèles

| Modèle | Composant | Paramètres | Entraînables | Remarque |
|---|---|---:|---:|---|
| **Image-only** | Backbone MobileNetV3-Small | 927 008 | 0 (gelé) | ImageNet |
| | Tête 576 → 512 → 150 | 372 374 | 372 374 | Warm-up |
| | **Total** | **1 299 382** | **372 374** (warm-up) | |
| | Total en fine-tuning | 1 299 382 | **960 566** | Blocs 10–11 + tête |
| | Gelés en fine-tuning | — | 338 816 | Blocs 0–9 et 12 |
| **E1** | TF-IDF + LinearSVC | 2 261 100 | 2 261 100 | 15 073 × 150 + biais |
| **E2** | TF-IDF + MLP | 3 897 494 | 3 897 494 | 15 073→256→150 |
| **E3** | GloVe moyen + MLP | 51 606 | 51 606 | 50→256→150 |
| **E4** | TextCNN + attention | 168 867 | **81 367** | Embeddings gelés |
| **F1** | Fusion tardive | **0** | 0 | α appris par grille |
| **F2** | Fusion précoce | **236 950** | 236 950 | 768→256→150 |
| **F3** | Fusion à portes | **237 719** | 237 719 | Gate 512→1 |
| **CLIP** | ViT-B/32 | **151 277 313** | 0 | Gelé |

### 6.1 Détail de F2

| Composant | Paramètres |
|---|---:|
| `LayerNorm(512)` | 1 024 |
| `LayerNorm(256)` | 512 |
| `Linear(768 → 256)` | 196 864 |
| `Linear(256 → 150)` | 38 550 |
| **Total** | **236 950** |

### 6.2 Détail de F3

| Composant | Paramètres |
|---|---:|
| `LayerNorm(512)` + `LayerNorm(256)` | 1 536 |
| `Linear(512 → 256)` | 131 328 |
| `Linear(256 → 256)` | 65 792 |
| `Gate Linear(512 → 1)` | 513 |
| `Linear(256 → 150)` | 38 550 |
| **Total** | **237 719** |

### 6.3 Détail du backbone image

| Bloc | Paramètres | Dégelé en fine-tuning |
|---|---:|---|
| `features[0]` | 464 | Non |
| `features[1]` | 744 | Non |
| `features[2]` | 3 864 | Non |
| `features[3]` | 5 416 | Non |
| `features[4]` | 13 736 | Non |
| `features[5]` | 57 264 | Non |
| `features[6]` | 57 264 | Non |
| `features[7]` | 21 968 | Non |
| `features[8]` | 29 800 | Non |
| `features[9]` | 91 848 | Non |
| `features[10]` | 294 096 | **Oui** |
| `features[11]` | 294 096 | **Oui** |
| `features[12]` | 56 448 | Non |

---

## 7. Table de toutes les métriques

### 7.1 Modèles supervisés — Validation

| Modèle | Accuracy | Préc. macro | Rappel macro | F1 macro | F1 pondéré | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Image-only | 44,95 % | 48,46 % | 45,07 % | 44,41 % | 44,27 % | 67,85 % | 75,60 % |
| E1 LinearSVC | 67,39 % | — | — | 66,83 % | 66,75 %* | 83,43 %* | 88,70 %* |
| **E2 MLP** | **69,58 %** | 70,99 % | 69,67 % | **69,41 %** | 69,31 % | 86,67 % | 91,64 % |
| E3 GloVe MLP | 32,91 % | — | — | 29,45 % | 29,42 %* | 53,39 %* | 63,18 % |
| E4 TextCNN | 66,87 % | — | — | 66,43 % | 66,32 %* | 84,04 %* | 90,44 %* |
| F1 tardive | 73,80 % | 75,37 % | 73,86 % | 73,69 % | 73,62 % | 89,31 % | 92,92 % |
| F2 seed 44 | **75,53 %** | 77,51 % | 75,59 % | **75,48 %** | 75,40 % | 89,76 % | 93,37 % |
| F2 moyenne 3 seeds | 75,10 % | — | — | 74,90 % | — | 89,68 % | 93,00 % |
| F3 moyenne 3 seeds | 67,85 % | — | — | 67,25 % | — | 84,29 % | 89,11 % |

\* Les valeurs marquées d'un tiret ne sont pas publiées dans le fichier agrégé
correspondant. Les colonnes `val_f1_weighted`, `val_top3_accuracy` et
`val_top5_accuracy` de E1/E3/E4 proviennent directement de `experiments.csv`.

### 7.2 Modèles supervisés — Test interne (1 329 images)

| Modèle | Accuracy | Préc. macro | Rappel macro | F1 macro | F1 pondéré | Top-3 | Top-5 | Loss CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Image-only | 44,70 % | 48,94 % | 44,80 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % | 2,2180 |
| Text E2 | 68,70 % | 69,92 % | 68,57 % | 67,98 % | 68,07 % | 86,00 % | 90,37 % | 1,5009 |
| **F2 seed 44** | **71,48 %** | **72,88 %** | **71,35 %** | **70,71 %** | **70,81 %** | **88,64 %** | **91,95 %** | **1,2216** |

### 7.3 Sous-ensemble strict — Test (373 images, 142 classes)

| Modèle | Accuracy | F1 macro (présentes) | F1 macro (150) | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|
| Text E2 | 64,08 % | 57,08 % | — | 80,97 % | 86,33 % |
| **F2 seed 44** | **66,22 %** | **63,43 %** | **60,89 %** | **83,91 %** | **87,67 %** |

### 7.4 Zéro-shot (50 classes Unseen, 2 933 images)

| Variante | Top-1 | Top-3 | Top-5 | Préc. macro | Rappel macro | F1 macro | F1 pondéré |
|---|---:|---:|---:|---:|---:|---:|---:|
| ZS-1 | 68,91 % | 89,84 % | 95,09 % | 70,66 % | 69,12 % | 67,10 % | 66,95 % |
| **ZS-2** | **69,11 %** | **90,56 %** | **95,33 %** | **71,27 %** | **69,30 %** | **67,41 %** | **67,27 %** |

### 7.5 Incertitude et tests statistiques

| Indicateur | Valeur | Contexte |
|---|---:|---|
| IC 95 % accuracy F2 | **[68,92 % ; 73,97 %]** | Test, 1 000 bootstraps |
| IC 95 % F1 macro F2 | **[67,31 % ; 71,90 %]** | Test, 1 000 bootstraps |
| IC 95 % accuracy strict | [61,39 % ; 70,78 %] | 373 images |
| IC 95 % F1 strict | [54,33 % ; 64,32 %] | 373 images |
| McNemar F2 vs F1 | p = **0,0826** | Validation |
| McNemar F2 vs texte | p = **4,78e−8** | Validation |
| McNemar F1 vs texte | p = **4,04e−7** | Validation |
| Bootstrap Δ F1 F2−F1 | [−0,01 ; +3,59] pt | Validation, 3 000 tirages |
| Bootstrap Δ acc ZS-2−ZS-1 | [−0,51 ; +0,92] pt | 2 933 images |
| Bootstrap Δ F1 ZS-2−ZS-1 | [−0,43 ; +1,09] pt | 2 933 images |
| ECE F2 | **0,2393** | Validation |
| Confiance moyenne F2 | 0,5159 | Validation |
| Confiance correctes / incorrectes | 0,6053 / 0,2873 | Test |

### 7.6 Écarts Validation → Test (F2)

| Métrique | Validation | Test | Δ |
|---|---:|---:|---:|
| Accuracy | 75,53 % | 71,48 % | **−4,04 pt** |
| Précision macro | 77,51 % | 72,88 % | −4,63 pt |
| Rappel macro | 75,59 % | 71,35 % | −4,24 pt |
| F1 macro | 75,48 % | 70,71 % | **−4,77 pt** |
| F1 pondéré | 75,40 % | 70,81 % | −4,59 pt |
| Top-3 | 89,76 % | 88,64 % | −1,12 pt |
| Top-5 | 93,37 % | 91,95 % | −1,42 pt |
| Accuracy strict | 74,53 % | 66,22 % | **−8,31 pt** |
| F1 strict (classes présentes) | 68,40 % | 63,43 % | **−4,97 pt** |

### 7.7 Sous-ensemble strict — Validation (369 images)

| Modèle | F1 macro strict |
|---|---:|
| Image-only | 37,07 % |
| Text E2 | 61,98 % |
| F1 tardive | 66,68 % |
| F2 moyenne 3 seeds | 65,90 % |
| F2 seed 44 | **68,40 %** |

---

## 8. Traçabilité des phases

| Phase | Code | Artefacts | Rapport | Notebook | Test utilisé ? |
|---|---|---|---|---|---|
| 1 — Audit | `src/dataset_audit.py` | `audit_summary.json`, figures | `01_dataset_audit_report.md` | 01 | Non |
| 2 — Prétraitement | `src/preprocess.py`, `text_preprocessing.py`, `image_preprocessing.py` | tables, tenseurs, TF-IDF, GloVe | `02_preprocessing_report.md` | 02 | Non |
| 3 — Image | `src/phase3/` | `best.pt`, `metrics.json` | `03_image_only_report.md` | 03 | Oui, une fois |
| 3 — Texte | `src/phase3_text/` | `best.pt`, `selection.json` | `04_text_only_report.md` | 04 | Oui, une fois |
| 4 — Fusion | `src/phase4/` | checkpoints F2/F3, `selection.json` | `05_multimodal_report.md` | 05 | **Non, scellé** |
| 5 — Test final | `scripts/evaluate_phase4_test_once.py` | `metrics.json`, manifestes | `final_test_report.md` | — | **Oui, unique** |
| 5 — Erreurs | `scripts/analyze_phase4_test_errors.py` | 31 fichiers, 13 figures | `error_analysis_report.md` | — | Lecture seule |
| 5 — Zéro-shot | `scripts/phase5_zero_shot/` | 18 fichiers, 11 figures | `zero_shot_report.md` | 07 | Unseen |
| Application | `streamlit_app/` | — | `streamlit_app/README.md` | — | Non |

### 8.1 Environnement d'exécution constaté

| Élément | Valeur |
|---|---|
| Système | Windows 10 |
| Python | 3.11.0 |
| Matériel | CPU uniquement, 14,88 Go de RAM |
| torch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| scikit-learn | 1.9.1 |
| numpy | 2.4.6 |
| pandas | 3.1.1 |
| scipy | 1.17.1 |
| transformers | 5.27.0 |
| huggingface_hub | 2.6.0 |
| psutil | 7.2.2 |
| streamlit | 1.68.0 |
| altair | 6.3.0 |
| matplotlib | 3.11.2 |
| Pillow | 13.0.0 |
| joblib | 1.6.0 |
| nbformat | 5.11.1 |

> **Écart de déclaration.** `requirements.txt` ne mentionne ni `transformers`,
> ni `huggingface_hub`, ni `psutil`, pourtant nécessaires à la Phase 5. Aucune
> version n'est verrouillée : c'est une limite de reproductibilité.

---

## 9. Points à vérifier et éléments non vérifiables

### 9.1 Ce qui a été vérifié pendant cette mission

| Vérification | Méthode | Résultat |
|---|---|---|
| Existence de tous les rapports | Lecture directe | Oui |
| Cohérence des chiffres clés | Recoupement JSON ↔ CSV ↔ rapports | Oui, sauf exceptions listées |
| Versions des bibliothèques | `importlib.metadata` | Oui |
| Hashes des checkpoints | Lecture des manifestes | Oui |
| Notebooks exécutés | Présence des sorties | Oui |
| Absence de réentraînement | Aucun script d'entraînement lancé | Oui |

### 9.2 Points restant à vérifier (honnêteté)

| # | Point | Statut |
|---:|---|---|
| 1 | ECE calculé sur le Test | **Non calculé** ; seul l'ECE Validation existe |
| 2 | Variance de re-run de F2 | **Non mesurée** (une seule exécution par seed) |
| 3 | Sensibilité aux prompts CLIP | **Non mesurée** (7 templates figés, pas de grille) |
| 4 | Audit taxonomique exhaustif des labels de genre | **Non réalisé** ; `Sayornis` identifié par son nom |
| 5 | Test `AppTest` Streamlit | **Non relancé** pendant la mission |
| 6 | Latence réelle de l'application | **Non mesurée** dans un fichier |
| 7 | Reproductibilité sur une autre machine | **Non testée** |
| 8 | `pip freeze` complet | **Absent** du dépôt |
| 9 | Origine exacte du fichier GloVe | **Non documentée** dans le dépôt |
| 10 | Validation formelle de la Phase 2 | **Absente** ; validation implicite par usage aval |
| 11 | ECE du zéro-shot | **Non calculé** (scores non probabilistes) |
| 12 | Impact des descriptions CUB sur CLIP | **Non testé** (`captions_used = false`) |
| 13 | Nombre exact de classes CUB au niveau genre | **Non audité** exhaustivement |
| 14 | Comportement de l'application sur texte français | **Non quantifié** |
| 15 | Détection d'absence d'oiseau | **Non implémentée** |

### 9.3 Contradictions documentées

| # | Contradiction | Ce que dit le document | Ce que dit l'implémentation | Résolution |
|---:|---|---|---|---|
| 1 | README vs réalité | Phases 3–7 « à venir », Phase 2 « en attente » | Toutes les phases sont exécutées | Le code et les artefacts font foi |
| 2 | `requirements.txt` | Ne liste pas `transformers`, `huggingface_hub`, `psutil` | Ces paquets sont installés et utilisés | Dépendances réelles constatées |
| 3 | Tenseur 8 855 vs tables 8 854 | Le tenseur garde une ligne de trop | Les tables finales excluent 40339 | La table fait foi |
| 4 | ZS-2 : +0,20 vs +0,23 pt | Écart observé vs moyenne bootstrap | Les deux valeurs sont exactes | Les deux sont reportées |
| 5 | `Sayornis` à 0 % | Parfois présenté comme une espèce | C'est un genre | Explication partielle |
| 6 | Notebook 06 absent | Phase 5 numérotée 07 | Convention de nommage | Aucun code manquant |
| 7 | ECE 0,239 vs confiance 0,516 | Deux indicateurs différents | L'un est l'erreur de calibration, l'autre la confiance moyenne | Ne pas confondre |
| 8 | F1 strict 63,43 vs 60,89 | Deux périmètres de classes | Présentes vs 150 classes | Les deux sont légitimes |

### 9.4 Choix de forme, pas de résultat

| Sujet | Choix | Pourquoi |
|---|---|---|
| Matrice de confusion zéro-shot | `zero_shot_confusion_matrix.csv` = ZS-2 50 × 50 | Format canonique unique |
| Arrondis | 2 décimales en %, 4 en proportions | Lisibilité |
| Ordre des phases | 1, 2, 3, 4, 5, puis 7 | Le notebook 06 n'existe pas |
| Langue | Français, derja en arabe | Public tunisien |

---

## 10. Ce que la documentation ne fait pas

- Elle ne **réentraîne** aucun modèle.
- Elle ne **réévalue** pas le Test.
- Elle ne **génère** pas de nouvelles prédictions.
- Elle ne **modifie** ni notebook, ni script, ni checkpoint, ni CSV, ni figure.
- Elle ne **corrige** pas le README ni `requirements.txt` : elle signale.
- Elle ne **comble** pas les trous par des estimations non signalées.

---

## 11. Trois parcours de lecture

### Parcours « soutenance en 15 minutes »

1. `01` sections 1–2 (contexte et hypothèses).
2. `02` section 2 (splits) et section 5 (TF-IDF).
3. `03` section 2.5 et 3.7 (résultats unimodaux).
4. `04` sections 3 et 6 (F1/F2/F3 et sélection).
5. `05` sections 2 et 5 (Test et confusions).
6. `06` sections 6 et 7 (zéro-shot).
7. `08` section 3 (significativité) et section 6 (limites).

### Parcours « questions techniques »

1. `00` section 5 (fonctions) et 6 (paramètres).
2. `03` sections 2.1–2.3 et 3.3–3.5.
3. `04` sections 3.1–3.3.
4. `06` sections 2–4.
5. `10` pour reformuler.

### Parcours « vérification »

1. `00` section 9 (points à vérifier).
2. `08` section 7 (contradictions).
3. Les fichiers pivots listés en 4.3.

---

## 12. Conclusion

BirdVision AI est un projet **complet et exécuté**, pas une maquette :

- les données ont été auditées, nettoyées et découpées sans fuite ;
- deux branches unimodales ont été entraînées et comparées ;
- trois fusions ont été testées, une seule retenue par une règle prédéfinie ;
- le Test interne a été scellé et évalué une seule fois ;
- un sous-ensemble strict mesure la généralisation textuelle ;
- CLIP a été évalué en zéro-shot avec un gel des prédictions avant labels ;
- une application Streamlit sert le modèle réel avec vérification des hashes.

Le résultat central — **71,48 % d'accuracy et 70,71 % de F1 macro** pour F2 sur
1 329 images — n'est pas un record de l'état de l'art. C'est un résultat
**honnête, traçable et reproductible dans sa procédure**, accompagné de ses
limites : Test interne, une seule seed de production, calibration imparfaite,
résolution 128×128, dépendances non verrouillées.

La contribution principale est méthodologique : **un protocole expérimental
vérifiable**, documenté de l'audit jusqu'à l'application.
