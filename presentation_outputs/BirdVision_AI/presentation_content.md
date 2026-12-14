# BirdVision AI — contenu détaillé et notes orales

PowerPoint : `C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\presentation_outputs\BirdVision_AI\BirdVision_AI_presentation.pptx`

## Diapositive 1 — BirdVision AI

*Section :* —  
*Source :* CUB-200-2011 · projet universitaire · artefacts réels

Couverture
Couverture ; informations universitaires à compléter.

**Figures :** streamlit_app/assets/hero_goldfinch.png (non insérée en couverture pour préserver la composition ; disponible)

### Notes du présentateur

**Explication orale naturelle.** Bonjour. Je présente BirdVision AI, un projet universitaire de classification multimodale d'espèces d'oiseaux.

**Comment cela a été fait.** Le système combine une image et une description textuelle pour classifier parmi 150 classes Seen ; une évaluation zéro-shot séparée porte sur 50 classes Unseen avec CLIP.

**Pourquoi cette méthode.** L'objectif est de mesurer si la fusion apporte un gain scientifique par rapport aux modalités unimodales, sans masquer les limites.

**Résultats et interprétation.** Le modèle final F2 seed 44 obtient 71,48 % d'accuracy et 70,71 % de F1 macro sur le Test interne. CLIP ZS-2 obtient 69,11 % sur un autre périmètre. Ces résultats sont comparés uniquement dans leur périmètre respectif.

**Termes techniques à expliquer.** Multimodalité, classification fine, Seen / Unseen, F2, CLIP.

**Précautions scientifiques.** Aucune métrique inventée ; nom de l'étudiant, université, encadrant et année restent à compléter.

**Transition.** Je commence par la problématique scientifique.

## Diapositive 2 — Contexte et problématique

*Section :* Introduction  
*Source :* src/ + data/processed + data/reports/08_complete_project_documentation/01_project_overview.md

« La combinaison d'une image et d'une description textuelle améliore-t-elle la classification fine des espèces d'oiseaux par rapport à chaque modalité utilisée séparément ? »

- Vision / silhouette.
- Langage / descriptions.
- Fusion.
- Limites.

### Notes du présentateur

**Explication orale naturelle.** La classification fine d'oiseaux est difficile : plusieurs espèces peuvent se ressembler par la silhouette, les couleurs ou le fond, alors qu'un seul détail comme le bec, la queue ou le plumage peut être décisif.

**Comment cela a été fait.** Le projet compare une branche image, une branche texte et une fusion sur exactement les mêmes images de Test interne.

**Pourquoi cette méthode.** Une seule modalité peut être insuffisante ; la question est de savoir si les représentations sont complémentaires.

**Résultats et interprétation.** F2 dépasse le texte seul de 2,78 points d'accuracy et l'image seule de 26,78 points. Le gain est réel dans ce protocole, mais il ne signifie pas que F2 soit supérieur à F1 au sens statistique.

**Termes techniques à expliquer.** Classification fine, multimodalité, signal complémentaire, conditions d'évaluation.

**Précautions scientifiques.** Le gain n'est mesuré que sur CUB-200-2011 et sur le périmètre expérimental défini.

**Transition.** Je détaille maintenant les objectifs et les hypothèses testées.

## Diapositive 3 — Objectifs et hypothèses H1–H5

*Section :* Cadre expérimental  
*Source :* data/reports/08_complete_project_documentation/01_project_overview.md + data/reports/04_multimodal/selection.json

## Objectifs
- Quantifier la contribution des modalités image et texte.
- Comparer E1–E4, puis sélectionner la branche texte.
- Comparer F1, F2 et F3 sans utiliser le Test pour sélectionner.
- Retenir F2 seed 44 selon une règle prédéfinie.
- Évaluer le Test interne une seule fois et analyser les erreurs.
- Évaluer CLIP zéro-shot sur les 50 classes Unseen avec scellement des labels.

| Hypothèse | Formulation | Résultat | Preuve |
|---|---|---|---|
| H1 | Image seule au-dessus du hasard | Confirmée | 44,70 % vs 0,67 % |
| H2 | Texte > image | Confirmée | 68,70 % vs 44,70 % |
| H3 | Fusion > meilleures branches seules | Confirmée | +2,78 pt accuracy vs texte |
| H4 | Portes F3 pondèrent les modalités | Rejetée | F1 67,25 % ; gates → texte |
| H5 | CLIP zéro-shot reconnaît Unseen | Confirmée | 69,11 % vs 2,00 % hasard |

### Notes du présentateur

**Explication orale naturelle.** Je fixe d'abord les hypothèses pour éviter d'ajuster les conclusions après avoir vu les résultats.

**Comment cela a été fait.** Les choix sont sélectionnés sur Validation. Le Test interne final est évalué une seule fois pour F2. Le zéro-shot est un protocole séparé.

**Pourquoi cette méthode.** Cette discipline réduit la fuite de sélection et rend la comparaison reproductible.

**Résultats et interprétation.** H1, H2, H3 et H5 sont confirmées dans leur périmètre ; H4 est rejetée. H3 concerne le dépassement des meilleures branches seules, pas nécessairement la supériorité statistique de F2 contre F1.

**Termes techniques à expliquer.** Validation-only selection, Test scellé, hypothèses confirmées / rejetées.

**Précautions scientifiques.** Confirmée ne signifie pas causalité universelle ; rejetée ne signifie pas impossibilité de tout autre modèle à portes.

**Transition.** Je décris la chaîne complète du projet.

## Diapositive 4 — Vue globale du pipeline

*Section :* Architecture expérimentale  
*Source :* src/preprocess.py + src/phase3 + src/phase4 + scripts/evaluate_phase4_test_once.py + scripts/phase5_zero_shot

```mermaid
flowchart LR
    A[Audit] --> B[Prétraitement]
    B --> C[Modèles unimodaux]
    C --> D[Sélection E2]
    C --> E[Image]
    D --> F[Fusion F1/F2/F3]
    E --> F
    F --> G[Sélection F2 seed 44]
    G --> H[Test interne scellé]
    H --> I[Analyse des erreurs]
    B --> J[CLIP zéro-shot 50 Unseen]
    G --> K[Application Streamlit]
```

### Notes du présentateur

**Explication orale naturelle.** La présentation suit la chaîne Dataset → Audit → Prétraitement → modèles unimodaux → E2 → fusion → F2 → Test → erreurs → CLIP → application.

**Comment cela a été fait.** Chaque phase produit des artefacts réutilisés en lecture seule. Les features image et texte sont mises en cache pour la fusion.

**Pourquoi cette méthode.** Cette séparation permet de tester l'apport de la fusion sans réentraîner les branches.

**Résultats et interprétation.** E2 est sélectionné parmi E1–E4 ; F2 parmi F1/F2/F3 ; F2 seed 44 est la checkpoint final. Le sous-ensemble strict et les analyses post hoc n'influencent pas la sélection principale.

**Termes techniques à expliquer.** Features gelées, caches, checkpoint, pipeline, protocole scellé.

**Précautions scientifiques.** Le zéro-shot CLIP n'utilise pas les classes Seen ; l'application Streamlit sert F2 supervisé.

**Transition.** Je commence par les données.

## Diapositive 5 — CUB-200-2011 : périmètre et effectifs

*Section :* Dataset  
*Source :* data/reports/preprocessing_summary.json + data/processed/metadata/class_mapping.csv

| Élément | Valeur |
|---|---|
| Images brutes | 11 788 |
| Images finales | 11 787 |
| Descriptions | 117 870 |
| Espèces | 200 |
| Seen / Unseen | 150 / 50 |
| Train / Val / Test | 6 197 / 1 328 / 1 329 |
| Zero-shot | 2 933 |

### Notes du présentateur

**Explication orale naturelle.** CUB-200-2011 contient 200 espèces d'oiseaux. Le projet sépare 150 classes Seen pour la supervision et 50 classes Unseen pour le zéro-shot.

**Comment cela a été fait.** Le doublon exact 40339 a été retiré. Les 150 classes Seen contiennent 8 854 images ; les 50 Unseen contiennent 2 933 images.

**Pourquoi cette méthode.** Le split officiel préserve la séparation des classes et les classes Seen sont découpées en Train, Validation et Test.

**Résultats et interprétation.** Train 6 197, Validation 1 328, Test 1 329, Zero-shot 2 933 ; total 11 787. Il y a 10 descriptions par image, soit 117 870 descriptions après suppression du doublon.

**Termes techniques à expliquer.** Seen, Unseen, classes, images, descriptions, splits.

**Précautions scientifiques.** Le total original avant nettoyage est 11 788 images ; le tenseur source peut contenir une ligne supplémentaire qui n'est pas référencée.

**Transition.** Je détaille le contrôle qualité réalisé.

## Diapositive 6 — Phase 1 — Audit et contrôle qualité

*Section :* Dataset audit  
*Source :* src/dataset_audit.py + data/processed/splits/dropped_duplicates.csv + data/reports/figures/audit_duplicate_pair.png

- IDs `image_id` uniques.
- 10 descriptions par image.
- Ordre `image_row`, `tensor_index`, `image_ref`.
- Captions et métadonnées alignées.
- Classes `train_val` / `test` disjointes.
- Dimensions, dtype, plages et invalidités contrôlées.
- Recherche de doublons exacts et cross-split.
- Splits stratifiés sans intersection d'image_id.

**Doublon :** 40195 / 40339 ; 40339 retirée.

### Notes du présentateur

**Explication orale naturelle.** L'audit ne suppose pas que le dataset est correct : il vérifie les identifiants, l'alignement image-label-description, les dimensions, les splits et les doublons.

**Comment cela a été fait.** Le script vérifie 10 captions par image, l'ordre des tenseurs, les résolutions 64/128/256, le texte, les embeddings et les classes train_val / test.

**Pourquoi cette méthode.** Sans ces contrôles, une accuracy apparente pourrait refléter un décalage systématique ou une fuite.

**Résultats et interprétation.** Le doublon 40339 est exactement identique à 40195 aux résolutions 64, 128 et 256 ; 40195 est conservée et 40339 exclue. L'image conservée 40195 est dans le Test. La ligne supplémentaire du tenseur source n'est pas référencée par les tables finales.

**Termes techniques à expliquer.** IDs, alignement, doublon exact, leakage, tenseurs.

**Précautions scientifiques.** Aucun doublon exact restant entre splits selon l'audit ; les descriptions répétées entre splits ne sont pas une fuite image ↔ label.

**Transition.** Je présente les deux CSV construits.

## Diapositive 7 — Construction finale : dataset_images + dataset_captions

*Section :* Tables CSV  
*Source :* data/processed/dataset_images.csv + data/processed/dataset_captions.csv + src/data_loader.py

## dataset_images.csv
- `image_id`
- `image_index_full`
- `tensor_file`
- `tensor_index`
- `image_ref`
- `species_id`
- `species_name`
- `label`
- `pool`
- `n_captions`
- `n_unique_captions`
- `duplicate_group`
- `duplicate_role`
- `split`
- `image_row`

## dataset_captions.csv
- `image_row`
- `image_id`
- `species_id`
- `species_name`
- `label`
- `pool`
- `split`
- `caption_index`
- `caption_id`
- `description_original`
- `description_clean`
- `description_tfidf`
- `n_words`
- `n_chars`
- `has_unknown`
- `caption_row`

Jointure : `image_row` / `image_id`.

### Notes du présentateur

**Explication orale naturelle.** Deux tables permettent de garder une seule ligne par image et plusieurs descriptions par image sans dupliquer les informations visuelles.

**Comment cela a été fait.** `dataset_images.csv` porte l'image, son espèce, son label, sa source tensorielle et son split. `dataset_captions.csv` porte les 10 descriptions associées par `image_row`.

**Pourquoi cette méthode.** Cette séparation facilite la jointure multimodale, l'audit, la vectorisation TF-IDF et la construction des séquences GloVe.

**Résultats et interprétation.** Chaque image finale référence un tenseur existant ; `image_id`, `image_row`, `caption_id`, `caption_index`, `species_id`, `label`, `split` sont exploités. La représentation par deux tables évite de stocker dix fois la même image.

**Termes techniques à expliquer.** Schéma relationnel, clés de jointure, splits, labels.

**Précautions scientifiques.** Aucune colonne inventée : les noms indiqués sont ceux des CSV réels.

**Transition.** Je détaille les prétraitements image et texte.

## Diapositive 8 — Prétraitement des images

*Section :* Image pipeline  
*Source :* src/image_preprocessing.py + src/transforms.py + src/phase3/data.py + streamlit_app/services/preprocessing.py

| Mode | Transformations |
|---|---|
| Train | RandomResizedCrop(128, scale=(.75,1), ratio=(.9,1.1)) ; RandomHorizontalFlip(.5) ; ColorJitter(.2,.2,.2,.02) ; Normalize ImageNet |
| Validation / Test | Resize 128 ; ToTensor ; Normalize ImageNet |
| ImageNet mean | 0.485 ; 0.456 ; 0.406 |
| ImageNet std | 0.229 ; 0.224 ; 0.225 |

### Notes du présentateur

**Explication orale naturelle.** Les tenseurs sources sont RGB uint8 NCHW 128×128. En entraînement seulement, on applique une augmentation modérée. En Validation, Test et inférence, le pipeline est déterministe.

**Comment cela a été fait.** Train : RandomResizedCrop 128, scale 0.75–1.0, ratio 0.9–1.1 ; flip horizontal p=0.5 ; ColorJitter 0.2/0.2/0.2/0.02 ; ToTensor ; Normalize ImageNet.

**Pourquoi cette méthode.** Les oiseaux sont souvent centrés ; une augmentation trop agressive pourrait supprimer le bec, la tête ou le plumage. Pas de rotation.

**Résultats et interprétation.** Validation / Test : Resize 128×128 ; ToTensor ; Normalize. ImageNet mean [0.485,0.456,0.406], std [0.229,0.224,0.225]. Le modèle MobileNetV3-Small pré-entraîné reçoit des données alignées avec ImageNet.

**Termes techniques à expliquer.** Augmentation, normalisation, déterminisme, RandomResizedCrop, ColorJitter.

**Précautions scientifiques.** Les statistiques CUB calculées sont archivées mais ne remplacent pas ImageNet pour ce pipeline pré-entraîné.

**Transition.** Je passe au prétraitement textuel.

## Diapositive 9 — Prétraitement du texte : TF-IDF + GloVe

*Section :* NLP pipeline  
*Source :* src/text_preprocessing.py + data/processed/text/tfidf_config.json + data/processed/text/glove_config.json

| Bloc | Valeur |
|---|---|
| TF-IDF | 15 073 ; (1,2) ; min_df 2 ; max_df .95 ; max_features 30000 ; sublinear |
| Fit | 61 970 captions Train |
| Image-level | 10 vecteurs → moyenne → L2 |
| GloVe | 50d ; max_len 32 ; 1 750 vocab ; coverage 98.07 % |
| Truncation | 1.93 % ; 2 273 captions |
| Unknown | 5 961 tokens retirés |

### Notes du présentateur

**Explication orale naturelle.** Le texte original est nettoyé. `clean_text`, `text_for_tfidf`, `caption_to_glove_ids`, `build_glove_arrays`, `fit_tfidf_caption`, `aggregate_caption_tfidf_by_image`.

**Comment cela a été fait.** TF-IDF est ajusté uniquement sur les 61 970 descriptions Train. Paramètres : unigrammes + bigrammes, min_df=2, max_df=.95, max_features=30000, sublinear_tf=True ; vocabulaire réel 15 073.

**Pourquoi cette méthode.** Le vocabulaire ne peut pas être ajusté sur Validation, Test ou Unseen sans fuite. Les autres splits sont transformés.

**Résultats et interprétation.** Les 10 vecteurs TF-IDF sont moyennés puis normalisés L2 pour produire un vecteur par image. GloVe 50d, max_len 32, padding, troncature ; coverage 98,07 % ; 1 750 embeddings. E2 utilise les 15 073 dimensions TF-IDF. E3 utilise GloVe moyen. E4 utilise les séquences. Le texte domine parce que CUB contient des descriptions discriminantes.

**Termes techniques à expliquer.** TF-IDF, bigrammes, IDF, L2, GloVe, tokenization, padding, OOV.

**Précautions scientifiques.** 2 captions sans terme TF-IDF au niveau caption existent mais aucune image vide au niveau image ; `n_train_texts` dans un audit peut compter des textes uniques, pas contredire les 61 970 captions.

**Transition.** Je présente la répartition des données sans fuite.

## Diapositive 10 — Splits et prévention des fuites de données

*Section :* Validation protocol  
*Source :* data/reports/preprocessing_summary.json + src/phase4/preflight.py + data/reports/05_final_test_evaluation/verification.json

| Split | Images | Captions | Rôle | Classes |
|---|---|---|---|---|
| Train | 6197 | 61970 | Apprentissage | 150 |
| Validation | 1328 | 13280 | Sélection | 150 |
| Test | 1329 | 13290 | Final | 150 |
| Zero-shot | 2933 | 29330 | CLIP Unseen | 50 |

### Notes du présentateur

**Explication orale naturelle.** Train apprend les paramètres. Validation choisit architecture, hyperparamètres, époque et seed. Test interne mesure la généralisation après sélection. Zero-shot sépare 50 classes jamais vues.

**Comment cela a été fait.** Splits Train 6 197 / Val 1 328 / Test 1 329 pour les 150 classes. Les intersections d'image_id sont nulles. TF-IDF fit Train only.

**Pourquoi cette méthode.** Le scellement évite que le Test influence les décisions. Le protocole CLIP protège les labels Unseen et hache les prédictions avant de les lire.

**Résultats et interprétation.** Strict subset ne sert pas à sélectionner : il teste l'absence de correspondance textuelle exacte de même espèce dans Train. Validation strict n=369 ; Test strict n=373 ; définitions précises.

**Termes techniques à expliquer.** Data leakage, leakage textuel, test scellé, classes disjointes.

**Précautions scientifiques.** Certaines descriptions génériques sont répétées entre splits ; ce n'est pas une fuite image ↔ label. Cela motive le strict subset.

**Transition.** Je commence les modèles unimodaux.

## Diapositive 11 — Architecture Image-only : MobileNetV3-Small

*Section :* Phase 3 · image  
*Source :* src/phase3/model.py + src/phase3/config.py + models/phase3/image_only/model_summary.txt

```mermaid
flowchart LR
A[Image 128x128]-->B[MobileNetV3-Small]-->C[GAP 576]-->D[Dropout .2]-->E[Linear 576→512]-->F[Hardswish]-->G[Dropout .3]-->H[Linear 512→150]
```

| Paramètre | Valeur |
|---|---|
| Warm-up | 5 |
| Fine-tuning | 15 |
| Blocs dégelés | 10, 11 + classifier |
| Paramètres | 1 299 382 |

### Notes du présentateur

**Explication orale naturelle.** Le modèle image est MobileNetV3-Small pré-entraîné ImageNet. La tête ImageNet est remplacée par une tête à 150 classes.

**Comment cela a été fait.** Entrée 128×128. Global Average Pooling → 576. Tête : Dropout(.2) → Linear(576,512) → Hardswish → Dropout(.3) → Linear(512,150).

**Pourquoi cette méthode.** MobileNetV3-Small convient au CPU ; le transfert d'apprentissage réutilise des filtres visuels génériques.

**Résultats et interprétation.** 1 299 382 paramètres. Warm-up 5 époques ; fine-tuning 15 ; dégel features[10], features[11] + classifier. AdamW ; batch 16 ; label smoothing .1 ; patience 4 ; seed 42 ; poids déterministes.

**Termes techniques à expliquer.** CNN, transfer learning, backbone, warm-up, fine-tuning, GAP, Hardswish.

**Précautions scientifiques.** Le classifier final reste entraînable ; features[12] reste gelée ; blocs 0–9 restent gelés.

**Transition.** Je présente les résultats image.

## Diapositive 12 — Résultats Image-only : Validation + Test interne

*Section :* Phase 3 · image  
*Source :* data/reports/03_model_training/image_only/metrics_table.csv + data/reports/06_error_analysis/model_comparison_test.csv + data/reports/03_model_training/image_only/metrics.json

| Métrique | Validation | Test interne |
|---|---|---|
| Accuracy | 44,95 % | 44,70 % |
| Precision macro | 48,46 % | 48,94 % |
| Recall macro | 45,07 % | 44,80 % |
| F1 macro | 44,41 % | 44,40 % |
| Precision weighted | non calculé / non sauvegardé | 48,89 % |
| Recall weighted | non calculé / non sauvegardé | 44,70 % |
| F1 weighted | 44,27 % | 44,34 % |
| Top-3 accuracy | 67,85 % | 64,71 % |
| Top-5 accuracy | 75,60 % | 72,69 % |
| Loss CE | 2,74 | 2,22 |

### Notes du présentateur

**Explication orale naturelle.** Toutes les métriques réellement sauvegardées pour Image-only sont présentées en colonnes Validation et Test interne.

**Comment cela a été fait.** Validation best : meilleure epoch 14 du fine-tuning, global 19. Checkpoint `models/phase3/image_only/best.pt`.

**Pourquoi cette méthode.** La sélection repose sur Validation F1 macro ; le Test interne ne sert pas à choisir.

**Résultats et interprétation.** Image-only Test : accuracy 44,70 ; F1 macro 44,40 ; Top-5 72,69. Validation F1 44,41. Le modèle capture un signal visuel mais reste insuffisant seul ; les confusions concernent des espèces proches.

**Termes techniques à expliquer.** Precision / recall, F1 macro/weighted, Top-k, Loss, Validation vs Test.

**Précautions scientifiques.** Image-only n'a pas `precision_weighted` / `recall_weighted` Validation sauvegardés. `recall_weighted` Test = accuracy pour classification single-label. `precision_weighted` Test provient de model_comparison_test.csv si présent.

**Transition.** Je présente les quatre expériences texte.

## Diapositive 13 — Phase 3 Text-only : E1, E2, E3, E4

*Section :* Modèles textuels  
*Source :* src/phase3_text/model.py + train_text_only.py + select_text_model.py

| Exp. | Représentation | Architecture | Paramètres |
|---|---|---|---|
| E1 | TF-IDF | LinearSVC | 2 261 100 |
| E2 | TF-IDF | MLP | 3 897 494 |
| E3 | GloVe moyen | MLP | 51 606 |
| E4 | GloVe séquences | TextCNN + attention | 168 867 |

### Notes du présentateur

**Explication orale naturelle.** Quatre représentations et architectures textuelles sont comparées sur les mêmes images, avec 10 descriptions par image et 150 classes.

**Comment cela a été fait.** E1 TF-IDF + LinearSVC. E2 TF-IDF + MLP. E3 GloVe moyen + MLP. E4 GloVe + TextCNN + attention.

**Pourquoi cette méthode.** E1 teste une baseline linéaire ; E2 teste la non-linéarité sur TF-IDF ; E3 isole GloVe ; E4 teste les séquences et la complémentarité des descriptions.

**Résultats et interprétation.** E2 gagne avec F1 macro Validation 69,41 %. E1 n'est pas systématiquement inférieure en sous-questions : elle reste rapide et robuste ; E3 est rejetée ici.

**Termes techniques à expliquer.** LinearSVC, MLP, ReLU, Dropout, TextCNN, attention, masked pooling.

**Précautions scientifiques.** E4 utilise TextCNN partagé + attention, pas uniquement une moyenne GloVe. Caption dropout conserve au moins une description.

**Transition.** Je détaille toutes les métriques E1–E4.

## Diapositive 14 — E1–E4 : toutes les métriques Validation (1/2)

*Section :* Comparaison exhaustive  
*Source :* models/phase3/text_only/experiments/*/metrics_val.json + experiments.csv

| Métrique | E1 | E2 | E3 | E4 |
|---|---|---|---|---|
| Accuracy | 67,39 % | 69,58 % | 32,91 % | 66,87 % |
| Precision macro | 68,53 % | 70,99 % | 31,59 % | 69,55 % |
| Recall macro | 67,46 % | 69,67 % | 32,87 % | 66,96 % |
| F1 macro | 66,83 % | 69,41 % | 29,45 % | 66,43 % |
| Precision weighted | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Recall weighted | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé |
| F1 weighted | 66,75 % | 69,31 % | 29,42 % | 66,32 % |

### Notes du présentateur

**Explication orale naturelle.** Cette diapositive ne se limite pas au F1 macro. Elle donne Accuracy, Precision macro, Recall macro, F1 macro, F1 weighted, Top-3, Top-5.

**Comment cela a été fait.** Les valeurs sont lues dans `metrics_val.json`, recoupées avec `experiments.csv`.

**Pourquoi cette méthode.** Toutes les expériences ont n=1328 et les mêmes classes.

**Résultats et interprétation.** E2 a F1 macro 69,41, Accuracy 69,58, F1 weighted 69,31, Top-3 86,67, Top-5 91,64. Les rangs peuvent changer selon la métrique ; la sélection projet reste F1 macro.

**Termes techniques à expliquer.** F1 macro vs F1 weighted, precision vs recall, top-k.

**Précautions scientifiques.** Aucune valeur Test n'est substituée à une valeur Validation.

**Transition.** Je passe aux métriques complémentaires.

## Diapositive 15 — E1–E4 : métriques restantes + efficience

*Section :* Comparaison exhaustive  
*Source :* models/phase3/text_only/experiments/*/ + experiments.csv + metrics_val.json

| Métrique | E1 | E2 | E3 | E4 |
|---|---|---|---|---|
| Loss CE Validation | non calculé / non sauvegardé | 1,47 | 2,94 | 1,40 |
| Paramètres | 2 261 100 | 3 897 494 | 51 606 | 168 867 |
| Paramètres entraînables | 2 261 100 | 3 897 494 | 51 606 | 81 367 |
| Temps d'entraînement (s) | 16,38 | 260,13 | 16,52 | 293,05 |
| Best epoch / C | C=1,000 | 14 | 29 | 24 |

### Notes du présentateur

**Explication orale naturelle.** On complète la comparaison avec Loss si sauvegardée, nombre de paramètres, temps d'entraînement, best epoch et best C pour E1.

**Comment cela a été fait.** Loss CE Validation pour E2/E3/E4 est lue au meilleur epoch ; E1 LinearSVC n'a pas de Loss CE dans ses artefacts.

**Pourquoi cette méthode.** Le temps d'entraînement mesure une exécution machine, pas la qualité ; il ne peut pas remplacer F1.

**Résultats et interprétation.** E2 best epoch 14 ; E4 best epoch 24 ; E3 best epoch 29 ; E1 best C=1.0. E4 est plus complexe mais ne dépasse pas E2. Le temps E4 n'est pas inférieur à E2.

**Termes techniques à expliquer.** Loss, paramètres, runtime, epochs, C, compromis.

**Précautions scientifiques.** Best epoch E1 n'est pas un epoch de gradient ; c'est l'indice de la grille C. Les temps ne sont pas une comparaison contrôlée sur autre machine.

**Transition.** Je justifie le choix E2.

## Diapositive 16 — Pourquoi E2 a-t-il été sélectionné ?

*Section :* Sélection  
*Source :* src/phase3_text/select_text_model.py + selection.json + metrics.json

- E2 obtient le meilleur F1 macro sur Validation.
- TF-IDF conserve les termes exacts et leur rareté.
- MLP apprend une combinaison non linéaire.
- E2 apporte une représentation forte et compacte `h256`.
- Branche texte retenue pour la fusion.

### Notes du présentateur

**Explication orale naturelle.** E2 obtient le meilleur F1 macro sur Validation parmi E1–E4.

**Comment cela a été fait.** `select_text_model.py` applique la règle validation-only. Le checkpoint `models/phase3/text_only/best.pt` est copié depuis `experiments/tfidf_mlp/best.pt` ; son SHA-256 est vérifié.

**Pourquoi cette méthode.** TF-IDF capture les termes discriminants sans perdre l'ordre comme la moyenne GloVe. Le MLP ajoute une non-linéarité.

**Résultats et interprétation.** E2 test F1 macro 67,98 ; accuracy 68,70. Validation F1 69,41. Le sous-ensemble strict montre que tout le signal ne vient pas de captions identiques dans Train.

**Termes techniques à expliquer.** Sélection prédéfinie, checkpoint, F1 macro, non-linéarité.

**Précautions scientifiques.** E2 n'est pas choisi sur Test. La mémorisation textuelle explique une partie mais pas toute la performance.

**Transition.** Je passe à la fusion multimodale.

## Diapositive 17 — Pourquoi fusionner les deux modalités ?

*Section :* Fusion  
*Source :* data/reports/04_multimodal/metrics.json + data/reports/08_complete_project_documentation/04_phase4_multimodal.md

| Information | Image | Texte | Fusion |
|---|---|---|---|
| Silhouette | Oui | — | Oui |
| Couleur / plumage | Partiel | Oui | Oui |
| Forme du bec | Partielle | Souvent | Oui |
| Comportement / habitat | — | Oui | Oui |
| Détail fin | Partiel | Souvent | Oui |
| Posture | Oui | Partiel | Oui |

### Notes du présentateur

**Explication orale naturelle.** L'image apporte silhouette, forme, couleurs, posture. Le texte apporte couleur précisément nommée, bec, queue, pattes, comportement.

**Comment cela a été fait.** Les représentations image et texte sont gelées. On extrait `v512` image et `h256` texte pour chaque split.

**Pourquoi cette méthode.** On teste si les deux modalités sont complémentaires plutôt que redondantes.

**Résultats et interprétation.** F2 sur Test dépasse E2 de 2,78 points accuracy et image-only de 26,78 points. Le gain reste modeste, notamment contre F1 tardive ; F2 reste choisi selon la règle validation-only.

**Termes techniques à expliquer.** Complémentarité, redondance, embeddings, branches gelées.

**Précautions scientifiques.** Ne pas confondre complémentarité observée avec preuve causale ; F2 dépasse F1 non significativement.

**Transition.** Je décris F1, F2 et F3.

## Diapositive 18 — F1, F2, F3 : trois stratégies de fusion

*Section :* Architectures  
*Source :* src/phase4/fusion.py + data/reports/04_multimodal/figures

```mermaid
flowchart LR
A[p_img + p_txt]-->B[F1 α + 1−α]
C[LN v512 + LN h256]-->D[Concat 768]-->E[Linear 256 GELU Dropout]-->F[Linear 150]
G[v512→256]-->H[Gate sigmoid]
I[h256→256]-->H
H-->J[m=g·i+(1−g)·t]-->K[Linear 150]
```

### Notes du présentateur

**Explication orale naturelle.** F1 mélange les probabilités image et texte avec α image ; F2 concatène les représentations normalisées puis applique un MLP ; F3 apprend une porte scalaire par image.

**Comment cela a été fait.** F1 : p = α p_image + (1−α) p_text ; grille α_image 0 à .5 pas .05. F2 : LN(v);LN(h) concat 768 → 256 GELU Dropout → 150.

**Pourquoi cette méthode.** F3 : projections 512→256 et 256→256, gate sigmoid, merged = g(1)image + (1-g)text.

**Résultats et interprétation.** F1 α=.25 ; F2 236 950 params ; F3 237 719 params. F3 n'apprend pas un partage utile ; les portes s'effondrent.

**Termes techniques à expliquer.** Fusion tardive, fusion précoce, portes, softmax, α, GELU, LayerNorm.

**Précautions scientifiques.** F1 n'apprend aucun poids de branche au-delà de α global ; F2 ne choisit pas par image un poids scalaire comme F3.

**Transition.** Je compare les résultats numériques.

## Diapositive 19 — Comparaison F1 / F2 / F3 : toutes les métriques

*Section :* Validation  
*Source :* data/reports/04_multimodal/metrics.json + data/reports/04_multimodal/selection.json + data/reports/04_multimodal/seed_metrics.csv

| Métrique | F1 | F2 seed 44 | F2 moy. 3 | F3 moy. 3 |
|---|---|---|---|---|
| Accuracy | 73,80 % | 75,53 % | 75,10 % | 67,85 % |
| Precision macro | 75,37 % | 77,51 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Recall macro | 73,86 % | 75,59 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| F1 macro | 73,69 % | 75,48 % | 74,90 % | 67,25 % |
| Precision weighted | non calculé / non sauvegardé | 77,43 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Recall weighted | non calculé / non sauvegardé | 75,53 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| F1 weighted | 73,62 % | 75,40 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Top-3 accuracy | 89,31 % | 89,76 % | 89,68 % | 84,29 % |
| Top-5 accuracy | 92,92 % | 93,37 % | 93,00 % | 89,11 % |
| Loss CE | non calculé / non sauvegardé | 1,77 | non calculé / non sauvegardé | non calculé / non sauvegardé |

### Notes du présentateur

**Explication orale naturelle.** Cette diapositive compare F1, F2 et F3 sur Validation. F2 agrège trois seeds ; F2 seed 44 est le checkpoint choisi.

**Comment cela a été fait.** F1 cherche α sur Validation. F2/F3 entraînent seeds 42,43,44 et sauvegardent le meilleur epoch selon F1 macro.

**Pourquoi cette méthode.** F2 est le seul challenger admissible. F1 reste référence. F3 échoue.

**Résultats et interprétation.** F1 F1=73,69 ; F2 mean=74,90 ; F2 44=75,48 ; F3 mean=67,25. F2 bat F1 de 1,21 point en moyenne, mais le test McNemar F2 vs F1 sur seed 44 n'est pas significatif.

**Termes techniques à expliquer.** Seeds, moyenne, checkpoint, strict subset, sélection prédéfinie.

**Précautions scientifiques.** F2 mean n'est pas F2 seed 44. F3 métriques complémentaires indisponibles ne sont pas remplacées par zéro.

**Transition.** Je détaille F2 et la sélection seed 44.

## Diapositive 20 — Diagnostic F3 : pourquoi les portes s'effondrent

*Section :* Fusion  
*Source :* data/reports/04_multimodal/seed_metrics.csv + data/reports/04_multimodal/gate_stats.csv

| Seed | Moyenne | Std | Min | Max | Fraction image > .5 |
|---|---|---|---|---|---|
| Seed 42 | 0,01377 | 0,05799 | 0,00000 | 0,6474 | 0,60 % |
| Seed 43 | 0,00038 | 0,00085 | 0,00000 | 0,0128 | 0,00 % |
| Seed 44 | 0,00013 | 0,00026 | 0,00000 | 0,0038 | 0,00 % |

### Notes du présentateur

**Explication orale naturelle.** F3 échoue non seulement sur F1 macro, mais aussi sur la stabilité interne des portes.

**Comment cela a été fait.** On inspecte gate_mean, gate_std, min, max, fraction > .5 pour les trois seeds et les courbes `fig_gate_curves`.

**Pourquoi cette méthode.** Une porte utile devrait arbitrer par image entre image et texte ; ici le texte domine.

**Résultats et interprétation.** Gate moyen global .00476. Seeds : .013773, .000375, .000131. F1 macro 67,25. Le modèle devient une copie dégradée d'E2. Causes probables : texte plus fort, pas de régularisation de porte, données insuffisantes.

**Termes techniques à expliquer.** Gate, sigmoid, collapse, under-confidence, hubness n'est pas ici.

**Précautions scientifiques.** Les diagnostics permettent une rejet explicite ; ils ne permettent pas de reconstruire une nouvelle expérience F3.

**Transition.** Je détaille F2.

## Diapositive 21 — Architecture détaillée F2 seed 44

*Section :* Modèle final supervisé  
*Source :* src/phase4/fusion.py + data/reports/04_multimodal + models/phase4/fusion/f2/seed44.pt

| Composant | Paramètres |
|---|---|
| LayerNorm(512) | 1 024 |
| LayerNorm(256) | 512 |
| Linear(768 → 256) | 196 864 |
| Linear(256 → 150) | 38 550 |
| Total | 236 950 |

```mermaid
flowchart LR
V[v512]-->VN[LayerNorm]-->C[Concat]
H[h256]-->HN[LayerNorm]-->C
C-->L1[Linear 768→256]-->G[GELU]-->D[Dropout .3]-->L2[Linear 256→150]
```

### Notes du présentateur

**Explication orale naturelle.** F2 prend les features image et texte gelées. LayerNorm séparément, concaténation, MLP.

**Comment cela a été fait.** Dimensions : image `v512` 512 ; texte `h256` 256 ; concat 768 ; hidden 256 ; output 150.

**Pourquoi cette méthode.** Les branches Phase 3 sont gelées. F2 apprend uniquement image_norm, text_norm, Linear 768→256, GELU, Dropout .3, Linear 256→150.

**Résultats et interprétation.** 236 950 paramètres. Batch 64 ; AdamW LR 1e-3 ; wd 1e-4 ; label smoothing .1 ; grad clip 5 ; max 40 ; patience 8. F2 seed 44 best epoch 2 ; checkpoint hash `0fba0586…b9a57`.

**Termes techniques à expliquer.** LayerNorm, concaténation, GELU, dropout inactif en eval, logits, softmax.

**Précautions scientifiques.** GELU n'est pas ReLU. Le dropout est inactif à l'évaluation. Les deux branches préentraînées sont gelées mais leurs features sont utilisées.

**Transition.** Je montre pourquoi seed 44.

## Diapositive 22 — F2 seed 44 : pourquoi ce checkpoint ?

*Section :* Sélection  
*Source :* data/reports/04_multimodal/seed_metrics.csv + data/reports/04_multimodal/selection.json + data/reports/05_final_test_evaluation/metrics.json

| Seed | Epoch | F1 macro | Accuracy | Top-3 | Top-5 | Strict F1 | Strict F1 150 |
|---|---|---|---|---|---|---|---|
| 42 | 2 | 75,14 % | 75,23 % | 90,29 % | 93,60 % | 63,28 % | 60,33 % |
| 43 | 4 | 74,07 % | 74,55 % | 89,01 % | 92,02 % | 66,02 % | 62,06 % |
| 44 | 2 | 75,48 % | 75,53 % | 89,76 % | 93,37 % | 68,40 % | 64,75 % |

### Notes du présentateur

**Explication orale naturelle.** Trois seeds F2 ont été entraînées. La sélection repose sur le F1 macro de Validation, pas sur les résultats Test.

**Comment cela a été fait.** Seed 42 : F1 .751449 ; seed 43 : .740743 ; seed 44 : .754775. Best epochs 2,4,2.

**Pourquoi cette méthode.** La règle prédéfinie exige +1 point de gain moyen, au moins 2 seeds sur 3, baisse strict ≤ 2, simplicité, stabilité F3.

**Résultats et interprétation.** F2 passe. F2 seed 44 a le meilleur F1 macro Validation. Le checkpoint a un hash SHA-256. Le choix final n'est pas F2 moyenne. Seed 44 n'est pas la seed moyenne.

**Termes techniques à expliquer.** Seed selection, reproducibility, best epoch, SHA-256.

**Précautions scientifiques.** La performance de seed 44 ne permet pas de conclure à un re-run identique sans verrouiller environnement et hashes.

**Transition.** Je présente le protocole Test scellé.

## Diapositive 23 — Protocole de Test interne scellé

*Section :* Évaluation finale  
*Source :* scripts/evaluate_phase4_test_once.py + data/reports/05_final_test_evaluation/verification.json

```mermaid
sequenceDiagram
Dev->>Validation: choisir F2 seed44 epoch2
Dev->>Checkpoint: geler + SHA256
Dev->>Test: ouverture contrôlée unique
Test-->>Dev: métriques + prédictions
Note over Test,Dev: aucun réglage après Test
```

### Notes du présentateur

**Explication orale naturelle.** Architecture, seed, epoch, checkpoint et hash sont fixés avant ouverture du Test.

**Comment cela a été fait.** La sélection a lieu sur Validation. Le checkpoint F2 seed 44 est évalué une seule fois. Les scripts vérifient sortie absente, checkpoint, hashes, splits, TF-IDF, alignement, ressources.

**Pourquoi cette méthode.** Cette discipline distingue estimation honnête de tuning après Test.

**Résultats et interprétation.** 163 contrôles `ok`. Évaluation du Test unique. Aucun réentraînement ni réglage après Test. Le pipeline dry-run Validation a servi à tester le script sans toucher le Test.

**Termes techniques à expliquer.** Test scellé, verification, manifests, preservation, SHA-256.

**Précautions scientifiques.** 163 contrôles de vérification ne signifient pas 163 métriques. Le Test interne n'est pas un benchmark externe.

**Transition.** Je présente les résultats.

## Diapositive 24 — Test interne : comparaison complète Image / Texte / F2

*Section :* Résultats  
*Source :* data/reports/06_error_analysis/model_comparison_test.csv + data/reports/05_final_test_evaluation/metrics.json + data/reports/03_model_training/text_only/metrics.json

| Métrique | Image-only | Text-only E2 | Fusion F2 |
|---|---|---|---|
| Accuracy | 44,70 % | 68,70 % | 71,48 % |
| Precision macro | 48,94 % | 69,92 % | 72,88 % |
| Recall macro | 44,80 % | 68,57 % | 71,35 % |
| F1 macro | 44,40 % | 67,98 % | 70,71 % |
| Precision weighted | 48,89 % | 69,98 % | 72,97 % |
| Recall weighted | 44,70 % | 68,70 % | 71,48 % |
| F1 weighted | 44,34 % | 68,07 % | 70,81 % |
| Top-3 accuracy | 64,71 % | 86,00 % | 88,64 % |
| Top-5 accuracy | 72,69 % | 90,37 % | 91,95 % |
| Loss CE | 2,22 | 1,50 | 1,22 |

### Notes du présentateur

**Explication orale naturelle.** Comparaison strictement sur les mêmes 1 329 images et 150 classes.

**Comment cela a été fait.** Toutes les métriques disponibles : accuracy, precision macro, recall macro, F1 macro, precision weighted, recall weighted, F1 weighted, Top-3, Top-5, Loss si sauvegardée.

**Pourquoi cette méthode.** F2 est l'unique modèle Fusion F2 retenu. Text-only E2 est la meilleure branche unimodale selon Validation.

**Résultats et interprétation.** F2 accuracy 71,48 ; F1 macro 70,71 ; F1 weighted 70,81 ; Top-3 88,64 ; Top-5 91,95. F2 améliore F1 macro de 26,31 vs image et 2,73 vs texte ; accuracy +26,78 / +2,78.

**Termes techniques à expliquer.** Macro vs weighted, recall_weighted = accuracy en single-label, Loss CE.

**Précautions scientifiques.** Image-only `precision_weighted` provient de model_comparison si sauvegardé ; `precision_weighted` n'est pas toujours dans metrics.json. `loss_ce` F2 n'est pas mis dans la table si absent du test summary ; voir history Validation.

**Transition.** Je présente la décomposition des métriques.

## Diapositive 25 — Test interne : graphiques + écarts F2

*Section :* Résultats  
*Source :* data/reports/06_error_analysis/model_comparison_test.csv + data/reports/05_final_test_evaluation/validation_vs_test.csv

Voir graphiques `test_all_metrics_grouped.png`, `f1_gains_f2.png`.

### Notes du présentateur

**Explication orale naturelle.** On complète la lecture tabulaire par un graphique groupé et les gains de F2.

**Comment cela a été fait.** Toutes les métriques comparatives disponibles sont présentées. Les cases non calculées restent explicites.

**Pourquoi cette méthode.** Les écarts sont calculés en points de pourcentage à partir des mêmes artefacts, sans changer les valeurs.

**Résultats et interprétation.** F2 gagne accuracy +2,78 vs texte ; F1 macro +2,73 ; F1 weighted +2,77 ; Top-3 +2,64 ; Top-5 +1,58. F2 n'atteint pas la significativité contre F1 tardive, qui est un autre challenger, pas la comparaison de cette diapositive.

**Termes techniques à expliquer.** Grouped bar chart, gains, arrondis, sources.

**Précautions scientifiques.** Ne pas déduire significativité simplement parce que la différence est positive. Les gains ne sont pas tous statistiquement testés contre E2.

**Transition.** Je donne l'intervalle de confiance.

## Diapositive 26 — Validation → Test interne → robustesse

*Section :* Évaluation tripartite  
*Source :* data/reports/05_final_test_evaluation/metrics_summary.csv + data/reports/05_final_test_evaluation/validation_vs_test.csv + data/reports/03_model_training/text_only/metrics.json

Voir tables `validation_vs_test.csv`, `metrics_summary.csv`.

### Notes du présentateur

**Explication orale naturelle.** Cette diapositive distingue clairement Validation, Test interne et Strict subset.

**Comment cela a été fait.** Validation n=1328 ; Test n=1329 ; Strict test n=373. Validation strict n=369. Les métriques ne sont jamais transférées d'un périmètre à l'autre.

**Pourquoi cette méthode.** Validation est optimiste car elle a servi à sélectionner. Strict subset retire les correspondances textuelles exactes.

**Résultats et interprétation.** Validation F1 F2 75,48 ; Test F1 F2 70,71 ; Strict test F1 63,43. Écart Val→Test F1 −4,77. La baisse Validation→Test est normale. La baisse test→strict mesure sensibilité à la mémorisation / correspondance textuelle.

**Termes techniques à expliquer.** Validation, test_internal, strict subset, robustness, generalization.

**Précautions scientifiques.** La strict subset Test n'est pas nécessairement identique à la strict subset Validation ; n et classes diffèrent.

**Transition.** Je détaille Strict subset.

## Diapositive 27 — Analyse statistique et intervalles de confiance

*Section :* Incertitude  
*Source :* data/reports/04_multimodal/statistical_analysis.json + data/reports/05_final_test_evaluation/bootstrap_ci_test.json

| Test | Valeur |
|---|---|
| Bootstrap | 1 000 ; seed 20261207 |
| Accuracy CI | 68,92 % ; 73,97 % |
| F1 CI | 67,31 % ; 71,90 % |
| McNemar p | 0.08262582271649331 |

### Notes du présentateur

**Explication orale naturelle.** Un score ponctuel ne suffit pas. On quantifie l'incertitude et la comparaison appariée.

**Comment cela a été fait.** Bootstrap stratifié 1 000 rééchantillonnages seed 20261207 pour Test F2 accuracy et F1. IC95 percentiles.

**Pourquoi cette méthode.** McNemar + bootstrap Phase 4 Validation F2 vs F1 tardive ; 3 000 rééchantillonnages seed 42.

**Résultats et interprétation.** Test accuracy IC [68,92;73,97] ; F1 IC [67,31;71,90]. F2 vs F1 F1 macro Δ +1,78 [−.01;+3.59] ; McNemar p=.0826. F2 vs F1 non significatif au seuil .05 ; F2 vs texte significatif en Validation.

**Termes techniques à expliquer.** Bootstrap, IC95, McNemar, discordants, Holm, p-value.

**Précautions scientifiques.** McNemar Phase 4 n'est pas le même test que bootstrap Test F2. Pas de significativité Test contre F1 inventée.

**Transition.** Je présente Strict subset.

## Diapositive 28 — Strict subset Test : 373 images sans texte mémorisable

*Section :* Robustesse  
*Source :* data/reports/05_final_test_evaluation/metrics.json + data/reports/03_model_training/text_only/metrics.json + data/reports/06_error_analysis

| Métrique | F2 strict | F2 complet | E2 strict | E2 complet |
|---|---|---|---|---|
| Accuracy | 66,22 % | 71,48 % | 64,08 % | 68,70 % |
| Precision macro | 66,67 % | 72,88 % | 60,24 % | 69,92 % |
| Recall macro | 66,68 % | 71,35 % | 60,27 % | 68,57 % |
| F1 macro | 63,43 % | 70,71 % | 57,08 % | 67,98 % |
| Precision weighted | 71,92 % | 72,97 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Recall weighted | 66,22 % | 71,48 % | non calculé / non sauvegardé | non calculé / non sauvegardé |
| F1 weighted | 65,86 % | 70,81 % | 63,51 % | 68,07 % |
| Top-3 accuracy | 83,91 % | 88,64 % | 80,97 % | 86,00 % |
| Top-5 accuracy | 87,67 % | 91,95 % | 86,33 % | 90,37 % |

### Notes du présentateur

**Explication orale naturelle.** Le strict subset contient les images de Test sans aucune description dont le texte original exact existe dans Train avec le même label.

**Comment cela a été fait.** n=373 ; classes présentes=142. F1 macro peut être calculée sur classes présentes ou sur 150 classes. Les deux périmètres sont distincts.

**Pourquoi cette méthode.** Il mesure la généralisation textuelle en retirant les correspondances exactes ; il n'a pas servi à sélectionner.

**Résultats et interprétation.** F2 accuracy 66,22 ; F1 classes présentes 63,43 ; F1 150 60,89 ; Top-3 83,91 ; Top-5 87,67. Vs E2 strict accuracy +2,14 ; F1 macro +6,35. F1 macro test→strict baisse mais F2 profite moins des textes mémorisés.

**Termes techniques à expliquer.** Strict subset, classes présentes vs 150, mémorisation, généralisation.

**Précautions scientifiques.** Image-only test strict n'est pas calculé ; ne pas remplir ses cases avec une autre métrique.

**Transition.** Je présente l'évaluation tripartite.

## Diapositive 29 — Strict subset Validation + robustesse

*Section :* Évaluation tripartite  
*Source :* data/reports/04_multimodal/metrics.json + metrics_table.csv

| Modèle | Accuracy | Precision macro | Recall macro | F1 macro | Precision weighted | F1 weighted | Recall weighted | Top-3 | Top-5 |
|---|---|---|---|---|---|---|---|---|---|
| Image-only | 41,73 % | 41,94 % | 39,02 % | 37,07 % | non calculé / non sauvegardé | 42,00 % | non calculé / non sauvegardé | 65,04 % | 71,82 % |
| Text-only E2 | 68,29 % | 64,07 % | 64,14 % | 61,98 % | non calculé / non sauvegardé | 67,71 % | non calculé / non sauvegardé | 83,74 % | 89,43 % |
| F1 tardive | 72,36 % | 68,57 % | 69,95 % | 66,68 % | non calculé / non sauvegardé | 71,40 % | non calculé / non sauvegardé | 86,72 % | 89,97 % |
| F2 seed 44 | 74,53 % | 71,27 % | 71,11 % | 68,40 % | 78,35 % | 73,84 % | 74,53 % | 89,43 % | 91,87 % |

### Notes du présentateur

**Explication orale naturelle.** On compare aussi la strict subset Validation, sans mélanger ses n=369 avec n=373 du Test strict.

**Comment cela a été fait.** Validation strict : image, E2, F1, F2/F3 moyennes, F2 seed 44. F1 macro présentes ; F1 macro all_150 séparée pour F2.

**Pourquoi cette méthode.** Cette comparaison vérifie que les choix de F2 restent admissibles sans texte exact.

**Résultats et interprétation.** F2 seed 44 strict F1 .684 ; F1 tardive .6668 ; E2 .6198 ; image .3707. F2 mean strict .659 ; F3 mean strict .6067. F2 baisse strict moyenne vs F1 .783 pt, seuil 2.

**Termes techniques à expliquer.** Strict validation vs test, all_150 vs present, classes.

**Précautions scientifiques.** Validation strict all_150 ne peut pas être comparée à F1 strict sur les classes présentes.

**Transition.** Je passe à l'analyse d'erreurs.

## Diapositive 30 — Matrice complète : Validation / Test interne / Strict

*Section :* Synthèse évaluation  
*Source :* data/reports/05_final_test_evaluation/metrics_summary.csv + data/reports/03_model_training/text_only/metrics.json + data/reports/05_final_test_evaluation/metrics.json + data/reports/04_multimodal/metrics.json

| Modèle | Périmètre | n | Accuracy | Precision | Recall | F1 | F1w | Top3 | Top5 |
|---|---|---|---|---|---|---|---|---|---|
| Image-only | Validation | 1 328 | 44,95 % | 48,46 % | 45,07 % | 44,41 % | 44,27 % | 67,85 % | 75,60 % |
| Image-only | Test interne | 1 329 | 44,70 % | 48,94 % | 44,80 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % |
| Image-only | Validation strict | 369 | 41,73 % | 41,94 % | 39,02 % | 37,07 % | 42,00 % | 65,04 % | 71,82 % |
| Image-only | Test strict | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé | non calculé / non sauvegardé |
| Text-only E2 | Validation | 1 328 | 69,58 % | 70,99 % | 69,67 % | 69,41 % | 69,31 % | 86,67 % | 91,64 % |
| Text-only E2 | Test interne | 1 329 | 68,70 % | 69,92 % | 68,57 % | 67,98 % | 68,07 % | 86,00 % | 90,37 % |
| Text-only E2 | Validation strict | 369 | 68,29 % | 64,07 % | 64,14 % | 61,98 % | 67,71 % | 83,74 % | 89,43 % |
| Text-only E2 | Test strict | 373 | 64,08 % | 60,24 % | 60,27 % | 57,08 % | 63,51 % | 80,97 % | 86,33 % |
| Fusion F2 | Validation | 1 328 | 75,53 % | 77,51 % | 75,59 % | 75,48 % | 75,40 % | 89,76 % | 93,37 % |
| Fusion F2 | Test interne | 1 329 | 71,48 % | 72,88 % | 71,35 % | 70,71 % | 70,81 % | 88,64 % | 91,95 % |
| Fusion F2 | Validation strict | 369 | 74,53 % | 71,27 % | 71,11 % | 68,40 % | 73,84 % | 89,43 % | 91,87 % |
| Fusion F2 | Test strict | 373 | 66,22 % | 66,67 % | 66,68 % | 63,43 % | 65,86 % | 83,91 % | 87,67 % |

### Notes du présentateur

**Explication orale naturelle.** Cette diapositive synthétise les métriques par modèle et par périmètre sans les mélanger.

**Comment cela a été fait.** Pour chaque cellule, on indique la valeur si elle existe, sinon `non calculé / non sauvegardé`.

**Pourquoi cette méthode.** La robustesse se lit en comparant les mêmes métriques sous plusieurs périmètres, pas en choisissant le meilleur.

**Résultats et interprétation.** F2 améliore F1 macro Validation 75,48 / Test 70,71 / Strict 63,43. La baisse Test→Strict ne signifie pas que la fusion agit seulement sur les textes mémorisés : la comparaison F2 vs E2 strict montre un gain.

**Termes techniques à expliquer.** Robustesse, généralisation, scope, périmètres.

**Précautions scientifiques.** Strict subset n'est pas un Test externe. F1 macro classes présentes vs 150.

**Transition.** Je présente l'analyse par espèce.

## Diapositive 31 — Appendice : matrice complète Validation / Test / Strict

*Section :* Synthèse exhaustive  
*Source :* data/reports/05_final_test_evaluation/metrics_summary.csv + metrics_val + metrics + strict

Version exhaustive dans `presentation_content.md`.

### Notes du présentateur

**Explication orale naturelle.** On conserve la version exhaustive même si la diapositive précédente donne une vue compacte.

**Comment cela a été fait.** Les cellules absentes sont marquées non calculées. Les valeurs non publiées ne sont pas reconstruites.

**Pourquoi cette méthode.** Le but est d'éviter toute perte de métrique dans le rendu PowerPoint.

**Résultats et interprétation.** La version Markdown associée contient la table complète ; ici on sélectionne les colonnes essentielles pour la lisibilité. On ne remplace jamais NS par zéro.

**Termes techniques à expliquer.** Métriques complètes, sources, honnêteté.

**Précautions scientifiques.** Une table trop dense nuit à la soutenance ; la version complète reste dans `presentation_content.md`.

**Transition.** Je passe aux erreurs.

## Diapositive 32 — Analyse par espèce et supports

*Section :* Erreurs  
*Source :* data/reports/05_final_test_evaluation/per_species_report_test.csv + f1_per_species_f2.png + f1_top_bottom_species_f2.png

| Analyse | Détail |
|---|---|
| Plus fort F1=100 | Bronzed_Cowbird, Eared_Grebe, Evening_Grosbeak, ... |
| Pires | Whip_poor_Will 0 ; Least_Flycatcher .125 ; Vesper_Sparrow .167 |
| F2 vs E2 | 81 améliorées ; 49 dégradées ; 20 inchangées |
| Support | 6–9 images par espèce en Test |

### Notes du présentateur

**Explication orale naturelle.** On examine les meilleures et pires classes, sans se laisser tromper par des supports très petits.

**Comment cela a été fait.** `per_species_report_test.csv`, `f1_per_species_f2`, `f1_top_bottom_species_f2`, `species_delta_f2_vs_text`.

**Pourquoi cette méthode.** CUB a souvent 6–9 images de Test par classe ; une erreur change fortement le F1.

**Résultats et interprétation.** 10 classes ont F1=100 ; Whip_poor_Will F1=0 ; Least_Flycatcher .125. F2 améliore 81 classes vs texte, en dégrade 49, inchangée 20. Les extrêmes ne se généralisent pas à d'autres datasets.

**Termes techniques à expliquer.** F1 par classe, support, top/bottom, deltas.

**Précautions scientifiques.** F2 vs F1 pour les comptes 90/39/21 en Validation si discuté ; F2 vs E2 Test 81/49/20.

**Transition.** Je présente la matrice de confusion.

## Diapositive 33 — Matrice de confusion et confusions dominantes

*Section :* Erreurs  
*Source :* data/reports/06_error_analysis/figures/confusion_matrix_f2.png + data/reports/06_error_analysis/figures/top_confused_pairs_f2.png

| Vraie | Prédite | N | Support |
|---|---|---|---|
| Common_Raven | Fish_Crow | 7 | 9 |
| Whip_poor_Will | Chuck_wills_Widow | 6 | 7 |
| Barn_Swallow | Cliff_Swallow | 4 | 9 |
| Common_Tern | Artic_Tern | 4 | 9 |
| Bairds_Sparrow | Henslows_Sparrow | 3 | 7 |

### Notes du présentateur

**Explication orale naturelle.** La matrice montre les classes réellement prédites à la place de la vraie classe. Les confusions dominantes sont lues sans inventer leur cause unique.

**Comment cela a été fait.** `confusion_matrix_f2`, `top_confused_pairs_f2`, `top_confused_pairs_test`.

**Pourquoi cette méthode.** Les erreurs concernent souvent des espèces proches morphologiquement et taxonomiquement.

**Résultats et interprétation.** Common_Raven→Fish_Crow 7/9 ; Whip_poor_Will→Chuck_wills_Widow 6/7 ; Barn_Swallow→Cliff_Swallow 4/9 ; Common_Tern→Artic_Tern 4/9. Corbeau / corneille, engoulevents, hirondelles, sternes, bruants.

**Termes techniques à expliquer.** Matrice normalisée / non normalisée, faux positifs, faux négatifs.

**Précautions scientifiques.** Sur classes rares, une seule erreur pèse fort. Les paires inverses ne sont pas systématiquement symétriques.

**Transition.** Je présente la calibration.

## Diapositive 34 — Confiance, calibration et erreurs très confiantes

*Section :* Incertitude  
*Source :* data/reports/06_error_analysis/confidence_summary.csv + high_confidence_errors.csv + fig_calibration

*Contenu repris dans le PowerPoint.*

### Notes du présentateur

**Explication orale naturelle.** Une prédiction peut être fausse malgré une confiance élevée. La confiance n'est pas une probabilité calibrée.

**Comment cela a été fait.** Confiance correcte / incorrecte (Test interne) : .6053 / .2873. ECE Validation .2393 ; confiance moyenne Validation .5159 vs accuracy .755.

**Pourquoi cette méthode.** Le label smoothing et softmax non calibré produisent des scores imparfaits. Aucune recalibration après Test.

**Résultats et interprétation.** 3 erreurs très confiantes >80 %. Green_Kingfisher→Ringed_Kingfisher 91,27 ; Red_headed_Woodpecker→Red_bellied_Woodpecker 86,54 ; Rusty_Blackbird→Shiny_Cowbird 81,30. Le modèle est globalement sous-confiant en Validation mais peut être sûr et faux.

**Termes techniques à expliquer.** ECE, calibration, confidence, reliability, température scaling.

**Précautions scientifiques.** ECE Test n'est pas calculé. Température scaling apprise sur Validation serait une piste, pas un résultat.

**Transition.** Je passe au zéro-shot.

## Diapositive 35 — Zero-shot learning avec CLIP

*Section :* Phase 5  
*Source :* data/reports/07_zero_shot/zero_shot_config.json + scripts/phase5_zero_shot/clip_model.py

```mermaid
flowchart LR
I[Image]-->VE[Encodeur vision]-->E1[Embedding image L2]
C[Nom classe + templates]-->TE[Encodeur texte]-->E2[Prototypes texte L2]
E1-->S[Cosinus 2933×50]
E2-->S
S-->A[Argmax + Top-k]
```

### Notes du présentateur

**Explication orale naturelle.** CLIP est un modèle vision-langage : encodeur image et encodeur texte projettent dans un espace commun.

**Comment cela a été fait.** Ici CLIP ViT-B/32 `openai/clip-vit-base-patch32`, révision exacte, poids gelés, 512 dimensions, 151 277 313 paramètres.

**Pourquoi cette méthode.** Le zéro-shot teste si le nom d'une classe et son image peuvent être rapprochés sans exemple supervisé pour cette classe.

**Résultats et interprétation.** 50 classes Unseen ; 2 933 images ; aucune caption utilisée ; aucun entraînement. CLIP ne fait pas partie du classifier F2 supervisé ; il est une expérience indépendante.

**Termes techniques à expliquer.** Embeddings, espace partagé, encodeurs, zéro-shot, few-shot.

**Précautions scientifiques.** Le zéro-shot ne signifie pas absence totale d'exposition dans le pré-entraînement CLIP généraliste ; il signifie aucun exemple des classes Unseen dans cet entraînement supervisé.

**Transition.** Je détaille le protocole.

## Diapositive 36 — Protocole CLIP : ZS-1, ZS-2 et scellement

*Section :* Phase 5  
*Source :* scripts/phase5_zero_shot/{clip_model,encode_images,classify,seal_labels,evaluate,make_checks,verify_final}.py

| Variante | Définition |
|---|---|
| ZS-1 | a photo of a {class_name}. |
| ZS-2 | Moyenne 7 templates + L2 re-normalisation |

- `a photo of a {class_name}.`
- `a photo of the bird species {class_name}.`
- `a bird called {class_name}.`
- `a wildlife photograph of a {class_name}.`
- `a close-up photo of a {class_name}.`
- `a {class_name} perched on a branch.`
- `a natural photograph of a {class_name}.`

### Notes du présentateur

**Explication orale naturelle.** ZS-1 utilise un prompt `a photo of a {class_name}.`. ZS-2 moyenne sept embeddings L2 par classe puis re-normalise.

**Comment cela a été fait.** Les 7 templates sont figés. Underscores sont remplacés par des espaces. Aucun choix ZS-1 vs ZS-2 n'est fait sur les labels Unseen.

**Pourquoi cette méthode.** Le préprocessing CLIP officiel est utilisé : resize 224, center crop, RGB, normalisation CLIP. La source est le tenseur 256×256.

**Résultats et interprétation.** Prototype ZS-2 t_c = normalize(1/7 Σ normalize(f_txt(p_k(c)))). Prédictions écrites + hachées avant labels. Hash prédictions `cb7b2f0a…aef5` ; labels `3ee2a3d9…1944`.

**Termes techniques à expliquer.** Prompt ensembling, freeze, seal, hash, verification, ZS-1 vs ZS-2.

**Précautions scientifiques.** 12 contrôles PASS ; 415 artefacts phase1-4 inchangés. Le Test interne F2 et le zero-shot ne sont pas mélangés.

**Transition.** Je présente les résultats.

## Diapositive 37 — Résultats zéro-shot CLIP : ZS-1 / ZS-2

*Section :* 50 classes Unseen  
*Source :* data/reports/07_zero_shot/zero_shot_metrics.csv + zero_shot_report.md

| Métrique | ZS-1 | ZS-2 |
|---|---|---|
| n images | 2 933 | 2 933 |
| n classes | 50 | 50 |
| Accuracy Top-1 | 68,91 % | 69,11 % |
| Top-3 accuracy | 89,84 % | 90,56 % |
| Top-5 accuracy | 95,09 % | 95,33 % |
| Precision macro | 70,66 % | 71,27 % |
| Recall macro | 69,12 % | 69,30 % |
| F1 macro | 67,10 % | 67,41 % |
| F1 weighted | 66,95 % | 67,27 % |

### Notes du présentateur

**Explication orale naturelle.** On donne toutes les métriques disponibles pour ZS-1 et ZS-2.

**Comment cela a été fait.** n=2 933 ; classes=50. Scores cosinus, pas probabilités calibrées.

**Pourquoi cette méthode.** ZS-2 améliore en moyenne mais le bootstrap montre que l'écart n'est pas significatif.

**Résultats et interprétation.** ZS-2 Top-1 69,11 ; Top-3 90,56 ; Top-5 95,33 ; F1 macro 67,41. Δ accuracy +.20 pt observé [−.51;+.92] IC95 ; moyenne bootstrap +.23. Δ F1 +.31 [−.43;+1.09].

**Termes techniques à expliquer.** Accuracy Top-1, macro F1, weighted F1, Top-k, bootstrap.

**Précautions scientifiques.** Ne pas confondre Top-1 avec Accuracy macro. Ne pas comparer avec F2 150 classes.

**Transition.** Je donne les analyses par espèce.

## Diapositive 38 — CLIP : analyse par espèce

*Section :* Zéro-shot  
*Source :* zero_shot_per_species.csv + fig05 + fig06 + fig07

Voir `zero_shot_per_species.csv`, `zero_shot_top_confusions.csv`.

### Notes du présentateur

**Explication orale naturelle.** On regarde les meilleures et pires classes, les confusions, `Sayornis` et `Acadian_Flycatcher`.

**Comment cela a été fait.** ZS-2 per-species. Supports 41–60, médiane accuracy 78,79, F1 74,76.

**Pourquoi cette méthode.** Erreurs taxonomiques : genres, espèces jumelles, familles proches.

**Résultats et interprétation.** Sayornis 0 % ; Brewers_Blackbird 1,69 ; Great_Crested_Flycatcher 3,33. Indigo_Bunting 98,33 ; Northern_Flicker 98,33. Sayornis est un genre, pas une espèce ; explication partielle. Acadian_Flycatcher recall 79,66 precision 21,96.

**Termes techniques à expliquer.** Hubness, granularité, sink, per-species.

**Précautions scientifiques.** Sayornis 0% n'est pas un bug prouvé ; un audit taxonomique plus complet reste à faire.

**Transition.** Je présente l'application.

## Diapositive 39 — Application Streamlit avec le vrai modèle F2

*Section :* Application  
*Source :* streamlit_app/app.py + pages/1_Classification.py + services/*

| Entrée | Traitement | Sortie |
|---|---|---|
| Image | EXIF ; RGB ; 128×128 ; normalisation ImageNet | v512 |
| Texte | clean_text ; TF-IDF transform ; moyenne ; L2 ; E2 | h256 |
| F2 | LN + concat + MLP | softmax Top-5 |

### Notes du présentateur

**Explication orale naturelle.** L'application sert F2 seed 44, pas CLIP et pas F1/F3.

**Comment cela a été fait.** Image JPG/PNG → 128×128 → `v512`. Texte anglais 1–10 lignes → TF-IDF → `h256`. Fusion F2 → softmax float64 → Top-5.

**Pourquoi cette méthode.** Au démarrage, SHA-256 de F2, Image-only, Text-only E2 est vérifié ; architectures reconstruites ; shapes contrôlées.

**Résultats et interprétation.** F2 checkpoint `models/phase4/fusion/f2/seed44.pt`. 236 950 paramètres. Classes 150. Aucune prédiction n'a été produite pendant cette mission. Aucune capture d'écran réelle dans le dépôt ; une image hero CUB n'est pas une capture de l'app.

**Termes techniques à expliquer.** Streamlit, cache_resource, validation, EXIF, RGB, MIME, top5.

**Précautions scientifiques.** Scores softmax ne sont pas calibrés. Les 50 Unseen ne sont pas proposées. Aucun détection d'oiseau ni rejet hors distribution.

**Transition.** Je passe aux limites.

## Diapositive 40 — Limites scientifiques et honnêteté

*Section :* Discussion  
*Source :* data/reports/08_global_results_and_limitations.md + data/reports/08_complete_project_documentation + verification

- Test interne uniquement ; aucun benchmark externe.
- Une seule seed de production F2 seed 44 ; seeds multiples uniquement pour F2/F3 Validation.
- Images 128×128 ; contexte limité ; détails fins perdus.
- Texte anglais ; descriptions répétitives ; texte parfois générique.
- Classes CUB-200-2011 ; aucune garantie sur autres espèces.
- Calibration imparfaite ; ECE Validation .2393 ; ECE Test non calculé.
- F2 vs F1 non significatif ; CLIP ZS2 vs ZS1 non significatif.
- Pas de rejet d'inconnu ; pas de détection d'oiseau.
- Reproductibilité : `requirements.txt` sans verrouillage ; dépendances Phase 5 absentes déclarées.
- README obsolète : phases 3–7 « à venir » contredites par artefacts.

### Notes du présentateur

**Explication orale naturelle.** Les conclusions sont solides dans le périmètre, mais pas universelles.

**Comment cela a été fait.** On distingue ce qui a été vérifié de ce qui n'a pas été calculé.

**Pourquoi cette méthode.** Aucune métrique inventée, aucun résultat masqué, aucune contradiction cachée.

**Résultats et interprétation.** Le gain F2 vs F1 n'est pas significatif ; F2 vs E2 est significatif en Validation ; CLIP ZS1/ZS2 Δ non significatif. Contradictions documentées : README obsolète ; requirements incomplets ; 8 855 vs 8 854 ; ZS1 vs bootstrap ; Sayornis genre.

**Termes techniques à expliquer.** Validité interne / externe / construction / statistique / reproductibilité.

**Précautions scientifiques.** Le dépôt n'est pas git ; requirements non verrouillés ; CPU only ; pas de GPU ; pas de benchmark externe.

**Transition.** Je conclus.

## Diapositive 41 — Conclusion et perspectives

*Section :* Conclusion  
*Source :* data/reports/08_global_results_and_limitations.md + data/reports/05_final_test_evaluation + data/reports/07_zero_shot

| Modèle | Accuracy | F1 macro | Top-5 |
|---|---|---|---|
| Image-only | 44,70 % | 44,40 % | 72,69 % |
| Text-only E2 | 68,70 % | 67,98 % | 90,37 % |
| Fusion F2 | 71,48 % | 70,71 % | 91,95 % |

### Notes du présentateur

**Explication orale naturelle.** Je résume les résultats sans dépasser les preuves.

**Comment cela a été fait.** Le projet construit un pipeline audité, sélectionne E2, compare F1/F2/F3, retient F2 seed 44, évalue Test une fois, analyse erreurs, teste CLIP, sert Streamlit.

**Pourquoi cette méthode.** Le choix final n'est pas le score maximal possible mais la meilleure décision sous la règle prédéfinie et les ressources.

**Résultats et interprétation.** F2 accuracy 71,48 ; F1 macro 70,71 ; F2 vs texte +2,78 accuracy ; F2 vs F1 non significatif ; CLIP ZS2 69,11. Contribution principale : protocole expérimental honnête, reproductible, documenté.

**Termes techniques à expliquer.** Contribution, résultat, limite, perspective.

**Précautions scientifiques.** Ne pas présenter le projet comme système de production ni comme benchmark externe.

**Transition.** Merci, je suis prêt pour les questions.
