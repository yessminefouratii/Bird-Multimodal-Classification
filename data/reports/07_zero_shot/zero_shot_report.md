# Phase 5 — Reconnaissance zéro-shot des 50 espèces Unseen avec CLIP ViT-B/32

**Projet** : BirdVision AI — classification multimodale d'espèces d'oiseaux sur CUB-200-2011  
**Phase** : 5 — apprentissage zéro-shot, modèle gelé, évaluation indépendante des phases 1 à 4  
**Date d'exécution** : 8 décembre 2026  
**Statut** : terminé — prédictions gelées avant lecture des labels ; 12/12 contrôles d'intégrité PASS  
**Modèle unique** : `openai/clip-vit-base-patch32`, révision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`

> **Avertissement scientifique.** CLIP a été pré-entraîné sur des centaines de millions de paires image–texte issues du web. L'absence d'images CUB-200-2011, ou d'images visuellement très proches, dans ce corpus ne peut pas être prouvée. Les résultats ci-dessous mesurent une performance zéro-shot *dans les conditions du projet* ; ils ne démontrent pas une généralisation à des espèces jamais vues par le modèle pendant son pré-entraînement. Cette limite est détaillée en section 13.

---

## 1. Résumé exécutif

- **2 933 images**, **50 espèces Unseen**, **29 330 descriptions** auditées ; aucune image, aucun label et aucune description Unseen n'ont servi à entraîner ou à ajuster CLIP.
- **ZS-1** (un prompt par espèce) : **68,91 %** de Top-1, **67,10 %** de F1 macro, **89,84 %** de Top-3, **95,09 %** de Top-5.
- **ZS-2** (moyenne de 7 prompts) : **69,11 %** de Top-1, **67,41 %** de F1 macro, **90,56 %** de Top-3, **95,33 %** de Top-5.
- L'écart ZS-2 − ZS-1 est **+0,20 point** de Top-1 et **+0,31 point** de F1 macro. Le bootstrap apparié indique un intervalle de confiance à 95 % de **[−0,51 ; +0,92] point** pour l'accuracy : l'écart n'est **pas significatif**. Aucune variante n'a été sélectionnée à partir des labels Unseen.
- Les performances sont très hétérogènes : de **0,00 %** (`Sayornis`) à **98,33 %** (`Indigo_Bunting`) d'accuracy par espèce. Les erreurs se concentrent sur des paires visuellement et taxonomiquement proches (orioles, moucherolles, carouges/grackles, coucous, parulines, goélands/alcidés, grèbes).
- Le hasard sur 50 classes est de **2,00 %** : le Top-1 zéro-shot est environ **34,6 fois** supérieur au hasard.
- Les scores sont des **similarités cosinus brutes**, non calibrées ; aucun softmax, aucune température et aucun seuil de confiance n'ont été appliqués.
- Les 415 artefacts des phases 1 à 4 hachés avant Phase 5 sont **bit-à-bit identiques** après exécution ; aucun checkpoint, split, métrique ou rapport antérieur n'a été modifié.

---

## 2. Objectif et positionnement

### 2.1 Question de recherche

Peut-on reconnaître les **50 espèces CUB-200-2011 absentes de l'entraînement supervisé** en utilisant uniquement un encodeur vision-langage pré-entraîné, sans aucune image étiquetée de ces espèces, sans fine-tuning et sans description propre à ces images ?

### 2.2 Réponses attendues

1. Mesurer le Top-1, Top-3 et Top-5 sur les 50 classes Unseen, avec précision, rappel et F1 macro/pondéré.
2. Comparer deux formulations de prompts **figées avant évaluation** : ZS-1 (prompt simple) et ZS-2 (moyenne de 7 templates).
3. Identifier les espèces bien reconnues, les espèces échouées et la structure des confusions.
4. Vérifier la robustesse descriptive par bootstrap apparié.
5. Garantir la reproductibilité et l'absence de contamination par les labels ou les descriptions Unseen.

### 2.3 Ce que la Phase 5 ne fait pas

- Aucun entraînement, aucun fine-tuning, aucune adaptation de domaine, aucune mise à jour des poids CLIP.
- Aucune utilisation des **captions** Unseen pour construire les prompts : seuls les **noms officiels d'espèces** et des templates génériques anglais sont utilisés.
- Aucune utilisation du **Test Seen** des phases 3–4 pour choisir un prompt, une température ou une variante.
- Aucune comparaison directe « pomme contre pomme » avec les modèles supervisés : les espaces de classes et les protocoles diffèrent (section 9.3).

---

## 3. Audit du split Unseen

L'audit complet est consigné dans `data/reports/07_zero_shot/zero_shot_audit_phase5.md` et `zero_shot_audit_phase5.json`. Il a été réalisé **avant** toute inférence CLIP.

| Élément | Valeur vérifiée |
|---|---:|
| Images Unseen | **2 933** |
| Espèces Unseen | **50** |
| Descriptions Unseen | **29 330** |
| Images par espèce | min. **41**, max. **60**, moyenne **58,66** |
| Chevauchement d'images avec Seen | **0** |
| Chevauchement d'espèces avec Seen | **0** |
| Doublons d'images | **0** |
| Tenseurs 128×128 et 256×256 | **2 933 images chacun, alignés** |
| Identifiants | `image_id`, `species_id`, ordre tenseur vérifiés |

**Alignement des tenseurs.** Les deux tenseurs 128×128 et 256×256 ont été comparés image par image après ré-échantillonnage. L'erreur absolue moyenne est de **3,15** niveaux (médiane 2,63, p99 10,07, maximum 20,41) ; 32 images sur 2 933 dépassent 10, ce qui s'explique par la différence de ré-échantillonnage et non par un désalignement d'index.

**Source des images.** Le tenseur `imgs_test_256x256.pth` contient des images RGB `uint8` déjà ré-échantillonnées en **256×256** ; il est utilisé comme source de meilleure résolution. Le tenseur 128×128 existe mais n'a pas été utilisé.

**Gel des données.** Les tables `data/processed/splits/zero_shot_images.csv` et `zero_shot_captions.csv` sont hachées dans la configuration. Aucun fichier des phases 1 à 4 n'a été réécrit.

---

## 4. Modèle CLIP et provenance

| Propriété | Valeur |
|---|---|
| Identifiant | `openai/clip-vit-base-patch32` |
| Révision Hugging Face | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Architecture | CLIP ViT-B/32 |
| Poids | `pytorch_model.bin` |
| SHA-256 des poids | `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` |
| Taille des poids | 605 247 071 octets |
| Paramètres | 151 277 313 |
| Dimension de projection | 512 |
| Taille d'image du modèle | 224 × 224 |
| `logit_scale` | 100,000008 |
| Mode | `model.eval()` |
| Gradients | `requires_grad=False` sur tous les paramètres |
| Fine-tuning | **aucun** |
| Device | CPU |
| Version transformers | 5.27.0 |
| Version torch | 2.15.0+cpu |

La provenance complète (chemin du snapshot, hash, date de téléchargement, environnement) est enregistrée dans `data/phase5_zero_shot/cache/clip_model_config.json` et reprise dans `zero_shot_config.json`.

**Mode d'inférence.** Toutes les inférences sont exécutées sous `torch.inference_mode()`, sans augmentation, sans test-time augmentation et sans ensemble de modèles. Le seed global est 42 ; les tailles de batch (32) et de chunk (256) sont fixes.

---

## 5. Prétraitement des images

Le processeur officiel `CLIPProcessor` est utilisé sans modification :

1. conversion RGB ;
2. redimensionnement du plus petit côté à **224** (interpolation bicubique du processeur) ;
3. recadrage central **224 × 224** ;
4. normalisation avec les moyennes et écarts-types officiels CLIP :
   - moyenne : `[0.48145466, 0.4578275, 0.40821073]` ;
   - écart-type : `[0.26862954, 0.26130258, 0.27577711]`.

**Limite importante.** Les images sources sont déjà des tenseurs **carrés 256×256**. Le ratio d'aspect original de CUB a donc pu être modifié avant cette phase ; le recadrage central 224×224 peut en outre retirer des bords. Cette limite est explicitement reportée dans la configuration et ne peut pas être corrigée sans revenir aux images JPEG originales, ce qui n'était pas l'objet de cette phase.

**Coût d'inférence.** Extraction des 2 933 embeddings image sur CPU : **190,58 s**, soit **0,065 s/image**, en 12 chunks de 256 images. Le pic de mémoire de contrôle est de **1 457,2 Mo** (voir section 12.4). Les embeddings produits sont de forme **(2 933, 512)**, normalisés L2 (norme = 1).

---

## 6. Prompts et prototypes textuels

### 6.1 Templates fixes

Les 7 templates suivants ont été fixés **avant** toute évaluation et n'ont jamais été modifiés en fonction des résultats Unseen :

| Index | Template |
|---:|---|
| 0 | `a photo of a {class_name}.` |
| 1 | `a photo of the bird species {class_name}.` |
| 2 | `a bird called {class_name}.` |
| 3 | `a wildlife photograph of a {class_name}.` |
| 4 | `a close-up photo of a {class_name}.` |
| 5 | `a {class_name} perched on a branch.` |
| 6 | `a natural photograph of a {class_name}.` |

`{class_name}` est le **nom officiel CUB** de l'espèce, avec les underscores remplacés par des espaces (seule transformation autorisée). Les noms sont ceux du mapping officiel, sans synonyme ajouté.

### 6.2 Définitions ZS-1 et ZS-2

- **ZS-1** : un seul prompt par espèce, template d'index **0**.
- **ZS-2** : les 7 embeddings de templates sont normalisés L2, moyennés, puis le vecteur moyen est à nouveau normalisé L2.

Les prototypes textuels ont pour forme **50 × 512** et une norme unitaire. Les fichiers `clip_text_zs1.npy` et `clip_text_zs2.npy` sont hachés dans `text_prototypes_manifest.json`.

### 6.3 Absence de contamination textuelle

- Les **29 330 captions** Unseen n'ont pas été lues pour construire les prompts.
- Aucun nom de sous-espèce, attribut ou description propre aux images n'a été injecté.
- Aucun prompt n'a été choisi ou pondéré à partir des labels Unseen.
- Les deux variantes sont rapportées séparément ; il n'y a **pas de sélection** de la meilleure variante sur les labels Unseen.

---

## 7. Gel des prédictions et scellé des labels

Le protocole est conçu pour rendre toute fuite de labels détectable.

| Étape | Horodatage UTC | Artefact | SHA-256 |
|---|---|---|---|
| Embeddings image terminés | 2026-12-08T16:24:03Z | `clip_image_embeddings_256.npy` | haché dans le manifeste |
| Prédictions label-free écrites et gelées | 2026-12-08T16:24:33Z | `predictions_freeze.json` | `cb7b2f0a167b86abe92ad6f83f15c917a92e8609e5fda599230276bf9b88aef5` |
| Labels Unseen scellés | 2026-12-08T16:25:06Z | `unseen_labels.csv` | `3ee2a3d91dd6efa5487d65c8bcdfdaa039ae35237e0b7dd1417450d32c991944` |

**Points de contrôle :**

- `predictions_freeze.json` déclare `labels_read: false` et `ground_truth_used: false`.
- Les fichiers de prédictions label-free (`predictions_zs1_label_free.csv`, `predictions_zs2_label_free.csv`) et les matrices de scores (`scores_zs1.npy`, `scores_zs2.npy`) sont hachés dans le gel.
- Le manifeste de scellé reprend le hash du gel : le scellé n'est valide que si le gel est intact.
- Le script d'évaluation vérifie ces hashes **avant** de charger les labels ; toute modification des prédictions ou des scores interrompt l'évaluation.
- Seul `evaluate.py` lit les labels scellés, après vérification du gel. Les scripts de classification et d'extraction ne lisent jamais `unseen_labels.csv`.

Cette séparation rend vérifiable *a posteriori* que les prédictions n'ont pas été ajustées après observation des résultats.

---

## 8. Métriques et protocole d'évaluation

### 8.1 Espace de décision

La classification est restreinte aux **50 classes Unseen** ; aucune classe Seen n'est candidate. La matrice de similarité a pour forme **2 933 × 50**. La classe prédite est l'argmax de la similarité cosinus entre l'embedding image normalisé et les prototypes textuels normalisés.

Le hasard uniforme vaut **1/50 = 2,00 %**.

### 8.2 Métriques

- **Accuracy Top-1** : proportion d'images dont la classe prédite est correcte.
- **Top-3 / Top-5** : proportion d'images dont la vraie classe figure parmi les 3 ou 5 meilleures similarités.
- **Précision, rappel et F1 macro** : moyenne non pondérée des 50 classes.
- **F1 pondéré** : moyenne pondérée par le support de chaque classe.
- **Par espèce** : support, nombre de corrects, accuracy, précision, rappel, F1.
- **Matrice de confusion 50 × 50** : effectifs, en format large (deux configurations) et en matrices séparées.
- **Confusions principales** : couples hors diagonale les plus fréquents, avec pourcentage de la classe réelle.

### 8.3 Scores et calibration

Les scores livrés sont des **similarités cosinus brutes**. Aucun softmax n'a été appliqué, aucune température n'a été calibrée et aucun seuil de confiance n'a été appris. Les valeurs ne sont **pas des probabilités** et ne doivent pas être interprétées comme telles. La configuration `zero_shot_config.json` déclare explicitement `softmax_applied: false`, `softmax_temperature: null` et `calibrated_probabilities: false`.

### 8.4 Robustesse

Un bootstrap apparié de **1 000 rééchantillonnages** (seed `20261208`) est calculé sur les mêmes 2 933 images pour ZS-1 et ZS-2, avec les mêmes indices à chaque tirage. Il fournit des intervalles de confiance descriptifs à 95 % pour l'accuracy, le F1 macro et leur différence. Il n'a **pas** servi à sélectionner une variante.

---

## 9. Résultats globaux

### 9.1 Tableau principal

| Configuration | Top-1 | Top-3 | Top-5 | Précision macro | Rappel macro | F1 macro | F1 pondéré |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ZS-1** (1 prompt) | **68,91 %** | 89,84 % | 95,09 % | 70,66 % | 69,12 % | 67,10 % | 66,95 % |
| **ZS-2** (7 prompts) | **69,11 %** | 90,56 % | 95,33 % | 71,27 % | 69,30 % | 67,41 % | 67,27 % |
| Écart ZS-2 − ZS-1 | +0,20 pt | +0,72 pt | +0,24 pt | +0,61 pt | +0,18 pt | +0,31 pt | +0,32 pt |

Nombre de corrects : ZS-1 **2 021 / 2 933** ; ZS-2 **2 027 / 2 933**. Top-3 : 2 635 vs 2 656 ; Top-5 : 2 789 vs 2 796.

![Performances ZS-1 et ZS-2](figures/fig03_zs1_vs_zs2.png)

*Figure 3 — Performances réelles sur les 50 classes Unseen. Les deux variantes sont rapportées séparément ; aucun choix n'est fait à partir des labels Unseen.*

![Courbes Top-1 à Top-5](figures/fig10_topk_curve.png)

*Figure 10 — Top-k accuracy de 1 à 5 pour ZS-1 et ZS-2.*

### 9.2 Lecture honnête de l'écart

L'écart en faveur de ZS-2 est faible : **+0,20 point de Top-1** et **+0,31 point de F1 macro**. Le bootstrap apparié (section 12.3) donne un IC 95 % de l'écart d'accuracy de **[−0,51 ; +0,92] point**, qui contient zéro. On ne peut donc pas conclure que ZS-2 est supérieur à ZS-1. Les deux configurations restent des résultats légitimes du protocole ; ZS-2 est légèrement meilleure en moyenne sur cet échantillon, sans significativité statistique établie.

### 9.3 Comparaison contextuelle avec les phases supervisées

À titre de **contexte uniquement**, et sans classement direct :

| Modèle | Classes évaluées | Jeu évalué | Accuracy | F1 macro |
|---|---:|---|---:|---:|
| Phase 3 — image only (supervisé) | 150 Seen | Test interne (1 329 images) | 44,70 % | 44,40 % |
| Phase 3 — texte only (supervisé) | 150 Seen | Test interne (1 329 images) | 68,70 % | 67,98 % |
| Phase 4 — fusion F2 (supervisé) | 150 Seen | Test interne (1 329 images) | 71,48 % | 70,71 % |
| **Phase 5 — CLIP ZS-2 (zéro-shot)** | **50 Unseen** | **2 933 images Unseen** | **69,11 %** | **67,41 %** |

Cette table ne doit pas être lue comme « CLIP bat ou égale la fusion supervisée » : les jeux d'évaluation, les nombres de classes, les supports et les protocoles diffèrent. La performance zéro-shot est remarquable pour un modèle non entraîné sur les classes cibles, mais une partie de cette performance peut refléter une exposition préalable de CLIP à des images d'oiseaux ou à des distributions visuellement proches. La comparaison sert à situer l'ordre de grandeur, pas à établir une supériorité.

---

## 10. Résultats par espèce

Le support varie de **41 à 60 images** par espèce (moyenne 58,66). Sur ZS-2, l'accuracy médiane par espèce est de **78,79 %** et le F1 médian de **74,76 %**. **15 espèces sur 50** atteignent une accuracy ≥ 90 % ; **9** atteignent un F1 ≥ 90 % ; **5** restent sous 10 % d'accuracy ; **1** est à 0 %. Les tableaux ci-dessous détaillent ZS-2 ; `zero_shot_per_species.csv` contient les deux configurations, et les classements ZS-1 sont très proches (mêmes espèces en tête et en queue, à quelques rangs près).

### 10.1 Dix meilleures espèces (ZS-2, classement par F1)

| Espèce | Support | Accuracy | F1 |
|---|---:|---:|---:|
| Indigo_Bunting | 60 | 98,33 % | 98,33 % |
| White_Pelican | 50 | 98,00 % | 98,00 % |
| American_Three_toed_Woodpecker | 50 | 94,00 % | 96,91 % |
| Northern_Flicker | 60 | 98,33 % | 96,72 % |
| Marsh_Wren | 60 | 96,67 % | 94,31 % |
| Purple_Finch | 60 | 95,00 % | 94,21 % |
| Belted_Kingfisher | 60 | 95,00 % | 94,21 % |
| Least_Tern | 60 | 93,33 % | 93,33 % |
| White_breasted_Kingfisher | 60 | 85,00 % | 91,89 % |
| Tree_Swallow | 60 | 86,67 % | 88,14 % |

![Top 10 des meilleures espèces](figures/fig06_top10_best_species.png)

*Figure 6 — Dix espèces les mieux reconnues en ZS-2.*

### 10.2 Dix espèces les plus difficiles (ZS-2, classement par F1)

| Espèce | Support | Accuracy | F1 | Commentaire |
|---|---:|---:|---:|---|
| Sayornis | 60 | 0,00 % | 0,00 % | 36/60 vers `Western_Wood_Pewee`, le reste vers d'autres classes |
| Brewers_Blackbird | 59 | 1,69 % | 3,23 % | absorbée par `Boat_tailed_Grackle` (43) |
| Great_Crested_Flycatcher | 60 | 3,33 % | 6,25 % | absorbée par `Acadian_Flycatcher` (39) |
| Yellow_bellied_Flycatcher | 59 | 5,08 % | 6,59 % | absorbée par `Acadian_Flycatcher` (46) |
| Scotts_Oriole | 60 | 5,00 % | 8,51 % | absorbée par `Hooded_Oriole` (47) |
| Acadian_Flycatcher | 59 | 79,66 % | 34,43 % | rappel élevé mais précision 21,96 % : classe « puits » |
| White_eyed_Vireo | 60 | 35,00 % | 42,00 % | confondue avec les moucherolles |
| Bank_Swallow | 59 | 33,90 % | 42,07 % | confondue avec `Western_Wood_Pewee` |
| Western_Wood_Pewee | 60 | 70,00 % | 43,08 % | précision 31,10 % : attire aussi les moucherolles |
| Pomarine_Jaeger | 60 | 38,33 % | 46,88 % | confusion avec les laridés/alcidés |

![Top 10 des espèces les moins bien reconnues](figures/fig07_top10_worst_species.png)

*Figure 7 — Dix espèces les moins bien reconnues en ZS-2.*

![F1 par espèce](figures/fig05_f1_per_species.png)

*Figure 5 — F1-score des 50 espèces en ZS-2.*

### 10.3 Le phénomène de « classe puits »

`Acadian_Flycatcher` illustre un point essentiel : son **rappel est élevé (79,66 %)** mais sa **précision n'est que de 21,96 %**, car elle est prédite **214 fois** pour seulement **59 images réelles**. Elle absorbe une partie des images de `Yellow_bellied_Flycatcher`, `Great_Crested_Flycatcher`, `White_eyed_Vireo` et `Western_Wood_Pewee`. Le F1 bas (34,43 %) ne signifie donc pas que le modèle ne reconnaît pas Acadian : il signifie que le prototype d'Acadian est trop « attractif » dans l'espace cosinus.

Le même mécanisme, à un degré moindre, concerne `Hooded_Oriole` (rappel 78,33 %, précision 42,30 %), `Western_Wood_Pewee` (rappel 70,00 %, précision 31,10 %), `Field_Sparrow` (rappel 94,92 %, précision 52,80 %) et `Boat_tailed_Grackle` (rappel 90,00 %, précision 50,00 %). Ces classes ont un rappel élevé mais une précision plus faible parce qu'elles attirent des espèces proches. C'est une signature classique d'une similarité cosinus non calibrée, pas nécessairement une méconnaissance de l'espèce.

---

## 11. Matrice de confusion et structure des erreurs

![Matrice de confusion ZS-2](figures/fig04_confusion_matrix_zs2.png)

*Figure 4 — Matrice de confusion ZS-2 (50 × 50, échelle logarithmique). La diagonale concentre les prédictions correctes ; les blocs hors diagonale révèlent les familles visuellement proches.*

![Matrice de confusion ZS-1](figures/fig04b_confusion_matrix_zs1.png)

*Figure 4b — Matrice de confusion ZS-1, pour comparaison descriptive.*

### 11.1 Confusions les plus fréquentes (ZS-2)

| Espèce réelle | Espèce prédite | Effectif | % de la classe réelle |
|---|---|---:|---:|
| Scotts_Oriole | Hooded_Oriole | 47 | 78,33 % |
| Yellow_bellied_Flycatcher | Acadian_Flycatcher | 46 | 77,97 % |
| Brewers_Blackbird | Boat_tailed_Grackle | 43 | 72,88 % |
| Great_Crested_Flycatcher | Acadian_Flycatcher | 39 | 65,00 % |
| Sayornis | Western_Wood_Pewee | 36 | 60,00 % |
| Tree_Sparrow | Field_Sparrow | 34 | 56,67 % |
| Yellow_billed_Cuckoo | Black_billed_Cuckoo | 33 | 55,93 % |
| White_eyed_Vireo | Acadian_Flycatcher | 31 | 51,67 % |
| Bank_Swallow | Western_Wood_Pewee | 21 | 35,59 % |
| Rhinoceros_Auklet | Least_Auklet | 19 | 39,58 % |
| Horned_Grebe | Western_Grebe | 18 | 30,00 % |
| Western_Wood_Pewee | Acadian_Flycatcher | 17 | 28,33 % |

Le fichier `zero_shot_top_confusions.csv` contient les 30 premières confusions de chaque configuration. `zero_shot_confusion_matrix.csv` contient la matrice 50 × 50 de ZS-2 (choix de format pour le livrable canonique, et non sélection de modèle) ; `zero_shot_confusion_matrix_zs1.csv` et `zero_shot_confusion_matrix_zs2.csv` contiennent les deux matrices complètes ; `zero_shot_confusion_matrix_long.csv` fournit le format long des deux configurations.

### 11.2 Interprétation

Les erreurs ne sont pas aléatoires. Elles suivent des groupes cohérents :

- **Orioles** : `Scotts_Oriole` → `Hooded_Oriole` (47/60), `Baltimore_Oriole` → `Hooded_Oriole` (13). Les plumages jaune/noir et les silhouettes sont proches.
- **Moucherolles (Tyrannidae)** : `Yellow_bellied_Flycatcher`, `Great_Crested_Flycatcher`, `White_eyed_Vireo` et `Western_Wood_Pewee` sont massivement attirés par `Acadian_Flycatcher`. Le groupe forme un bloc de confusion dans la matrice.
- **Carouges et grackles** : `Brewers_Blackbird` → `Boat_tailed_Grackle` (43/59), avec `American_Crow` et `Groove_billed_Ani` dans le Top-5.
- **Coucous** : `Yellow_billed_Cuckoo` → `Black_billed_Cuckoo` (33/59) ; les deux espèces sont très similaires et le Top-2 est souvent serré.
- **Pinsons** : `Tree_Sparrow` → `Field_Sparrow` (34/60).
- **Alcidés** : `Rhinoceros_Auklet` → `Least_Auklet` (19/48).
- **Grèbes** : `Horned_Grebe` → `Western_Grebe` (18/60).

`Sayornis` est un cas particulier : le nom officiel CUB désigne un genre (*Sayornis*, les phoebes) plutôt qu'une espèce au sens strict. Aucune image n'est correctement classée ; 36/60 partent vers `Western_Wood_Pewee`. Cette classe est également un rappel de la limite des noms officiels comme seul signal textuel.

---

## 12. Similarités, exemples et robustesse

### 12.1 Distribution des similarités

| Statistique (ZS-2) | Toutes | Correctes | Incorrectes |
|---|---:|---:|---:|
| Nombre | 2 933 | 2 027 | 906 |
| Similarité Top-1 moyenne | 0,3425 | 0,3463 | 0,3342 |
| Écart-type | 0,0205 | 0,0197 | 0,0198 |
| Médiane | 0,3440 | 0,3475 | 0,3346 |
| Minimum | 0,2541 | 0,2541 | 0,2727 |
| Maximum | 0,4039 | 0,4039 | 0,3883 |

Pour ZS-1, la similarité Top-1 moyenne est de **0,3351** (correctes 0,3385 ; incorrectes 0,3276). La marge Top-1 − Top-2 moyenne est de **0,0225** en ZS-2 (médiane 0,0167) et **0,0230** en ZS-1.

![Distributions de similarité](figures/fig09_similarity_distributions.png)

*Figure 9 — Distributions du score Top-1 et de la marge Top-1 − Top-2, correctes vs incorrectes.*

Les distributions des correctes et des incorrectes **se chevauchent largement** : la similarité cosinus seule ne permet pas de construire un seuil de confiance fiable. Un score élevé n'implique pas une prédiction correcte, et inversement. C'est pourquoi aucune précision conditionnelle par seuil n'est revendiquée.

### 12.2 Exemples qualitatifs

![Exemples corrects et incorrects](figures/fig08_examples_correct_incorrect.png)

*Figure 8 — Quatre prédictions correctes et quatre erreurs parmi les plus confiantes (ZS-2).*

Les exemples corrects incluent `Black_footed_Albatross` (0,359), `Groove_billed_Ani` (0,308), `Least_Auklet` (0,339) et `Rhinoceros_Auklet` (0,357). Les erreurs confiantes incluent `Brewers_Blackbird` → `Boat_tailed_Grackle` (0,388), `Black_billed_Cuckoo` → `Yellow_billed_Cuckoo` (0,386), `Yellow_bellied_Flycatcher` → `Acadian_Flycatcher` (0,383) et `Great_Crested_Flycatcher` → `Western_Wood_Pewee` (0,379). Dans plusieurs cas, la vraie classe est dans le Top-2 ou le Top-3, ce qui explique le Top-5 élevé malgré les erreurs Top-1.

### 12.3 Bootstrap apparié

| Métrique | ZS-1 moyenne [IC 95 %] | ZS-2 moyenne [IC 95 %] | Écart ZS-2 − ZS-1 [IC 95 %] |
|---|---|---|---|
| Accuracy | 68,89 % [67,13 ; 70,51] | 69,12 % [67,34 ; 70,82] | +0,23 pt [−0,51 ; +0,92] |
| F1 macro | 66,97 % [65,58 ; 68,32] | 67,30 % [65,92 ; 68,77] | +0,33 pt [−0,43 ; +1,09] |

Les intervalles de l'écart contiennent zéro : **aucune supériorité statistique de ZS-2 n'est démontrée** sur cet échantillon. Le bootstrap est descriptif et ne corrige pas pour comparaisons multiples ; il ne remplace pas un test formel sur un jeu indépendant.

### 12.4 Contrôle mémoire et reproductibilité numérique

Une passe de contrôle a rechargé le modèle gelé et ré-exécuté **128 images** (4 batches de 32) avec le même code de prétraitement :

- pic de mémoire observé : **1 457,2 Mo** (`psutil` `peak_wset`, Windows) ;
- différence absolue maximale des embeddings par rapport au cache : **0,0** ;
- cosine minimale avec le cache : **0,99999976** ;
- accord Top-1 avec les scores ZS-2 gelés : **100 %** ;
- différence maximale des scores : **2,68 × 10⁻⁷**.

Cette passe confirme que l'extraction est numériquement reproductible sur CPU et fournit une mesure de mémoire traçable. Elle n'a modifié aucun embedding, score ou label.

---

## 13. Limites, reproductibilité et conclusion

### 13.1 Limites méthodologiques

1. **Contamination par pré-entraînement.** CLIP a été entraîné sur un corpus web massif. Des images de CUB, des doublons ou des images très proches ont pu être vus. Le protocole zéro-shot du projet garantit l'absence d'utilisation des labels/captions Unseen, **pas** l'absence de ces espèces dans le pré-entraînement. Les résultats ne doivent pas être présentés comme une preuve de généralisation à des espèces réellement jamais vues par le modèle.
2. **Résolution et ratio d'aspect.** Les images sources sont des tenseurs carrés 256×256 déjà ré-échantillonnés. Le ratio d'aspect original a pu être modifié ; le processeur recadre ensuite en 224×224. Une partie de l'information morphologique peut être perdue.
3. **Prompts génériques.** Les prompts sont des templates anglais fixes, sans attributs visuels ni descriptions CUB. Ils ne sont pas optimisés pour les espèces Unseen. ZS-2 réduit légèrement la variance de formulation mais n'est pas significativement supérieur à ZS-1.
4. **Scores non calibrés.** Les similarités cosinus ne sont pas des probabilités. Aucune température softmax n'a été calibrée, aucun seuil de confiance n'a été appris, et les distributions correctes/incorrectes se chevauchent.
5. **Taille et support.** 2 933 images pour 50 classes, avec 41 à 60 images par classe. Les estimations par espèce sont donc plus fragiles que les métriques globales.
6. **Une seule exécution, un seul modèle.** Pas d'ensemble, pas de répétition multi-seed de l'inférence, pas de comparaison à d'autres encodeurs vision-langage. Le bootstrap mesure la variabilité d'échantillonnage, pas la variabilité de pré-entraînement.
7. **Comparaison supervisée non appariée.** Les phases 3–4 évaluent 150 classes Seen sur 1 329 images ; la Phase 5 évalue 50 classes Unseen sur 2 933 images. Les chiffres ne sont pas directement comparables.
8. **Nom officiel `Sayornis`.** Cette classe CUB correspond à un genre, ce qui peut expliquer en partie son échec ; le prompt ne peut pas désambiguïser une espèce absente du nom.

### 13.2 Reproductibilité

**Environnement** : Python 3.11.0, torch 2.15.0+cpu, transformers 5.27.0, numpy 2.4.6, scikit-learn 1.9.1, Windows 10, CPU uniquement.

**Ordre d'exécution** (depuis `bird_multimodal_project/scripts/phase5_zero_shot/`) :

```powershell
python audit_unseen.py          # audit du split Unseen
python clip_model.py            # config modèle + prototypes textuels
python encode_images.py         # embeddings image, cache par chunks
python classify.py              # scores + prédictions label-free + gel
python seal_labels.py           # scellé des labels après le gel
python evaluate.py              # évaluation unique sur labels scellés
python bootstrap_ci.py          # IC descriptifs appariés
python figures.py               # 11 figures
python measure_memory.py        # contrôle mémoire + reproductibilité numérique
python make_config.py           # configuration finale
python make_manifest.py         # manifeste des entrées/sorties
python make_checks.py           # contrôles d'intégrité
python make_manifest.py         # manifeste final incluant le hash des checks
python verify_final.py          # vérification finale indépendante des hashes
```

**Paramètres fixes** : seed 42 ; batch 32 ; chunk 256 ; CPU ; `torch.inference_mode()` ; aucun entraînement.

**Contrôle des phases antérieures** : 415 artefacts des phases 1 à 4 ont été hachés avant Phase 5 (`baseline_phase1_4_sha256.json`). Le contrôle final vérifie qu'aucun fichier n'est manquant ou modifié. Les 12 contrôles de `zero_shot_checks.json` couvrent également le gel, le scellé, l'espace de classes, les prompts, la reproduction des prédictions, le recalcul des métriques, les matrices, la provenance du modèle, la mémoire et le bootstrap. La vérification indépendante finale des hashes est consignée dans `data/phase5_zero_shot/final_verification.json` (statut `pass`).

### 13.3 Livrables

| Fichier | Contenu |
|---|---|
| `zero_shot_report.md` | Le présent rapport |
| `zero_shot_metrics.csv` | Métriques globales ZS-1 et ZS-2 |
| `zero_shot_per_species.csv` | Support, accuracy, précision, rappel, F1 par espèce |
| `zero_shot_predictions.csv` | 5 866 lignes (2 × 2 933) avec Top-5, rangs et scores |
| `zero_shot_confusion_matrix.csv` | Matrice 50 × 50 ZS-2 (livrable canonique ; ZS-1 fournie séparément) |
| `zero_shot_confusion_matrix_zs1.csv` | Matrice 50 × 50 ZS-1 |
| `zero_shot_confusion_matrix_zs2.csv` | Matrice 50 × 50 ZS-2 |
| `zero_shot_confusion_matrix_long.csv` | Format long des deux matrices |
| `zero_shot_top_confusions.csv` | 30 principales confusions par configuration |
| `zero_shot_classification_report_zs1.txt` | Rapport par classe ZS-1 |
| `zero_shot_classification_report_zs2.txt` | Rapport par classe ZS-2 |
| `zero_shot_config.json` | Modèle, prompts, prétraitement, protocole, limites |
| `zero_shot_manifest.json` | Hashes des entrées, sorties, figures et code |
| `zero_shot_checks.json` | 12 contrôles d'intégrité et environnement |
| `figures/` | 11 figures PNG (architecture, distribution, comparaison, confusions, F1, meilleures/pires, exemples, similarités, Top-k) |

Les artefacts intermédiaires (embeddings, prototypes, scores, labels scellés, logs) restent dans `data/phase5_zero_shot/` pour audit.

### 13.4 Conclusion

CLIP ViT-B/32, utilisé **gelé** et **sans aucun entraînement sur les 50 espèces Unseen**, atteint **69,11 % de Top-1** et **95,33 % de Top-5** sur 2 933 images. C'est très au-dessus du hasard (2 %) et cohérent avec les résultats zéro-shot attendus pour CLIP sur des classes fine-grained. Les deux variantes de prompts donnent des résultats proches ; l'écart n'est pas significatif. Les erreurs sont structurées par similarité visuelle et taxonomique, avec des classes « puits » qui absorbent leurs voisines.

La contribution de cette phase n'est pas seulement le chiffre final : c'est un protocole **auditable** où les prédictions sont gelées et hachées avant l'ouverture des labels, où les prompts ne utilisent ni caption ni label Unseen, où les métriques sont recalculées indépendamment, et où les artefacts des phases antérieures sont prouvés inchangés. Les limites — contamination possible par le pré-entraînement, résolution carrée, prompts génériques, scores non calibrés — sont documentées et empêchent de surinterpréter le résultat comme une généralisation à des espèces véritablement inconnues du modèle.

---

## Annexe A — Inventaire des figures

| Figure | Fichier |
|---|---|
| Architecture zéro-shot | `figures/fig01_clip_zero_shot_architecture.png` |
| Distribution des images par espèce | `figures/fig02_unseen_images_per_species.png` |
| ZS-1 vs ZS-2 | `figures/fig03_zs1_vs_zs2.png` |
| Matrice de confusion ZS-2 | `figures/fig04_confusion_matrix_zs2.png` |
| Matrice de confusion ZS-1 | `figures/fig04b_confusion_matrix_zs1.png` |
| F1 par espèce | `figures/fig05_f1_per_species.png` |
| Top 10 meilleures espèces | `figures/fig06_top10_best_species.png` |
| Top 10 pires espèces | `figures/fig07_top10_worst_species.png` |
| Exemples corrects/incorrects | `figures/fig08_examples_correct_incorrect.png` |
| Distributions de similarité | `figures/fig09_similarity_distributions.png` |
| Courbe Top-k | `figures/fig10_topk_curve.png` |
