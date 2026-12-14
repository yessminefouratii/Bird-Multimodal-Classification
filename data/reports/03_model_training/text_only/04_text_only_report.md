# Phase 3 — Modèle Text-only

**Date :** 2026-12-06 13:21:29  
**Modèle sélectionné :** E2 — TF-IDF image + MLP  
**Sélection :** F1 macro de Validation uniquement, sans utilisation du Test.

---

## 1. Objectif et périmètre

Ce rapport documente le modèle **texte seul** de la Phase 3. Il utilise
exclusivement les **10 descriptions** de chaque image, le TF-IDF ajusté sur le
Train en Phase 2 et les embeddings GloVe fournis. Aucune image, aucun tenseur
visuel et aucune feature Image-only n'entrent dans l'entraînement ou dans
l'inférence.

Le split supervisé est identique à celui du modèle Image-only :

| Split | Images | Descriptions | Classes |
|---|---:|---:|---:|
| Train | 6,197 | 61,970 | 150 |
| Validation | 1,328 | 13,280 | 150 |
| Test interne | 1,329 | 13,290 | 150 |
| Zero-shot (exclu) | 2,933 | 29,330 | 50 |

Le Test interne n'a été évalué **qu'une seule fois**, après la sélection du
modèle sur Validation.

---

## 2. Audit des descriptions et des répétitions

- **96 706 textes uniques** sur 117 870 descriptions.
- **2 413 textes** apparaissent dans plusieurs splits.
- **941 textes** apparaissent à la fois dans Train et dans Test.
- **2 547 lignes de Test** ont un texte exact déjà présent dans Train sur une
  autre image.
- **1 599 lignes de Test** ont une correspondance exacte **de même espèce**
  dans Train.
- **956 images de Test** ont au
  moins une correspondance exacte de même espèce dans Train.
- **373 images de Test**
  n'ont aucune correspondance exacte de même espèce : c'est le sous-ensemble
  strict utilisé pour l'analyse secondaire.
- **1 182 images** ont moins de 10 descriptions distinctes (minimum 7), mais
  conservent toujours 10 lignes.

Ces répétitions ne sont pas une fuite d'image : les splits restent disjoints au
niveau image. Elles constituent cependant un risque de mémorisation textuelle.
Le sous-ensemble strict ne sert **jamais** à sélectionner le modèle.

---

## 3. Architectures comparées

| ID | Représentation | Modèle | Rôle |
|---|---|---|---|
| E1 | TF-IDF image (15 073) | LinearSVC, C choisi sur Validation | Baseline classique |
| E2 | TF-IDF image (15 073) | MLP 15 073 → 256 → 150 | Non-linéarité |
| E3 | Moyenne GloVe (50) | MLP 50 → 256 → 150 | Ablation de représentation |
| E4 | 10 séquences GloVe (10 × 32) | TextCNN partagé + attention sur les 10 descriptions | Modèle Deep Learning principal |

Pour E4, chaque description est encodée séparément par trois convolutions 1D
(noyaux 2, 3 et 4), puis un **Global Max Pooling masqué** ignore explicitement
les positions PAD. Une attention additive apprend un poids par description et
produit un embedding image de 128 dimensions. Les embeddings GloVe sont gelés.

Le masquage PAD a été vérifié par le préflight : une séquence de longueur 5
avec un noyau de taille 4 ne conserve que les positions 2 et 3, et modifier le
contenu des positions PAD ne change pas les logits.

---

## 4. Protocole d'entraînement et anti-fuite

- Splits figés de Phase 2, aucune recréation.
- TF-IDF ajusté sur le Train uniquement ; Validation/Test seulement transformés.
- GloVe externes et figés ; aucun vocabulaire appris sur Validation/Test.
- Zero-shot et tenseur zero-shot jamais utilisés.
- Aucune image en entrée.
- Sélection du modèle et de C uniquement sur le F1 macro de Validation.
- Early stopping sur Validation, patience 5.
- Test évalué une seule fois, avec `--confirm-test`.
- Aucun réentraînement sur Train + Validation.

---

## 5. Résultats de Validation

| ID | Modèle | F1 macro Validation | Accuracy Validation | Paramètres | Époque | C | Sélectionné |
|---|---|---|---|---|---|---|---|
| E2 | TF-IDF image + MLP | 69.41 % | 69.58 % | 3,897,494 | 14 | — | oui |
| E1 | TF-IDF image + LinearSVC | 66.83 % | 67.39 % | 2,261,100 | — | 1 | non |
| E4 | GloVe + TextCNN + attention sur 10 descriptions | 66.43 % | 66.87 % | 168,867 | 24 | — | non |
| E3 | GloVe moyen image + MLP | 29.45 % | 32.91 % | 51,606 | 29 | — | non |

![Comparaison Validation](figures/fig_val_comparison.png)

![Courbes d'entraînement](figures/fig_training_curves.png)

Le modèle retenu est **E2 — TF-IDF image + MLP**
avec un F1 macro de Validation de **69.41 %**.

---

## 6. Résultats du Test interne

| Split | n | Loss CE | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted | Top-3 | Top-5 |
|---|---|---|---|---|---|---|---|---|---|
| Validation (meilleure) | 1328 | 1.4735 | 69.58 % | 70.99 % | 69.67 % | 69.41 % | 69.31 % | 86.67 % | 91.64 % |
| Test interne (unique) | 1329 | 1.5009 | 68.70 % | 69.92 % | 68.57 % | 67.98 % | 68.07 % | 86.00 % | 90.37 % |
| Test strict (373 images) | 373 | 1.7181 | 64.08 % | 60.24 % | 60.27 % | 57.08 % | 63.51 % | 80.97 % | 86.33 % |

La Loss CE est calculée sans label smoothing pour Validation et Test, alors que
la loss d'entraînement utilise un label smoothing de 0,1 : elle n'est donc pas
directement comparable à la courbe de perte d'entraînement.

![Test vs strict](figures/fig_test_vs_strict.png)

### 6.1 Comparaison avec Image-only

| Modèle | Accuracy Test | F1 macro Test | Top-5 Test |
|---|---|---|---|
| Image-only (MobileNetV3) | 44.70 % | 44.40 % | 72.69 % |
| Text-only (E2) | 68.70 % | 67.98 % | 90.37 % |

La comparaison porte sur le **même Test interne** de 1 329 images. Le modèle
texte seul ne dispose que des descriptions ; il ne voit jamais l'image.

Le modèle Text-only dépasse nettement Image-only sur ce Test. Une partie de cet
avantage est toutefois associée aux formulations déjà rencontrées : sur le
sous-ensemble strict, le F1 macro revient à 57.08 %, soit
-10.90 points par rapport au Test complet.

### 6.2 Analyse secondaire sur les 373 images strictes

Le sous-ensemble strict contient **373 images** et
**142 classes**. Il exclut toute image
du Test ayant au moins une description dont le texte exact existe dans Train
avec le même label.

| Indicateur | Test complet | Sous-ensemble strict |
|---|---:|---:|
| Images | 1329 | 373 |
| Accuracy | 68.70 % | 64.08 % |
| Precision macro | 69.92 % | 60.24 % |
| Recall macro | 68.57 % | 60.27 % |
| F1 macro | 67.98 % | 57.08 % |
| F1 weighted | 68.07 % | 63.51 % |
| Top-3 | 86.00 % | 80.97 % |
| Top-5 | 90.37 % | 86.33 % |

Une baisse sur ce sous-ensemble est attendue : elle mesure la part de
performance associée à des formulations déjà vues, sans modifier les splits.
Elle est plus marquée sur le F1 macro que sur l'accuracy, car le F1 macro
moyenne les 142 classes du sous-ensemble, dont certaines n'ont que quelques
images et sont donc très sensibles aux erreurs individuelles.

### 6.3 Écart Validation → Test

| Indicateur | Validation | Test complet | Écart |
|---|---:|---:|---:|
| Accuracy | 69.58 % | 68.70 % | -0.88 pts |
| F1 macro | 69.41 % | 67.98 % | -1.43 pts |
| Top-5 | 91.64 % | 90.37 % | -1.27 pts |

L'écart Validation → Test reste faible : **-1.43 point
de F1 macro** et **-0.88 point d'accuracy**. Il
n'indique pas de sur-ajustement marqué à la Validation ni de fuite via la
sélection. La baisse est beaucoup plus nette sur le sous-ensemble strict :
**-10.90 points** de F1 macro et
**-4.62 points** d'accuracy par rapport au Test
complet. Cela suggère qu'une partie des performances provient de formulations
exactement déjà vues dans Train, sans que cela constitue une fuite d'image.

---

## 7. Erreurs et confusions

![Matrice de confusion](figures/fig_confusion_matrix.png)

![Principales confusions](figures/fig_top_confusions.png)

![F1 par espèce](figures/fig_per_class_f1.png)

Les confusions les plus fréquentes sont disponibles dans
`top_confused_pairs.csv`. Les espèces proches partageant les mêmes couleurs
(`black`, `white`, `brown`) et les mêmes parties du corps (`wings`, `belly`,
`beak`) sont les plus vulnérables.

| Vraie espèce | Espèce prédite | Confusions | Taux dans l'espèce |
|---|---|---|---|
| Forsters_Tern | Common_Tern | 6 | 66.67 % |
| Whip_poor_Will | Chuck_wills_Widow | 6 | 85.71 % |
| Common_Raven | Fish_Crow | 5 | 55.56 % |
| Brewers_Sparrow | Clay_colored_Sparrow | 4 | 44.44 % |
| American_Pipit | House_Wren | 3 | 33.33 % |
| Artic_Tern | Common_Tern | 3 | 33.33 % |

Les cinq espèces les plus difficiles avec un support d'au moins 5 images sont :

| Espèce | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Whip_poor_Will | 0.000 | 0.000 | 0.000 | 7 |
| Bairds_Sparrow | 0.000 | 0.000 | 0.000 | 7 |
| Forsters_Tern | 0.000 | 0.000 | 0.000 | 9 |
| Blue_winged_Warbler | 0.000 | 0.000 | 0.000 | 9 |
| Song_Sparrow | 0.100 | 0.111 | 0.105 | 9 |

Quatre espèces obtiennent un F1 nul sur le Test. Le tableau suivant indique
leur confusion dominante :

| Espèce (F1 = 0) | Images | Confusion dominante | Images confondues |
|---|---|---|---|
| Whip_poor_Will | 7 | Chuck_wills_Widow | 6 |
| Bairds_Sparrow | 7 | Song_Sparrow | 2 |
| Forsters_Tern | 9 | Common_Tern | 6 |
| Blue_winged_Warbler | 9 | Pine_Warbler | 3 |

---

## 8. Limites

1. **Répétitions de descriptions** : 72 % des images de Test ont au moins une
   correspondance exacte de même espèce dans Train. Le sous-ensemble strict
   quantifie cette dépendance, mais ne remplace pas le Test complet.
2. **GloVe non documenté** : l'origine exacte du corpus GloVe fourni n'est pas
   connue. Les embeddings sont traités comme une ressource externe figée.
3. **Descriptions génériques** : les textes très courts ou partagés par de
   nombreuses espèces apportent peu d'information discriminante.
4. **Doublons internes** : 1 182 images ont moins de 10 descriptions
   distinctes ; la moyenne TF-IDF peut surpondérer une formulation répétée.
5. **Capacité du modèle** : E4 reste volontairement compact pour un CPU avec
   environ 1 à 2 Go de RAM disponible ; un Transformer pré-entraîné n'a pas été
   utilisé.
6. **LinearSVC** : les scores utilisés pour le Top-3/Top-5 et la confiance sont
   une softmax non calibrée des `decision_function`, pas des probabilités
   calibrées.
7. **Comparabilité des pertes** : la Loss CE rapportée pour Validation et Test
   est calculée sans label smoothing, alors que la loss d'entraînement utilise
   un label smoothing de 0,1. Seules les métriques de classification sont
   directement comparables entre les splits.
8. **Taille du sous-ensemble strict** : 373 images et 142 classes, avec
   seulement 2 à 3 images par classe pour certaines espèces. Le F1 macro y est
   donc plus instable que sur le Test complet.

---

## 9. Conclusion

Le modèle texte seul atteint **67.98 % de F1 macro** et
**68.70 % d'accuracy** sur le Test interne. L'écart avec la
Validation reste faible (-1.43 point de F1 macro),
mais la performance descend à **57.08 %** sur les 373 images
sans correspondance textuelle exacte de même espèce. Cette analyse quantifie la
part de l'avantage textuel liée aux formulations déjà vues, sans modifier les
splits ni la sélection. La comparaison avec Image-only permet de mesurer
l'apport respectif des deux modalités avant la fusion multimodale.

Le protocole est reproductible : splits figés, TF-IDF appris sur Train, GloVe
figés, sélection sur Validation, Test évalué une seule fois. Les artefacts
d'Image-only sont restés strictement inchangés.

---

## 10. Fichiers produits

- `metrics.json`, `metrics_table.csv`
- `classification_report.csv`, `confusion_matrix.csv`,
  `confusion_matrix_normalized.csv`, `top_confused_pairs.csv`
- `predictions_test.csv`
- `strict_subset_metrics.json`, `strict_subset_predictions.csv`,
  `strict_subset_classification_report.csv`,
  `strict_subset_confusion_matrix.csv`
- `test_evaluated.json`
- `figures/`
- `notebooks/04_text_only.ipynb`
