# Phase 4 — Fusion multimodale Image + Texte

**Date :** 2026-12-06 21:51:10  
**Modèle sélectionné :** F2 — seed 44  
**Sélection :** F1 macro de Validation uniquement ; Test scellé.

---

## 1. Objectif et périmètre

La Phase 4 teste si la combinaison des branches **Image-only** et **Text-only E2**,
toutes deux gelées en Phase 3, apporte un gain mesurable par rapport à la
meilleure branche seule. Trois fusions sont comparées :

- **F1** : fusion tardive des probabilités, légère et sans apprentissage ;
- **F2** : fusion précoce des représentations image `v512` et texte `h256` ;
- **F3** : fusion à portes apprenant un poids image par image.

Le Test interne reste **scellé** : aucune métrique Phase 4 n'est calculée dessus.
Le zero-shot et son tenseur ne sont jamais ouverts. Aucun fichier Phase 3 n'a
été modifié ; les hashes des checkpoints gelés sont vérifiés par le préflight.

---

## 2. Données et branches gelées

| Split | Images | Descriptions | Classes | Usage |
|---|---|---|---|---|
| Train | 6,197 | 61,970 | 150 | Apprentissage des fusions |
| Validation | 1,328 | 13,280 | 150 | Sélection, early stopping, analyses |
| Test interne | 1 329 | 13 290 | 150 | Scellé, non évalué en Phase 4 |
| Zero-shot (exclu) | 2 933 | 29 330 | 50 | Jamais ouvert |

Les branches Image-only et Text-only ont été reproduites à l'identique avant
l'entraînement des fusions :

| Branche | Représentation | Paramètres | F1 Validation | Accuracy Validation | SHA-256 (12) |
|---|---|---|---|---|---|
| Image-only | MobileNetV3-Small, features v512 | 1 299 382 | 44.41 % | 44.95 % | c50876827d7f |
| Text-only E2 | TF-IDF 15 073 → 256 → 150, features h256 | 3 897 494 | 69.41 % | 69.58 % | 966675e6c542 |

L'écart entre les métriques reproduites et les métriques Phase 3 est exactement
nul (`0.00e+00`) sur les deux branches. Les features mises en cache ont les
formes suivantes : Train `(6197, 512)` pour `v512`, `(6197, 256)` pour `h256`,
`(6197, 150)` pour les logits ; Validation `(1328, 512)`, `(1328, 256)`,
`(1328, 150)`. L'extraction complète a duré 24.5 s
avec un pic mesuré de 975 Mo.

La branche image utilise les features `v512` (pénultième couche de
MobileNetV3-Small) et ses logits ; la branche texte utilise la couche cachée
`h256` du MLP TF-IDF E2 et ses logits. Les deux branches restent **gelées** :
seules les têtes de fusion apprennent.

---

## 3. Protocole et anti-fuite

- Splits Phase 2 figés : 6 197 images Train, 1 328 Validation, 1 329 Test.
- TF-IDF ajusté sur Train uniquement en Phase 2 ; aucune réestimation.
- Features extraites une seule fois depuis les checkpoints Phase 3 gelés.
- Apprentissage des fusions **sur Train uniquement**.
- Early stopping et sélection **sur Validation uniquement**.
- Test interne jamais lu, jamais évalué, aucun artefact Phase 4 ne le référence.
- Zero-shot et tenseur zero-shot jamais ouverts.
- Aucune écriture dans les rapports, checkpoints ou sélections Phase 3.
- Préflight, extraction et smoke test exécutés avant l'entraînement complet.

---

## 4. Architectures de fusion

| ID | Fusion | Entrées | Architecture | Paramètres |
|---|---|---|---|---|
| F1 | Tardive | logits image 150 + logits texte 150 | α · p_image + (1 − α) · p_texte, α ∈ [0, 0,50] par pas de 0,05 | 1 |
| F2 | Précoce | v512 + h256 | LayerNorm, concat 768 → 256, GELU, dropout 0,3 → 150 | 236 950 |
| F3 | Portes | v512 + h256 | projections 256, porte sigmoïde 512 → 1, fusion, dropout → 150 | 237 719 |

**F1** ne possède aucun paramètre appris : pour chaque image, les probabilités
softmax des deux branches sont mélangées avec un poids image `α`. La grille
`α ∈ [0,00 ; 0,50]` par pas de 0,05 est évaluée sur Validation ; le meilleur
`α` est retenu.

**F2** normalise chaque modalité, concatène les deux vecteurs (768 dimensions),
puis applique une couche cachée de 256 unités, GELU, dropout 0,3 et une couche
de sortie 150. Elle apprend donc une interaction non linéaire entre image et
texte.

**F3** projette chaque modalité en 256 dimensions, calcule une porte scalaire
par image à partir des deux projections concaténées, fusionne
`σ · image + (1 − σ) · texte`, puis classifie. La porte est initialisée sans
biais particulier ; aucune supervision auxiliaire de la porte n'est utilisée.

Les hyperparamètres sont identiques pour F2 et F3 : AdamW, learning rate
`1e-3`, weight decay `1e-4`, batch 64, label smoothing 0,1, gradient clipping
5,0, 40 époques maximum, patience 8, seeds 42/43/44. Le smoke test a vérifié
les nombres de paramètres, le rechargement exact des checkpoints, la stabilité
de la porte et le déterminisme de F2.

---

## 5. Résultats de Validation

| Modèle | F1 macro | Accuracy | Top-3 | Top-5 | F1 strict 136 | Paramètres | Δ F1 vs F1 |
|---|---|---|---|---|---|---|---|
| Image-only | 44.41 % | 44.95 % | 67.85 % | 75.60 % | 37.07 % | 1 299 382 | -29.28 |
| Text-only E2 | 69.41 % | 69.58 % | 86.67 % | 91.64 % | 61.98 % | 3 897 494 | -4.28 |
| F1 tardive (α=0.25) | 73.69 % | 73.80 % | 89.31 % | 92.92 % | 66.68 % | 1 | référence |
| F2 moyenne (3 seeds) | 74.90 ± 0.73 % | 75.10 ± 0.50 % | 89.68 % | 93.00 % | 65.90 % | 236 950 | +1.21 |
| F2 seed 44 (sélectionné) | 75.48 % | 75.53 % | 89.76 % | 93.37 % | 68.40 % | 236 950 | +1.78 |
| F3 moyenne (3 seeds) | 67.25 ± 0.55 % | 67.85 ± 0.53 % | 84.29 % | 89.11 % | 60.67 % | 237 719 | -6.44 |

![Comparaison Validation](figures/fig_val_comparison.png)

La fusion tardive F1 atteint **73.69 %** de F1 macro et
**73.80 %** d'accuracy, soit
**+4.28 points** au-dessus de Text-only et
**+29.28 points** au-dessus d'Image-only. Le
meilleur poids est `α = 0.25` ; la grille est
peu plate entre 0,20 et 0,30, ce qui indique que le texte domine mais que
l'image apporte une correction utile.

| α image | F1 macro | Accuracy | F1 strict 136 | F1 strict 150 | Meilleur |
|---|---|---|---|---|---|
| 0.00 | 69.41 % | 69.58 % | 61.98 % | 58.67 % |  |
| 0.05 | 70.64 % | 70.78 % | 63.37 % | 59.99 % |  |
| 0.10 | 71.45 % | 71.61 % | 64.58 % | 60.71 % |  |
| 0.15 | 72.36 % | 72.44 % | 64.89 % | 60.99 % |  |
| 0.20 | 73.58 % | 73.57 % | 67.09 % | 63.07 % |  |
| 0.25 | 73.69 % | 73.80 % | 66.68 % | 62.68 % | oui |
| 0.30 | 73.22 % | 73.27 % | 66.26 % | 62.28 % |  |
| 0.35 | 72.90 % | 72.89 % | 67.27 % | 62.79 % |  |
| 0.40 | 71.89 % | 72.06 % | 66.10 % | 61.70 % |  |
| 0.45 | 70.54 % | 70.71 % | 64.77 % | 60.89 % |  |
| 0.50 | 68.68 % | 68.83 % | 62.47 % | 58.72 % |  |

![Grille de fusion tardive](figures/fig_late_fusion_grid.png)

F2 fait mieux en moyenne : **74.90 % ± 0.73**
sur les 3 seeds, avec un gain de **+1.21 points** vs F1. La seed
44 atteint **75.48 %** et
**75.53 %** d'accuracy. F3 échoue : sa moyenne
tombe à **67.25 % ± 0.55**, soit
**-6.44 points** vs F1, en dessous de Text-only.

| Fusion | Seed | Époque | F1 macro | Accuracy | Top-3 | Top-5 | F1 strict 136 | F1 strict 150 | Porte moy. | Porte std |
|---|---|---|---|---|---|---|---|---|---|---|
| F2 | 42 | 2 | 75.14 % | 75.23 % | 90.29 % | 93.60 % | 63.28 % | 60.33 % | — | — |
| F2 | 43 | 4 | 74.07 % | 74.55 % | 89.01 % | 92.02 % | 66.02 % | 62.06 % | — | — |
| F2 | 44 | 2 | 75.48 % | 75.53 % | 89.76 % | 93.37 % | 68.40 % | 64.75 % | — | — |
| F3 | 42 | 12 | 67.08 % | 67.85 % | 82.83 % | 87.80 % | 62.22 % | 58.49 % | 0.0138 | 0.0580 |
| F3 | 43 | 4 | 67.87 % | 68.37 % | 85.24 % | 89.01 % | 60.68 % | 57.85 % | 0.0004 | 0.0009 |
| F3 | 44 | 2 | 66.82 % | 67.32 % | 84.79 % | 90.51 % | 59.10 % | 55.56 % | 0.0001 | 0.0003 |

![Courbes d'entraînement](figures/fig_training_curves.png)

Les meilleures époques de F2 sont très précoces (2, 4 et 2), alors que la loss
de Validation remonte ensuite : la sélection sur le F1 macro arrête donc le
modèle avant sur-ajustement, mais le modèle reste peu entraîné. F3 va plus
loin (jusqu'à l'époque 12 pour la seed 42) sans retrouver le niveau du texte.

---

## 6. Application de la règle de sélection

La règle approuvée est appliquée mécaniquement, sans intervention manuelle :

1. F1 tardive est la référence.
2. Un challenger doit gagner **au moins 1,00 point** de F1 macro moyen sur 3 seeds.
3. Au moins **2 seeds sur 3** doivent dépasser F1 ; F2 en a 3/3.
4. La baisse moyenne sur le sous-ensemble strict 136 classes doit rester
   **inférieure ou égale à 2,00 points**.
5. Pour F3, la porte doit être stable : moyenne entre 0,05 et 0,95 et
   écart-type moyen d'au moins 0,01.

| Challenger | F1 moyen | Gain vs F1 (pts) | Seeds > F1 | Strict 136 moyen | Baisse stricte (pts) | Porte moy. | Porte std | Admissible |
|---|---|---|---|---|---|---|---|---|
| F2 | 74.90 % | +1.21 | 3/3 | 65.90 % | 0.78 | — | — | oui |
| F3 | 67.25 % | -6.44 | 0/3 | 60.67 % | 6.02 | 0.0048 | 0.0197 | non |

**Décision : F2**, seed **44**. F2 est le seul challenger
admissible : gain de **+1.21 points**, 3 seeds sur 3 au-dessus de F1,
baisse stricte moyenne de **0.78 point** (donc sous le seuil
de 2 points) et aucune contrainte de porte. F3 est rejeté pour trois raisons
cumulatives : gain négatif (-6.44 points), 0 seed sur 3 au-dessus de
F1, et porte effondrée vers le texte.

La seed 44 est choisie parmi les trois seeds F2 parce qu'elle
maximise le F1 macro de Validation. Cette étape de sélection de seed est
conforme au protocole, mais elle peut introduire un léger optimisme : la
moyenne F2 (**74.90 % ± 0.73**) reste
l'estimation la plus robuste, et le score de la seed sélectionnée
(**75.48 %**) doit être lu comme une estimation
légèrement optimiste.

Le gain F2 vs F1 est réel mais proche du seuil : **+1.21 point**. La
section 10 montre que l'incertitude Validation est compatible avec un gain
faible, voire nul, même si la règle fixée a priori sélectionne F2. Cette
lecture ne change pas la décision ; elle en précise la portée.

---

## 7. Sensibilité au sous-ensemble strict

Le sous-ensemble strict contient **369 images** et
**136 classes** de Validation. Il exclut toute
image ayant au moins une description dont le texte original exact existe dans
Train avec le même label. Il ne sert **jamais** à sélectionner le modèle ; il
quantifie la dépendance aux formulations déjà vues.

| Modèle | F1 complète | F1 stricte 136 | F1 stricte 150 | Accuracy complète | Accuracy stricte 136 | Δ F1 (pts) |
|---|---|---|---|---|---|---|
| Image-only | 44.41 % | 37.07 % | 35.34 % | 44.95 % | 41.73 % | -7.34 |
| Text-only E2 | 69.41 % | 61.98 % | 58.67 % | 69.58 % | 68.29 % | -7.43 |
| F1 tardive (α=0.25) | 73.69 % | 66.68 % | 62.68 % | 73.80 % | 72.36 % | -7.01 |
| F2 moyenne | 74.90 % | 65.90 % | 62.38 % | 75.10 % | 73.35 % | -9.00 |
| F2 seed 44 | 75.48 % | 68.40 % | 64.75 % | 75.53 % | 74.53 % | -7.08 |
| F3 moyenne | 67.25 % | 60.67 % | 57.30 % | 67.85 % | 68.02 % | -6.59 |

![Validation complète vs stricte](figures/fig_strict_sensitivity.png)

Sur la convention `136 classes présentes`, F2 moyen baisse de
**0.78 point** par rapport à F1, sous le seuil de 2 points.
Mais la moyenne cache une forte variabilité : le Δ de la seed 42 est de
**-3.40 point**, celui de la seed 43 de
**-0.66 point**, et celui de la seed 44 de
**+1.72 point**.
La règle n'avait pas fixé le niveau d'agrégation ; le rapport documente donc à
la fois la moyenne (qui passe) et la variabilité par seed. La seed 44,
finalement retenue, est celle qui résiste le mieux au sous-ensemble strict.

La convention `150 labels` donne des valeurs plus basses, car les 14 classes
absentes du sous-ensemble strict comptent comme F1 nul. Elle est reportée pour
transparence, mais la convention `136 classes présentes` est la plus
interprétable pour ce diagnostic.

---

## 8. Analyse des erreurs — F2 seed 44

La matrice de confusion normalisée et les principales confusions sont
calculées sur les 1 328 images de Validation.

![Matrice de confusion](figures/fig_confusion_matrix.png)

![Principales confusions](figures/fig_top_confusions.png)

Les confusions dominantes sont cohérentes avec les proximités visuelles et
taxonomiques : Common Raven → Fish Crow (6/9), Song Sparrow → Vesper Sparrow
(4/9), Annas Hummingbird → Ruby-throated Hummingbird (3/9), Baird's Sparrow →
Henslow's Sparrow (3/9), Caspian Tern → Arctic Tern (3/9), Clay-colored
Sparrow → Brewer's Sparrow (3/9), Common Tern → Arctic Tern (3/9). Les goélands,
sternes, corvidés et bruants concentrent l'essentiel des erreurs.

Les classes les mieux classées atteignent un F1 de 1,00 avec 9 images de
support (Rose-breasted Grosbeak, Green Violetear, Gray Kingbird,
White-breasted Nuthatch, Brown Pelican, Loggerhead Shrike, Green-tailed Towhee,
Pileated Woodpecker, Red-bellied Woodpecker, Red-headed Woodpecker). Les plus
difficiles avec un support d'au moins 5 images sont :

| Espèce | Support | Precision | Recall | F1 |
|---|---|---|---|---|
| Herring_Gull | 9 | 0.286 | 0.222 | 0.250 |
| Common_Tern | 9 | 0.286 | 0.222 | 0.250 |
| Common_Raven | 9 | 0.333 | 0.222 | 0.267 |
| California_Gull | 9 | 0.250 | 0.333 | 0.286 |
| American_Pipit | 9 | 0.400 | 0.222 | 0.286 |
| Bairds_Sparrow | 8 | 0.333 | 0.250 | 0.286 |
| Henslows_Sparrow | 9 | 0.300 | 0.333 | 0.316 |
| Clay_colored_Sparrow | 9 | 0.286 | 0.444 | 0.348 |

![F1 par espèce](figures/fig_per_class_f1.png)

F2 ne domine pas F1 tardive sur toutes les classes. Il progresse fortement sur
certaines (House Sparrow, White-throated Sparrow, Gray Kingbird, Winter Wren,
Le Conte's Sparrow) mais recule sur d'autres (Long-tailed Jaeger, Common Raven,
Palm Warbler, California Gull, Common Tern). Le gain global de
**+1.21 point** est donc une moyenne, pas une amélioration uniforme.

| Type | Espèce | Support | F1 tardive | F1 F2 | Δ F1 (pts) |
|---|---|---|---|---|---|
| Gain | House_Sparrow | 9 | 0.182 | 0.615 | +43.36 |
| Gain | White_throated_Sparrow | 9 | 0.571 | 0.875 | +30.36 |
| Gain | Gray_Kingbird | 9 | 0.762 | 1.000 | +23.81 |
| Gain | Winter_Wren | 9 | 0.556 | 0.778 | +22.22 |
| Gain | Le_Contes_Sparrow | 9 | 0.462 | 0.667 | +20.51 |
| Perte | Long_tailed_Jaeger | 9 | 0.667 | 0.353 | -31.37 |
| Perte | Common_Raven | 9 | 0.571 | 0.267 | -30.48 |
| Perte | Palm_Warbler | 9 | 0.824 | 0.609 | -21.48 |
| Perte | California_Gull | 9 | 0.500 | 0.286 | -21.43 |
| Perte | Common_Tern | 9 | 0.444 | 0.250 | -19.44 |

Face à Text-only, les gains les plus nets concernent des espèces où l'image
apporte un indice visuel discriminant :

| Espèce | Support | F1 texte | F1 F2 | Δ F1 (pts) |
|---|---|---|---|---|
| Winter_Wren | 9 | 0.286 | 0.778 | +49.21 |
| House_Sparrow | 9 | 0.125 | 0.615 | +49.04 |
| Seaside_Sparrow | 9 | 0.308 | 0.750 | +44.23 |
| Nelsons_Sparrow | 9 | 0.462 | 0.824 | +36.20 |
| Philadelphia_Vireo | 9 | 0.308 | 0.667 | +35.90 |

À l'inverse, F2 perd jusqu'à 19 points sur California Gull et 17 points sur
Long-tailed Jaeger par rapport au texte seul, ce qui suggère que la fusion
précoce ne préserve pas toujours les indices textuels fins.

### 8.1 Erreurs à forte confiance

| image_id | Vraie espèce | Espèce prédite | Confiance | Rang vrai | Strict |
|---|---|---|---|---|---|
| 79112 | Hooded_Merganser | Red_breasted_Merganser | 88.58 % | 10 | oui |
| 100456 | Whip_poor_Will | Chuck_wills_Widow | 85.11 % | 2 | non |
| 158453 | Warbling_Vireo | Tennessee_Warbler | 84.81 % | 16 | oui |
| 73012 | Ringed_Kingfisher | Green_Kingfisher | 84.71 % | 2 | oui |
| 150954 | Elegant_Tern | Caspian_Tern | 79.36 % | 2 | non |
| 109937 | Vesper_Sparrow | Dark_eyed_Junco | 77.06 % | 30 | oui |
| 150960 | Elegant_Tern | Caspian_Tern | 73.13 % | 4 | non |
| 796218 | Bronzed_Cowbird | Fish_Crow | 72.09 % | 9 | non |

Ces erreurs sont plausibles pour un ornithologue : mergansers, engoulevents,
vireos, martins-pêcheurs et sternes. La confiance affichée n'est cependant pas
calibrée : l'ECE est de **23.9 points** et le
modèle est globalement **sous-confiant** (confiance moyenne
51.59 % pour une accuracy de
75.53 %). La label smoothing 0,1 et l'arrêt précoce à
l'époque 2 expliquent probablement une partie de ce phénomène.

![Calibration](figures/fig_calibration.png)

Le Top-k montre que le gain F2 se concentre sur le Top-1 ; le Top-3 et le
Top-5 progressent peu par rapport à F1 :

![Top-k](figures/fig_topk_curve.png)

---

## 9. Analyse des portes F3

| Seed | Moyenne | Écart-type | Médiane | Min | Max | σ > 0,5 | σ < 0,01 |
|---|---|---|---|---|---|---|---|
| 42 | 0.0138 | 0.0580 | 0.000939 | 4.48e-06 | 6.47e-01 | 0.60 % | 86.75 % |
| 43 | 0.0004 | 0.0009 | 0.000135 | 7.04e-07 | 1.28e-02 | 0.00 % | 99.77 % |
| 44 | 0.0001 | 0.0003 | 0.000054 | 8.95e-07 | 3.82e-03 | 0.00 % | 100.00 % |

![Portes par époque](figures/fig_gate_curves.png)

![Distribution des portes](figures/fig_gate_distribution.png)

La porte s'effondre vers le texte. Pour la meilleure seed F3 (43),
moyenne 0.0004, écart-type 0.0009, 0.0 % des images avec σ > 0,5. La seed 42 conserve une minorité d'images avec une porte
supérieure à 0,5, mais les seeds 43 et 44 sont presque entièrement sous 0,01.
F3 est donc effectivement un modèle texte avec une correction image
marginale ; il sous-performe Text-only E2
(67.25 % vs 69.41 %). Ce résultat négatif
est conservé : il montre que la paramétrisation actuelle de la porte n'apprend
pas un compromis utile, probablement parce que les features texte dominent et
qu'aucune régularisation de la porte n'est imposée.

---

## 10. Analyse statistique descriptive

Les tests suivants sont **descriptifs** : ils n'ont pas servi à la sélection,
qui reste régie par la règle de la section 6. Le bootstrap est stratifié par
classe (3 000 rééchantillonnages, graine 42) et porte sur le F1 macro à
150 labels. McNemar porte sur l'accuracy image-level.

| Comparaison | A correct / B faux | A faux / B correct | Discordants | p exact McNemar | p Holm McNemar |
|---|---|---|---|---|---|
| F2 vs F1 | 92 | 69 | 161 | 0.083 | 0.083 |
| F2 vs Text | 144 | 65 | 209 | < 0.001 | < 0.001 |
| F1 vs Text | 89 | 33 | 122 | < 0.001 | < 0.001 |

| Comparaison | Δ F1 macro (pts) | IC 95 % bas | IC 95 % haut | p bootstrap | p Holm |
|---|---|---|---|---|---|
| F2 vs F1 | +1.78 | -0.01 | +3.59 | 0.053 | 0.053 |
| F2 vs Text | +6.07 | +4.07 | +8.08 | < 0.001 | < 0.001 |
| F1 vs Text | +4.28 | +2.79 | +5.90 | < 0.001 | < 0.001 |

Pour la seed 44 retenue, le gain F2 vs F1 est à la limite de
l'incertitude : différence observée
**+1.78 point**,
IC 95 % **[ -0.01 ; +3.59 ]**,
p bootstrap 0.053,
McNemar p = 0.083.
Après correction de Holm sur les trois comparaisons, le p bootstrap devient
0.053.
Le signal est donc **faible à modéré**, contrairement au gain F2 vs Text-only,
très net (**+6.07 points**,
IC 95 % **[ +4.07 ; +8.08 ]**,
p < 0.001).

Ces intervalles reflètent l'échantillonnage de Validation, pas la variabilité
d'entraînement. Celle-ci est déjà visible dans l'écart-type F2 de
**0.73 point** entre seeds. Les deux sources d'incertitude
vont dans le même sens : le gain F2 vs F1 est modéré.

---

## 11. Limites

1. **Test scellé** : aucune estimation de généralisation Phase 4 n'est
   disponible. Toute évaluation future nécessiterait une autorisation
   explicite et le gel préalable du modèle.
2. **Validation unique de 1 328 images** : environ 8,9 images par classe ; le
   F1 macro est sensible aux classes à faible support.
3. **Sélection de seed sur Validation** : la seed 44 est la
   meilleure des trois, ce qui peut surestimer légèrement le score final. La
   moyenne F2 est l'estimation robuste.
4. **Arrêt précoce** : les meilleures époques F2 sont 2, 4 et 2 ; le modèle est
   peu entraîné et la calibration est mauvaise (ECE
   23.9 points).
5. **Gain F2 vs F1 proche du seuil** : +1.21 point, avec un intervalle
   de confiance bootstrap proche de zéro. La décision respecte la règle, mais
   le gain ne doit pas être présenté comme une supériorité fortement établie.
6. **Hétérogénéité stricte** : la seed 42 perd plus de 3 points sur le
   sous-ensemble strict ; la moyenne passe, la stabilité par seed est
   imparfaite.
7. **F3 négatif** : la porte s'effondre vers le texte ; la paramétrisation
   actuelle n'exploite pas l'image. Une porte avec dropout de modalité,
   supervision auxiliaire ou initialisation différente pourrait être testée,
   mais hors du périmètre approuvé.
8. **Représentations gelées** : la fusion ne peut pas réparer les erreurs des
   branches. Un fine-tuning multimodal complet n'a pas été réalisé.
9. **Valeur `v576` non utilisée** : l'ablation optionnelle `v576` n'a pas été
   exécutée ; `v512` était la représentation principale approuvée.
10. **Répétitions de descriptions** : 72 % des images de Validation ont au
    moins une correspondance textuelle exacte de même espèce dans Train. Le
    sous-ensemble strict quantifie cette dépendance mais ne remplace pas une
    validation indépendante.

---

## 12. Reproductibilité et artefacts

Commandes utilisées :

```text
python -B -m src.phase4.preflight --num-threads 6
python -B -m src.phase4.features extract-and-verify --num-threads 6
python -B -m src.phase4.smoke_test
python -B -m src.phase4.train_multimodal --num-threads 6 --seeds 42,43,44 --max-epochs 40 --patience 8
python -B -m src.phase4.report_multimodal --num-threads 6
python -B -m src.phase4.build_notebook
```

Artefacts principaux :

- `models/phase4/fusion/selection.json` et `data/reports/04_multimodal/selection.json`
- `models/phase4/fusion/f2/seed42.pt`, `seed43.pt`, `seed44.pt`
- `models/phase4/fusion/f3/seed42.pt`, `seed43.pt`, `seed44.pt`
- `data/reports/04_multimodal/metrics.json`, `metrics_table.csv`, `seed_metrics.csv`
- `late_fusion_grid.csv`, `predictions_val.csv`, `predictions_val_strict.csv`
- `classification_report.csv`, `classification_report_strict.csv`
- `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion_matrix_strict.csv`
- `top_confused_pairs.csv`, `selected_class_extremes.json`
- `per_class_f1_comparison.csv`, `gate_stats.csv`, `gate_values_val.csv`
- `statistical_analysis.json`
- `figures/`, `05_multimodal_report.md`
- `notebooks/05_multimodal.ipynb`

Contrôles d'intégrité :

- Hash Image-only :
  `c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68`
- Hash Text-only E2 :
  `966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f`
- Aucun artefact Phase 4 ne porte le nom du split interne de test.
- Aucune métrique Test Phase 4 n'a été produite.
- Le préflight final vérifie à nouveau ces points.

---

## 13. Conclusion

La fusion **F2** est retenue par la règle approuvée. Elle atteint
**74.90 % ± 0.73** de F1 macro en moyenne
sur 3 seeds, contre **73.69 %** pour F1 tardive, soit un gain de
**+1.21 point**. La seed 44 atteint
**75.48 %** et **75.53 %**
d'accuracy, avec un F1 strict de **68.40 %** sur les
136 classes présentes. Pour cette seed, le gain vs Text-only est net
(**+6.07 points**) et le gain vs Image-only très important
(**+31.07 points**).

F3 est un résultat négatif instructif : la porte s'effondre vers le texte et
le modèle sous-performe la branche texte seule. F2 reste la meilleure fusion,
mais son avantage sur F1 est modéré et proche du seuil de 1 point ; l'analyse
statistique invite à ne pas surinterpréter ce gain.

Le Test interne n'a pas été évalué. Les splits, checkpoints, rapports et
sélections Phase 3 sont inchangés. La prochaine étape, si elle est autorisée,
serait une évaluation Test unique du modèle F2 seed 44 gelé, sans
réentraînement ni nouvelle sélection.
