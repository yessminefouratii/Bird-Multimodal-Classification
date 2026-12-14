# Analyse des erreurs — Fusion F2 seed 44 sur le Test interne

**Date de generation :** 2026-12-07 00:25:59
**Modele analyse :** F2 seed 44, epoque 2, checkpoint `models/phase4/fusion/f2/seed44.pt`
**Split :** Test interne officiel, 1329 images, 150 classes
**Nature :** analyse descriptive et post hoc des predictions deja enregistrees
**Script :** `scripts/analyze_phase4_test_errors.py` (lecture seule, sans chargement de modele)

> Cette analyse ne charge aucun modele, ne relance aucune inference, ne modifie aucun checkpoint et ne modifie aucun resultat de Validation ou de Test. Elle ne sert ni a selectionner ni a ameliorer le modele. Le Test n'est pas reutilise pour l'entrainement, la selection ou le reglage.

## 1. Resume executif

- F2 classe correctement **950 images sur 1329**, soit **71.48 %** d'accuracy, avec **379 erreurs**.
- Le F1 macro Test est de **70.71 %** et le F1 pondere de **70.81 %**.
- Le Top-3 atteint **88.64 %** et le Top-5 **91.95 %**.
- F2 depasse Text-only E2 de **+2.78 pt** d'accuracy et de **+2.73 pt** de F1 macro ; le test de McNemar apparie donne **p = 0.0090**.
- F2 depasse Image-only de **+26.79 pt** d'accuracy et de **+26.31 pt** de F1 macro ; le test de McNemar apparie donne **p = 2.83e-63**.
- La fusion ne domine toutefois pas Text-only : elle corrige 114 images que Text-only rate, mais introduit 77 erreurs que Text-only n'avait pas.
- Les erreurs sont concentrees : les 10 especes les plus touchees totalisent **71 erreurs sur 379** (18.73 %).
- La vraie classe est au rang 1 pour 950 images, mais reste hors du Top-5 pour 107 images.
- **3 erreurs** ont une confiance superieure ou egale a 0,80 ; elles sont detaillees ci-dessous.
- Le F1 macro Test est **-4.77 pt** sous celui de la Validation, sans que cela remette en cause la validite de l'evaluation : le Test reste un split distinct, jamais utilise pour la selection.

## 2. Donnees et alignement des branches

Les trois jeux de predictions portent sur **les memes 1329 images**, dans le meme ordre, avec les memes labels vrais. Les probabilites softmax sont de forme `(1329, 150)`, finies, de somme 1 par ligne, et leur argmax coincide exactement avec la prediction enregistree.

| Source | Modele | Fichier de predictions | Probabilites |
|---|---|---|---|
| Phase 3 | Image-only, checkpoint `best.pt` (epoque 14) | `data/reports/03_model_training/image_only/predictions_test.csv` | `test_probabilities.npy` |
| Phase 3 | Text-only E2, checkpoint `best.pt` (epoque 14) | `data/reports/03_model_training/text_only/predictions_test.csv` | `test_probabilities.npy` |
| Phase 4 / Test final | Fusion F2 seed 44, epoque 2 | `data/reports/05_final_test_evaluation/predictions_test.csv` | `probabilities_test.npy` |

Les predictions des branches sont des artefacts deja produits par leurs pipelines respectifs. Elles sont utilisees ici uniquement pour comparer, image par image, les trois modeles sur le meme Test. Aucune prediction n'a ete recalculee.

## 3. Performance globale des trois modeles

| Modele | Accuracy | Precision macro | Rappel macro | F1 macro | F1 pondere | Top-3 | Top-5 |
|---|---|---|---|---|---|---|---|
| Image-only | 44.70 % | 48.94 % | 44.80 % | 44.40 % | 44.34 % | 64.71 % | 72.69 % |
| Text-only E2 | 68.70 % | 69.92 % | 68.57 % | 67.98 % | 68.07 % | 86.00 % | 90.37 % |
| Fusion F2 | 71.48 % | 72.88 % | 71.35 % | 70.71 % | 70.81 % | 88.64 % | 91.95 % |

![Comparaison des trois modeles](figures/model_comparison_test.png)

Le classement est net : Image-only est le plus faible, Text-only E2 intermediaire, F2 le meilleur. L'ecart F2 - Text-only est reel mais modeste ; l'ecart F2 - Image-only est important.

![Matrice de confusion F2](figures/confusion_matrix_f2.png)

### Sous-ensemble strict

Le sous-ensemble strict conserve les images pour lesquelles aucune caption Test n'a de correspondance exacte de meme label dans le Train. Il contient **373 images** et **142 classes presentes**. F2 y atteint **66.22 %** d'accuracy et **63.43 %** de F1 macro (macro calculee sur l'union des classes vraies et predites, comme dans le rapport final). Cette baisse par rapport au Test global est coherente avec un sous-ensemble plus difficile et plus petit ; elle ne doit pas etre interpretee comme une seconde evaluation independante.

## 4. F1 par espece

### 4.1 Dix meilleures especes

| Rang | Espece | Support | Precision | Rappel | F1 |
|---|---|---|---|---|---|
| 1 | Bronzed_Cowbird | 9 | 100.00 % | 100.00 % | 100.00 % |
| 2 | Eared_Grebe | 9 | 100.00 % | 100.00 % | 100.00 % |
| 3 | Evening_Grosbeak | 9 | 100.00 % | 100.00 % | 100.00 % |
| 4 | Rose_breasted_Grosbeak | 9 | 100.00 % | 100.00 % | 100.00 % |
| 5 | Green_Violetear | 9 | 100.00 % | 100.00 % | 100.00 % |
| 6 | Green_Jay | 9 | 100.00 % | 100.00 % | 100.00 % |
| 7 | Horned_Lark | 9 | 100.00 % | 100.00 % | 100.00 % |
| 8 | White_necked_Raven | 9 | 100.00 % | 100.00 % | 100.00 % |
| 9 | Summer_Tanager | 9 | 100.00 % | 100.00 % | 100.00 % |
| 10 | Red_cockaded_Woodpecker | 9 | 100.00 % | 100.00 % | 100.00 % |

Les dix meilleures especes ont toutes un F1 de 100 % avec un support de 9 images. Ce resultat doit etre lu avec prudence : un support de 9 rend le F1 tres instable, et plusieurs especes peuvent etre visuellement ou textuellement tres distinctes.

### 4.2 Dix especes au F1 le plus faible

| Rang | Espece | Support | Precision | Rappel | F1 |
|---|---|---|---|---|---|
| 150 | Whip_poor_Will | 7 | 0.00 % | 0.00 % | 0.00 % |
| 149 | Least_Flycatcher | 8 | 12.50 % | 12.50 % | 12.50 % |
| 148 | Vesper_Sparrow | 9 | 13.33 % | 22.22 % | 16.67 % |
| 147 | Nelsons_Sparrow | 9 | 50.00 % | 11.11 % | 18.18 % |
| 146 | Philadelphia_Vireo | 9 | 22.22 % | 22.22 % | 22.22 % |
| 145 | California_Gull | 9 | 25.00 % | 22.22 % | 23.53 % |
| 144 | Song_Sparrow | 9 | 28.57 % | 22.22 % | 25.00 % |
| 143 | Forsters_Tern | 9 | 40.00 % | 22.22 % | 28.57 % |
| 142 | Orange_crowned_Warbler | 9 | 50.00 % | 22.22 % | 30.77 % |
| 141 | Common_Raven | 9 | 50.00 % | 22.22 % | 30.77 % |

Les difficultes les plus marquees concernent `Whip_poor_Will` (F1 0 %, 0/7), `Least_Flycatcher` (12,50 %, 1/8), `Vesper_Sparrow` (16,67 %), `Nelsons_Sparrow` (18,18 %) et `Philadelphia_Vireo` (22,22 %). Plusieurs de ces especes appartiennent a des groupes proches (parulines, bruants, gobes-mouches) ou ont un support faible.

![F1 par espece](figures/f1_per_species_f2.png)

![Dix meilleurs et dix plus faibles F1](figures/f1_top_bottom_species_f2.png)

## 5. Principales paires d'especes confondues

| Vraie espece | Espece predite | Images | Support | Taux intra-classe | Part des erreurs |
|---|---|---|---|---|---|
| Common_Raven | Fish_Crow | 7 | 9 | 77.78 % | 1.85 % |
| Whip_poor_Will | Chuck_wills_Widow | 6 | 7 | 85.71 % | 1.58 % |
| Barn_Swallow | Cliff_Swallow | 4 | 9 | 44.44 % | 1.06 % |
| Common_Tern | Artic_Tern | 4 | 9 | 44.44 % | 1.06 % |
| Bairds_Sparrow | Henslows_Sparrow | 3 | 7 | 42.86 % | 0.79 % |
| Brewers_Sparrow | Vesper_Sparrow | 3 | 9 | 33.33 % | 0.79 % |
| Cliff_Swallow | Barn_Swallow | 3 | 9 | 33.33 % | 0.79 % |
| Forsters_Tern | Common_Tern | 3 | 9 | 33.33 % | 0.79 % |
| Prairie_Warbler | Blue_winged_Warbler | 3 | 9 | 33.33 % | 0.79 % |
| Ring_billed_Gull | California_Gull | 3 | 9 | 33.33 % | 0.79 % |
| Rusty_Blackbird | Shiny_Cowbird | 3 | 9 | 33.33 % | 0.79 % |
| Annas_Hummingbird | Ruby_throated_Hummingbird | 2 | 9 | 22.22 % | 0.53 % |

![Top des paires confondues](figures/top_confused_pairs_f2.png)

![Zoom sur les principales confusions](figures/confusion_matrix_f2_top_confusions.png)

La confusion la plus frequente est **`Common_Raven` predit `Fish_Crow`** : 7 images sur 9, soit 77,78 % de la classe. Vient ensuite **`Whip_poor_Will` predit `Chuck_wills_Widow`** : 6 images sur 7 (85,71 %). Les paires `Barn_Swallow` / `Cliff_Swallow` et `Common_Tern` / `Artic_Tern` sont symetriques ou quasi symetriques, ce qui suggere des difficultes de discrimination fine entre especes proches, possiblement accentuees par la resolution 128 x 128 et par des descriptions textuelles proches.

## 6. Analyse des erreurs de prediction

### 6.1 Repartition correct / incorrect

- Images correctes : **950** (71.48 %).
- Images incorrectes : **379** (28.52 %).

![Repartition correct / incorrect](figures/correct_incorrect_distribution.png)

### 6.2 Especes contribuant le plus aux erreurs

| Espece | Erreurs | Support | Taux d erreur | F1 |
|---|---|---|---|---|
| Nelsons_Sparrow | 8 | 9 | 88.89 % | 18.18 % |
| Whip_poor_Will | 7 | 7 | 100.00 % | 0.00 % |
| Least_Flycatcher | 7 | 8 | 87.50 % | 12.50 % |
| California_Gull | 7 | 9 | 77.78 % | 23.53 % |
| Ovenbird | 7 | 9 | 77.78 % | 33.33 % |
| Common_Raven | 7 | 9 | 77.78 % | 30.77 % |
| Chipping_Sparrow | 7 | 9 | 77.78 % | 33.33 % |
| Song_Sparrow | 7 | 9 | 77.78 % | 25.00 % |
| Vesper_Sparrow | 7 | 9 | 77.78 % | 16.67 % |
| Forsters_Tern | 7 | 9 | 77.78 % | 28.57 % |

`Whip_poor_Will` cumule 7 erreurs pour 7 images, `Common_Raven` 7 erreurs pour 9 images, et plusieurs autres especes sont a 7 erreurs. Les erreurs ne sont donc pas uniformement reparties : une partie importante du taux d'erreur global provient d'un nombre limite d'especes difficiles.

### 6.3 Erreurs de forte confiance

| Image | Vraie espece | Prediction | Confiance | P vraie classe | Rang vraie classe |
|---|---|---|---|---|---|
| 71223 | Green_Kingfisher | Ringed_Kingfisher | 91.27 % | 1.35 % | 2 |
| 183383 | Red_headed_Woodpecker | Red_bellied_Woodpecker | 86.54 % | 1.45 % | 3 |
| 6967 | Rusty_Blackbird | Shiny_Cowbird | 81.30 % | 4.76 % | 3 |

Ces trois cas sont particulierement importants : le modele est tres confiant (plus de 80 %) et se trompe. Ils illustrent une limite de l'usage direct de la confiance softmax comme score de risque. Les probabilites ne sont pas calibrees, et une confiance elevee ne garantit pas une prediction correcte.

### 6.4 Cas de faible confiance

Le seuil descriptif de 0,40 retient **527 images** (39.65 %). Leur accuracy est de **44.02 %**, contre 71.48 % pour l'ensemble. Elles concentrent une part disproportionnee des erreurs.

| Image | Vraie espece | Prediction | Confiance | P vraie classe | Rang vraie classe |
|---|---|---|---|---|---|
| 100015 | American_Pipit | Seaside_Sparrow | 5.34 % | 2.97 % | 8 |
| 189990 | Winter_Wren | Pied_billed_Grebe | 6.23 % | 2.27 % | 11 |
| 143998 | Black_Tern | Mallard | 6.30 % | 0.97 % | 27 |
| 156617 | Philadelphia_Vireo | Rock_Wren | 6.91 % | 2.43 % | 9 |
| 82820 | Nighthawk | Gadwall | 6.91 % | 2.63 % | 8 |
| 795235 | Le_Contes_Sparrow | Lincolns_Sparrow | 6.95 % | 5.56 % | 3 |
| 20955 | Gray_Catbird | Bewicks_Wren | 7.09 % | 4.36 % | 6 |
| 185556 | Cactus_Wren | Sage_Thrasher | 7.14 % | 0.47 % | 51 |
| 796878 | Olive_sided_Flycatcher | House_Wren | 7.21 % | 4.07 % | 5 |
| 796934 | Nelsons_Sparrow | Cliff_Swallow | 7.33 % | 2.71 % | 10 |

![Accuracy par tranche de confiance](figures/confidence_bins_accuracy.png)

### 6.5 Rang de la vraie classe

| Rang de la vraie classe | Images | Part |
|---|---|---|
| 1 | 950 | 71.48 % |
| 2 | 157 | 11.81 % |
| 3 | 71 | 5.34 % |
| 4-5 | 44 | 3.31 % |
| 6-10 | 61 | 4.59 % |
| >10 | 46 | 3.46 % |

La vraie classe est au rang 1 pour **950 images** (71.48 %) et dans le Top-3 pour **1178 images** (88.64 %). Elle sort du Top-5 pour **107 images**, ce qui indique que les erreurs ne sont pas seulement des hésitations entre deux classes : dans une centaine de cas, le bon candidat n'est meme pas dans les cinq meilleurs.

![Rang de la vraie classe](figures/true_class_rank_distribution.png)

## 7. Probabilites, confiance et risque

| Groupe | Images | Confiance moyenne | Confiance mediane | P vraie classe moyenne | Entropie normalisee | Marge moyenne |
|---|---|---|---|---|---|---|
| correct | 950 | 0.6053 | 0.6349 | 0.6053 | 0.3897 | 0.5234 |
| incorrect | 379 | 0.2873 | 0.2505 | 0.0981 | 0.6182 | 0.1515 |
| all | 1329 | 0.5146 | 0.5035 | 0.4606 | 0.4549 | 0.4173 |

La confiance moyenne est de **0.6053** pour les predictions correctes et de **0.2873** pour les incorrectes. La probabilite moyenne affectee a la vraie classe chute de **0.6053** a **0.0981**, et l'entropie normalisee augmente de **0.3897** a **0.6182**. La confiance softmax est donc informative, mais imparfaite.

| Tranche | Images | Part | Accuracy | Erreurs | Confiance moyenne |
|---|---|---|---|---|---|
| [0,0.2) | 197 | 14.82 % | 28.93 % | 140 | 14.52 % |
| [0.2,0.4) | 330 | 24.83 % | 53.03 % | 155 | 29.96 % |
| [0.4,0.6) | 281 | 21.14 % | 76.16 % | 67 | 50.39 % |
| [0.6,0.8) | 256 | 19.26 % | 94.53 % | 14 | 70.55 % |
| [0.8,1.0] | 265 | 19.94 % | 98.87 % | 3 | 88.38 % |

![Courbe risque-couverture](figures/risk_coverage_f2.png)

| Couverture | Images | Accuracy | Taux d erreur |
|---|---|---|---|
| 49.96 % | 664 | 93.52 % | 6.48 % |
| 79.98 % | 1063 | 81.47 % | 18.53 % |
| 89.99 % | 1196 | 77.09 % | 22.91 % |
| 95.03 % | 1263 | 74.66 % | 25.34 % |
| 100.00 % | 1329 | 71.48 % | 28.52 % |

La courbe risque-couverture est **descriptive** : elle trie les images par confiance decroissante et mesure l'accuracy sur les images conservees. Elle ne constitue pas une procedure de rejet validee, ni une garantie de couverture conditionnelle. A 50 % de couverture, l'accuracy monte a **93.52 %** ; a 80 %, elle est de **81.47 %**. Ces chiffres montrent le potentiel d'un tri par confiance, pas une performance deployable en l'etat.

## 8. Comparaison Image-only / Text-only E2 / Fusion F2

### 8.1 Corrections et regressions

| Comparaison | Corrections | Corrections, autre branche correcte | Corrections, deux branches fausses | Regressions | Regressions, autre branche correcte | Regressions, deux branches fausses | Solde net |
|---|---|---|---|---|---|---|---|
| F2 vs Text-only E2 | 114 | 65 | 49 | 77 | 6 | 71 | 37 |
| F2 vs Image-only | 426 | 377 | 49 | 70 | 6 | 64 | 356 |

- **F2 vs Text-only E2 :** 114 corrections, 77 regressions, solde **+37** images correctes.
- **F2 vs Image-only :** 426 corrections, 70 regressions, solde **+356** images correctes.

Parmi les 114 corrections face a Text-only, **65** correspondent a des images ou Image-only etait correct et Text-only faux, et **49** a des images ou les deux branches etaient fausses. Parmi les 77 regressions face a Text-only, **71** avaient aussi Image-only faux.

Parmi les 426 corrections face a Image-only, **377** correspondent a des images ou Text-only etait correct, et **49** a des images ou les deux branches etaient fausses.

![Delta F1 F2 - Text-only par espece](figures/species_delta_f2_vs_text.png)

Par espece, F2 ameliore le F1 de **81** especes, en degrade **49** et en laisse **20** inchangees. Le gain le plus fort concerne `Blue_winged_Warbler` (+52.6 pt) ; la baisse la plus forte concerne `Chipping_Sparrow` (-37.3 pt). Ces extremes portent sur des supports de 7 a 9 images et ne doivent pas etre generalises.

### 8.2 Accuracy conditionnelle

| Condition sur les branches | Images | Part | Accuracy F2 |
|---|---|---|---|
| Image faux, Texte correct | 448 | 33.71 % | 84.15 % |
| Image correct, Texte faux | 129 | 9.71 % | 50.39 % |
| Les deux faux | 287 | 21.60 % | 17.07 % |
| Les deux corrects | 465 | 34.99 % | 98.71 % |
| Image faux | 735 | 55.30 % | 57.96 % |
| Texte faux | 416 | 31.30 % | 27.40 % |
| Image correct | 594 | 44.70 % | 88.22 % |
| Texte correct | 913 | 68.70 % | 91.57 % |

Quand Image-only est faux et Text-only correct, F2 atteint **84.15 %** ; quand Image-only est correct et Text-only faux, F2 atteint **50.39 %**. Quand les deux branches sont fausses, F2 ne corrige que **17.07 %** des cas. La fusion exploite donc surtout l'accord ou la complémentarité des branches ; elle ne compense pas miraculeusement deux branches simultanement fausses.

### 8.3 Tests appariés de McNemar

| Modele A | Modele B | Deux corrects | A seul correct | B seul correct | p McNemar |
|---|---|---|---|---|---|
| Image-only | Text-only E2 | 465 | 129 | 448 | 3.26e-42 |
| Fusion F2 | Image-only | 524 | 426 | 70 | 2.83e-63 |
| Fusion F2 | Text-only E2 | 836 | 114 | 77 | 0.0090 |

Les tests de McNemar sont fournis a titre descriptif. Ils ne sont pas corriges pour comparaisons multiples et ne constituent pas une procedure de selection : le modele etait deja choisi avant l'evaluation Test.

### 8.4 Motifs conjoints des trois modeles

| Motif | Images | Part | Confiance moyenne |
|---|---|---|---|
| Tous corrects (F2, Image, Texte) | 459 | 34.54 % | 73.73 % |
| F2 + Image corrects, Texte faux | 65 | 4.89 % | 43.73 % |
| F2 + Texte corrects, Image faux | 377 | 28.37 % | 51.73 % |
| F2 seule correcte (les deux branches fausses) | 49 | 3.69 % | 26.77 % |
| F2 seule fausse (les deux branches correctes) | 6 | 0.45 % | 29.62 % |
| F2 + Image faux, Texte correct | 64 | 4.82 % | 31.66 % |
| F2 + Texte faux, Image correct | 71 | 5.34 % | 30.01 % |
| Tous faux (F2, Image, Texte) | 238 | 17.91 % | 27.53 % |

![Motifs de reussite et d'echec](figures/fusion_outcome_patterns.png)

### 8.5 Attribution de l'amelioration

Les predictions comparables apportent des elements factuels :

- F2 est meilleur que Text-only E2 sur l'accuracy et le F1 macro, avec un test apparie significatif au seuil de 5 % (p = 0.0090).
- Le solde reste positif : 114 corrections contre 77 regressions, soit +37 images correctes.
- Dans 65 des 114 corrections face a Text-only, Image-only etait correct, ce qui est compatible avec un apport de l'information visuelle.
- Dans 49 corrections, les deux branches etaient fausses : la fusion produit alors une prediction correcte qui n'est attribuable ni a l'une ni a l'autre branche prise isolement.
- Les 77 regressions face a Text-only rappellent que la fusion n'est pas une simple domination : elle peut degrader des cas que le texte seul traitait correctement.

**Conclusion d'attribution :** les artefacts sont compatibles avec l'utilisation d'une information complementaire par la fusion, et F2 est globalement superieur aux deux branches ; ils ne permettent toutefois pas d'isoler formellement la contribution causale du texte ni celle de l'image. Aucune conclusion du type « le texte apporte X points » n'est justifiee sans ablation ou sans modele d'attention interprete. Les comparaisons ci-dessus sont descriptives et conditionnelles aux predictions enregistrees.

## 9. Validation vs Test

| Metrique | Validation | Test | Delta |
|---|---|---|---|
| Accuracy | 75.53 % | 71.48 % | -4.04 pt |
| F1 macro | 75.48 % | 70.71 % | -4.77 pt |
| F1 pondere | 75.40 % | 70.81 % | -4.59 pt |
| Top-3 | 89.76 % | 88.64 % | -1.12 pt |
| Top-5 | 93.37 % | 91.95 % | -1.42 pt |

![Validation vs Test](figures/validation_vs_test_f2.png)

Le F1 macro passe de **75.48 %** en Validation a **70.71 %** en Test, soit **-4.77 pt**. L'accuracy passe de **75.53 %** a **71.48 %**, soit **-4.04 pt**. Le Top-3 et le Top-5 baissent moins, ce qui suggere que le bon candidat reste souvent present dans les premiers rangs meme lorsque le rang 1 change.

Cet ecart est une observation post hoc. Il ne doit pas conduire a un nouveau reglage, a une nouvelle selection ou a une modification du checkpoint : le Test a deja servi a l'evaluation finale unique.

## 10. Limites

1. **Analyse descriptive uniquement.** Aucune inference, aucun entrainement, aucune modification de checkpoint ou de prediction. Les tests statistiques sont post hoc et non corriges pour comparaisons multiples.
2. **Un seul modele et un seul split.** Les resultats decrivent F2 seed 44 et le Test interne officiel ; ils ne resument pas la distribution des performances sur d'autres seeds ou d'autres splits.
3. **Supports faibles.** Les 150 classes ont un support de 7 a 9 images dans le Test. Les F1 par espece sont donc tres instables ; les rangs extremaux ne doivent pas etre surinterpretes.
4. **Chevauchement Train/Test des captions.** Au total, 2 547 lignes de captions Test ont une correspondance exacte dans le Train (toutes classes confondues), dont 1 599 de meme label ; 956 images Test sont concernees. Le sous-ensemble strict ne contient que 373 images et 142 classes. Les performances y sont plus basses que sur le Test global ; les metriques globales ne sont donc pas exemptes de proximite textuelle avec le Train.
5. **Confiance non calibree.** Les probabilites softmax ne sont pas calibrees. Les tranches de confiance et la courbe risque-couverture sont descriptives et ne constituent pas une garantie de risque.
6. **Pas d'inspection visuelle des images.** L'analyse ne lit pas les images brutes et ne fournit ni Grad-CAM ni analyse de textures ou de fond. Les causes visuelles des confusions ne sont pas etudiees ici.
7. **Pas de causalite.** Les corrections et regressions sont des associations au niveau des predictions. Elles ne quantifient pas la contribution propre de chaque branche et ne permettent pas de conclure a un mecanisme.
8. **Zero-shot exclu.** Le modele zero-shot n'est ni ouvert ni utilise dans cette analyse.

## 11. Fichiers produits

Tous les fichiers sont dans `data/reports/06_error_analysis/`, sauf les figures, dans `data/reports/06_error_analysis/figures/`.

| Fichier | Contenu | Taille (Ko) |
|---|---|---|
| model_comparison_test.csv | Metriques Test des trois modeles | 0.4 |
| species_f1_comparison.csv | F1 par espece pour Image-only, Text-only et F2 | 18.5 |
| species_f1_ranking_f2.csv | Classement F2 des 150 especes | 10.5 |
| top10_species_f1_f2.csv | Dix meilleures especes F2 | 0.8 |
| bottom10_species_f1_f2.csv | Dix especes F2 au F1 le plus faible | 0.8 |
| top_confused_pairs_analysis.csv | Principales paires confondues F2 | 3.1 |
| confused_pairs_all.csv | Toutes les paires confondues non nulles | 19.1 |
| misclassified_images.csv | Images mal classees par F2 | 49.6 |
| all_predictions_comparison.csv | Predictions Image, Texte et F2 pour chaque image | 221.7 |
| error_by_species.csv | Nombre et taux d erreurs par espece | 5.0 |
| confidence_summary.csv | Confiance, probabilite vraie, entropie et marge | 0.3 |
| confidence_bins.csv | Accuracy et erreurs par tranche de confiance | 0.3 |
| low_confidence_cases.csv | Cas de confiance inferieure a 0.4 | 116.5 |
| high_confidence_errors.csv | Erreurs de confiance superieure ou egale a 0.8 | 1.0 |
| true_class_rank_distribution.csv | Rang de la vraie classe | 0.1 |
| topk_cumulative.csv | Top-k cumule | 0.2 |
| risk_coverage.csv | Courbe risque-couverture | 0.7 |
| pairwise_mcnemar.csv | Tests de McNemar apparies | 0.2 |
| conditional_analysis.csv | Accuracy F2 selon les branches | 0.4 |
| fusion_outcome_patterns.csv | Huit motifs de correction Image/Texte/F2 | 0.6 |
| fusion_correction_summary.csv | Corrections et regressions de la fusion | 0.3 |
| fusion_corrections_vs_text.csv | Cas ou F2 corrige Text-only | 18.3 |
| fusion_regressions_vs_text.csv | Cas ou F2 introduit une erreur face a Text-only | 12.5 |
| fusion_corrections_vs_image.csv | Cas ou F2 corrige Image-only | 65.8 |
| fusion_regressions_vs_image.csv | Cas ou F2 introduit une erreur face a Image-only | 11.5 |
| species_delta_f2_vs_text.csv | Delta F1 F2 - Text-only par espece | 10.0 |
| confusion_matrix_f2.png | Matrice de confusion F2 normalisee par vraie classe | 109.3 |
| confusion_matrix_f2_top_confusions.png | Zoom sur les classes des principales confusions | 252.0 |
| model_comparison_test.png | Comparaison Image-only / Text-only E2 / Fusion F2 | 83.3 |
| validation_vs_test_f2.png | Comparaison Validation / Test pour F2 | 65.7 |
| f1_per_species_f2.png | F1 par espece pour les 150 classes | 532.2 |
| f1_top_bottom_species_f2.png | Dix meilleurs et dix plus faibles F1 | 205.9 |
| top_confused_pairs_f2.png | Top 15 des paires d especes confondues | 203.5 |
| correct_incorrect_distribution.png | Repartition correct/incorrect et confiance | 110.6 |
| confidence_bins_accuracy.png | Accuracy par tranche de confiance | 84.3 |
| risk_coverage_f2.png | Courbe risque-couverture descriptive | 109.6 |
| true_class_rank_distribution.png | Rang de la vraie classe | 69.7 |
| fusion_outcome_patterns.png | Motifs de reussite et d echec des trois modeles | 133.0 |
| species_delta_f2_vs_text.png | Delta F1 F2 - Text-only par espece | 231.6 |

Fichiers de tracabilite supplementaires :

- `error_analysis_report.md` : ce rapport.
- `verification.json` : controles d'integrite et d'absence d'inference.
- `input_manifest.json` : empreintes SHA-256 des entrees.
- `preserved_artifacts_manifest.json` : preuve que les artefacts Phase 3, Phase 4 et Test final sont inchanges.
- `output_manifest.json` : empreintes SHA-256 des fichiers produits.

## 12. Conclusion

F2 seed 44 obtient sur le Test interne **71.48 %** d'accuracy et **70.71 %** de F1 macro. Il surpasse nettement Image-only et modestement Text-only E2. La fusion corrige davantage d'images qu'elle n'en degrade par rapport aux deux branches, mais elle introduit tout de meme 77 regressions face au texte seul. Les erreurs sont concentrees sur quelques especes proches et sur des cas de faible confiance ; trois erreurs tres confiantes montrent que la confiance softmax ne doit pas etre utilisee comme unique critere de decision. L'analyse ne permet pas d'attribuer causalement l'amelioration au texte ou a l'image : elle documente les differences observees, sans reentrainement, sans nouvelle inference et sans reutilisation du Test pour selectionner un modele.

---

*Rapport genere automatiquement a partir des artefacts de `data/reports/03_model_training/` et `data/reports/05_final_test_evaluation/`. Aucun modele n'a ete charge pendant cette analyse.*
