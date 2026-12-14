# Évaluation finale unique — F2 seed 44 sur le Test interne

Date : 2026-12-06 23:14:49

## 1. Cadre et engagement

Cette évaluation constitue l'unique utilisation autorisée du split Test interne
de Phase 2 pour le modèle multimodal sélectionné. Elle intervient après la
sélection effectuée exclusivement sur Validation. Aucun réentraînement, aucune
augmentation, aucun réglage d'hyperparamètre, aucun changement de seuil, aucune
calibration et aucune nouvelle sélection n'ont été effectués avant, pendant ou
après cette évaluation.

Le split Test reste un jeu d'évaluation uniquement. Les résultats ci-dessous ne
doivent pas être utilisés pour modifier le modèle, choisir une variante ou
ajuster un seuil. Le zero-shot reste hors périmètre et n'a pas été ouvert.

## 2. Modèle évalué et checkpoint

- Modèle sélectionné : **F2** (fusion précoce image + texte), seed **44**.
- Checkpoint : `C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\models\phase4\fusion\f2\seed44.pt`
- SHA-256 du checkpoint : `0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57`
- Époque sauvegardée : **2**.
- Paramètres : **236,950**.
- F1 macro Validation du checkpoint : **75.48 %**.
- Règle de sélection : Gain moyen ≥ 1,0 point face à F1, au moins 2 seeds sur 3 au-dessus de F1, dégradation stricte ≤ 2,0 points, et F2 préféré à F3 si l'écart moyen est inférieur à 1 point.
- Motif enregistré : F2 est le seul challenger admissible et depasse F1 de 1.21 points en moyenne.
- `test_used_for_selection` : **false**.

Note d'exécution : une première tentative technique a été interrompue par un bug du générateur de rapport (clé manquante), après le calcul des prédictions mais avant l'écriture de tout artefact. Aucun résultat Test n'a été affiché, enregistré ou utilisé pour une décision. Le bug a été corrigé et le gabarit validé ; l'exécution ci-dessous est la seule dont les résultats ont été observés et conservés. Le checkpoint, les données, le prétraitement et le protocole sont identiques entre les deux tentatives.

Le vecteur TF-IDF a été chargé depuis l'artefact ajusté sur Train uniquement
(`caption_tfidf_vectorizer.joblib`) et utilisé exclusivement en mode
`transform`. Les matrices Test image-level ont été reproduites à l'identique
avant l'évaluation (écart maximal nul), puis réutilisées pour le modèle.

## 3. Vérifications préalables

- Vérifications exécutées : **163**, toutes réussies.
- Préflight Phase 4 : **ok**, 12 contrôles.
- Copies de sélection identiques : oui, SHA-256 `b76b77882aa7362de1665871ca829389bcdcf687b4047d27a01a78389c1b7568`.
- Split Test officiel : **1,329 images**, **13,290 descriptions**, **150 classes**, 10 descriptions par image.
- Chevauchements Train/Validation/Test : **0** identifiant, **0** index tensor.
- Tenseur image : `C:\Users\21624\Downloads\projetmultimodal\archive (2)\imgs_train_val_128x128.pth`, forme `[8855, 3, 128, 128]`, dtype `torch.uint8` ; indices Test `0`–`8853`.
- TF-IDF Test : `image_tfidf_test.npz` `[1329, 15073]`, `caption_tfidf_test.npz` `[13290, 15073]` ; reproduction exacte en `transform` seulement.
- Audit des répétitions Test/Train : 2,547 descriptions Test ont une correspondance textuelle exacte dans Train (toutes classes confondues), dont 1,599 avec le même label ; 956 images Test ont au moins une correspondance same-label. Le sous-ensemble strict compte 373 images et 142 classes.

## 4. Résultats Test

| Métrique | Test (150 classes) | Strict (classes présentes) | Strict (150 classes) |
|---|---|---|---|
| n | 1329 | 373 | 373 |
| Accuracy | 71.48 % | 66.22 % | 66.22 % |
| Precision macro | 72.88 % | 66.67 % | 64.00 % |
| Recall macro | 71.35 % | 66.68 % | 64.01 % |
| F1 macro | 70.71 % | 63.43 % | 60.89 % |
| Precision pondérée | 72.97 % | 71.92 % | 71.92 % |
| Recall pondéré | 71.48 % | 66.22 % | 66.22 % |
| F1 pondéré | 70.81 % | 65.86 % | 65.86 % |
| Top-3 | 88.64 % | 83.91 % | 83.91 % |
| Top-5 | 91.95 % | 87.67 % | 87.67 % |

## 5. Sous-ensemble strict

Le sous-ensemble strict exclut les images Test dont au moins une description
originale exacte existe dans Train avec le même label. Il mesure la
généralisation sur des images sans correspondance textuelle same-label.

| Métrique | Validation stricte | Test strict | Écart Test − Validation |
|---|---|---|---|
| accuracy | 74.53 % | 66.22 % | -8.31 pt |
| precision_macro | 71.27 % | 66.67 % | -4.61 pt |
| recall_macro | 71.11 % | 66.68 % | -4.43 pt |
| f1_macro | 68.40 % | 63.43 % | -4.97 pt |
| f1_weighted | 73.84 % | 65.86 % | -7.98 pt |
| top3_accuracy | 89.43 % | 83.91 % | -5.52 pt |
| top5_accuracy | 91.87 % | 87.67 % | -4.20 pt |

## 6. Comparaison Validation → Test

La comparaison porte sur les mêmes métriques image-level. Le Test n'a servi à
aucune décision : les écarts sont descriptifs et ne justifient aucun changement.

| Métrique | Validation (150 classes) | Test (150 classes) | Écart Test − Validation |
|---|---|---|---|
| accuracy | 75.53 % | 71.48 % | -4.04 pt |
| precision_macro | 77.51 % | 72.88 % | -4.63 pt |
| recall_macro | 75.59 % | 71.35 % | -4.24 pt |
| f1_macro | 75.48 % | 70.71 % | -4.77 pt |
| precision_weighted | 77.43 % | 72.97 % | -4.45 pt |
| recall_weighted | 75.53 % | 71.48 % | -4.04 pt |
| f1_weighted | 75.40 % | 70.81 % | -4.59 pt |
| top3_accuracy | 89.76 % | 88.64 % | -1.12 pt |
| top5_accuracy | 93.37 % | 91.95 % | -1.42 pt |

Le F1 macro passe de **75.48 %** sur Validation à
**70.71 %** sur Test, soit un écart de
**-4.77 point**.
L'accuracy passe de **75.53 %** à
**71.48 %**
(-4.04 point).

## 7. Analyse par espèce et confusions

Le rapport par espèce complet est fourni dans `per_species_report_test.csv`
(150 lignes) et `classification_report_test.csv` (avec les moyennes). Les
classes avec le meilleur F1 :

| Label | Espèce | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| 18 | Bronzed_Cowbird | 100.00 % | 100.00 % | 100.00 % | 9 |
| 32 | Eared_Grebe | 100.00 % | 100.00 % | 100.00 % | 9 |
| 35 | Evening_Grosbeak | 100.00 % | 100.00 % | 100.00 % | 9 |
| 37 | Rose_breasted_Grosbeak | 100.00 % | 100.00 % | 100.00 % | 9 |
| 49 | Green_Violetear | 100.00 % | 100.00 % | 100.00 % | 9 |

Les classes avec le F1 le plus faible :

| Label | Espèce | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| 72 | Whip_poor_Will | 0.00 % | 0.00 % | 0.00 % | 7 |
| 23 | Least_Flycatcher | 12.50 % | 12.50 % | 12.50 % | 8 |
| 93 | Vesper_Sparrow | 13.33 % | 22.22 % | 16.67 % | 9 |
| 89 | Nelsons_Sparrow | 50.00 % | 11.11 % | 18.18 % | 9 |
| 112 | Philadelphia_Vireo | 22.22 % | 22.22 % | 22.22 % | 9 |

Principales confusions hors diagonale :

| Vraie espèce | Espèce prédite | Occurrences | Support vraie classe | Taux intra-classe |
|---|---|---|---|---|
| Common_Raven | Fish_Crow | 7 | 9 | 77.78 % |
| Whip_poor_Will | Chuck_wills_Widow | 6 | 7 | 85.71 % |
| Barn_Swallow | Cliff_Swallow | 4 | 9 | 44.44 % |
| Common_Tern | Artic_Tern | 4 | 9 | 44.44 % |
| Bairds_Sparrow | Henslows_Sparrow | 3 | 7 | 42.86 % |
| Brewers_Sparrow | Vesper_Sparrow | 3 | 9 | 33.33 % |
| Cliff_Swallow | Barn_Swallow | 3 | 9 | 33.33 % |
| Forsters_Tern | Common_Tern | 3 | 9 | 33.33 % |
| Prairie_Warbler | Blue_winged_Warbler | 3 | 9 | 33.33 % |
| Ring_billed_Gull | California_Gull | 3 | 9 | 33.33 % |

La matrice de confusion complète (comptes et normalisation par ligne) est
fournie dans `confusion_matrix_test.csv` et
`confusion_matrix_test_normalized.csv`.

## 8. Incertitude d'échantillonnage

Un intervalle de confiance descriptif à 95 % a été calculé par
rééchantillonnage bootstrap des 1,329 images Test
(1000 rééchantillonnages, graine 20261207), sans réentraînement :

- Accuracy : **71.48 %** (estimation ponctuelle), IC 95 % [68.92 % ; 73.97 %].
- F1 macro : **70.71 %** (estimation ponctuelle), IC 95 % [67.31 % ; 71.90 %].

Ces intervalles reflètent uniquement la variabilité d'échantillonnage des
images Test ; ils ne couvrent ni la variabilité d'entraînement, ni celle de la
sélection, ni un éventuel décalage de domaine.

## 9. Limites

1. **Une seule graine et un seul split Test.** Le modèle F2 seed 44 a été
   sélectionné parmi trois seeds sur Validation. Les résultats Test décrivent
   ce checkpoint précis, pas la distribution des modèles F2.
2. **Gain de fusion non significatif au seuil 5 % sur Validation.** Le gain
   F2 seed 44 face à la fusion tardive F1 est de +1,78 point de F1 macro, avec
   un IC bootstrap 95 % de [−0,01 ; +3,59] et un test de McNemar à p = 0,083
   (bootstrap p = 0,053). Le Test ne permet pas de corriger cette incertitude.
3. **Correspondances textuelles Train/Test.** 2,547
   descriptions Test ont une correspondance exacte dans Train, dont
   1,599 same-label ; 956
   images Test sont concernées. Le sous-ensemble strict (373
   images, 142 classes) est plus
   petit et plus incertain ; ses métriques sont un diagnostic de sensibilité,
   pas une seconde évaluation principale.
4. **Métriques image-level uniquement.** Les descriptions ne sont agrégées
   qu'au niveau image (moyenne des 10 vecteurs TF-IDF, puis normalisation L2).
   Aucune métrique caption-level n'est revendiquée.
5. **Pas de calibration.** Les probabilités sont des softmax brutes ; aucune
   calibration n'a été appliquée. Les niveaux de confiance ne doivent pas être
   interprétés comme des probabilités calibrées.
6. **Environnement CPU-only.** L'évaluation a été réalisée sans GPU, avec un
   nombre de threads fixé ; de légères variations numériques entre
   environnements sont possibles, mais les dépendances et le checkpoint sont
   figés par empreinte SHA-256.
7. **Zero-shot exclu.** Le pool zero-shot (50 espèces) n'a pas été ouvert et
   ne fait pas partie de cette évaluation.

## 10. Fichiers produits

Tous les fichiers sont dans `data/reports/05_final_test_evaluation/` :

| Fichier | Contenu |
|---|---|
| `metrics.json` | Métriques Test, Validation, strictes et comparaison |
| `metrics_summary.csv` | Tableau synthétique Validation / Test / strict |
| `validation_vs_test.csv` | Écarts Validation → Test par métrique |
| `predictions_test.csv` | Prédictions par image (top-1, confiance, rangs) |
| `probabilities_test.npy` | Matrice 1329 × 150 des probabilités softmax |
| `probabilities_test.csv` | Même matrice avec image_id et noms d'espèces |
| `confusion_matrix_test.csv` | Matrice de confusion (comptes) |
| `confusion_matrix_test_normalized.csv` | Matrice normalisée par ligne |
| `classification_report_test.csv` | Rapport de classification complet |
| `per_species_report_test.csv` | Rapport par espèce (150 lignes) |
| `top_confused_pairs_test.csv` | Principales confusions hors diagonale |
| `per_class_extremes_test.json` | Meilleures et pires classes par F1 |
| `bootstrap_ci_test.json` | IC bootstrap descriptifs |
| `verification.json` | Détail des vérifications |
| `run_manifest.json` | Checkpoint, environnement, protocole, durées |
| `input_manifest.json` | Empreintes des entrées |
| `preserved_artifacts_manifest.json` | Preuve de non-modification Phase 3/4 |
| `output_manifest.json` | Empreintes des sorties |
| `final_test_report.md` | Rapport final |

Les empreintes SHA-256 des entrées, du checkpoint et des sorties sont
consignées dans `run_manifest.json`, `input_manifest.json` et
`output_manifest.json`. Les manifestes des artefacts Phase 3/Phase 4
(`preserved_artifacts_manifest.json`) montrent qu'ils sont restés inchangés.

## 11. Conclusion

Sur l'unique évaluation Test autorisée, F2 seed 44 atteint
**71.48 % d'accuracy**, un **F1 macro de
70.71 %**, un **F1 pondéré de
70.81 %**, un **Top-3 de
88.64 %** et un **Top-5 de
91.95 %** sur 1,329 images et
150 classes. Sur le sous-ensemble strict, l'accuracy est de
66.22 % et le F1 macro de
63.43 % (373 images).

Ces résultats sont rapportés sans modification du modèle ni du protocole. Le
Test interne reste scellé pour toute décision future ; toute nouvelle
utilisation constituerait une seconde évaluation et invaliderait la lecture
« une seule fois » de ce rapport.
