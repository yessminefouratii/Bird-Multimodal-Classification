# 05 — Évaluation finale sur le Test interne et analyse d'erreurs

**Modèle évalué :** F2, fusion précoce, seed 44, époque 2
**Checkpoint :** `models/phase4/fusion/f2/seed44.pt`
**SHA-256 :** `0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57`
**Split :** Test interne officiel, 1 329 images, 150 classes Seen
**Nature :** évaluation unique, après sélection sur Validation
**Sources :** `data/reports/05_final_test_evaluation/`, `data/reports/06_error_analysis/`,
`scripts/evaluate_phase4_test_once.py`, `scripts/analyze_phase4_test_errors.py`

---

## 1. Protocole d'évaluation scellée

### 1.1 Principe

Le Test interne a été **scellé** pendant toutes les phases de développement.
Il n'a été ouvert qu'une seule fois, après :

1. la sélection de l'architecture (F2 contre F1/F3) ;
2. la sélection de la seed (44) ;
3. la sélection de l'époque (2) ;
4. le gel du checkpoint et de son hash.

```mermaid
sequenceDiagram
    participant Dev as Développement
    participant Val as Validation
    participant Seal as Test scellé
    participant Eval as Script unique
    Dev->>Val: entraînement + sélection
    Val-->>Dev: F2 seed 44, époque 2
    Dev->>Dev: hash du checkpoint
    Dev->>Seal: ouverture contrôlée
    Seal->>Eval: 1 329 images
    Eval-->>Dev: métriques + prédictions
    Note over Eval: aucune décision de modèle après
```

### 1.2 Garanties vérifiées

| Garantie | Valeur |
|---|---|
| Test évalué une seule fois | `true` |
| Test utilisé pour la sélection | `false` |
| Réentraînement après le Test | `false` |
| Réglage d'hyperparamètres après le Test | `false` |
| Changement de seuil ou de calibration | `false` |
| TF-IDF en mode `transform` seulement | `true` |
| Tenseur zero-shot ouvert | `false` |
| Modèle modifié après le Test | `false` |
| Contrôles de vérification | **163**, tous `ok` |

Le script vérifie notamment que le dossier de sortie n'existe pas déjà, que le
checkpoint sélectionné est présent, qu'aucun artefact de Test antérieur
n'existe, et que les ressources mémoire/disque sont suffisantes.

### 1.3 Alignement et audits

| Contrôle | Valeur |
|---|---:|
| Images de Test | 1 329 |
| Descriptions de Test | 13 290 |
| Lignes de Test avec un texte exact présent dans Train | 2 547 |
| Lignes avec correspondance exacte **de même espèce** | 1 599 |
| Images avec au moins une correspondance de même espèce | 956 |
| Images **sans** correspondance de même espèce (strict) | **373** |
| Classes présentes dans le strict | 142 |

---

## 2. Résultats globaux

### 2.1 Table complète

| Métrique | Valeur |
|---|---:|
| Images | 1 329 |
| Classes | 150 |
| **Accuracy** | **71,48 %** |
| Précision macro | 72,88 % |
| Rappel macro | 71,35 % |
| **F1 macro** | **70,71 %** |
| Précision pondérée | 72,97 % |
| Rappel pondéré | 71,48 % |
| F1 pondéré | 70,81 % |
| Top-3 | 88,64 % |
| Top-5 | 91,95 % |
| Loss CE (sans label smoothing) | 1,2216 |

### 2.2 Intervalle de confiance (bootstrap)

| Métrique | IC 95 % |
|---|---|
| Accuracy | **[68,92 % ; 73,97 %]** |
| F1 macro | **[67,31 % ; 71,90 %]** |

Méthode : 1 000 rééchantillonnages bootstrap, seed `20261207`.

> L'intervalle est large (~5 points) car le Test ne contient que 1 329 images.
> Une accuracy de 71,48 % est donc compatible avec une vraie performance entre
> 69 % et 74 %.

### 2.3 Écart Validation → Test

| Métrique | Validation | Test | Δ |
|---|---:|---:|---:|
| Accuracy | 75,53 % | 71,48 % | **−4,04 pt** |
| Précision macro | 77,51 % | 72,88 % | −4,63 pt |
| Rappel macro | 75,59 % | 71,35 % | −4,24 pt |
| F1 macro | 75,48 % | 70,71 % | **−4,77 pt** |
| F1 pondéré | 75,40 % | 70,81 % | −4,59 pt |
| Top-3 | 89,76 % | 88,64 % | −1,12 pt |
| Top-5 | 93,37 % | 91,95 % | −1,42 pt |

**Interprétation.** Une baisse de 4 à 5 points entre Validation et Test est
normale : la Validation a servi à sélectionner l'époque et la seed, elle est
donc optimiste par construction. Le Test reste au-dessus du texte seul.

### 2.4 Sous-ensemble strict (373 images)

| Métrique | Test complet | Test strict | Δ |
|---|---:|---:|---:|
| Images | 1 329 | 373 | — |
| Accuracy | 71,48 % | **66,22 %** | −5,26 pt |
| F1 macro (classes présentes) | 70,71 % | **63,43 %** | −7,28 pt |
| F1 macro (150 classes) | 70,71 % | **60,89 %** | −9,82 pt |
| Top-3 | 88,64 % | 83,91 % | −4,73 pt |
| Top-5 | 91,95 % | 87,67 % | −4,28 pt |

> Le F1 strict est calculé de deux façons : sur les seules classes présentes
> (63,43 %) et sur les 150 classes (60,89 %). La première est utilisée pour la
> comparaison avec la Validation ; la seconde est plus sévère.

---

## 3. Comparaison des modèles sur le même Test

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro | F1 pondéré | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Image-only | 44,70 % | 48,94 % | 44,80 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % |
| Text-only E2 | 68,70 % | 69,92 % | 68,57 % | 67,98 % | 68,07 % | 86,00 % | 90,37 % |
| **Fusion F2** | **71,48 %** | **72,88 %** | **71,35 %** | **70,71 %** | **70,81 %** | **88,64 %** | **91,95 %** |

### 3.1 Gains

| Comparaison | Δ Accuracy | Δ F1 macro |
|---|---:|---:|
| F2 − Image | **+26,78 pt** | **+26,31 pt** |
| F2 − Texte | **+2,78 pt** | **+2,73 pt** |
| Texte − Image | +24,00 pt | +23,58 pt |

### 3.2 Sous-ensemble strict

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| Image-only | — | — |
| Texte E2 | 64,08 % | 57,08 % |
| **F2** | **66,22 %** | **63,43 %** |

Sur les textes non mémorisés, F2 conserve **+2,14 points** d'accuracy et
**+6,35 points** de F1 macro par rapport au texte. C'est la preuve que le gain
ne vient pas uniquement de la mémorisation textuelle.

---

## 4. Analyse par espèce

### 4.1 Dix espèces à F1 = 100 %

| Espèce | Support | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|
| Bronzed_Cowbird | 9 | 100 % | 100 % | 100 % |
| Eared_Grebe | 9 | 100 % | 100 % | 100 % |
| Evening_Grosbeak | 9 | 100 % | 100 % | 100 % |
| Rose_breasted_Grosbeak | 9 | 100 % | 100 % | 100 % |
| Green_Violetear | 9 | 100 % | 100 % | 100 % |
| Green_Jay | 9 | 100 % | 100 % | 100 % |
| Horned_Lark | 9 | 100 % | 100 % | 100 % |
| White_necked_Raven | 9 | 100 % | 100 % | 100 % |
| Summer_Tanager | 9 | 100 % | 100 % | 100 % |
| Red_cockaded_Woodpecker | 9 | 100 % | 100 % | 100 % |

Avec 9 images, un sans-faute reste fragile statistiquement.

### 4.2 Dix espèces les plus faibles

| Rang | Espèce | Support | Précision | Rappel | F1 |
|---:|---|---:|---:|---:|---:|
| 150 | Whip_poor_Will | 7 | 0,00 % | 0,00 % | **0,00 %** |
| 149 | Least_Flycatcher | 8 | 12,50 % | 12,50 % | 12,50 % |
| 148 | Vesper_Sparrow | 9 | 13,33 % | 22,22 % | 16,67 % |
| 147 | Nelsons_Sparrow | 9 | 50,00 % | 11,11 % | 18,18 % |
| 146 | Philadelphia_Vireo | 9 | 22,22 % | 22,22 % | 22,22 % |
| 145 | California_Gull | 9 | 25,00 % | 22,22 % | 23,53 % |
| 144 | Song_Sparrow | 9 | 28,57 % | 22,22 % | 25,00 % |
| 143 | Forsters_Tern | 9 | 40,00 % | 22,22 % | 28,57 % |
| 142 | Orange_crowned_Warbler | 9 | 50,00 % | 22,22 % | 30,77 % |
| 141 | Common_Raven | 9 | 50,00 % | 22,22 % | 30,77 % |

### 4.3 Espèces contribuant le plus aux erreurs

| Espèce | Erreurs | Support | Taux d'erreur | F1 |
|---|---:|---:|---:|---:|
| Nelsons_Sparrow | 8 | 9 | 88,89 % | 18,18 % |
| Whip_poor_Will | 7 | 7 | 100,00 % | 0,00 % |
| Least_Flycatcher | 7 | 8 | 87,50 % | 12,50 % |
| California_Gull | 7 | 9 | 77,78 % | 23,53 % |
| Ovenbird | 7 | 9 | 77,78 % | 33,33 % |
| Common_Raven | 7 | 9 | 77,78 % | 30,77 % |
| Chipping_Sparrow | 7 | 9 | 77,78 % | 33,33 % |
| Song_Sparrow | 7 | 9 | 77,78 % | 25,00 % |
| Vesper_Sparrow | 7 | 9 | 77,78 % | 16,67 % |
| Forsters_Tern | 7 | 9 | 77,78 % | 28,57 % |

Les 10 espèces les plus touchées totalisent **71 erreurs sur 379** (18,73 %).
L'erreur n'est donc pas uniforme : quelques espèces difficiles pèsent lourd.

### 4.4 Delta F2 vs texte par espèce

- F2 améliore **81 espèces** ;
- en dégrade **49** ;
- en laisse **20** inchangées.

| Cas | Espèce | Δ F1 |
|---|---|---:|
| Plus fort gain | Blue_winged_Warbler | **+52,6 pt** |
| Plus forte baisse | Chipping_Sparrow | **−37,3 pt** |

Ces extrêmes portent sur 7 à 9 images : ils ne doivent pas être généralisés.

![F1 par espèce](../06_error_analysis/figures/f1_per_species_f2.png)

![Top et bottom des espèces](../06_error_analysis/figures/f1_top_bottom_species_f2.png)

---

## 5. Confusions principales

| Vraie espèce | Espèce prédite | Images | Support | Taux intra-classe | Part des erreurs |
|---|---|---:|---:|---:|---:|
| Common_Raven | Fish_Crow | **7** | 9 | 77,78 % | 1,85 % |
| Whip_poor_Will | Chuck_wills_Widow | **6** | 7 | 85,71 % | 1,58 % |
| Barn_Swallow | Cliff_Swallow | 4 | 9 | 44,44 % | 1,06 % |
| Common_Tern | Artic_Tern | 4 | 9 | 44,44 % | 1,06 % |
| Bairds_Sparrow | Henslows_Sparrow | 3 | 7 | 42,86 % | 0,79 % |
| Brewers_Sparrow | Vesper_Sparrow | 3 | 9 | 33,33 % | 0,79 % |
| Cliff_Swallow | Barn_Swallow | 3 | 9 | 33,33 % | 0,79 % |
| Forsters_Tern | Common_Tern | 3 | 9 | 33,33 % | 0,79 % |
| Prairie_Warbler | Blue_winged_Warbler | 3 | 9 | 33,33 % | 0,79 % |
| Ring_billed_Gull | California_Gull | 3 | 9 | 33,33 % | 0,79 % |
| Rusty_Blackbird | Shiny_Cowbird | 3 | 9 | 33,33 % | 0,79 % |
| Annas_Hummingbird | Ruby_throated_Hummingbird | 2 | 9 | 22,22 % | 0,53 % |

### 5.1 Lecture taxonomique

| Groupe | Paires | Explication |
|---|---|---|
| Corvidés | Common_Raven → Fish_Crow | Silhouette et plumage noirs très proches |
| Engoulevents | Whip_poor_Will → Chuck_wills_Widow | Plumage cryptique, posture au sol |
| Hirondelles | Barn_Swallow ↔ Cliff_Swallow | Même silhouette en vol, queue et gorge fines |
| Sternes | Common_Tern ↔ Artic_Tern | Blanc/gris, bec et calotte subtils |
| Bruants | Bairds ↔ Henslows, Brewers ↔ Vesper | Petits passereaux rayés |
| Goélands | Ring_billed → California | Manteau gris, bec annelé |

Les confusions sont **structurées par similarité visuelle et taxonomique**, pas
aléatoires. C'est cohérent avec un modèle qui a appris des indices réels mais
insuffisants à 128×128 pour séparer des espèces jumelles.

![Matrice de confusion F2](../06_error_analysis/figures/confusion_matrix_f2.png)

![Top confusions](../06_error_analysis/figures/top_confused_pairs_f2.png)

---

## 6. Analyse des erreurs

### 6.1 Répartition

| Indicateur | Valeur |
|---|---:|
| Images correctes | **950 / 1 329** |
| Erreurs | **379** |
| Accuracy | 71,48 % |
| F1 macro | 70,71 % |

### 6.2 Confiance des bonnes et mauvaises prédictions

| Groupe | Confiance moyenne | P(vraie classe) moyenne | Entropie normalisée | Marge moyenne |
|---|---:|---:|---:|---:|
| Correct | **0,6053** | 0,6053 | 0,3897 | — |
| Incorrect | **0,2873** | 0,0981 | 0,6182 | — |

La confiance softmax est **informative** : elle chute fortement quand le modèle
se trompe. Mais elle est imparfaite : trois erreurs dépassent 80 % de confiance.

### 6.3 Erreurs de forte confiance

| Image | Vraie espèce | Prédiction | Confiance | P(vraie classe) | Rang vraie classe |
|---|---|---|---:|---:|---:|
| 71223 | Green_Kingfisher | Ringed_Kingfisher | **91,27 %** | 1,35 % | 2 |
| 183383 | Red_headed_Woodpecker | Red_bellied_Woodpecker | **86,54 %** | 1,45 % | 3 |
| 6967 | Rusty_Blackbird | Shiny_Cowbird | **81,30 %** | 4,76 % | 3 |

Ces cas sont pédagogiquement importants : une confiance élevée **ne garantit
pas** une prédiction correcte. L'application ne doit donc pas présenter le score
comme une probabilité calibrée.

### 6.4 Cas de faible confiance

| Image | Vraie espèce | Prédiction | Confiance | Rang vraie classe |
|---|---|---|---:|---:|
| 100015 | American_Pipit | Seaside_Sparrow | 5,34 % | 8 |
| 189990 | Winter_Wren | Pied_billed_Grebe | 6,23 % | 11 |
| 143998 | Black_Tern | Mallard | 6,30 % | 27 |
| 156617 | Philadelphia_Vireo | Rock_Wren | 6,91 % | 9 |
| 82820 | Nighthawk | Gadwall | 6,91 % | 8 |

Le modèle « sait qu'il ne sait pas » dans une certaine mesure : la vraie classe
est souvent mal classée, mais les scores restent bas.

### 6.5 Calibration

| Indicateur (Validation) | Valeur |
|---|---:|
| ECE | **0,2393** |
| Confiance moyenne | 0,5159 |
| Accuracy | 75,53 % |

La calibration n'a **pas** été recalibrée après le Test (interdit par le
protocole). L'ECE de 0,239 indique un écart important entre confiance et
performance. Une température scaling aurait pu être apprise sur Validation,
mais elle n'a pas été appliquée.

![Courbe de calibration](../06_error_analysis/figures/validation_vs_test_f2.png)

![Bins de confiance](../06_error_analysis/figures/confidence_bins_accuracy.png)

---

## 7. Typologie des erreurs

| Type | Description | Exemple |
|---|---|---|
| **Espèces jumelles** | Morphologie presque identique | Common_Tern / Artic_Tern |
| **Plumage cryptique** | Camouflage, posture | Whip_poor_Will |
| **Faible support** | 7–9 images, une erreur pèse 11–14 % | Whip_poor_Will (0/7) |
| **Contexte inhabituel** | Pose, occlusion, arrière-plan | Nighthawk → Gadwall |
| **Description générique** | Texte peu discriminant | « brown wings, white belly » |
| **Erreur confiante** | Le modèle est sûr et faux | Green_Kingfisher → Ringed_Kingfisher |

### 7.1 Rôle des descriptions répétitives

956 images de Test ont au moins une description dont le texte exact, avec le
même label, existe dans Train. Cela **aide** F2 sur le Test complet, mais le
sous-ensemble strict montre que le F1 chute de 7,28 points. Une partie de la
performance est donc de la **mémorisation textuelle**, pas de la généralisation.

---

## 8. Ce que le Test permet d'affirmer

### Affirmations solides

- F2 atteint **71,48 %** d'accuracy et **70,71 %** de F1 macro sur 1 329 images.
- F2 dépasse le texte seul de **+2,78 pt** d'accuracy et **+2,73 pt** de F1.
- F2 dépasse l'image seule de **+26,78 pt** d'accuracy.
- Le gain vs texte **persiste** sur le sous-ensemble strict (+6,35 pt de F1).
- Le Top-5 de **91,95 %** montre que la bonne espèce est presque toujours dans
  les cinq propositions.

### Affirmations à nuancer

- Le gain F2 vs F1 tardive **n'est pas significatif** (McNemar p = 0,0826 en
  Validation).
- L'intervalle de confiance de l'accuracy est large : **[68,92 ; 73,97]**.
- La confiance n'est **pas calibrée**.
- Le Test est **interne** : ce n'est pas un benchmark externe.
- Les F1 par espèce sont **instables** (support 6–9).

---

## 9. Limites

| Limite | Impact |
|---|---|
| 1 329 images | IC large, pas de puissance statistique fine |
| Test interne | Pas de validation externe |
| Une seule évaluation | Pas de variance de re-run |
| 150 classes | Tâche difficile, hasard 0,67 % |
| 128×128 | Détails fins perdus |
| Texte anglais | Biais culturel et linguistique |
| Descriptions répétitives | Optimisme du Test complet |
| Pas de calibration | Scores non probabilistes |
| CPU | Pas d'ensemble de modèles |

---

## 10. Ce qui reste à vérifier

- Les valeurs exactes du Top-3/Top-5 du strict (83,91 % / 87,67 %) sont dans
  `metrics.json` ; le rapport d'erreurs ne les répète pas.
- L'ECE de Test n'est pas calculé ; seul l'ECE de Validation (0,2393) existe.
- Le nombre exact d'images strictes par classe n'est pas détaillé ici ;
  `per_species_report_test.csv` le contient.
- Aucun réentraînement, aucune réévaluation et aucune nouvelle prédiction n'ont
  été effectués pendant cette documentation.

---

## 11. Formules

**Accuracy :**

$$
\text{Acc} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[\hat{y}_i = y_i]
$$

**F1 par classe :**

$$
F1_c = \frac{2 P_c R_c}{P_c + R_c}
$$

**F1 macro :**

$$
F1_{\text{macro}} = \frac{1}{150}\sum_{c=1}^{150} F1_c
$$

**ECE (bins de 10) :**

$$
\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N}
\left| \operatorname{acc}(B_b) - \operatorname{conf}(B_b) \right|
$$

**Bootstrap :**

$$
\theta^*_b = \theta(\text{échantillon}_b), \quad
IC_{95\%} = \left[\theta^*_{(0,025)}, \theta^*_{(0,975)}\right]
$$
