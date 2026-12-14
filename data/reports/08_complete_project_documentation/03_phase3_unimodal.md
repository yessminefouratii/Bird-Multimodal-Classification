# 03 — Phase 3 : modèles unimodaux

**Objectif :** mesurer le signal de chaque modalité séparément avant toute fusion.
**Modèles :** Image-only (MobileNetV3-Small) et Text-only (E1–E4).
**Sélection :** F1 macro de Validation uniquement. Test interne évalué une seule fois.
**Sources :** `src/phase3/`, `src/phase3_text/`, `data/reports/03_model_training/`,
notebooks `03_image_only.ipynb` et `04_text_only.ipynb`.

---

## 1. Pourquoi commencer par des modèles unimodaux ?

Une fusion n'a de sens que si l'on connaît la contribution de chaque branche.
Trois questions doivent être tranchées avant la Phase 4 :

1. **L'image suffit-elle ?** Si l'image seule atteint déjà 90 %, la fusion apporte
   peu et peut même dégrader.
2. **Le texte suffit-il ?** Sur CUB, les descriptions sont très informatives ;
   il faut vérifier si le texte domine l'image.
3. **Quelle représentation texte retenir ?** TF-IDF, GloVe moyen ou TextCNN ?
   La réponse conditionne l'entrée de la fusion.

La Phase 3 produit donc deux branches **gelées** qui deviendront les entrées de
la Phase 4, avec des représentations de dimensions fixes : `v512` pour l'image
et `h256` pour le texte.

---

## 2. Branche Image-only : MobileNetV3-Small

### 2.1 Architecture exacte

```mermaid
flowchart LR
    I[Image RGB 128x128] --> B[MobileNetV3-Small<br/>ImageNet]
    B --> G[Global Average Pooling<br/>576]
    G --> D1[Dropout 0.2]
    D1 --> L1[Linear 576->512]
    L1 --> A[Hardswish]
    A --> D2[Dropout 0.3]
    D2 --> L2[Linear 512->150]
    L2 --> S[Logits 150]
```

```text
Image RGB 128×128
  └─ MobileNetV3-Small (poids ImageNet IMAGENET1K_V1)
       └─ Global Average Pooling → 576
            └─ Dropout(0.2)
                 └─ Linear(576 → 512)
                      └─ Hardswish
                           └─ Dropout(0.3)
                                └─ Linear(512 → 150)
```

```python
# src/phase3/model.py
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(576, 512),
    nn.Hardswish(),
    nn.Dropout(p=0.3),
    nn.Linear(512, num_classes),
)
```

### 2.2 Paramètres

| Composant | Paramètres |
|---|---:|
| Backbone MobileNetV3-Small | 927 008 |
| Tête personnalisée | 372 374 |
| **Total** | **1 299 382** |
| Entraînables en warm-up | 372 374 |
| Entraînables en fine-tuning | 960 566 |
| Gelés en fine-tuning | 338 816 |

Détail du backbone :

| Bloc | Paramètres | Dégelé ? |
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
| `classifier` | 372 374 | Oui |

> **Pourquoi seulement les blocs 10 et 11 ?** Ce sont les deux derniers
> `InvertedResidual`. Les dégeler permet d'adapter les représentations de haut
> niveau aux oiseaux, sans détruire les filtres génériques des premières couches.
> `features[12]`, la convolution finale, reste gelée conformément au plan validé.

### 2.3 Protocole d'entraînement

| Paramètre | Warm-up | Fine-tuning |
|---|---|---|
| Époques | 5 | 15 |
| Optimiseur | AdamW | AdamW |
| LR tête | 1e-3 | 5e-4 |
| LR backbone | — (gelé) | 1e-4 |
| Weight decay | 1e-4 | 1e-4 |
| Label smoothing | 0,1 | 0,1 |
| Batch size | 16 | 16 |
| Patience | 4 | 4 |
| Gradient clipping | — | — (non activé) |
| Seed | 42 | 42 |

**Logique du warm-up.** La tête est initialisée aléatoirement. Si le backbone
était dégelé immédiatement, des gradients importants détruiraient les poids
ImageNet. On entraîne donc d'abord la tête seule, puis on dégèle les deux
derniers blocs avec un LR backbone plus faible que le LR tête.

### 2.4 Courbes et sélection

| Étape | Époque | Loss val. | Accuracy val. | F1 macro val. | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| Meilleur warm-up | — | — | — | **27,37 %** | — | — |
| **Meilleur fine-tuning** | **14** | **2,7442** | **44,95 %** | **44,41 %** | **67,85 %** | **75,60 %** |
| Meilleur global (retenu) | 14 (globale 19) | 2,7442 | 44,95 % | 44,41 % | 67,85 % | 75,60 % |

Le fine-tuning apporte **+17,04 points** de F1 macro par rapport au meilleur
warm-up. C'est la preuve que le dégel des blocs profonds est nécessaire.

![Courbes de loss](../03_model_training/image_only/figures/training_curves_loss.png)

*Figure — `data/reports/03_model_training/image_only/figures/training_curves_loss.png`.*

![Courbes F1 macro](../03_model_training/image_only/figures/training_curves_macro_f1.png)

*Figure — F1 macro de Validation au fil des époques.*

### 2.5 Résultats finaux

| Métrique | Validation | Test interne | Écart |
|---|---:|---:|---:|
| Accuracy | 44,95 % | 44,70 % | −0,25 pt |
| Précision macro | 48,46 % | 48,94 % | +0,48 pt |
| Rappel macro | 45,07 % | 44,80 % | −0,27 pt |
| **F1 macro** | **44,41 %** | **44,40 %** | **−0,01 pt** |
| F1 pondéré | 44,27 % | 44,34 % | +0,07 pt |
| Top-3 | 67,85 % | 64,71 % | −3,14 pt |
| Top-5 | 75,60 % | 72,69 % | −2,91 pt |

L'écart Validation → Test est quasi nul sur le F1 macro. C'est un signe de
stabilité, pas nécessairement de qualité : le modèle plafonne autour de 44 %.

### 2.6 Analyse par espèce

| Meilleures espèces | Rappel | Pires espèces | Rappel |
|---|---:|---|---:|
| Eared_Grebe | 94,1 % | California_Gull | 0,00 % |
| Rose_breasted_Grosbeak | 94,1 % | House_Sparrow | 0,00 % |
| Hooded_Merganser | 88,9 % | Orange_crowned_Warbler | 0,00 % |
| Pied_Kingfisher | 84,2 % | Least_Flycatcher | 0,00 % |
| Red_breasted_Merganser | 84,2 % | Tennessee_Warbler | 11,1 % |

Avec 8 à 9 images de Test par espèce, **une seule erreur fait varier le rappel
de 11 à 12 points**. Les classements individuels sont donc des indicateurs,
pas des vérités.

### 2.7 Confusions principales

| Vraie espèce | Espèce prédite | Images | Taux |
|---|---|---:|---:|
| Caspian_Tern | Elegant_Tern | 5 | 55,6 % |
| California_Gull | Ring_billed_Gull | 3 | 33,3 % |
| Glaucous_winged_Gull | California_Gull | 3 | 33,3 % |
| Kentucky_Warbler | Common_Yellowthroat | 3 | 33,3 % |

Les confusions sont **visuellement structurées** : goélands et sternes,
parulines jaunes, oiseaux de même silhouette. C'est exactement le type d'erreur
qu'une description textuelle peut corriger (bec, pattes, position, comportement).

### 2.8 Interprétation

- 44,70 % pour 150 classes est **très au-dessus du hasard** (0,67 %), mais
  reste faible pour une application réelle.
- Le Top-5 de 72,69 % montre que la bonne espèce est souvent dans les cinq
  meilleures : le modèle hésite entre espèces proches.
- La résolution 128×128 limite l'accès aux détails fins (bec, yeux, motifs).
- L'image seule ne suffit pas : il faut soit plus de résolution, soit une
  autre modalité. C'est l'argument direct de la Phase 4.

![Prédictions correctes](../03_model_training/image_only/figures/correct_predictions.png)

![Prédictions incorrectes](../03_model_training/image_only/figures/incorrect_predictions.png)

---

## 3. Branche Text-only : quatre expériences

### 3.1 Vue d'ensemble

| Expérience | Représentation | Modèle | Paramètres | Rôle |
|---|---|---|---:|---|
| E1 | TF-IDF image (15 073) | LinearSVC, C choisi sur Validation | 2 261 100 | Baseline classique |
| **E2** | **TF-IDF image (15 073)** | **MLP 15 073 → 256 → 150** | **3 897 494** | **Non-linéarité** |
| E3 | GloVe moyen image (50) | MLP 50 → 256 → 150 | 51 606 | Ablation de représentation |
| E4 | 10 séquences GloVe (10×32) | TextCNN partagé + attention | 168 867 (81 367 entraînables) | Deep Learning principal |

### 3.2 E1 — TF-IDF + LinearSVC

```python
# Grille de C évaluée sur Validation
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
LinearSVC(C=best_C, max_iter=5000, tol=1e-3, dual=True)
```

| Propriété | Valeur |
|---|---:|
| Meilleur C | **1,0** |
| F1 macro Validation | **66,83 %** |
| Accuracy Validation | 67,39 % |
| Paramètres | 2 261 100 |
| Temps d'entraînement | 16,38 s |

E1 est une baseline solide et très rapide. Elle est toutefois **linéaire** : elle
ne capture pas les interactions entre termes.

### 3.3 E2 — TF-IDF + MLP (modèle retenu)

```python
# src/phase3_text/model.py — TFIDFMLP
nn.Sequential(
    nn.Linear(15_073, 256),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(256, 150),
)
```

| Hyperparamètre | Valeur |
|---|---|
| Batch size | 32 |
| Époques max | 30 |
| LR | 1e-3 |
| Hidden dim | 256 |
| Dropout | 0,3 |
| Optimiseur | AdamW |
| Weight decay | 1e-4 |
| Label smoothing | 0,1 |
| Gradient clipping | 5,0 |
| Patience | 5 |
| Meilleure époque | **14** |
| Temps d'entraînement | 260,13 s |

La représentation `h256` est la sortie ReLU de la couche cachée. C'est elle que
la Phase 4 concatène avec `v512`.

### 3.4 E3 — GloVe moyen + MLP

```text
GloVe moyen (50) → Linear(50, 256) → ReLU → Dropout(0.3) → Linear(256, 150)
```

| Métrique | Validation |
|---|---:|
| F1 macro | **29,45 %** |
| Accuracy | 32,91 % |
| Top-5 | 63,18 % |
| Paramètres | 51 606 |

L'ablation est nette : **−39,96 points** de F1 par rapport à E2. La moyenne
d'embeddings détruit l'ordre des mots et les négations ; le vocabulaire GloVe
fourni (1 750 entrées) est trop petit.

### 3.5 E4 — TextCNN + attention sur 10 descriptions

```text
Pour chaque description (32 tokens, GloVe 50d gelé) :
  Conv1D(k=2,64) ─┐
  Conv1D(k=3,64) ─┼→ max-pooling temporel → concat 192
  Conv1D(k=4,64) ─┘
Puis attention sur les 10 descriptions → vecteur image
Puis Linear → 150
```

| Hyperparamètre | Valeur |
|---|---|
| Batch size | 16 |
| Époques max | 25 |
| LR | 1e-3 |
| Hidden dim | 128 |
| Filtres de convolution | 64 |
| Noyaux | (2, 3, 4) |
| Dropout | 0,3 |
| Caption dropout | 0,1 |
| Embeddings Gelés | Oui |
| Paramètres totaux | 168 867 |
| Paramètres entraînables | **81 367** |
| Meilleure époque | **24** |

| Métrique | Validation |
|---|---:|
| F1 macro | **66,43 %** |
| Accuracy | 66,87 % |
| Top-5 | 90,44 % |

E4 est compétitif mais **ne dépasse pas E2**, tout en étant plus complexe à
entraîner (293 s) et plus fragile (captions répétitives, padding).

### 3.6 Classement et sélection

| Rang | Expérience | F1 macro Validation | Accuracy Validation | Paramètres |
|---:|---|---:|---:|---:|
| **1** | **E2 — TF-IDF + MLP** | **69,41 %** | **69,58 %** | 3 897 494 |
| 2 | E1 — TF-IDF + LinearSVC | 66,83 % | 67,39 % | 2 261 100 |
| 3 | E4 — GloVe + TextCNN | 66,43 % | 66,87 % | 168 867 |
| 4 | E3 — GloVe moyen + MLP | 29,45 % | 32,91 % | 51 606 |

**Règle de sélection :** meilleur F1 macro de Validation ; à moins de 1 point,
préférence au modèle le plus simple (E1 < E2 < E3 < E4). E2 gagne avec
**+2,58 points** sur E1 : aucune ambiguïté, pas besoin d'arbitrage de simplicité.

### 3.7 Résultats Test de E2

| Métrique | Validation | Test interne | Écart |
|---|---:|---:|---:|
| Accuracy | 69,58 % | 68,70 % | −0,88 pt |
| Précision macro | 70,99 % | 69,92 % | −1,07 pt |
| Rappel macro | 69,67 % | 68,57 % | −1,10 pt |
| **F1 macro** | **69,41 %** | **67,98 %** | **−1,43 pt** |
| F1 pondéré | 69,31 % | 68,07 % | −1,24 pt |
| Top-3 | 86,67 % | 86,00 % | −0,67 pt |
| Top-5 | 91,64 % | 90,37 % | −1,27 pt |

L'écart Validation → Test est faible (−1,43 pt de F1). Le modèle texte est
**nettement plus performant que l'image** : +24,00 points d'accuracy.

### 3.8 Sous-ensemble strict (373 images)

| Indicateur | Test complet | Test strict | Écart |
|---|---:|---:|---:|
| Images | 1 329 | 373 | — |
| Accuracy | 68,70 % | **64,08 %** | −4,62 pt |
| F1 macro | 67,98 % | **57,08 %** | **−10,90 pt** |
| Top-5 | 90,37 % | 86,33 % | −4,04 pt |

**Interprétation.** 956 images de Test ont au moins une description dont le
texte exact, avec le même label, existe dans Train. Sur ces images, le modèle
peut « reconnaître » un texte mémorisé. Le sous-ensemble strict retire cette
facilité : le F1 chute de 10,90 points. C'est une **mesure de généralisation
textuelle**, pas une seconde évaluation indépendante.

> **Point d'intégrité.** Le sous-ensemble strict n'a jamais servi à sélectionner
> le modèle. Il est analysé après coup, à titre descriptif.

### 3.9 Confusions texte

Les espèces proches partageant les mêmes couleurs et le même habitat sont
confondues. Quatre espèces ont un F1 nul sur le Test, dont les confusions
dominantes sont documentées dans `top_confused_pairs.csv`. Les descriptions
génériques (« brown wings, white belly ») ne permettent pas de trancher.

![Matrice de confusion texte](../03_model_training/text_only/figures/fig_confusion_matrix.png)

![Test vs strict](../03_model_training/text_only/figures/fig_test_vs_strict.png)

---

## 4. Comparaison image vs texte

| Modèle | Accuracy | F1 macro | Top-3 | Top-5 |
|---|---:|---:|---:|---:|
| Image-only | 44,70 % | 44,40 % | 64,71 % | 72,69 % |
| Text-only E2 | **68,70 %** | **67,98 %** | **86,00 %** | **90,37 %** |
| Gain texte − image | **+24,00 pt** | **+23,58 pt** | +21,29 pt | +17,68 pt |

### Pourquoi le texte domine-t-il ?

1. **Les descriptions CUB sont discriminantes** : elles nomment la couleur du
   plumage, la forme du bec, la queue, les pattes, le comportement.
2. **Le texte est moins sensible à la résolution** : pas de perte de détail
   due au 128×128.
3. **Les répétitions aident** : des formulations fréquentes sont associées à
   des espèces, ce qui donne un avantage mémorisable (mesuré par l'écart strict).

### Pourquoi l'image reste utile ?

Malgré sa faible performance seule, l'image apporte une information **non
redondante** : forme globale, silhouette, posture. La Phase 4 montre que la
fusion dépasse le texte seul de +1,21 point en moyenne sur Validation.

---

## 5. Ce que la Phase 3 a produit pour la Phase 4

| Artefact | Chemin | Rôle |
|---|---|---|
| Checkpoint image | `models/phase3/image_only/best.pt` | Branche gelée |
| Checkpoint texte | `models/phase3/text_only/best.pt` | Branche E2 gelée |
| Features `v512` | `data/phase4/features/*_image_v512.npy` | Entrée image de F2/F3 |
| Features `v576` | `.../image_v576.npy` | Variante non utilisée |
| Logits image | `.../image_logits.npy` | Entrée de F1 |
| Features `h256` | `.../text_h256.npy` | Entrée texte de F2/F3 |
| Logits texte | `.../text_logits.npy` | Entrée de F1 |

Les hashes SHA-256 des checkpoints sont vérifiés par le préflight de Phase 4 :

```text
Image-only : c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68
Text-only  : 966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f
```

---

## 6. Limites de la Phase 3

| Limite | Impact |
|---|---|
| Résolution 128×128 | Détails fins perdus |
| Test interne de 1 329 images | Intervalle de confiance large |
| Une seule seed par modèle | Variabilité non estimée |
| Support 6–9 images par classe au Test | F1 par espèce instable |
| Descriptions anglaises génériques | Biais vers les formulations fréquentes |
| GloVe d'origine non documentée | E3 difficile à interpréter |
| Pas de calibration | Scores non probabilistes |
| CPU uniquement | Peu d'itérations d'optimisation |

---

## 7. Ce qui reste à vérifier

- Le meilleur warm-up (27,37 %) est confirmé dans `summary.json`
  (`warmup_best_f1_macro = 0.2737235596539717`).
- Le détail des paramètres du backbone (926 008) est déduit du total et de la
  tête ; `model_summary.txt` donne le détail par bloc.
- Les temps d'entraînement dépendent de la machine et ne sont pas comparables
  entre exécutions.
- Aucun réentraînement n'a été effectué pendant cette documentation.

---

## 8. Formules utiles

**Entropie croisée avec label smoothing :**

$$
\mathcal{L} = -\sum_{c=1}^{150} \tilde{y}_c \log \hat{p}_c,
\qquad
\tilde{y}_c = (1-\varepsilon)\, y_c + \frac{\varepsilon}{150}
$$

avec \(\varepsilon = 0{,}1\).

**F1 macro :**

$$
F1_{\text{macro}} = \frac{1}{150} \sum_{c=1}^{150}
\frac{2 \, P_c \, R_c}{P_c + R_c}
$$

**Top-k :**

$$
\text{Top-}k = \frac{1}{N} \sum_{i=1}^{N}
\mathbb{1}\left[ y_i \in \operatorname{TopK}(\hat{p}_i, k) \right]
$$
