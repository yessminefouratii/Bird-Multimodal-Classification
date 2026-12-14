# 04 — Phase 4 : fusion multimodale

**Objectif :** déterminer si la combinaison image + texte dépasse la meilleure
branche seule, et selon quelle architecture.
**Candidats :** F1 (tardive), F2 (précoce apprise), F3 (à portes).
**Sélection :** F1 macro de Validation uniquement. Test interne **scellé**.
**Sources :** `src/phase4/`, `data/reports/04_multimodal/`, `05_multimodal.ipynb`.

---

## 1. Hypothèse et principe

La Phase 3 a montré :

- image seule : 44,41 % de F1 macro en Validation ;
- texte seul : 69,41 % de F1 macro en Validation.

La fusion doit répondre à une question précise :

> Les deux modalités sont-elles **complémentaires** ou **redondantes** ?

Si l'image n'apporte rien au texte, la fusion ne dépassera pas 69,41 %. Si elle
apporte un signal non redondant (silhouette, posture, forme du bec), une fusion
bien réglée doit gagner quelques points.

**Contrainte méthodologique forte :** les branches Phase 3 sont **gelées**. On
n'entraîne que la tête de fusion, sur des représentations mises en cache. Cela
évite de réentraîner 1,3 M + 3,9 M de paramètres et garantit que le gain vient
de la fusion, pas d'un réentraînement des branches.

---

## 2. Représentations gelées

```mermaid
flowchart LR
    I[Image 128x128] --> M[MobileNetV3-Small gelé]
    M --> V[GAP 576]
    V --> P[Linear 576->512 + Hardswish]
    P --> V512[v512 : 512]
    T[10 descriptions] --> TF[TF-IDF 15073]
    TF --> E2[E2 gelé]
    E2 --> H256[h256 : 256]
    V512 --> F[Fusion]
    H256 --> F
```

| Représentation | Dimension | Source | Fichier |
|---|---:|---|---|
| `v512` | 512 | Sortie de la tête image avant la couche 150 | `*_image_v512.npy` |
| `v576` | 576 | GAP du backbone | `*_image_v576.npy` (non utilisée) |
| `h256` | 256 | Couche cachée ReLU de E2 | `*_text_h256.npy` |
| Logits image | 150 | Sortie du modèle image | `*_image_logits.npy` |
| Logits texte | 150 | Sortie de E2 | `*_text_logits.npy` |
| Image IDs / labels | — | Alignement | `*_ids.npy`, `*_labels.npy` |

### 2.1 Contrôles de reproduction

Le préflight vérifie que les branches gelées reproduisent **exactement** leurs
métriques Phase 3 :

```text
EXPECTED_IMAGE_VAL_F1 = 0.4441085742719668
EXPECTED_TEXT_VAL_F1  = 0.6941200494868148
METRIC_TOLERANCE      = 1e-12
```

Les hashes des checkpoints sont vérifiés avant extraction. Aucune branche n'est
modifiée : la Phase 4 ne fait que lire.

### 2.2 Alignement

Les features sont stockées dans l'ordre des lignes des matrices TF-IDF
(`image_row`). Chaque split est trié par `image_row` avant concaténation, puis
contrôlé : longueurs, IDs, labels, absence de doublons. Une désynchronisation
image/texte produirait un modèle qui apprend du bruit ; ce contrôle est donc
critique.

---

## 3. Les trois fusions

### 3.1 F1 — fusion tardive des probabilités

Principe : moyenner les probabilités des deux branches, sans apprentissage.

$$
p_{\text{F1}}(c \mid x) =
\alpha \, p_{\text{image}}(c \mid x) +
(1-\alpha) \, p_{\text{texte}}(c \mid x)
$$

avec \(\alpha \in \{0{,}00, 0{,}05, \ldots, 0{,}50\}\).

```python
# src/phase4/fusion.py — late_fusion_grid
image_scores = softmax(image_logits)
text_scores  = softmax(text_logits)
scores = alpha * image_scores + (1 - alpha) * text_scores
```

| Propriété | Valeur |
|---|---|
| Paramètres appris | **0** |
| Alpha image retenu | **0,25** |
| Alpha texte | 0,75 |
| F1 macro Validation | **73,69 %** |
| Accuracy Validation | 73,80 % |
| Top-3 / Top-5 | 89,31 % / 92,92 % |

**Pourquoi α = 0,25 ?** La grille montre un maximum à 0,25 (F1 73,69 %), avec
0,20 à 73,58 % et 0,30 à 73,22 %. La règle de départage choisit le poids image
le plus faible en cas d'égalité exacte. Le texte pèse donc trois fois plus que
l'image, ce qui reflète la supériorité de la branche texte.

![Grille de fusion tardive](../04_multimodal/figures/fig_late_fusion_grid.png)

*Figure — F1 macro de Validation en fonction de α_image.*

### 3.2 F2 — fusion précoce apprise (modèle retenu)

Principe : normaliser chaque représentation, les concaténer, puis apprendre une
décision jointe.

$$
z = \big[ \operatorname{LayerNorm}_{512}(v_{512}) \;;\;
\operatorname{LayerNorm}_{256}(h_{256}) \big] \in \mathbb{R}^{768}
$$

$$
\hat{y} = W_2 \,\operatorname{GELU}(W_1 z + b_1) + b_2
$$

```python
# src/phase4/fusion.py — EarlyFusion
self.image_norm = nn.LayerNorm(512)
self.text_norm  = nn.LayerNorm(256)
self.net = nn.Sequential(
    nn.Linear(768, 256),
    nn.GELU(),
    nn.Dropout(0.3),
    nn.Linear(256, 150),
)
```

| Composant | Paramètres |
|---|---:|
| LayerNorm(512) | 1 024 |
| LayerNorm(256) | 512 |
| Linear(768 → 256) | 196 864 |
| Linear(256 → 150) | 38 550 |
| **Total** | **236 950** |

**Pourquoi LayerNorm ?** Les échelles de `v512` et `h256` diffèrent. Sans
normalisation, la concaténation donnerait un poids implicite arbitraire à une
modalité. LayerNorm remet chaque vecteur sur une échelle comparable.

**Pourquoi 256 unités cachées ?** Compromis capacité / sur-ajustement sur
6 197 images d'entraînement. Le modèle reste très petit (237 k paramètres).

### 3.3 F3 — fusion à portes

Principe : apprendre, **pour chaque image**, un poids \(g \in [0,1]\) entre les
deux modalités projetées.

$$
g = \sigma\!\left(W_g \big[\operatorname{GELU}(W_{iv} v);\;
\operatorname{GELU}(W_{th} h)\big]\right)
$$

$$
m = g \odot \tilde{v} + (1-g) \odot \tilde{h},
\qquad
\hat{y} = W_c \, m
$$

```python
# src/phase4/fusion.py — GatedFusion
image_hidden = F.gelu(self.image_projection(self.image_norm(image_features)))
text_hidden  = F.gelu(self.text_projection(self.text_norm(text_features)))
gate = torch.sigmoid(self.gate(torch.cat([image_hidden, text_hidden], dim=1)))
merged = gate * image_hidden + (1.0 - gate) * text_hidden
logits = self.classifier(self.dropout(merged))
```

| Composant | Paramètres |
|---|---:|
| LayerNorm(512) + LayerNorm(256) | 1 536 |
| Linear(512 → 256) | 131 328 |
| Linear(256 → 256) | 65 792 |
| Gate Linear(512 → 1) | 513 |
| Linear(256 → 150) | 38 550 |
| **Total** | **237 719** |

**Hypothèse de F3 :** le modèle apprendrait à faire confiance à l'image quand
le texte est pauvre, et au texte quand l'image est ambiguë. C'est élégant, mais
cela n'a pas fonctionné (section 5).

---

## 4. Protocole d'entraînement

| Paramètre | Valeur |
|---|---|
| Batch size | 64 |
| Époques max | 40 |
| Optimiseur | AdamW |
| LR | 1e-3 |
| Weight decay | 1e-4 |
| Label smoothing | 0,1 |
| Gradient clipping | 5,0 |
| Patience | 8 |
| Dropout | 0,3 |
| Seeds F2/F3 | 42, 43, 44 |
| Sélection | F1 macro Validation |

**Arrêt anticipé.** Le meilleur F1 macro de Validation est sauvegardé. Les
meilleures époques de F2 sont très précoces (2, 4, 2) : la loss de Validation
remonte ensuite, signe d'un sur-ajustement rapide sur 6 197 exemples.

```python
# Sélection : uniquement Validation
improved = val_f1_macro > best_f1 + 1e-12
if improved:
    best_state = copy.deepcopy(model.state_dict())
```

Aucune métrique de Test n'est calculée pendant la Phase 4. Le Test est évalué
une seule fois par un script distinct (`scripts/evaluate_phase4_test_once.py`).

---

## 5. Résultats sur Validation

### 5.1 Vue complète

| Modèle | Seed | Meilleure époque | F1 macro | Accuracy | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| Image seule | 42 | 14 | 44,41 % | 44,95 % | 67,85 % | 75,60 % |
| Texte E2 | 42 | 14 | 69,41 % | 69,58 % | 86,67 % | 91,64 % |
| F1 tardive | — | — | 73,69 % | 73,80 % | 89,31 % | 92,92 % |
| F2 | 42 | 2 | 75,14 % | 75,23 % | 90,29 % | 93,60 % |
| F2 | 43 | 4 | 74,07 % | 74,55 % | 89,01 % | 92,02 % |
| **F2** | **44** | **2** | **75,48 %** | **75,53 %** | **89,76 %** | **93,37 %** |
| F3 | 42 | 12 | 67,08 % | 67,85 % | 82,83 % | 87,80 % |
| F3 | 43 | 4 | 67,87 % | 68,37 % | 85,24 % | 89,01 % |
| F3 | 44 | 2 | 66,82 % | 67,32 % | 84,79 % | 90,51 % |

### 5.2 Moyennes par architecture

| Architecture | F1 macro moyen | Écart vs F1 | Seeds > F1 | Verdict |
|---|---:|---:|---:|---|
| F1 | 73,69 % | référence | — | Référence |
| **F2** | **74,90 %** | **+1,21 pt** | **3/3** | **Admis** |
| F3 | 67,25 % | −6,44 pt | 0/3 | Rejeté |

### 5.3 Effondrement des portes de F3

| Seed | Gate moyen | Gate std | Min | Max | Fraction > 0,5 |
|---|---:|---:|---:|---:|---:|
| 42 | 0,0138 | 0,0580 | 0,000004 | 0,647 | 0,60 % |
| 43 | 0,000375 | 0,000852 | 0,000001 | 0,013 | 0,00 % |
| 44 | 0,000131 | 0,000258 | 0,000001 | 0,004 | 0,00 % |
| **Moyenne** | **0,00476** | 0,0197 | — | — | ~0,2 % |

**Diagnostic.** La porte s'effondre vers 0 : F3 utilise presque exclusivement
le texte, et sa performance se rapproche de celle du texte seul (67,25 % vs
69,41 %). Le mécanisme d'attention entre modalités n'a pas appris un partage
utile. Le modèle est instable (le gate moyen varie d'un facteur 100 entre
seeds), donc rejeté pour **non-stabilité**, pas seulement pour performance.

![Courbes des portes](../04_multimodal/figures/fig_gate_curves.png)

![Distribution des portes](../04_multimodal/figures/fig_gate_distribution.png)

---

## 6. Règle de sélection (appliquée mécaniquement)

La règle a été fixée **avant** de regarder les résultats :

1. **Référence :** F1 tardive.
2. **Gain minimal :** +1,00 point de F1 macro moyen sur 3 seeds.
3. **Robustesse :** au moins 2 seeds sur 3 dépassent F1.
4. **Sous-ensemble strict :** baisse moyenne ≤ 2,00 points.
5. **Simplicité :** F2 préféré à F3 si l'écart moyen est < 1 point.
6. **Stabilité des portes :** F3 rejeté si les portes s'effondrent.

| Critère | F2 | F3 |
|---|---|---|
| Gain ≥ +1,00 pt | **+1,21 pt** ✅ | −6,44 pt ❌ |
| ≥ 2 seeds > F1 | **3/3** ✅ | 0/3 ❌ |
| Baisse strict ≤ 2,00 pt | **0,78 pt** ✅ | 6,02 pt ❌ |
| Portes stables | — | ❌ |
| **Admissible** | **Oui** | **Non** |

**Décision :** F2 est le seul challenger admissible. La seed 44 est retenue
car elle a le meilleur F1 macro de Validation (75,48 %).

> **Point d'intégrité.** Le choix de la seed 44 repose sur la Validation.
> Le Test n'a pas été consulté. Les seeds 42 et 43 servent uniquement à montrer
> la variabilité.

### 6.1 Sous-ensemble strict

| Modèle | F1 macro strict (Validation, 369 images) |
|---|---:|
| Image seule | 37,07 % |
| Texte E2 | 61,98 % |
| F1 tardive | 66,68 % |
| **F2 moyenne 3 seeds** | **65,90 %** |
| F2 seed 44 | 68,40 % |

La baisse moyenne de F2 par rapport à F1 est de **0,78 point**, sous le seuil
de 2,00 points. F2 reste donc admissible même sur les textes non mémorisés.

---

## 7. Analyse statistique (Validation)

### 7.1 Bootstrap et McNemar

| Comparaison | Δ F1 macro | IC 95 % du Δ F1 | McNemar p | Conclusion |
|---|---:|---|---:|---|
| F2 vs F1 | +1,78 pt | [−0,01 ; +3,59] pt | 0,0826 | Non significatif |
| F2 vs Texte | +6,07 pt | [+4,07 ; +8,08] pt | 4,78e−8 | Significatif |
| F1 vs Texte | +4,28 pt | [+2,79 ; +5,90] pt | 4,04e−7 | Significatif |

**Lecture.** F2 dépasse F1 de 1,78 point sur cette seed, mais l'intervalle de
confiance contient zéro et McNemar donne p = 0,0826. **Le gain F2 vs F1 n'est
pas statistiquement significatif** sur 1 328 images. En revanche, la fusion
(tardive ou précoce) dépasse clairement le texte seul.

> Cette nuance est essentielle pour la soutenance : on ne peut pas affirmer
> « F2 > F1 » avec une certitude statistique. On peut affirmer « F2 est le
> meilleur choix selon la règle de sélection prédéfinie, avec un gain de
> 1,21 point en moyenne sur 3 seeds, non significatif à l'échelle de 1 328 images ».

### 7.2 Calibration (Validation)

| Indicateur | Valeur |
|---|---:|
| ECE (Expected Calibration Error) | **0,2393** |
| Confiance moyenne | 0,5159 |
| Accuracy | 75,53 % |
| Écart confiance − accuracy | **−23,94 pt** |

Le modèle est **sous-confiant** en moyenne : il annonce 51,6 % de confiance
alors qu'il est correct dans 75,5 % des cas. Mais la relation n'est pas
monotone parfaitement : certaines erreurs sont très confiantes (analyse Test,
document 05).

| Tranche de confiance | Images | Accuracy |
|---|---:|---:|
| 0,0–0,1 | 14 | 21,4 % |
| 0,1–0,2 | 139 | 38,1 % |
| 0,2–0,3 | 186 | 50,0 % |
| 0,3–0,4 | 175 | 65,1 % |
| 0,4–0,5 | 165 | 73,3 % |
| 0,5–0,6 | 138 | 89,9 % |
| 0,6–0,7 | 124 | 94,4 % |
| 0,7–0,8 | 128 | 96,1 % |
| 0,8–0,9 | 155 | 97,4 % |
| 0,9–1,0 | 104 | 100 % |

![Courbe de calibration](../04_multimodal/figures/fig_calibration.png)

*Figure — calibration de F2 sur Validation.*

### 7.3 Courbes Top-k

| k | Image | Texte E2 | F1 | F2 seed 44 |
|---:|---:|---:|---:|---:|
| 1 | 44,95 % | 69,58 % | 73,80 % | 75,53 % |
| 2 | 59,49 % | 81,33 % | 84,64 % | 86,07 % |
| 3 | 67,85 % | 86,67 % | 89,31 % | 89,76 % |
| 5 | 75,60 % | 91,64 % | 92,92 % | 93,37 % |
| 10 | 85,02 % | 95,26 % | 96,69 % | 96,61 % |

![Courbes Top-k](../04_multimodal/figures/fig_topk_curve.png)

### 7.4 Analyse par classe

- F2 améliore le F1 de **90 espèces** par rapport au texte seul ;
- il en dégrade **39** ;
- **21** restent inchangées.
- Corrélation F1 tardive / F1 précoce : **0,854**.

Plus forts gains vs F1 tardive :

| Espèce | F1 F1 tardive | F1 F2 | Δ |
|---|---:|---:|---:|
| House_Sparrow | 18,18 % | 61,54 % | +43,36 pt |
| White_throated_Sparrow | 57,14 % | 87,50 % | +30,36 pt |

![F1 par classe](../04_multimodal/figures/fig_per_class_f1.png)

---

## 8. Interprétation

### 8.1 Ce que la fusion apporte

- **+6,07 points** de F1 macro par rapport au texte seul (significatif).
- **+30,49 points** par rapport à l'image seule (moyenne 3 seeds).
- Le gain vient de la **complémentarité** : le texte décrit le plumage et le bec,
  l'image apporte la silhouette et la posture.
- F2 apprend une combinaison non linéaire, meilleure qu'une moyenne de scores.

### 8.2 Ce que la fusion n'apporte pas

- Le gain vs F1 tardive est faible (+1,21 pt moyen) et **non significatif**.
- F3 n'apprend pas de partage utile et s'effondre.
- La fusion ne corrige pas les confusions entre espèces très proches
  (goélands, sternes, parulines).

### 8.3 Pourquoi F2 bat F1 (un peu)

F1 moyenne des probabilités déjà saturées par chaque branche. F2 peut apprendre
des interactions : par exemple, ignorer une dimension textuelle peu fiable
lorsque l'image est nette. Mais avec seulement 6 197 exemples et des branches
gelées, la marge reste modeste.

---

## 9. Limites

| Limite | Détail |
|---|---|
| Branches gelées | Le texte et l'image ne s'adaptent pas l'un à l'autre |
| 6 197 images Train | Sur-ajustement rapide (meilleure époque 2) |
| Test interne unique | Pas de validation croisée |
| Gain F2 vs F1 non significatif | Ne pas surinterpréter |
| Calibration imparfaite | ECE 0,239 |
| Une seule architecture F2 | Pas de recherche d'hyperparamètres étendue |
| CPU | Peu d'époques, peu de seeds |

---

## 10. Ce qui reste à vérifier

- La valeur exacte du F1 strict de la seed 44 est 68,40 % (fichier
  `seed_metrics.csv`) ; le rapport arrondit parfois à 68,4 %.
- Les paramètres du backbone image sont déduits du total ; `model_summary.txt`
  fait foi.
- Le bootstrap Phase 4 utilise 3 000 rééchantillonnages stratifiés (seed 42),
  alors que le Test final utilise 1 000 rééchantillonnages (seed 20261207).
  Ce sont deux procédures distinctes, à ne pas confondre.
- Aucun réentraînement n'a été effectué pendant cette documentation.

---

## 11. Formules récapitulatives

**Softmax :**

$$
\hat{p}_c = \frac{\exp(z_c)}{\sum_{j=1}^{150} \exp(z_j)}
$$

**Fusion tardive :**

$$
p = \alpha \, p_{\text{img}} + (1-\alpha) \, p_{\text{txt}}
$$

**Fusion précoce :**

$$
\hat{y} = W_2 \, \operatorname{GELU}\!\left(W_1
[\operatorname{LN}(v); \operatorname{LN}(h)]\right)
$$

**Porte :**

$$
g = \sigma\!\left(W_g [\operatorname{GELU}(W_{iv}v);
\operatorname{GELU}(W_{th}h)]\right)
$$

**Entropie croisée lissée :**

$$
\mathcal{L} = -\sum_{c} \tilde{y}_c \log \hat{p}_c,
\qquad
\tilde{y}_c = (1-\varepsilon)y_c + \varepsilon/150
$$
