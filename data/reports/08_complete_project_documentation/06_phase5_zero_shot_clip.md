# 06 — Phase 5 : zéro-shot avec CLIP

**Objectif :** reconnaître les **50 espèces Unseen** sans aucun entraînement sur ces classes.
**Modèle :** CLIP ViT-B/32 (`openai/clip-vit-base-patch32`), gelé.
**Jeu :** 2 933 images, 50 classes, 29 330 descriptions (non utilisées).
**Protocole :** prédictions gelées **avant** lecture des labels, puis labels scellés.
**Sources :** `scripts/phase5_zero_shot/`, `data/reports/07_zero_shot/`,
`07_phase5_zero_shot.ipynb`.

---

## 1. Pourquoi le zéro-shot ?

Les phases 3–4 apprennent sur 150 classes. Elles ne peuvent pas reconnaître une
espèce jamais vue : la couche finale ne possède que 150 sorties.

Le zéro-shot répond à une autre question :

> Un modèle vision-langage pré-entraîné peut-il reconnaître une espèce à partir
> de son **nom** et d'une **image**, sans aucun exemple de cette espèce ?

C'est un test de **généralisation sémantique**. CLIP associe une image à un texte
en comparant leurs embeddings dans un espace commun de dimension 512.

```mermaid
flowchart LR
    I[Image 256x256<br/>2 933 Unseen] --> P[CLIPProcessor<br/>resize 224 + center crop]
    P --> V[Vision encoder ViT-B/32]
    V --> E1[Embedding image 512<br/>L2-normalisé]
    N[50 noms d'espèces] --> T[7 templates de prompts]
    T --> TT[Text encoder]
    TT --> E2[Embeddings texte 512<br/>L2-normalisés]
    E2 --> M[Moyenne ZS-2<br/>+ re-normalisation]
    E1 --> S[Matrice cosinus 2933 x 50]
    M --> S
    S --> K[Top-1 / Top-3 / Top-5]
```

---

## 2. Provenance exacte du modèle

| Champ | Valeur |
|---|---|
| Model ID | `openai/clip-vit-base-patch32` |
| Architecture | CLIP ViT-B/32 |
| Révision Hugging Face | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Poids | `pytorch_model.bin`, 605 247 071 octets |
| SHA-256 des poids | `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` |
| Paramètres | **151 277 313** |
| Vision hidden size | 768 |
| Patch size | 32 |
| Image size | 224 |
| Text hidden size | 512 |
| Projection dim | **512** |
| `logit_scale` | 100,000008 |
| Mode | `eval()`, `requires_grad = False` |
| Fine-tuning | **Aucun** |

Le cache local utilisé est :

```text
C:\Users\21624\.cache\huggingface\hub\
  models--openai--clip-vit-base-patch32\
  snapshots\3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268\
```

### 2.1 Préprocessing officiel

CLIP impose son propre préprocessing, lu directement depuis le `CLIPProcessor` :

1. resize à 224×224 (bicubique) ;
2. center crop 224×224 ;
3. conversion RGB ;
4. normalisation avec les statistiques CLIP ;
5. tenseur `(3, 224, 224)`.

Le script part du tenseur **256×256**, pas du 128×128. Upsampler 128→224 aurait
ajouté du flou ; le 256×256 préserve davantage de détail.

```python
# scripts/phase5_zero_shot/encode_images.py
inputs = processor(images=pil_images, return_tensors="pt")
with torch.inference_mode():
    vision = model.get_image_features(**inputs)
vision = vision / vision.norm(p=2, dim=-1, keepdim=True)
```

---

## 3. Protocole de prompts

### 3.1 Les 7 templates (figés avant évaluation)

```text
1. a photo of a {class_name}.
2. a photo of the bird species {class_name}.
3. a bird called {class_name}.
4. a wildlife photograph of a {class_name}.
5. a close-up photo of a {class_name}.
6. a {class_name} perched on a branch.
7. a natural photograph of a {class_name}.
```

`{class_name}` est le nom officiel CUB, underscores remplacés par des espaces.

### 3.2 ZS-1 et ZS-2

| Variante | Définition |
|---|---|
| **ZS-1** | Un seul prompt par espèce : template 0 |
| **ZS-2** | Moyenne des 7 embeddings texte L2-normalisés, puis re-normalisation L2 |

Formellement, pour une classe \(c\) :

$$
t_c^{(k)} = \frac{f_{\text{texte}}(\text{template}_k(c))}
{\lVert f_{\text{texte}}(\text{template}_k(c)) \rVert_2}
$$

$$
t_c^{\text{ZS-2}} = \frac{\frac{1}{7}\sum_{k=1}^{7} t_c^{(k)}}
{\left\lVert \frac{1}{7}\sum_{k=1}^{7} t_c^{(k)} \right\rVert_2}
$$

**Pourquoi moyenner ?** Un prompt unique est sensible à sa formulation. La
moyenne de plusieurs formulations produit un prototype plus robuste. C'est la
pratique standard du prompt ensembling.

### 3.3 Aucune sélection sur les labels

Les deux variantes sont rapportées **séparément**. Aucune règle ne choisit
ZS-2 parce qu'elle serait meilleure : ce serait une sélection sur le Test Unseen.
L'écart est décrit et testé, pas exploité.

---

## 4. Classification par similarité cosinus

### 4.1 Score

Pour chaque image \(i\) et chaque classe \(c\) :

$$
s_{i,c} = \cos(e_i, t_c) = e_i \cdot t_c
$$

car les deux vecteurs sont L2-normalisés. La matrice de scores est
**2 933 × 50**.

**Aucun softmax n'est appliqué.** Les scores sont des similarités cosinus brutes,
comprises approximativement entre 0,2 et 0,4. Ce ne sont **pas** des probabilités.

### 4.2 Prédiction

$$
\hat{y}_i = \arg\max_{c \in \{1,\dots,50\}} s_{i,c}
$$

Le Top-3 et le Top-5 sont les 3 et 5 plus grandes similarités.

```python
# scripts/phase5_zero_shot/classify.py
scores = image_embeddings @ text_prototypes.T   # (2933, 50)
order = np.argsort(-scores, axis=1)[:, :5]
```

### 4.3 Contrôles sans labels

Avant tout déscellement, le script vérifie :

- une ligne par image, aucun doublon d'`image_id` ;
- `top1_cosine >= top2_cosine` pour toutes les images ;
- embeddings image et texte bien L2-normalisés (tolérance 1e-5) ;
- scores finis ;
- au moins deux classes prédites (pas de prédiction dégénérée).

---

## 5. Gel et scellement des labels

### 5.1 Séquence

```mermaid
sequenceDiagram
    participant S as Script
    participant P as Prédictions
    participant L as Labels
    S->>P: écrit scores + Top-5
    S->>P: calcule sha256 du freeze
    Note over P: labels_read = false
    S->>L: scelle les labels (hash)
    S->>S: évalue après scellé
```

| Élément | SHA-256 |
|---|---|
| Manifeste de gel des prédictions | `cb7b2f0a167b86abe92ad6f83f15c917a92e8609e5fda599230276bf9b88aef5` |
| Labels scellés | `3ee2a3d91dd6efa5487d65c8bcdfdaa039ae35237e0b7dd1417450d32c991944` |

Le champ `labels_read` du manifeste vaut `false` au moment du gel. Les prédictions
sont écrites et hachées **avant** que le moindre `species_id` Unseen ne soit lu.

### 5.2 Preuve d'intégrité

Les 12 contrôles finaux sont tous `PASS` :

| # | Contrôle | Résultat |
|---:|---|---|
| 1 | Artefacts Phase 1–4 inchangés (415 fichiers) | ✅ |
| 2 | Sorties requises présentes, 11 figures | ✅ |
| 3 | Gel des prédictions avant scellé | ✅ |
| 4 | Espace des 50 classes correct | ✅ |
| 5 | Prompts conformes aux templates figés | ✅ |
| 6 | Reproductions des scores | ✅ |
| 7 | Recalcul des métriques | ✅ |
| 8 | Matrices de confusion | ✅ |
| 9 | Provenance du modèle | ✅ |
| 10 | Mémoire mesurée | ✅ |
| 11 | Bootstrap | ✅ |
| 12 | Vérification indépendante des hashes | ✅ |

Un contrôle supplémentaire confirme que **415 artefacts** des phases 1–4 sont
**bit-à-bit identiques** après la Phase 5 : aucun fichier antérieur n'a été
modifié.

---

## 6. Résultats

### 6.1 Table principale

| Configuration | Top-1 | Top-3 | Top-5 | Précision macro | Rappel macro | F1 macro | F1 pondéré |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ZS-1** (1 prompt) | 68,91 % | 89,84 % | 95,09 % | 70,66 % | 69,12 % | 67,10 % | 66,95 % |
| **ZS-2** (7 prompts) | **69,11 %** | **90,56 %** | **95,33 %** | **71,27 %** | **69,30 %** | **67,41 %** | **67,27 %** |

### 6.2 Comptages exacts

| Indicateur | ZS-1 | ZS-2 |
|---|---:|---:|
| Images | 2 933 | 2 933 |
| Classes | 50 | 50 |
| Top-1 correct | **2 021** | **2 027** |
| Top-3 correct | 2 635 | 2 656 |
| Top-5 correct | 2 789 | 2 796 |
| Hasard Top-1 (50 classes) | 2,00 % | 2,00 % |
| Ratio vs hasard | ×34,5 | **×34,6** |

### 6.3 Écart ZS-2 − ZS-1

| Métrique | ZS-1 | ZS-2 | Écart observé | Bootstrap moyen | IC 95 % |
|---|---:|---:|---:|---:|---|
| Accuracy | 68,91 % | 69,11 % | **+0,20 pt** | +0,23 pt | **[−0,51 ; +0,92]** |
| F1 macro | 67,10 % | 67,41 % | **+0,31 pt** | +0,33 pt | **[−0,43 ; +1,09]** |

L'intervalle contient zéro : **l'écart n'est pas significatif**. Les deux
variantes sont des résultats légitimes ; ZS-2 est légèrement meilleure en moyenne
sur cet échantillon, sans supériorité démontrée.

> **Cohérence des chiffres.** L'écart observé (69,11 − 68,91) vaut +0,20 point ;
> la moyenne bootstrap vaut +0,23 point. Les deux sont reportés, car ils ne
> mesurent pas exactement la même chose.

### 6.4 Similarités

| Indicateur | ZS-1 | ZS-2 |
|---|---:|---:|
| Cosinus Top-1 moyen | 0,3351 | **0,3425** |
| Cosinus Top-1, correctes | 0,3385 | 0,3463 |
| Cosinus Top-1, incorrectes | 0,3276 | 0,3342 |
| Marge Top-1 − Top-2 moyenne | 0,0230 | 0,0225 |
| Marge médiane | — | 0,0167 |

Les scores sont **très resserrés** : 0,33 en moyenne, avec une marge de 0,02
entre le premier et le deuxième. C'est typique de CLIP sur des classes
fine-grained : le modèle hésite entre espèces proches.

![Distributions de similarité](../07_zero_shot/figures/fig09_similarity_distributions.png)

---

## 7. Analyse par espèce

### 7.1 Statistiques globales

| Indicateur | Valeur |
|---|---:|
| Support par espèce | 41 à 60 images |
| Support moyen | 58,66 |
| Accuracy médiane par espèce | 78,79 % |
| F1 médian par espèce | 74,76 % |
| Espèces avec accuracy ≥ 90 % | **15 / 50** |
| Espèces avec F1 ≥ 90 % | 9 / 50 |
| Espèces sous 10 % d'accuracy | 5 / 50 |
| Espèce à 0 % | 1 / 50 |

### 7.2 Meilleures espèces (ZS-2)

| Espèce | Support | Accuracy | F1 |
|---|---:|---:|---:|
| Western_Grebe | 60 | **100,00 %** | 85,11 % |
| Indigo_Bunting | 60 | 98,33 % | 98,33 % |
| Northern_Flicker | 60 | 98,33 % | 96,72 % |
| White_Pelican | 50 | 98,00 % | 98,00 % |
| Marsh_Wren | 60 | 96,67 % | 94,31 % |
| Purple_Finch | 60 | 95,00 % | 94,21 % |
| Belted_Kingfisher | 60 | 95,00 % | 94,21 % |
| Western_Gull | 60 | 95,00 % | 80,28 % |

> Western_Grebe a 100 % d'accuracy mais un F1 de 85,11 % : sa précision est
> élevée, mais d'autres grèbes sont parfois prédits `Western_Grebe`, ce qui
> réduit le F1. Accuracy et F1 ne racontent pas la même histoire.

### 7.3 Pires espèces (ZS-2)

| Espèce | Support | Accuracy | F1 |
|---|---:|---:|---:|
| **Sayornis** | 60 | **0,00 %** | 0,00 % |
| Brewers_Blackbird | 59 | 1,69 % | 3,23 % |
| Great_Crested_Flycatcher | 60 | 3,33 % | 6,25 % |
| Scotts_Oriole | 60 | 5,00 % | 8,45 % |
| Yellow_bellied_Flycatcher | 59 | 5,08 % | 6,59 % |
| Bank_Swallow | 59 | 33,90 % | 42,11 % |
| White_eyed_Vireo | 60 | 35,00 % | 42,00 % |
| Yellow_billed_Cuckoo | 59 | 37,29 % | 47,83 % |

### 7.4 Le cas `Sayornis`

`Sayornis` n'est pas un nom d'espèce mais un **nom de genre** (les phoebes).
La classe CUB-200-2011 est donc **au niveau du genre**, pas de l'espèce.

Conséquences :

1. le prompt `« a photo of a Sayornis »` est **ambigu** : il désigne un genre,
   pas une espèce précise ;
2. les images de cette classe peuvent appartenir à plusieurs espèces de phoebes
   visuellement proches ;
3. CLIP, entraîné sur des concepts génériques, ne dispose pas d'un prototype
   textuel assez spécifique.

**Le 0 % s'explique donc en partie par la granularité du label**, pas uniquement
par une faiblesse du modèle. Cela ne suffit pas à expliquer un score nul, mais
c'est un facteur réel qu'il faut mentionner en soutenance.

### 7.5 Le puits `Acadian_Flycatcher`

| Métrique | Valeur |
|---|---:|
| Support | 59 |
| Accuracy | 79,66 % |
| Précision | **21,96 %** |
| Rappel | 79,66 % |
| F1 | 34,43 % |

`Acadian_Flycatcher` est un **puits** : il capture beaucoup d'images d'autres
moucherolles (Yellow_bellied, Great_Crested, White_eyed_Vireo, Western_Wood_Pewee).
Son rappel est bon, sa précision très faible. Ce phénomène de « hubness » est
classique en zéro-shot : certains prototypes attirent trop d'images.

### 7.6 Confusions principales (ZS-2)

| Vraie espèce | Prédite | Images | Taux |
|---|---|---:|---:|
| Scotts_Oriole | Hooded_Oriole | **47** | 78,33 % |
| Yellow_bellied_Flycatcher | Acadian_Flycatcher | 46 | 77,97 % |
| Brewers_Blackbird | Boat_tailed_Grackle | 43 | 72,88 % |
| Great_Crested_Flycatcher | Acadian_Flycatcher | 39 | 65,00 % |
| Sayornis | Western_Wood_Pewee | 36 | 60,00 % |
| Tree_Sparrow | Field_Sparrow | 34 | 56,67 % |
| Yellow_billed_Cuckoo | Black_billed_Cuckoo | 33 | 55,93 % |
| White_eyed_Vireo | Acadian_Flycatcher | 31 | 51,67 % |
| Bank_Swallow | Western_Wood_Pewee | 21 | 35,59 % |
| Rhinoceros_Auklet | Least_Auklet | 19 | 39,58 % |

Les confusions sont **taxonomiques** : orioles, moucherolles, carouges/grackles,
coucous, parulines, goélands/alcidés, grèbes. CLIP regroupe correctement les
familles mais ne sépare pas les espèces jumelles.

![Matrice de confusion ZS-2](../07_zero_shot/figures/fig04_confusion_matrix_zs2.png)

![Top 10 des meilleures espèces](../07_zero_shot/figures/fig06_top10_best_species.png)

![Top 10 des pires espèces](../07_zero_shot/figures/fig07_top10_worst_species.png)

---

## 8. Interprétation

### 8.1 Ce que le zéro-shot démontre

- CLIP **reconnaît des espèces jamais vues** à partir de leur nom : 69,11 % de
  Top-1, soit **34,6 fois le hasard**.
- Le Top-5 de 95,33 % montre que la bonne espèce est presque toujours dans les
  cinq similarités les plus fortes.
- La structure des erreurs est **sémantique**, pas aléatoire : familles proches,
  genres ambigus, espèces jumelles.

### 8.2 Ce qu'il ne démontre pas

- Ce n'est **pas** comparable aux 71,48 % de F2 : 50 classes vs 150, autre jeu,
  autre protocole.
- Ce n'est **pas** un système de production : pas de calibration, pas de rejet
  d'inconnu, pas de garantie.
- L'écart ZS-2 vs ZS-1 **n'est pas significatif**.
- Une seule exécution, un seul modèle, pas d'ensemble.

### 8.3 Pourquoi CLIP est si bon en Top-5

Les prototypes textuels des familles proches sont proches dans l'espace 512d.
Quand CLIP hésite, il propose souvent plusieurs espèces de la même famille :
la bonne réponse est fréquemment en rank 2 ou 3, d'où un Top-5 très élevé.

---

## 9. Limites

| Limite | Détail |
|---|---|
| Aucun fine-tuning | CLIP n'a jamais vu CUB |
| Un seul modèle | Pas de comparaison à SigLIP, OpenCLIP, etc. |
| Une seule exécution | Pas de variance de re-run |
| Prompts anglais figés | Sensibilité à la formulation non explorée |
| Labels au niveau genre | `Sayornis` et autres cas ambigus |
| 50 classes seulement | Le hasard est à 2 %, pas 0,67 % |
| Similarités non calibrées | Scores cosmétiques, pas des probabilités |
| Pas de rejet | Toute image reçoit une classe parmi 50 |
| Hubness | `Acadian_Flycatcher` attire trop d'images |
| Même environnement | Résultats liés à la révision exacte des poids |

---

## 10. Ce qui reste à vérifier

| Point | Statut |
|---|---|
| Rôle exact de `Sayornis` dans CUB | Genre, pas espèce ; confirmé par le nom, pas par une fiche taxonomique du dépôt |
| Nombre de classes CUB réellement au niveau genre | Non audité exhaustivement |
| Sensibilité aux prompts | Non mesurée (une seule formulation par variante) |
| Reproductibilité sur GPU / autre révision | Non testée |
| ECE du zéro-shot | Non calculé (scores non probabilistes) |
| Impact des descriptions CUB sur CLIP | Non utilisé : `captions_used = false` |

---

## 11. Formules

**Similarité cosinus :**

$$
\cos(e,t) = \frac{e \cdot t}{\lVert e \rVert_2 \, \lVert t \rVert_2}
= e \cdot t \quad \text{(si normalisés)}
$$

**Prototype ZS-2 :**

$$
t_c = \operatorname{normalize}\!\left(\frac{1}{7}\sum_{k=1}^{7}
\operatorname{normalize}(f_{\text{txt}}(p_k(c)))\right)
$$

**Prédiction :**

$$
\hat{y} = \arg\max_{c} \; e_{\text{image}} \cdot t_c
$$

**Top-k :**

$$
\text{Top-}k = \frac{1}{2933}\sum_{i=1}^{2933}
\mathbb{1}\left[y_i \in \operatorname{TopK}(s_i, k)\right]
$$

**Marge :**

$$
m_i = s_{i,(1)} - s_{i,(2)}
$$
