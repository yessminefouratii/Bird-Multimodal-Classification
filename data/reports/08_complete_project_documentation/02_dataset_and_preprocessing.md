# 02 — Dataset et prétraitement

**Phases couvertes :** 1 (audit) et 2 (prétraitement / EDA)
**Sources principales :** `data/reports/audit_summary.json`, `data/reports/preprocessing_summary.json`,
`data/processed/text/tfidf_config.json`, `data/processed/text/glove_config.json`,
`src/dataset_audit.py`, `src/preprocess.py`, `src/image_preprocessing.py`,
`src/text_preprocessing.py`, `src/transforms.py`
**Notebooks :** `01_dataset_audit.ipynb`, `02_preprocessing.ipynb`

---

## 1. Objectif de la phase

Le dataset CUB-200-2011 est fourni sous forme de **tenseurs pré-encodés** et de
**métadonnées**. La phase 1 doit prouver, et non supposer, que :

1. chaque image possède bien 10 descriptions ;
2. les identifiants `img_id` permettent un alignement exact image ↔ texte ;
3. l'ordre des lignes des tenseurs correspond aux identifiants ;
4. les classes `train_val` et `test` (zero-shot) sont disjointes ;
5. aucun doublon exact ne crée de fuite entre splits.

La phase 2 construit ensuite les artefacts consommés par les phases 3–5 :
tables finales, splits, transformations, TF-IDF, séquences GloVe et figures EDA.
**Aucun modèle n'est entraîné** pendant cette phase.

```mermaid
flowchart LR
    A[metadata.pth<br/>+ tenseurs] --> B[Phase 1<br/>Audit]
    B --> C[Doublon 40339<br/>retiré]
    C --> D[Tables images<br/>et descriptions]
    D --> E[Split stratifié<br/>Train/Val/Test]
    D --> F[TF-IDF<br/>fit Train]
    D --> G[GloVe<br/>10 x 32]
    E --> H[Zero-shot<br/>50 classes]
    F --> I[Artefacts<br/>Phase 3-5]
    G --> I
```

---

## 2. Contenu brut du dataset

Le dossier brut est `archive (2)/`, situé à côté du dépôt. Il contient :

| Fichier | Taille | Rôle |
|---|---:|---|
| `metadata.pth` | 5,53 Mo | Identifiants, classes, splits, vocabulaire, 10 captions/image |
| `glove_relevant_embeddings.pth` | 0,35 Mo | Embeddings GloVe 50d pour 1 750 entrées |
| `cub_200_2011_all_caps.txt` | 0,63 Mo | 11 788 lignes tokenisées, 1 caption/image, tronquée à 20 tokens |
| `imgs_64x64.pth` | 144,85 Mo | Toutes les images en 64×64 |
| `imgs_128x128.pth` | 579,40 Mo | Toutes les images en 128×128 |
| `imgs_train_val_64x64.pth` | 108,81 Mo | 8 855 images train_val en 64×64 |
| `imgs_train_val_128x128.pth` | 435,24 Mo | 8 855 images train_val en 128×128 |
| `imgs_train_val_256x256.pth` | 1 740,96 Mo | 8 855 images train_val en 256×256 |
| `imgs_test_64x64.pth` | 36,04 Mo | 2 933 images zero-shot en 64×64 |
| `imgs_test_128x128.pth` | — | 2 933 images zero-shot en 128×128 |
| `imgs_test_256x256.pth` | — | 2 933 images zero-shot en 256×256 (utilisé par CLIP) |

> Les tailles non renseignées (`—`) n'ont pas été recopiées car elles n'apparaissent
> pas dans l'extrait d'audit lu. Elles sont vérifiables dans `audit_summary.json`.

### 2.1 Volumétrie

| Grandeur | Valeur brute | Valeur finale après nettoyage |
|---|---:|---:|
| Images | 11 788 | **11 787** |
| Descriptions | 117 880 | **117 870** |
| Espèces | 200 | 200 |
| Classes supervisées (Seen) | 150 | 150 |
| Classes zero-shot (Unseen) | 50 | 50 |
| Images Seen | 8 855 | 8 854 |
| Images Unseen | 2 933 | 2 933 |

Le passage de 11 788 à 11 787 s'explique par **un unique doublon exact** (section 5).

### 2.2 Le fichier `.txt` n'est pas la source des 10 descriptions

L'audit confirme que `cub_200_2011_all_caps.txt` est aligné ligne à ligne avec les
`img_id`, mais qu'il ne contient **qu'une description par image**, tronquée à
20 tokens. Les 10 descriptions complètes proviennent de `metadata.pth`
(`img_id_to_encoded_caps`). Le `.txt` sert de contrôle, pas de vérité terrain.

---

## 3. Audit des associations et de l'ordre des tenseurs

### 3.1 Méthode

```python
# src/dataset_audit.py (extrait conceptuel)
# 1. Charger metadata.pth : img_id, species, split, encoded captions.
# 2. Vérifier que les 11 788 img_id sont uniques.
# 3. Vérifier que chaque img_id possède exactement 10 captions.
# 4. Charger chaque tenseur et comparer l'image décodée à l'image de référence
#    pour un échantillon (256×256) ou exhaustivement (64×64, 128×128).
```

L'audit est **exhaustif** en 64×64 et 128×128, et **par échantillons** en 256×256
(plus coûteux). Résultats :

| Contrôle | Résultat |
|---|---|
| Identifiants uniques | 11 788 / 11 788 |
| Images sans description | 0 |
| Descriptions par image | 10 partout |
| Ordre 64×64 vs référence | Vérifié exhaustivement |
| Ordre 128×128 vs référence | Vérifié exhaustivement |
| Ordre 256×256 vs référence | Vérifié par échantillons |
| Alignement `.txt` ↔ `img_id` | Vérifié ligne à ligne |

### 3.2 Conséquence

L'alignement image ↔ texte est **vérifié**, pas supposé. C'est la première
contribution méthodologique du projet : sans ce contrôle, une accuracy élevée
pourrait provenir d'un décalage systématique des labels.

---

## 4. Nettoyage, qualité image et doublons

### 4.1 Contrôle qualité des images

| Contrôle | Résultat |
|---|---|
| Références invalides | 0 |
| Formes incorrectes | 0 |
| Types incorrects | 0 |
| Valeurs hors [0, 255] | 0 |
| Images quasi constantes | 0 |
| Images entièrement noires | 0 |
| Images entièrement blanches | 0 |
| Groupes de doublons exacts (après nettoyage) | 0 |

Statistiques globales :

| Statistique | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|
| Luminosité | 0,4703 | 0,1250 | 0,0608 | 0,9507 |
| Contraste | 0,1981 | — | 0,0388 | — |

### 4.2 Le doublon `Pigeon_Guillemot`

| Champ | Valeur |
|---|---|
| Image supprimée | `40339` |
| Image conservée | `40195` |
| Espèce | `Pigeon_Guillemot` |
| Split de l'image conservée | `test` |
| Constat | Doublon exact aux résolutions 64, 128 et 256 |
| Décision | Retirer `40339` pour éviter une fuite entre sous-ensembles |

> **Détail important.** Le tenseur `imgs_train_val_128x128.pth` conserve
> **8 855 lignes** (il n'a pas été réécrit). Les tables finales n'en référencent
> que **8 854** : la ligne du doublon n'est jamais lue. C'est pourquoi
> `TRAIN_VAL_TENSOR_LENGTH = 8855` dans `src/phase3/config.py` alors que les splits
> totalisent 8 854 images.

### 4.3 Descriptions dupliquées

Les descriptions CUB sont génériques et se répètent :

| Statistique | Toutes classes | Train + Val seulement |
|---|---:|---:|
| Descriptions uniques | 96 706 | 73 308 |
| Répétées entre espèces | 2 762 | 1 965 |
| Répétées entre splits | 2 413 (2,5 %) | — |
| Espèces max pour une description | 124 | 93 |
| Occurrences max d'une description | 1 149 | 862 |

Exemple extrême :
`« this bird has wings that are brown and has a white belly »` apparaît
**1 149 fois**, sur **970 images** et **108 espèces**.

**Interprétation.** Ces répétitions ne constituent pas une fuite image ↔ label :
aucune image n'est présente dans deux splits. En revanche, elles expliquent
pourquoi un modèle texte peut apprendre des motifs fréquents peu discriminants.
Le sous-ensemble **strict** (section 8) a été construit précisément pour mesurer
l'effet de ces répétitions.

---

## 5. Splits finaux

### 5.1 Construction

La partition officielle CUB sépare déjà 150 classes `train_val` et 50 classes
`test` (Unseen). Les 150 classes Seen sont ensuite découpées **au niveau image**,
de façon stratifiée sur le label, avec les ratios 70 / 15 / 15 et la graine 42.

```python
# src/config.py
SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.7, 0.15, 0.15
N_TRAIN_VAL_CLASSES = 150
N_ZERO_SHOT_CLASSES = 50
```

| Split | Images | Descriptions | Classes | Usage |
|---|---:|---:|---:|---|
| Train | **6 197** | 61 970 | 150 | Apprentissage |
| Validation | **1 328** | 13 280 | 150 | Sélection / arrêt anticipé |
| Test interne | **1 329** | 13 290 | 150 | Évaluation finale unique |
| Zero-shot | **2 933** | 29 330 | 50 | Évaluation CLIP |
| **Total** | **11 787** | **117 870** | 200 | — |

### 5.2 Distribution par classe

| Split | Min | Max | Moyenne | Médiane |
|---|---:|---:|---:|---:|
| Train | 31 | 42 | 41,31 | 42 |
| Validation | 7 | 9 | 8,85 | 9 |
| Test | 6 | 9 | 8,86 | 9 |
| Total par classe Seen | 44 | 60 | 59,03 | 60 |

Les proportions par classe restent proches de 70 / 15 / 15 :

| Proportion | Min | Max | Moyenne |
|---|---:|---:|---:|
| Train | 69,49 % | 71,43 % | 70,00 % |
| Validation | 13,56 % | 16,07 % | 15,00 % |
| Test | 13,33 % | 16,07 % | 15,00 % |

### 5.3 Contrôles anti-fuite

| Paire | Intersection d'`image_id` |
|---|---:|
| Train ∩ Validation | **0** |
| Train ∩ Test | **0** |
| Train ∩ Zero-shot | **0** |
| Validation ∩ Test | **0** |
| Validation ∩ Zero-shot | **0** |
| Test ∩ Zero-shot | **0** |
| Intersection des classes Seen / Unseen | **0** |

Autres contrôles :

- toutes les images ont exactement 10 descriptions ;
- chaque description est rattachée au split de son image ;
- aucune classe Seen ne manque dans Train, Validation ou Test ;
- `all_image_ids_disjoint = true`.

### 5.4 Sous-ensemble strict

Le sous-ensemble strict conserve les images de Validation (et de Test) dont
**aucune description n'a de copie exacte, avec le même label, dans Train**.
Il mesure la performance sur des textes réellement inédits.

| Split | Images strictes | Classes | Source |
|---|---:|---:|---|
| Validation | 369 | 136 | `src/phase4/config.py` |
| Test | **373** | 142 présentes | `05_final_test_evaluation/metrics.json` |

> Le nombre de classes diffère (136 vs 142) car le masque est recalculé sur chaque
> split. Ce sont deux sous-ensembles distincts, pas une incohérence.

---

## 6. Prétraitement des images

### 6.1 Format

Les tenseurs sont des `torch.uint8` au format **NCHW**, en RGB, à 128×128 :

```text
imgs_train_val_128x128.pth : (8855, 3, 128, 128)
imgs_test_128x128.pth      : (2933, 3, 128, 128)
```

Aucune image n'est copiée sur disque : les tables stockent le **nom du tenseur**
et l'**indice de ligne**. C'est un choix de sobriété mémoire et de traçabilité.

### 6.2 Normalisation

Deux jeux de statistiques existent :

| Source | Moyenne (R, G, B) | Écart-type (R, G, B) |
|---|---|---|
| **Train CUB** (calculé) | `[0,48422, 0,49268, 0,422603]` | `[0,228394, 0,223781, 0,25857]` |
| **ImageNet** (utilisé par les modèles pré-entraînés) | `[0,485, 0,456, 0,406]` | `[0,229, 0,224, 0,225]` |

Le modèle image de Phase 3 utilise **ImageNet**, car MobileNetV3-Small a été
pré-entraîné avec ces statistiques. Les statistiques CUB sont calculées et
archivées, mais ne sont pas utilisées par le modèle pré-entraîné.

Formule appliquée canal par canal :

$$
x'_{c} = \frac{x_c / 255 - \mu_c}{\sigma_c}
$$

### 6.3 Augmentation (Train uniquement)

```python
# src/transforms.py
transforms.RandomResizedCrop(
    image_size, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True
),
transforms.RandomHorizontalFlip(p=0.5),
transforms.ColorJitter(
    brightness=0.20, contrast=0.20, saturation=0.20, hue=0.02
),
transforms.ToTensor(),
transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
```

**Pourquoi cette modération ?** Les oiseaux CUB sont déjà centrés et cadrés.
Une rotation ou un recadrage agressif pourrait supprimer le bec, la tête ou le
plumage, c'est-à-dire précisément les indices discriminants. Aucune rotation
n'est appliquée pour éviter les coins noirs appris comme artefact.

### 6.4 Validation et Test

```python
transforms.Resize((128, 128), antialias=True),
transforms.ToTensor(),
transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
```

Aucune augmentation, aucun aléa. Le `Resize` est conservé pour rendre le pipeline
robuste à une autre résolution d'entrée.

### 6.5 Aperçu des transformations

![Aperçu des augmentations](../figures/eda_augmentation_preview.png)

*Figure — `data/reports/figures/eda_augmentation_preview.png`.*

---

## 7. Prétraitement du texte

### 7.1 Deux nettoyages distincts

| Fonction | Usage | Opérations |
|---|---|---|
| `clean_text` | Lecture humaine, GloVe | minuscules, retrait de `<UNKNOWN>`, ponctuation → espace, espaces compactés |
| `text_for_tfidf` | Vectorisation TF-IDF | `clean_text` + retrait des stop words anglaises + tokens d'un caractère |

Les stop words ne sont **pas** retirées pour GloVe : elles portent une partie de
la syntaxe. Elles sont retirées pour TF-IDF, où elles ajoutent du bruit.

### 7.2 TF-IDF

Le vectoriseur est ajusté **uniquement sur les 61 970 descriptions de Train**.

```python
# src/text_preprocessing.py — paramètres effectifs
TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    max_features=30_000,
    sublinear_tf=True,
)
```

| Propriété | Valeur |
|---|---:|
| Textes d'ajustement | 61 970 (Train) |
| Taille du vocabulaire | **15 073** |
| Matrice complète | 117 870 × 15 073 |
| Éléments non nuls | 1 593 341 |
| Densité | 0,0897 % |
| Lignes vides après vectorisation | **2** |

Formules :

$$
\text{tf-idf}(t,d) = \underbrace{(1 + \log \text{tf}(t,d))}_{\text{sublinear}}
\times \underbrace{\log \frac{1 + N}{1 + \text{df}(t)} + 1}_{\text{idf lissé}}
$$

Puis normalisation L2 :

$$
v_d \leftarrow \frac{v_d}{\lVert v_d \rVert_2}
$$

Chaque description produit un vecteur creux. Le vecteur **image** est la moyenne
pondérée de ses 10 descriptions, puis re-normalisé L2 :

$$
v_{\text{image}} = \frac{\sum_{j=1}^{10} w_j \, v_j}{\lVert \sum_{j=1}^{10} w_j \, v_j \rVert_2}
$$

```python
# src/text_preprocessing.py
image_matrix = (weights @ caption_matrix).tocsr()
norms = np.sqrt(np.asarray(image_matrix.multiply(image_matrix).sum(axis=1)).ravel())
image_matrix = sparse.diags(1.0 / norms) @ image_matrix
```

> **Pourquoi normaliser après la moyenne ?** Sans cela, une image avec des
> descriptions longues aurait une norme plus grande et dominerait la couche
> linéaire. La normalisation L2 met toutes les images sur la même échelle.

### 7.3 GloVe

| Propriété | Valeur |
|---|---:|
| Dimension | 50 |
| Taille du vocabulaire | 1 750 entrées (dont 4 spéciales) |
| Longueur max | 32 tokens |
| Longueur moyenne | 16,973 |
| Longueur médiane | 15 |
| Longueur p95 | 28 |
| Longueur max originale | 84 |
| Couverture à 32 tokens | **98,07 %** |
| Taux de troncature | 1,93 % (2 273 descriptions) |
| Tokens inconnus retirés | 5 961 |
| Descriptions de longueur nulle | 0 |

Les identifiants spéciaux `PAD=0`, `START=1747`, `END=1748`, `UNKNOWN=1749` sont
retirés des séquences GloVe : ils ne décrivent pas l'oiseau et fausseraient la
moyenne sémantique.

Deux représentations sont sauvegardées :

- `caption_glove_mean.npy` : moyenne par description (N descriptions × 50) ;
- `image_glove_mean.npy` : moyenne des 10 descriptions par image (N images × 50).

### 7.4 Pourquoi GloVe n'a pas été retenu

E3 (GloVe moyen + MLP) obtient **29,45 %** de F1 macro en validation, contre
**69,41 %** pour E2 (TF-IDF + MLP). Deux causes probables :

1. la moyenne d'embeddings perd l'ordre des mots et les négations ;
2. le vocabulaire GloVe fourni est petit (1 750 entrées) et non documenté.

E4 (TextCNN sur séquences) remonte à 66,43 %, sans dépasser TF-IDF.

---

## 8. Analyse exploratoire (EDA)

| Figure | Fichier | Message |
|---|---|---|
| Distribution des splits | `eda_split_distribution.png` | 70 / 15 / 15 respecté |
| Images par espèce | `eda_images_per_species.png` | 44 à 60 images par classe |
| Distribution des classes | `eda_class_distribution.png` | Classes équilibrées |
| Longueurs de descriptions | `eda_caption_lengths.png` | Médiane 14 mots, queue jusqu'à 66 |
| Exemples de 10 descriptions | `eda_examples_10_captions.png` | Variabilité intra-image |
| Mots fréquents | `eda_top_words.png` | Couleurs et parties du corps dominent |
| Descriptions répétées | `eda_repeated_captions.png` | Nombreuses répétitions génériques |
| Aperçu des augmentations | `eda_augmentation_preview.png` | Augmentation modérée |
| Statistiques image | `eda_image_statistics.png` | Luminosité et contraste homogènes |

![Distribution des splits](../figures/eda_split_distribution.png)

*Figure — distribution finale des quatre splits.*

![Mots les plus fréquents](../figures/eda_top_words.png)

*Figure — les couleurs et parties du corps dominent le vocabulaire.*

---

## 9. Ce que le code confirme, ce qui reste à vérifier

### Confirmé par le code et les artefacts

- 11 787 images et 117 870 descriptions après retrait du doublon 40339.
- Alignement image ↔ texte vérifié, ordre des tenseurs contrôlé.
- Splits disjoints, aucune classe Seen manquante.
- TF-IDF ajusté sur Train uniquement, vocabulaire de 15 073.
- GloVe 50d, longueur 32, couverture 98,07 %.
- Normalisation ImageNet pour les modèles pré-entraînés.
- Augmentation absente en Validation et Test.

### À vérifier / non documenté

| Point | Statut |
|---|---|
| Origine exacte du corpus GloVe fourni | Non documentée dans le dépôt |
| Taille des tenseurs `imgs_test_128/256` | Non recopiée ici, présente dans `audit_summary.json` |
| Validation formelle de la Phase 2 | Aucun procès-verbal ; validation implicite par usage aval |
| Reproductibilité du split sur une autre version de scikit-learn | Non garantie (pas de version verrouillée) |
| Les 2 lignes TF-IDF vides | Identifiées, non corrigées ; impact négligeable mais non quantifié |

---

## 10. Formules récapitulatives

**Normalisation image :**

$$
x' = \frac{x/255 - \mu}{\sigma}
$$

**TF-IDF sublinéaire :**

$$
w(t,d) = (1 + \log \text{tf}(t,d)) \cdot \left(\log\frac{1+N}{1+\text{df}(t)} + 1\right)
$$

**Similarité cosinus (réutilisée en Phase 5) :**

$$
\cos(u,v) = \frac{u \cdot v}{\lVert u \rVert_2 \, \lVert v \rVert_2}
$$

**Moyenne GloVe d'une description :**

$$
e_{\text{desc}} = \frac{1}{L} \sum_{k=1}^{L} e_{t_k}
\quad \text{(hors PAD/START/END/UNKNOWN)}
$$
