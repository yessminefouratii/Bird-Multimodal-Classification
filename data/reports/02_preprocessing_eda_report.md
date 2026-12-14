# Rapport de prétraitement et d'analyse exploratoire — Phase 2

**Projet :** Classification multimodale des espèces d'oiseaux (images + descriptions)  
**Date :** 2026-12-05T18:16:16+00:00  
**Seed :** `42`  
**Statut :** dataset préparé, **aucun entraînement lancé**.

---

## 1. Résumé exécutif

Le dataset final est construit et contrôlé :

- **11 787 images** utilisées (11 788 images brutes moins le doublon 40339),
  dont **8 854 images / 150 classes** pour le split supervisé
  et **2 933 images / 50 classes** conservées en holdout zero-shot.
- **117 870 descriptions** (10 par image), décodées depuis `metadata.pth`.
- Split interne **70 / 15 / 15** stratifié par image : **6 197 / 1 328 / 1 329** images.
- **Aucune fuite d'identifiant** : les quatre sous-ensembles sont disjoints, chaque description suit son image, et aucun doublon exact d'image n'est présent entre les splits.
- Les représentations **TF-IDF** (vocabulaire appris sur le train uniquement) et **GloVe** (séquences de 32 tokens) sont prêtes pour la Phase 3.
- **Aucun modèle n'a été entraîné** pendant cette phase.

---

## 2. Décisions validées

| Décision | Choix appliqué |
|---|---|
| Périmètre supervisé | 150 classes du pool officiel `train_val` |
| Split interne | 70 % train / 15 % validation / 15 % test, stratifié par image |
| Holdout | 50 classes officielles `test`, conservées séparément pour le zero-shot |
| Résolution | 128×128 RGB |
| Texte | 10 descriptions complètes par image, décodées depuis `metadata.pth` |
| Doublon | 40339 retiré ; 40195 conservé |
| Reproductibilité | seed globale `42` |

Le split est réalisé **au niveau image**, jamais au niveau description : les 10 descriptions d'une image restent toujours ensemble.

---

## 3. Dataset final

### 3.1 Table `dataset_images.csv`

Une ligne par image. Les images ne sont **pas copiées** : `tensor_file` et `tensor_index` pointent vers les tenseurs 128×128 d'origine.

| Colonne | Rôle |
|---|---|
| `image_id` | identifiant externe CUB, clé d'association |
| `image_index_full` | indice dans `imgs_128x128.pth` |
| `tensor_file` | tenseur source (`imgs_train_val_128x128.pth` ou `imgs_test_128x128.pth`) |
| `tensor_index` | indice de l'image dans ce tenseur |
| `image_ref` | référence lisible `fichier#indice` |
| `species_id` | identifiant CUB de l'espèce (0–199) |
| `species_name` | nom de l'espèce |
| `label` | label 0–149 pour le pool supervisé, -1 pour le zero-shot |
| `pool` | `train_val` ou `zero_shot` |
| `n_captions` | nombre de descriptions (10) |
| `n_unique_captions` | nombre de descriptions distinctes pour cette image |
| `duplicate_group` / `duplicate_role` | traçabilité du doublon 40195/40339 |
| `split` | `train`, `val`, `test` ou `zero_shot` |
| `image_row` | indice de ligne dans les matrices image |

### 3.2 Table `dataset_captions.csv`

Une ligne par description, avec trois versions du texte.

| Colonne | Rôle |
|---|---|
| `caption_id` | identifiant `image_id_index` |
| `image_id`, `image_row` | lien vers l'image et sa ligne |
| `caption_index` | position 0–9 de la description |
| `description_original` | texte décodé complet, ponctuation d'origine |
| `description_clean` | minuscules, ponctuation retirée, `<UNKNOWN>` supprimé |
| `description_tfidf` | version sans stop words pour TF-IDF |
| `n_words`, `n_chars` | longueurs |
| `has_unknown` | présence du token `<UNKNOWN>` |
| `split` | split de l'image (jamais différent de celui de l'image) |

### 3.3 Exemples de lignes

**Images :**

| image_id | image_ref | espèce | label | split |
|---|---|---|---|---|
| 17057 | `imgs_train_val_128x128.pth#445` | Cardinal | 10 | train |
| 61521 | `imgs_train_val_128x128.pth#2480` | Blue_Jay | 51 | val |
| 137699 | `imgs_train_val_128x128.pth#4974` | Scarlet_Tanager | 99 | test |

**Descriptions :**

| caption_id | image_id | espèce | split | description_original |
|---|---|---|---|---|
| `17057_0` | 17057 | Cardinal | train | a small red and black bird with a relatively small head and a large… |
| `61521_0` | 61521 | Blue_Jay | val | a blue bird with a white neck , blue wings , and a short pointed… |
| `137699_0` | 137699 | Scarlet_Tanager | test | this bird has black wings while the rest of its body is bright red . |

---

## 4. Splits et volumétrie

### 4.1 Dimensions

| Sous-ensemble | Images | Descriptions | Classes | Part |
|---|---|---|---|---|
| Train | 6 197 | 61 970 | 150 | 70 % |
| Validation | 1 328 | 13 280 | 150 | 15 % |
| Test interne | 1 329 | 13 290 | 150 | 15 % |
| Zero-shot (holdout) | 2 933 | 29 330 | 50 | — |
| **Total** | 11 787 | 117 870 | 200 | — |

Le pool supervisé contient **8 854 images** et **88 540 descriptions**. Le holdout zero-shot contient **2 933 images** et **29 330 descriptions**.

### 4.2 Équilibre par classe

| Split | Images par classe (min–max) | Moyenne | Médiane |
|---|---|---|---|
| Train | 31 – 42 | 41,31 | 42,00 |
| Validation | 7 – 9 | 8,85 | 9,00 |
| Test interne | 6 – 9 | 8,86 | 9,00 |

Les 150 classes sont représentées dans les trois sous-ensembles. Les proportions par classe restent proches de 70/15/15, avec de petites variations dues aux effectifs de 44 à 60 images par classe.

### 4.3 Doublon exact

Le doublon `img_id` **40339** (identique à **40195** en 64, 128 et 256, même classe `Pigeon_Guillemot`) a été retiré du dataset supervisé. La ligne est conservée dans `data/processed/splits/dropped_duplicates.csv` pour traçabilité. L'image 40195 reste dans le split `test interne`.

---

## 5. Contrôles d'intégrité et anti-fuite

| Contrôle | Résultat | Détail |
|---|---|---|
| Identifiants d'images disjoints entre les 4 sous-ensembles | ✅ | 6 paires testées, toutes à 0 |
| Chaque description est dans le split de son image | ✅ | vérification ligne à ligne |
| Chaque image possède exactement 10 descriptions | ✅ | 11 787 images contrôlées |
| Les 150 classes sont présentes dans train, val et test | ✅ | 0 classe manquante |
| Aucune espèce commune entre train_val et zero_shot | ✅ | 0 espèce(s) en commun |
| Aucun doublon exact d'image entre les splits | ✅ | 0 groupe(s) inter-split |
| Doublon 40195 / 40339 traité | ✅ | 40339 retiré, 40195 conservé |
| Descriptions identiques entre plusieurs splits | ℹ️ | 2 413 textes génériques (2,50 %) — pas une fuite d'image |

### 5.1 Doublons d'images

- Groupes de doublons exacts après retrait : **0**.
- Groupes inter-splits : **0**.
- L'empreinte est calculée sur les octets des images 128×128 ; elle est donc indépendante des métadonnées.

### 5.2 Répétition des descriptions

- **96 706 descriptions uniques** dans l'ensemble des 200 espèces.
- **2 762** apparaissent dans plus d'une espèce.
- **2 413** apparaissent dans plus d'un split.
- La description présente dans le plus grand nombre d'espèces concerne **124 espèces** (**579 occurrences** sur **579 images**) : « this bird has a speckled belly and breast with a short pointy bill . ».
- La description la plus fréquente apparaît **1 149 fois** sur **970 images** (**108 espèces**) : « this bird has wings that are brown and has a white belly ».

Sur le seul pool supervisé (150 classes), la description la plus partagée concerne **93 espèces** (**454 occurrences**) et la plus fréquente apparaît **862 fois** sur **732 images** (**76 espèces**) ; **1 965** descriptions y sont partagées entre plusieurs espèces.

> **Cohérence avec la Phase 1 :** le rapport d'audit annonçait « 970 fois » pour la description `this bird has wings that are brown and has a white belly`. Ce chiffre comptait les **images** (970) ; ici on distingue **1 149 occurrences** (des images peuvent répéter la même description) sur **970 images**, ce qui est cohérent.

Ces répétitions sont **du bruit textuel générique**, pas une fuite d'image : deux descriptions identiques dans deux splits ne correspondent pas à la même image. Elles limitent la performance d'un modèle texte seul ; c'est une limite à discuter dans le rapport final.

---

## 6. Prétraitement des images

### 6.1 Contrôles

| Contrôle | Résultat |
|---|---|
| Images contrôlées | 11 787 |
| Références invalides | 0 |
| Formes incorrectes | 0 |
| Types incorrects | 0 |
| Valeurs hors 0–255 | 0 |
| Images quasi constantes | 0 |
| Images entièrement noires / blanches | 0 / 0 |
| Luminosité moyenne (0–1) | 0,4703 |
| Contraste moyen (0–1) | 0,1981 |

Aucune image corrompue ou invalide n'a été détectée.

### 6.2 Normalisation

Statistiques calculées **sur le train uniquement** :

| Canal | Moyenne (train) | Écart-type (train) | Moyenne ImageNet | Écart-type ImageNet |
|---|---|---|---|---|
| R | 0,4842 | 0,2284 | 0,485 | 0,229 |
| G | 0,4927 | 0,2238 | 0,456 | 0,224 |
| B | 0,4226 | 0,2586 | 0,406 | 0,225 |

Les transformations par défaut utilisent ImageNet, afin de rester compatibles avec les modèles pré-entraînés. Les statistiques du train sont fournies pour un entraînement from scratch.

### 6.3 Augmentation

- **Train uniquement** : `RandomResizedCrop(128, scale=(0.75, 1.0))`, flip horizontal, `ColorJitter` léger, puis normalisation.
- **Validation / test** : redimensionnement déterministe à 128×128, puis normalisation. Aucune augmentation.
- La configuration exacte est sauvegardée dans `data/processed/images/transform_config.json`.

![Aperçu des transformations](figures/eda_augmentation_preview.png)

**Interprétation :** les augmentations restent modérées pour ne pas supprimer les indices fins (bec, tête, motifs du plumage). La version validation/test est strictement déterministe, ce qui garantit une évaluation reproductible.

---

## 7. Prétraitement du texte

### 7.1 Décodage et nettoyage

- **117 870 descriptions** décodées depuis `metadata.pth` → `img_id_to_encoded_caps`.
- **5 133 descriptions** contiennent au moins un token `<UNKNOWN>`.
- **0 descriptions** deviennent vides après nettoyage.
- **1 182 images** ont moins de 10 descriptions distinctes (minimum **7**) : des doublons internes existent, mais restent dans le même split.
- Trois versions sont conservées : `description_original`, `description_clean`, `description_tfidf`.

Le nettoyage ne supprime ni les couleurs, ni les parties du corps, ni les verbes descriptifs. Seuls la ponctuation, les majuscules, `<UNKNOWN>` et les stop words (pour TF-IDF) sont retirés.

### 7.2 TF-IDF

Le vectoriseur est ajusté **uniquement sur les 61 970 descriptions du split train**. Validation, test et zero-shot sont seulement transformés.

| Paramètre / statistique | Valeur |
|---|---|
| N-grammes | 1–2 |
| `min_df` / `max_df` | 2 / 0,95 |
| `max_features` | 30 000 |
| `sublinear_tf` | oui |
| Taille du vocabulaire | 15 073 |
| Matrice descriptions | 117 870 × 15 073 |
| Valeurs non nulles | 1 593 341 |
| Densité | 0,090 % |
| Descriptions à vecteur nul | 2 |

**Termes de poids moyen les plus élevés :**

| Terme | TF-IDF moyen |
|---|---|
| `black` | 0,0579 |
| `white` | 0,0533 |
| `brown` | 0,0428 |
| `wings` | 0,0405 |
| `belly` | 0,0402 |
| `beak` | 0,0386 |
| `yellow` | 0,0350 |
| `small` | 0,0328 |
| `bird wings` | 0,0304 |
| `long` | 0,0280 |
| `grey` | 0,0270 |
| `crown` | 0,0254 |

La matrice image est obtenue en moyennant les 10 vecteurs TF-IDF de chaque image, puis en normalisant en L2. Elle est sauvegardée pour la baseline texte au niveau image.

Deux descriptions ne contiennent que des stop words et produisent donc un vecteur nul ; elles restent dans le dataset mais devront être ignorées par un entraînement purement textuel.

### 7.3 GloVe

- Matrice **(1750, 50)**, alignée sur le vocabulaire.
- Séquences tronquées à **32 tokens**, complétées par `<PAD>` (id 0).
- Couverture : **98,07 %** des descriptions tiennent dans 32 tokens.
- Descriptions tronquées : **2 273** (1,93 %).
- Tokens `<UNKNOWN>` retirés : **5 961**.
- Longueur moyenne : **16,97** tokens ; médiane : **15** ; maximum original : **84**.

Les moyennes d'embeddings par description et par image sont également sauvegardées. Les tokens spéciaux START/END/PAD/UNKNOWN ne participent pas aux moyennes.

---

## 8. Analyse exploratoire

### 8.1 Répartition des splits

![Répartition des splits](figures/eda_split_distribution.png)

**Interprétation :** le pool supervisé est majoritairement dans le train (69,99 %), avec environ 15 % pour la validation et 15 % pour le test interne. Le holdout zero-shot est volontairement séparé : il ne participe à aucun apprentissage.

### 8.2 Nombre d'images par espèce

![Images par espèce](figures/eda_images_per_species.png)

**Interprétation :** les 150 classes supervisées contiennent entre **44** et **60** images, avec une moyenne de **59,03**. Le dataset est raisonnablement équilibré : aucune classe n'est absente et l'écart maximal reste modéré. La stratification doit donc bien fonctionner.

### 8.3 Répartition des classes entre splits

![Répartition des classes](figures/eda_class_distribution.png)

**Interprétation :** chaque classe contribue aux trois sous-ensembles. Les pourcentages par classe restent proches des cibles 70/15/15 ; les écarts visibles viennent des petits effectifs (44 à 60 images par classe) et de l'arrondi du split. Aucune classe n'est concentrée dans un seul split.

### 8.4 Distribution des longueurs de description

![Longueurs des descriptions](figures/eda_caption_lengths.png)

**Interprétation :** après nettoyage (ponctuation retirée), les descriptions font en moyenne **15,25 mots** (médiane **14**, maximum **66**). Les longueurs varient fortement d'une description à l'autre, y compris pour une même image : la position 1 n'est pas plus longue que la position 10. La tokenisation GloVe (section 7.3) donne une longueur moyenne de **16,97 tokens**, car elle traite différemment les apostrophes et les tokens inconnus. La longueur GloVe de 32 tokens couvre **98,07 %** des cas ; les descriptions plus longues sont tronquées.

### 8.5 Exemples d'images avec leurs 10 descriptions

![Exemples avec 10 descriptions](figures/eda_examples_10_captions.png)

**Interprétation :** chaque image est bien associée à 10 descriptions plausibles ; certaines images ont quelques doublons internes (voir section 7.1), mais toutes leurs descriptions restent dans le même split. Les descriptions décrivent surtout des couleurs, des parties du corps et la taille ; elles ne nomment pas toujours l'espèce, ce qui est attendu pour ce dataset. Le contrôle visuel confirme que l'association image ↔ texte est cohérente.

### 8.6 Fréquence des mots

![Fréquence des mots](figures/eda_top_words.png)

**Interprétation :** les mots les plus fréquents sont des mots-outils (`the`, `a`, `and`, `with`), ce qui justifie leur retrait pour TF-IDF. Les mots de contenu dominants décrivent des couleurs (`black`, `white`, `brown`, `red`, `yellow`) et des parties du corps (`wings`, `head`, `belly`, `tail`, `beak`). Ce vocabulaire est cohérent avec la tâche, mais il est peu discriminant entre espèces proches.

### 8.7 Descriptions répétées entre espèces

![Descriptions répétées](figures/eda_repeated_captions.png)

**Interprétation :** **2 762** descriptions apparaissent dans plusieurs espèces. La description la plus partagée couvre **124 espèces** (579 occurrences sur 579 images) ; la plus fréquente apparaît **1 149 fois** sur **970 images** (108 espèces). C'est une limite intrinsèque du texte : une description générique peut décrire de nombreuses espèces. Le modèle multimodal devra s'appuyer sur l'image pour lever cette ambiguïté.

**Exemples :**

| Description | Occurrences | Espèces | Splits |
|---|---|---|---|
| this bird has a speckled belly and breast with a short pointy bill . | 579 | 124 | 4 |
| this bird has wings that are black and has a white belly | 848 | 119 | 4 |
| this bird has wings that are brown and has a white belly | 1 149 | 108 | 4 |
| this bird has wings that are grey and has a white belly | 506 | 90 | 4 |
| this bird is brown with white and has a very short beak . | 471 | 80 | 4 |
| this bird is brown with white and has a long , pointy beak . | 336 | 75 | 4 |

### 8.8 Aperçu de l'augmentation

![Aperçu de l'augmentation](figures/eda_augmentation_preview.png)

**Interprétation :** les transformations produisent des variantes plausibles (cadrage, orientation horizontale, couleurs) tout en conservant l'oiseau. La version validation/test reste identique à l'image d'origine. L'augmentation n'est jamais appliquée hors du train.

### 8.9 Statistiques photométriques

![Statistiques photométriques](figures/eda_image_statistics.png)

**Interprétation :** la luminosité moyenne est de **0,470** et le contraste moyen de **0,198**. Les distributions sont larges, sans image constante : le dataset contient des images sombres et claires, ce qui justifie une normalisation et une augmentation photométrique légère.

---

## 9. Problèmes rencontrés et limites

| Problème | Traitement / limite |
|---|---|
| Split officiel disjoint par classe | Les 50 classes `test` sont un holdout zero-shot, pas un test fermé. Le test interne est construit dans les 150 classes `train_val`. |
| Doublon exact 40195 / 40339 | 40339 retiré ; 40195 conservé. |
| Descriptions génériques et répétées | Quantifiées ; elles limitent le texte seul. La fusion multimodale est justifiée. |
| Résolution 128×128 | Compromis CPU ; les détails fins (bec, plumage) peuvent être perdus. Une version 256×256 pourra être testée en Phase 3 si les ressources le permettent. |
| 10 descriptions par image | Conservées ensemble dans le même split ; la matrice image moyenne les 10 vecteurs. |
| TF-IDF | Appris sur le train uniquement ; aucun vocabulaire de validation/test n'est utilisé. |

---

## 10. Fichiers créés

| Catégorie | Fichier |
|---|---|
| Table images (CSV) | `data/processed/dataset_images.csv` |
| Table images (Parquet) | `data/processed/dataset_images.parquet` |
| Table descriptions | `data/processed/dataset_captions.csv` |
| Table descriptions (Parquet) | `data/processed/dataset_captions.parquet` |
| Compteurs par classe | `data/processed/splits/split_counts_by_class.csv` |
| Doublon retiré | `data/processed/splits/dropped_duplicates.csv` |
| Mapping des labels | `data/processed/metadata/class_mapping.csv` |
| Encodeur de labels | `data/processed/metadata/label_encoder.json` |
| Configuration Phase 2 | `data/processed/metadata/preprocessing_config.json` |
| Configuration images | `data/processed/images/transform_config.json` |
| Statistiques de normalisation | `data/processed/images/normalization_stats.json` |
| Validation images | `data/processed/images/image_validation.json` |
| Séquences GloVe | `data/processed/text/caption_token_ids.npy` |
| Longueurs GloVe (après troncature) | `data/processed/text/caption_lengths.npy` |
| Longueurs GloVe (originales) | `data/processed/text/caption_lengths_original.npy` |
| Embeddings GloVe | `data/processed/text/glove_embeddings.npy` |
| Moyennes GloVe par description | `data/processed/text/caption_glove_mean.npy` |
| Moyennes GloVe par image | `data/processed/text/image_glove_mean.npy` |
| Vocabulaire GloVe | `data/processed/text/glove_vocabulary.json` |
| Configuration GloVe | `data/processed/text/glove_config.json` |
| Vectoriseur TF-IDF | `data/processed/text/caption_tfidf_vectorizer.joblib` |
| Matrice TF-IDF descriptions | `data/processed/text/caption_tfidf_matrix.npz` |
| Matrice TF-IDF images | `data/processed/text/image_tfidf_matrix.npz` |
| Configuration TF-IDF | `data/processed/text/tfidf_config.json` |
| Descriptions répétées | `data/reports/repeated_captions.csv` |
| Résumé JSON | `data/reports/preprocessing_summary.json` |
| Rapport Phase 2 | `data/reports/02_preprocessing_eda_report.md` |
| Splits images (4) | `data/processed/splits/{train,val,test,zero_shot}_images.csv` |
| Splits descriptions (4) | `data/processed/splits/{train,val,test,zero_shot}_captions.csv` |
| Index NumPy des splits | `data/processed/splits/{train,val,test,zero_shot}_{image_ids,image_rows,caption_rows}.npy` |
| Matrices TF-IDF par split | `data/processed/text/{caption,image}_tfidf_{train,val,test,zero_shot}.npz` |
| Statistiques photométriques | `data/processed/images/image_{brightness,contrast}.npy` |
| Figure EDA | `data/reports/figures/eda_split_distribution.png` |
| Figure EDA | `data/reports/figures/eda_images_per_species.png` |
| Figure EDA | `data/reports/figures/eda_class_distribution.png` |
| Figure EDA | `data/reports/figures/eda_caption_lengths.png` |
| Figure EDA | `data/reports/figures/eda_examples_10_captions.png` |
| Figure EDA | `data/reports/figures/eda_top_words.png` |
| Figure EDA | `data/reports/figures/eda_repeated_captions.png` |
| Figure EDA | `data/reports/figures/eda_augmentation_preview.png` |
| Figure EDA | `data/reports/figures/eda_image_statistics.png` |

Les données brutes n'ont **pas** été modifiées : tous les fichiers ci-dessus sont des sorties nouvelles dans `data/processed/` ou `data/reports/`.

---

## 11. Reproductibilité

- Seed globale : **42**.
- Split : `sklearn.model_selection.train_test_split` stratifié sur `label`, au niveau image.
- Versions : Python 3.11.0, PyTorch 2.15.0+cpu, scikit-learn 1.9.1, NumPy 2.4.6, pandas 3.1.1, SciPy 1.17.1.
- Configuration complète : `data/processed/metadata/preprocessing_config.json`.
- Commande : `python src/preprocess.py`.

Pour relancer la génération complète :

```powershell
cd bird_multimodal_project
python src/preprocess.py
```

---

## 12. Prochaine étape

La Phase 2 s'arrête ici : **aucun modèle n'a été entraîné**. Après validation, la Phase 3 pourra comparer :

1. une baseline image (features ou petit CNN) ;
2. une baseline texte (TF-IDF + classifieur linéaire, puis GloVe) ;
3. un modèle multimodal avec fusion réelle des deux représentations.

Les matrices, splits et tables sont prêts pour cette comparaison.
