# Rapport d'audit du dataset — Phase 1

**Projet :** Classification multimodale des espèces d'oiseaux (images + descriptions)  
**Date :** 2026-12-05T17:24:34+00:00  
**Dossier brut :** `C:\Users\21624\Downloads\projetmultimodal\archive (2)`  
**Statut :** audit terminé, aucun entraînement lancé.

---

## 1. Résumé exécutif

Le dataset est **bien multimodal** et les associations sont **vérifiées, pas supposées** :

- **11 788 images** RGB, réparties en **200 espèces**.
- **117 880 descriptions** complètes, soit **10 descriptions par image**.
- **Aucune image sans description** : 0 image(s) manquante(s).
- **Association exacte** via `img_id` : les 11 788 identifiants sont uniques et couvrent toutes les images.
- **Ordre des tenseurs vérifié exhaustivement** en 64×64 et 128×128 ; vérifié par échantillons en 256×256.
- **Le fichier `.txt` est aligné ligne à ligne avec `img_ids`**, mais il ne contient **qu'une description par image** et il est **tronqué à 20 tokens**.
- **Le split officiel est disjoint par classe** : 150 classes `train_val` (8 855 images) et 50 classes `test` (2 933 images), sans recouvrement.
- **Un doublon exact d'image** a été détecté : deux `img_id` différents partagent exactement les mêmes pixels aux trois résolutions.

**Conséquence importante :** les 50 classes du `test` officiel sont des classes **jamais vues** par un classifieur fermé entraîné sur les 150 classes `train_val`. Pour comparer proprement image / texte / multimodal, il faut créer un split 70/15/15 **à l'intérieur des 150 classes `train_val`** (recommandation A), ou choisir de fusionner les 200 classes et de refaire un split (option B). Ce choix doit être validé avant la Phase 2.

---

## 2. Inventaire des fichiers

| Fichier | Taille | Type / forme | Rôle |
|---|---:|---|---|
| `metadata.pth` | 5.53 Mo | pth | Métadonnées : identifiants, classes, splits, vocabulaire, 10 captions/image |
| `glove_relevant_embeddings.pth` | 0.35 Mo | pth | Embeddings GloVe 50d alignés sur les 1 750 entrées du vocabulaire |
| `cub_200_2011_all_caps.txt` | 0.63 Mo | txt | 11 788 lignes tokenisées (20 tokens, 1 caption/image, tronquée) |
| `imgs_64x64.pth` | 144.85 Mo | pth — 11788 × 3 × 64 × 64 | Toutes les images 64x64 (11 788) |
| `imgs_128x128.pth` | 579.40 Mo | pth — 11788 × 3 × 128 × 128 | Toutes les images 128x128 (11 788) |
| `imgs_train_val_64x64.pth` | 108.81 Mo | pth — 8855 × 3 × 64 × 64 | Images train_val 64x64 (8 855) |
| `imgs_train_val_128x128.pth` | 435.24 Mo | pth — 8855 × 3 × 128 × 128 | Images train_val 128x128 (8 855) |
| `imgs_train_val_256x256.pth` | 1740.96 Mo | pth — 8855 × 3 × 256 × 256 | Images train_val 256x256 (8 855) |
| `imgs_test_64x64.pth` | 36.04 Mo | pth — 2933 × 3 × 64 × 64 | Images test 64x64 (2 933) |
| `imgs_test_128x128.pth` | 144.16 Mo | pth — 2933 × 3 × 128 × 128 | Images test 128x128 (2 933) |
| `imgs_test_256x256.pth` | 576.65 Mo | pth — 2933 × 3 × 256 × 256 | Images test 256x256 (2 933) |
| `cub_200_2011_64x64_for_fid_10k/` | 83.45 Mo | dossier PNG | 10000 images 64x64 non étiquetées (probable référence FID) |

**Total de l'archive :** environ **3.86 Go** (hors fichiers temporaires). Les fichiers bruts n'ont pas été déplacés ni modifiés.

### 2.1 Tenseurs d'images

| Fichier | Forme | Type | Valeurs | Moyenne (échantillon) |
|---|---|---|---:|---:|
| `imgs_64x64.pth` | (11788, 3, 64, 64) | torch.uint8 | 0–255 | 120.5 |
| `imgs_train_val_64x64.pth` | (8855, 3, 64, 64) | torch.uint8 | 0–255 | 121.1 |
| `imgs_test_64x64.pth` | (2933, 3, 64, 64) | torch.uint8 | 0–255 | 123.2 |
| `imgs_128x128.pth` | (11788, 3, 128, 128) | torch.uint8 | 0–255 | 120.5 |
| `imgs_train_val_128x128.pth` | (8855, 3, 128, 128) | torch.uint8 | 0–255 | 121.1 |
| `imgs_test_128x128.pth` | (2933, 3, 128, 128) | torch.uint8 | 0–255 | 123.2 |
| `imgs_train_val_256x256.pth` | (8855, 3, 256, 256) | torch.uint8 | 0–255 | 121.1 |
| `imgs_test_256x256.pth` | (2933, 3, 256, 256) | torch.uint8 | 0–255 | 123.2 |

Les images sont en **RGB**, en `uint8` de 0 à 255, déjà redimensionnées en carré. Il n'y a **pas de tenseur 256×256 complet** : les versions 256 sont séparées en `train_val` et `test`.

---

## 3. Structure, classes et splits

| Split officiel | Images | Classes | Rôle |
|---|---:|---:|---|
| `train_val` | 8 855 | 150 | Pool d'entraînement / validation / test interne |
| `test` | 2 933 | 50 | Classes inconnues (holdout officiel) |
| **Total** | **11 788** | **200** | 200 espèces |

- Recouvrement d'images entre `train_val` et `test` : **0**.
- Recouvrement de classes entre `train_val` et `test` : **0**.
- L'union des deux splits reconstruit bien les 11 788 images : **True**.
- Toutes les classes sont connues dans `class_id_to_class_name` : **True**.
- Toutes les images ont une classe dans `img_id_to_class_id` : **True**.

### 3.1 Répartition des images par classe

| Split | Min | Max | Moyenne | Médiane | Ratio max/min |
|---|---:|---:|---:|---:|---:|
| `train_val` (150 classes) | 44 | 60 | 59.03 | 60 | 1.36 |
| `test` (50 classes) | 41 | 60 | 58.66 | 60 | — |

Le déséquilibre est **faible** (rapport 1,36 au maximum) : aucune classe n'a moins de 41 images. Une stratification simple suffira ; des poids de classes restent une sécurité.

![Répartition des images par classe](figures/audit_images_per_class.png)

![Répartition officielle des splits](figures/audit_split.png)

### 3.2 Conséquence du split officiel

Le split officiel **ne peut pas** servir directement de test pour un classifieur fermé à 150 sorties :

- Les 50 classes `test` ne sont pas dans les labels d'entraînement.
- Un modèle entraîné sur 150 classes ne peut pas prédire une 151ᵉ classe.
- Utiliser les images `test` dans l'entraînement détruirait le holdout officiel.

**Deux options rigoureuses :**

| Option | Principe | Avantages | Inconvénients |
|---|---|---|---|
| **A (recommandée)** | Garder les 150 classes `train_val`, faire un split stratifié 70/15/15 **par image** à l'intérieur de ce pool. Garder les 50 classes `test` comme holdout « classes inconnues » pour une extension zero-shot. | Respecte le split officiel ; test interne propre ; 150 classes déjà ambitieuses ; possibilité de zero-shot en bonus. | On n'utilise pas les 2 933 images `test` pour la classification fermée. |
| **B** | Fusionner les 200 classes, puis refaire un split stratifié 70/15/15 sur les 11 788 images. | Utilise toutes les images ; 200 classes. | On perd le holdout officiel ; les résultats ne sont plus comparables au split fourni ; tâche plus difficile. |

**Recommandation : option A.** Le projet demande une comparaison image / texte / multimodal, pas un benchmark zero-shot. 150 classes et 8 855 images suffisent largement, et le holdout de 50 classes reste disponible pour une expérience bonus.

---

## 4. Encodage des descriptions

### 4.1 Pourquoi des nombres ?

Le fichier `cub_200_2011_all_caps.txt` ne contient pas du texte brut : il contient des **identifiants de tokens**. Chaque nombre est l'indice d'un mot dans le vocabulaire du dataset. C'est un format classique pour les modèles NLP : les phrases sont déjà tokenisées et encodées en entiers.

Le vocabulaire se trouve dans **`metadata.pth`**, aux clés :

- `word_id_to_word` : liste de 1 750 mots, index → mot ;
- `word_to_word_id` : dictionnaire inverse mot → index.

Les deux sont cohérents. Aucun dictionnaire n'a été inventé.

### 4.2 Tokens spéciaux

| ID | Token | Rôle |
|---:|---|---|
| 0 | `<PAD>` | Remplissage pour une longueur fixe |
| 1747 | `<START>` | Début de séquence (présent dans le vocabulaire, non utilisé dans les captions) |
| 1748 | `<END>` | Fin de séquence (idem) |
| 1749 | `<UNKNOWN>` | Mot hors vocabulaire |

Le vocabulaire contient **1746 mots réels** + 4 tokens spéciaux = **1750 entrées**.

### 4.3 Les zéros en fin de ligne

Les `0` ne sont **pas** des mots inconnus : c'est le token **`<PAD>`**. Les lignes du `.txt` sont toutes de longueur fixe **20**. Exemple :

```text
14 4 15 6 16 17 18 19 18 9 20 12 0 0 0 0 0 0 0 0
```

se décode en :

```text
the bird has a very thick , curved , and beige beak
```

puis 8 fois `<PAD>`. Le mot inconnu serait `1749`, pas `0`.

![Exemple de padding](figures/audit_pad_example.png)

### 4.4 Le fichier `.txt` est incomplet

- **11 788 lignes** = une ligne par image, dans l'ordre de `img_ids`.
- **9 410 lignes** sont une caption **exacte** d'une des 10 captions de l'image.
- **2 378 lignes** sont un **préfixe tronqué** d'une caption plus longue de la même image.
- **0 ligne(s) inexpliquée(s)** : l'association est donc vérifiée à **100.0 %**.

Environ **20.17 %** des lignes sont tronquées à 20 tokens. La version complète est dans `metadata.pth` → `img_id_to_encoded_caps`, avec des captions de **1 à 86 tokens** (moyenne **17.02**, médiane **15.0**). **24 208 captions sur 117 880 (20.54 %)** dépassent 20 tokens.

**Conclusion :** pour le modèle texte, il faut utiliser **`metadata.pth`**, pas seulement le `.txt`. Le `.txt` peut servir de format de secours ou de baseline « une caption courte par image », mais il jette de l'information.

### 4.5 Qualité des descriptions

Les descriptions sont des légendes **crowd-sourcées**, pas des définitions scientifiques. Elles sont parfois génériques ou imprécises :

- **3 258 captions** apparaissent dans plus d'une image.
- **2 762 captions** apparaissent dans plus d'une classe.
- **1 544 captions** apparaissent à la fois dans `train_val` et `test`.
- La caption la plus fréquente apparaît **970 fois** et couvre **108 classes** : « this bird has wings that are brown and has a white belly ».

Exemples de captions très partagées :

| Caption | Occurrences | Classes couvertes |
|---|---:|---:|
| this bird has wings that are brown and has a white belly | 970 | 108 |
| this bird has wings that are black and has a white belly | 716 | 119 |
| this bird has a speckled belly and breast with a short pointy bill . | 579 | 124 |
| this bird has wings that are grey and has a white belly | 434 | 90 |
| this bird is brown with white and has a very short beak . | 417 | 80 |

Cela n'invalide **pas** l'association : ces captions appartiennent bien aux images, mais elles sont **peu discriminantes**. C'est une limite intrinsèque de la modalité texte, à expliquer dans le rapport final. Le modèle multimodal pourra compenser par l'image.

Taux de tokens `<UNKNOWN>` : **0.3 %** (5 961 / 2 006 693). Les descriptions restent donc largement exploitables.

![Longueur des descriptions](figures/audit_caption_lengths.png)

---

## 5. Association images ↔ descriptions

### 5.1 Preuves d'association

| Vérification | Résultat |
|---|---|
| Nombre d'images | 11 788 |
| Nombre de descriptions complètes | 117 880 |
| Descriptions par image | 10 (0 image avec un nombre de captions différent de 10) |
| Images sans description | 0 |
| `img_id` uniques | 11 788 / 11 788 |
| Clé d'association | `img_id` (commun aux images, classes et captions) |
| Ordre `imgs_64x64` ↔ `img_ids` | ✅ vérifié exhaustivement |
| Ordre `imgs_128x128` ↔ `img_ids` | ✅ vérifié exhaustivement |
| Ordre 256×256 | ✅ vérifié par échantillons |
| Ligne `i` du `.txt` ↔ `img_ids[i]` | ✅ 100.0 % (exact ou préfixe tronqué) |
| Associations aléatoires | ❌ aucune |

**Mécanisme exact :**

1. `metadata.pth` fournit `img_ids`, la liste ordonnée des identifiants.
2. `imgs_64x64.pth` et `imgs_128x128.pth` sont ordonnés **exactement** selon `img_ids` (vérifié image par image).
3. `imgs_train_val_*` et `imgs_test_*` sont ordonnés selon `train_val_img_ids` et `test_img_ids` (vérifié exhaustivement en 64 et 128).
4. `img_id_to_encoded_caps[img_id]` donne les 10 descriptions de cette image.
5. `img_id_to_class_id[img_id]` donne l'espèce.
6. Le `.txt`, ligne `i`, correspond à `img_ids[i]` (vérifié).

Il n'y a donc **aucune correspondance aléatoire** et **aucun appariement par position approximatif** : tout passe par `img_id` et par des listes d'index explicites.

### 5.2 Exemples concrets

| `img_id` | Classe | Espèce | Première description décodée |
|---:|---:|---|---|
| 17057 | 16 | Cardinal | a small red and black bird with a relatively small head and a large beak . |
| 31876 | 46 | American_Goldfinch | a small bright yellow bird with a black crown and wings . |
| 61463 | 72 | Blue_Jay | the bird is blue with a white belly and black markings on the face . |
| 137602 | 138 | Scarlet_Tanager | this bird is red breasted and is red in color from head to rump with black wings and a black tail . |

![Exemples d'espèces distinctives avec descriptions](figures/audit_examples_distinctive.png)

![Exemples aléatoires avec descriptions](figures/audit_examples_random.png)

**Lecture des images :** les images de Cardinal, American Goldfinch, Blue Jay et Scarlet Tanager correspondent bien aux espèces annoncées et aux descriptions. Certaines descriptions restent imprécises ou génériques (couleurs, parties du corps), ce qui est un bruit de caption, pas une erreur d'association.

---

## 6. Embeddings GloVe

`glove_relevant_embeddings.pth` est un tenseur **(1750, 50)** (`float32`), aligné ligne par ligne avec `word_id_to_word` : la ligne `i` est le vecteur du mot `i`. Il y a **1 ligne nulle** (la ligne 0, `<PAD>`), et la norme moyenne est **4.833**.

Quelques similarités cosinus :

| Mot A | Mot B | Cosinus |
|---|---|---:|
| red | blue | 0.890 |
| red | scarlet | 0.518 |
| red | crimson | 0.613 |
| bird | sparrow | 0.459 |
| bird | warbler | 0.437 |
| bird | albatross | 0.337 |
| beak | bill | 0.054 |
| white | black | 0.906 |
| yellow | gold | 0.542 |
| head | crown | 0.456 |
| wing | wings | 0.734 |
| grey | gray | 0.837 |

Voisins les plus proches :

| Mot | Voisins |
|---|---|
| red | red, yellow, blue, green, black, purple, white, pink |
| bird | bird, birds, avian, fish, wild, species, insect, fowl |
| warbler | warbler, tufted, woodpecker, songbird, speckled, hummingbird, featherless, dusky |
| beak | beak, elongated, claws, tails, slender, conical, appendages, feathers |

Les voisins de `red` sont les autres couleurs, ceux de `bird` sont des oiseaux, etc. **Les embeddings sont donc sémantiquement exploitables et compatibles avec le vocabulaire.** Ils pourront servir au modèle texte (moyenne des embeddings des mots d'une caption) ou à initialiser une couche d'embedding. Le TF-IDF reste la baseline recommandée.

---

## 7. Qualité des images et doublons

- Les images sont déjà redimensionnées en **64×64**, **128×128** et **256×256** ; il n'y a pas d'images originales haute résolution dans l'archive.
- Les tenseurs 64 et 128 contiennent **toutes** les images ; les tenseurs 256 sont séparés en `train_val` et `test`.
- Les versions 64/128/256 sont cohérentes entre elles (MAE moyenne **2.4** entre une image 256 redimensionnée et sa version 128, contre **65.8** pour une image tirée au hasard).
- **Un doublon exact** a été trouvé : deux `img_id` différents, même classe, mêmes pixels en 64, 128 et 256.

| `img_id` | Espèce | Split | Identique 64 | Identique 128 | Identique 256 |
|---:|---|---|---|---|---|
| 40195 | Pigeon_Guillemot | train_val | True | True | True |
| 40339 | Pigeon_Guillemot | train_val | True | True | True |

**Décision nécessaire en Phase 2 :** supprimer l'un des deux doublons, ou les **grouper** pour qu'ils restent dans le même sous-ensemble lors du split. Sans cela, le même contenu visuel pourrait apparaître en train et en test, ce qui serait une fuite de données.

![Paire de doublons exacts](figures/audit_duplicate_pair.png)

---

## 8. Le dossier `cub_200_2011_64x64_for_fid_10k`

- **10 000 images PNG** 64×64, RGB.
- **Aucun label, aucun `img_id`, aucune description** : impossible de l'utiliser pour un entraînement supervisé.
- **0 doublon exact** avec les 11 788 images du dataset (empreintes binaires).
- Son nom (`for_fid`) suggère un jeu de **référence pour le calcul de la FID** (Fréchet Inception Distance), pas un split de classification.

**Décision :** ne pas l'utiliser pour entraîner ou évaluer les trois modèles. Il pourra servir uniquement si une expérience de génération d'images / FID est ajoutée au projet (hors périmètre actuel).

![Exemples du dossier FID](figures/audit_fid_folder.png)

---

## 9. Problèmes détectés et décisions recommandées

| Problème | Impact | Décision recommandée |
|---|---|---|
| Split officiel disjoint par classe | Impossible d'évaluer un classifieur fermé sur les 50 classes `test` | Option A : split 70/15/15 dans les 150 classes `train_val` ; garder les 50 classes `test` comme holdout zero-shot |
| `.txt` tronqué à 20 tokens et 1 caption/image | Perte d'environ 20 % des fins de phrases ; moins riche que le metadata | Utiliser `metadata.pth` (`img_id_to_encoded_caps`) pour le texte ; `.txt` seulement comme baseline |
| Descriptions génériques / bruitées | Le texte seul sera limité ; certaines captions couvrent >100 classes | Le signaler ; comparer texte seul vs multimodal ; éventuellement pondérer les captions |
| Doublon exact 40195 / 40339 | Risque de fuite si les deux images tombent dans des splits différents | Supprimer un doublon ou les garder dans le même groupe lors du split |
| 50 classes `test` inutilisées en closed-set | Perte apparente de 2 933 images | Les réserver pour une expérience zero-shot optionnelle ; ne pas les mélanger au train |
| Images 64×64 très petites | Fine-grained difficile ; accuracy limitée | Utiliser 128×128 (compromis CPU) ou 256×256 (meilleure qualité, plus lourd) |
| Dossier FID non étiqueté | Inutilisable pour la classification | L'exclure du projet de classification |

---

## 10. Recommandation pour la Phase 2

Après validation, je propose de poursuivre avec :

1. **Périmètre :** 150 classes `train_val`, 8 855 images, 10 captions par image. Les 50 classes `test` restent un holdout zero-shot.
2. **Split :** stratifié 70/15/15 **par image** (environ 6 198 / 1 328 / 1 329 images). Les 10 captions d'une image suivent toujours la même image ; le doublon est groupé ou supprimé.
3. **Images :** commencer en **128×128** (bon compromis qualité/CPU), avec possibilité de passer en 256×256 pour le modèle final. Augmentation : flip horizontal, rotation légère, zoom/crop, luminosité — pas de transformations qui dénaturent l'oiseau.
4. **Texte :** utiliser les 10 captions complètes, pas seulement le `.txt`. Baseline TF-IDF + LinearSVC, puis éventuellement moyenne d'embeddings GloVe. Pour l'évaluation image-level, agréger les prédictions des 10 captions (moyenne des probabilités) ou utiliser une caption par image en ablation.
5. **Modèles :** MobileNetV3 ou EfficientNet-B0 en transfer learning, avec extraction de features puis tête de classification ; fusion par concaténation des features image + texte, puis MLP/SVM. Tout doit être comparable sur le **même split** et le **même test interne**.
6. **Reproductibilité :** seed fixe, sauvegarde des splits et des transformations, pas de réglage sur le test.

**Décisions à valider :**

- **Option A** (150 classes + split interne 70/15/15, recommandée) ou **option B** (200 classes, nouveau split) ?
- Résolution de départ : **128×128** (recommandée CPU) ou **256×256** ?
- Utilisation des **10 captions** complètes (recommandée) ou du `.txt` à 1 caption tronquée pour la baseline ?
- Souhaitez-vous un **sous-ensemble de 20 classes** pour une première itération rapide, puis passage aux 150 classes ?

---

## 11. Reproductibilité

```bash
# 1. Installer les dépendances
python -m pip install -r requirements.txt

# 2. Lancer l'audit (le dossier brut est détecté automatiquement)
python src/dataset_audit.py

# Variante si l'archive est ailleurs
set BIRD_DATA_DIR=C:\chemin\vers\archive
python src/dataset_audit.py

# Variante rapide sans charger les tenseurs 256×256
python src/dataset_audit.py --skip-256
```

Sorties générées :

- `data/reports/01_audit_report.md` (ce rapport)
- `data/reports/audit_summary.json`
- `data/reports/class_names.csv`
- `data/reports/figures/*.png`

---

## 12. Conclusion de l'audit

**Le dataset est utilisable pour un vrai projet multimodal.** Les descriptions sont décodables, complètes dans `metadata.pth`, et associées aux images par une clé fiable (`img_id`). Les images et les captions sont alignées, et les tenseurs sont cohérents entre résolutions.

Les points de vigilance sont :

1. le **split officiel par classes** (50 classes inconnues) ;
2. le **`.txt` tronqué** (utiliser le metadata) ;
3. le **bruit et le manque de spécificité des captions** ;
4. le **doublon exact** à exclure/regrouper ;
5. le **dossier FID non étiqueté** à ne pas utiliser pour la classification.

**Je m'arrête ici, comme demandé. Aucun prétraitement, aucun split définitif et aucun entraînement n'ont été lancés. J'attends votre validation et vos choix (option A/B, résolution, captions) avant de passer à la Phase 2.**
