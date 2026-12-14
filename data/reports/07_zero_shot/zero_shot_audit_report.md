# Audit zero-shot — 50 especes inconnues (CUB-200-2011)

**Date :** 2026-12-07
**Phase :** 5 — audit et conception du protocole zero-shot
**Nature :** audit en lecture seule, sans entrainement, sans inference sur les donnees du projet, sans telechargement
**Perimetre :** 50 classes `zero_shot`, 2 933 images, 29 330 descriptions
**Statut :** audit termine ; recommandation soumise a validation ; aucune implementation commencee

> Cet audit n'utilise aucun label des 50 classes inconnues pour choisir, regler ou evaluer une methode. Il ne modifie aucun script, checkpoint, split ou resultat des Phases 1–4. Il ne telecharge ni modele ni donnee. Il se limite a verifier l'etat des donnees, inventorier les ressources, comparer les familles de methodes et proposer un protocole reproductible. Toute mise en oeuvre reste bloquee jusqu'a validation explicite.

## 1. Resume executif

- Les donnees zero-shot sont completes et alignees : **2 933 images**, **50 classes**, **10 descriptions par image**, **29 330 descriptions**. Les controles d'integrite des donnees passent (20 OK, 0 echec) ; 5 avertissements methodologiques sont documentes en annexe C.
- Le pool officiel est bien **150 classes / 8 855 images** pour Seen et **50 classes / 2 933 images** pour Unseen. Le projet utilise **8 854 images Seen** apres suppression du doublon exact 40 339 ; le zero-shot n'est pas concerne.
- Le tenseur **256×256** des images zero-shot est disponible et aligne avec le 128×128. Il doit etre prefere pour CLIP, car il evite un sur-echantillonnage 128 -> 224.
- Les ressources textuelles locales sont insuffisantes pour representer les noms des 50 classes : TF-IDF ne produit **aucun feature pour 0/50 noms** avec underscores (34/50 seulement avec espaces, 1,26 feature en moyenne) et GloVe 50-d a **50 % de tokens OOV** et **0/50 noms complets**.
- Les annotations CUB d'attributs (312 attributs, labels par classe et par image) sont **absentes** de l'archive locale. La methode attributs n'est pas realisable sans telechargement d'annotations et sans entrainement d'attributs.
- Les modeles supervises **F2**, **Image-only** et **Text-only E2** ont une tete a **150 classes**. Ils ne peuvent pas classifier les 50 classes inconnues ; leur reutilisation directe serait invalide.
- **Recommandation :** un encodeur vision-langage **CLIP gele (OpenAI ViT-B/32)**, avec prompts de noms de classes et similarite cosinus, **sans entrainement**. Protocole principal strict **ZS-0** (image + noms de classes, sans captions de test). Protocole secondaire optionnel **ZS-1** (image + captions + noms de classes) pour une comparaison multimodale dans le meme espace de 50 classes.
- Cout : installation de `open_clip_torch` ou `transformers` et telechargement d'environ **350 Mo** de poids ; inference CPU estimee a **5–15 min** pour 2 933 images ; aucune GPU ; aucune modification des artefacts existants.
- **Action attendue :** validation explicite de l'audit et du telechargement CLIP avant toute implementation.

## 2. Cadre et regles de l'audit

### 2.1 Definitions

- **Seen :** 150 classes `train_val`, 8 854 images traitees (8 855 officielles moins un doublon exact).
- **Unseen :** 50 classes `zero_shot`, 2 933 images.
- **Zero-shot :** classer les images Unseen dans les 50 classes sans utiliser les labels de ces classes pour l'entrainement, la selection ou le reglage.
- **Zero-shot strict (ZS-0) :** seuls les **noms de classes** servent d'information semantique ; aucune caption de test n'est utilisee.
- **Zero-shot multimodal (ZS-1) :** les captions de test sont autorisees comme **entrees**, jamais comme labels ; protocole secondaire, rapporte separement.
- **Donnees de developpement :** Seen train et Seen validation uniquement. Le Test interne Seen reste scelle. Le zero-shot est reserve a l'evaluation finale.

### 2.2 Regles appliquees

- Aucun entrainement, aucun fine-tuning, aucun changement de checkpoint.
- Aucune inference sur les donnees du projet pendant l'audit.
- Aucun telechargement pendant l'audit.
- Aucun label zero-shot utilise pour choisir une methode, un prompt, un seuil ou une variante.
- Aucune modification des scripts, splits, modeles ou rapports des Phases 1–4.
- Les espaces de classes Seen et Unseen restent strictement separes ; les accuracies ne sont pas comparees directement.
- Toute implementation attend une validation explicite.

### 2.3 Note sur le sens de « zero-shot »

CLIP est pre-entraine sur des donnees web externes. « Zero-shot » signifie ici **aucun label des 50 classes CUB n'est utilise** ; cela ne signifie pas que le modele n'a jamais vu d'images d'oiseaux. Le risque de contamination par le pre-entrainement est documente et ne peut pas etre elimine par le protocole.

## 3. Etat des donnees zero-shot

### 3.1 Comptages et reconciliation

| Pool | Classes | Images officielles | Images traitees | Captions traitees | Usage |
|---|---:|---:|---:|---:|---|
| Seen `train_val` | 150 | 8 855 | 8 854 | 88 540 | train / validation / test interne |
| Unseen `zero_shot` | 50 | 2 933 | 2 933 | 29 330 | evaluation finale uniquement |
| **Total** | **200** | **11 788** | **11 787** | **117 870** | |

Le doublon exact d'image **40 339** a ete retire du pool Seen ; l'image **40 195** est conservee dans le Test interne Seen. Aucune des deux n'appartient au zero-shot. Le total traite est donc 11 787 images et 117 870 captions, coherent avec 10 captions par image.

- 150 classes `train_val` et 50 classes `zero_shot` : **0 espece commune**, **0 nom commun**, **0 identifiant d'image commun**.
- `class_mapping.csv` contient exactement 200 lignes : 150 `train_val` et 50 `zero_shot`.
- `label_encoder.json` contient les deux pools, avec `zero_shot_class_ids` et `zero_shot_species_names`.
- Dans `zero_shot_images.csv`, la colonne `label` vaut **-1** pour toutes les images ; `species_id` et `species_name` portent la vraie classe. Le `label = -1` n'est **pas** une cible d'entrainement.
- Une table de correspondance gelee `species_id -> target 0..49` est necessaire pour l'evaluation. L'ordre recommande est le tri croise par `species_id` ; il doit etre enregistre dans le manifeste du run.

### 3.2 Images et alignement

- `imgs_test_128x128.pth` : `[2933, 3, 128, 128]`, `torch.uint8`, min 0, max 255.
- `imgs_test_256x256.pth` : `[2933, 3, 256, 256]`, `torch.uint8`, min 0, max 255.
- L'ordre des identifiants du CSV est identique a `metadata.pth -> test_img_ids`; les fichiers `zero_shot_image_ids.npy`, `zero_shot_image_rows.npy` et `zero_shot_caption_rows.npy` correspondent exactement aux tables.
- Les 2 933 images ont des empreintes MD5 **toutes distinctes** ; aucun doublon exact interne.
- **0 doublon exact** entre le zero-shot et le pool Seen (comparaison des empreintes des images 128×128).
- Aucune image quasi vide : ecart-type minimal par image 0,048 ; 0 image sous 0,01.
- Statistiques pixel du tenseur 128 : moyenne `[0,4878 ; 0,5047 ; 0,4422]`, ecart-type `[0,2305 ; 0,2250 ; 0,2656]`. Les images sont dans une plage normale, proche du pool Seen.
- **Alignement 256/128 :** sur les 2 933 images, l'erreur absolue moyenne entre le 256 re-echantillonne et le 128 au meme index est de **2,87** (mediane 2,25 ; p99 10,52 ; maximum 22,24). Seules 41 images depassent 10, ce qui est compatible avec des differences de re-echantillonnage, pas avec un desalignement. Le tenseur 256 est donc utilisable pour CLIP.

### 3.3 Classes et distribution

- 50 classes, identifiants CUB epars entre 0 et 199.
- Images par classe : **minimum 41**, **maximum 60**, **mediane 60**, **moyenne 58,66**.
- **14 classes** ont moins de 60 images. Les plus petites sont `Least_Auklet` (41), `Rhinoceros_Auklet` (48), `White_Pelican` (50), `American_Three_toed_Woodpecker` (50) et `Red_legged_Kittiwake` (53).
- Les metriques macro donneront le meme poids aux classes rares ; les intervalles de confiance par classe et le support doivent etre rapportes.
- La liste complete des 50 classes et de leurs effectifs figure en annexe A.

### 3.4 Captions

- 29 330 lignes, soit exactement 10 par image ; `caption_id` unique ; aucune caption vide apres nettoyage.
- 24 902 captions nettoyees distinctes ; 4,34 % contiennent le token `<UNKNOWN>` ; longueur moyenne 15,24 mots, maximum 66.
- **18,6 %** des captions zero-shot (5 459 lignes) ont une correspondance textuelle exacte dans les captions Seen train. Ces descriptions sont generiques et repetitives ; ce n'est pas une fuite de label, mais cela montre leur faible specificite.
- Les captions les plus frequentes sont du type « this bird has wings that are brown and has a white belly » (287 occurrences), « this bird has wings that are black and has a white belly » (248), etc.
- **Deux noms complets d'especes Unseen apparaissent dans les captions** : `White Pelican` et `Black throated Sparrow`. Ils ne doivent jamais servir de source de label ou de prototype. Le protocole ZS-0 n'utilise pas les captions ; ZS-1 les traite uniquement comme entrees.
- Les captions ne sont pas utilisees dans le protocole principal.

### 3.5 Labels et protection

- Il n'existe pas de fichier de labels separe : les labels sont presents dans `zero_shot_images.csv` (`species_id`, `species_name`, `label = -1`) et dans `metadata.pth` (`img_id_to_class_id`).
- Pour l'evaluation, il faut creer un paquet scelle contenant `image_id`, `species_id` et `target 0..49`, avec un hash SHA-256. Seul le script de scoring lit ce fichier, **apres** que les predictions ont ete ecrites et hashees.
- Le mapping `species_id -> target` doit etre fige avant l'inference et inclus dans le manifeste.
- Les labels zero-shot ne doivent servir ni a choisir un prompt, ni a choisir un modele, ni a ajuster un seuil, ni a faire une analyse d'erreur avant le scoring final.
- Le `label = -1` ne doit jamais etre utilise comme classe ou comme cible.

### 3.6 Ce qui manque

- Aucun fichier d'attributs CUB (`attributes.txt`, `class_attribute_labels_continuous.txt`, `image_attribute_labels.txt`, parties).
- Aucune description au niveau de la classe (seulement des captions par image).
- Aucun poids CLIP ni package `transformers` / `open_clip` installe.
- Aucun fichier de labels scelle ni de protocole fige.
- Aucun script d'evaluation zero-shot.
- Aucun feature zero-shot dans le cache Phase 4 ; le manifeste des features indique `zero_shot_used: false`.

## 4. Inventaire des ressources

### 4.1 Fichiers de donnees

| Fichier | Taille | Role | Statut |
|---|---:|---|---|
| `data/processed/splits/zero_shot_images.csv` | 359 177 o | 2 933 images, classes, labels -1 | verifie |
| `data/processed/splits/zero_shot_captions.csv` | 8 557 691 o | 29 330 captions | verifie |
| `data/processed/splits/zero_shot_image_ids.npy` | 23 592 o | IDs dans l'ordre du tenseur | verifie |
| `data/processed/splits/zero_shot_image_rows.npy` | 23 592 o | lignes image | verifie |
| `data/processed/splits/zero_shot_caption_rows.npy` | 234 768 o | lignes caption | verifie |
| `data/processed/metadata/class_mapping.csv` | 6 902 o | 200 classes, pools | verifie |
| `data/processed/metadata/label_encoder.json` | 11 822 o | pools et noms | verifie |
| `../archive (2)/metadata.pth` | 5 530 081 o | IDs, classes, captions encodees | verifie |
| `../archive (2)/imgs_test_128x128.pth` | 144 163 160 o | images zero-shot 128 | verifie |
| `../archive (2)/imgs_test_256x256.pth` | 576 651 617 o | images zero-shot 256 | verifie |
| `../archive (2)/glove_relevant_embeddings.pth` | 350 335 o | GloVe 1750×50 | verifie |
| `data/processed/text/caption_tfidf_vectorizer.joblib` | 567 899 o | TF-IDF ajuste sur Seen train | verifie |

Les hashes SHA-256 complets figurent en annexe B. Pour un sanity check optionnel sur Seen validation, `../archive (2)/imgs_train_val_256x256.pth` (1,74 Go) est egalement disponible ; il n'est pas necessaire au protocole ZS-0 et ne doit servir qu'a des variantes pre-enregistrees sur Seen validation.

### 4.2 Modeles disponibles

| Modele | Architecture | Entree | Sortie | Entraine sur | Reutilisable pour 50 classes ? |
|---|---|---|---|---|---|
| Image-only | MobileNetV3-Small + tete 150 | image 128×128 | 576 / 512 / 150 logits | Seen train | Non : tete 150 classes, pas d'espace semantique |
| Text-only E2 | TF-IDF 15 073 -> MLP 256 -> 150 | caption TF-IDF | 256 / 150 logits | Seen train | Non : tete 150 classes, TF-IDF ajuste sur Seen |
| F2 seed 44 | Early fusion image_v512 + text_h256 -> 256 -> 150 | image + texte | 150 logits | Seen train/val | Non : tete 150 classes, features discriminatives Seen |
| F3 | Gated fusion | image + texte | 150 logits | Seen train/val | Non : non selectionne, meme limite |
| GloVe CNN / mean | Text-only 150 | GloVe 50-d | 150 logits | Seen train | Non : tete 150 classes |
| TF-IDF linear SVM | Text-only 150 | TF-IDF | 150 logits | Seen train | Non : tete 150 classes |

Le checkpoint F2 seed 44 est le modele supervise final. Il a ete evalue une seule fois sur le Test interne Seen (1 329 images, 150 classes) et ne doit pas etre applique au zero-shot. Son hash et celui de la selection sont rappeles en annexe B.

### 4.3 Ressources textuelles

- **TF-IDF :** 15 073 features, ngrammes (1,2), `min_df=2`, `max_df=0,95`, `sublinear_tf=True`, ajuste **uniquement** sur les 61 970 captions Seen train. Le vectorizer n'a jamais vu le zero-shot.
- **TF-IDF et noms de classes :** avec les underscores d'origine, **0/50** noms Unseen produisent au moins un feature ; avec des espaces, **34/50** en produisent, mais avec seulement **1,26 feature en moyenne** (maximum 5). Un prototype de classe base sur TF-IDF serait donc quasi vide.
- **GloVe :** matrice `[1750, 50]`, 1 746 mots reels, embeddings de dimension 50. Ce n'est pas un GloVe general de 300 dimensions : c'est un espace compact ajuste au vocabulaire du corpus.
- **GloVe et noms de classes :** **50 %** des tokens des noms Unseen sont hors vocabulaire ; **0/50** noms complets sont presents ; pour Seen, 46,7 % des tokens sont OOV et 2/150 noms complets seulement.
- **Captions :** disponibles, mais generiques, repetitives et partiellement chevauchantes avec Seen train (18,6 %). Elles ne constituent pas des descriptions de classe.
- **Descriptions de classe :** absentes. Les noms de classes sont la seule information semantique de classe disponible localement.

### 4.4 Hardware et logiciel

- CPU **AMD Ryzen 5 5600H**, 6 coeurs / 12 threads, 3,3 GHz ; **aucune CUDA**.
- RAM totale **14,88 Go** ; RAM disponible au moment de l'audit environ **2 Go** (fermer les applications lourdes avant l'inference).
- Disque C: **51,3 Go libres**.
- Python **3.11.0**, PyTorch **2.15.0+cpu**, torchvision **0.29.2+cpu**, scikit-learn, numpy, pandas, matplotlib, seaborn.
- Packages absents : `transformers`, `open_clip`, `clip`, `timm`, `sentence-transformers`.
- Benchmark CPU realise avec un ViT-B/32 **non entraine** (poids aleatoires, aucune inference sur les donnees du projet) : 88,2 M parametres ; a 224×224, batch 8, 6 threads, **0,076–0,088 s/image**. Pour 2 933 images, l'encodeur image prend environ **4 min** ; le text encoder et les metriques sont negligeables. Memoire modele < 3 Go en float32.

### 4.5 Incompatibilites et ressources manquantes

- Les tetes F2, Image-only et E2 sortent **150 logits Seen** ; elles n'ont aucune classe Unseen.
- Les features Phase 4 sont des representations **discriminatives Seen** ; elles ne sont pas alignees avec un espace textuel de classes.
- La resolution d'entrainement Phase 3/4 est **128×128** avec normalisation ImageNet ; CLIP attend **224×224** avec sa propre normalisation.
- Le cache Phase 4 ne contient que train et validation Seen ; aucun feature zero-shot.
- Les attributs CUB, les descriptions de classe et les poids CLIP sont absents.
- Conclusion : un **nouvel encodeur vision-langage pre-entraine** est la seule option qui utilise les donnees disponibles sans annotation manquante.

## 5. Comparaison des methodes zero-shot

### 5.1 Methode A — attributs CUB

**Principe.** CUB fournit 312 attributs binaires par classe (couleur du dos, forme du bec, etc.). On entraine un predicteur d'attributs sur les images Seen, on predit les attributs des images Unseen, puis on compare le vecteur predit aux vecteurs d'attributs des 50 classes (cosinus ou plus proche voisin).

**Donnees necessaires.** `attributes.txt` (noms des 312 attributs), `class_attribute_labels_continuous.txt` (vecteur par classe), `image_attribute_labels.txt` (labels par image, pour entrainer les predicteurs), éventuellement les annotations de parties. Les IDs d'images CUB sont compatibles avec les IDs locaux, mais ces fichiers ne sont pas dans l'archive.

**Modeles et dependances.** Backbone MobileNetV3 existant ou nouveau backbone ; 312 tetes binaires ; calibration et seuils. Aucun modele externe n'est indispensable, mais il faut telecharger les annotations et implementer l'entrainement multi-attributs.

**Avantages.** Interpretabilite ; base CUB classique de la litterature zero-shot ; information de classe explicite ; possibilite de diagnostiquer les attributs qui echouent ; pas de labels Unseen si les annotations image Unseen ne sont pas utilisees.

**Limites.** Annotations absentes localement ; 312 attributs bruites et desequilibres ; il faut des labels d'attributs par image pour entrainer ; cout d'ingenierie et de calcul eleve sur CPU ; les vecteurs de classe peuvent etre sparse ; performance probablement inferieure a CLIP ; resolution 128 limite les details fins.

**Faisabilite hardware.** Entrainement de 312 tetes lineaires sur 6 197 images et features 576 : faisable, mais le reglage, la calibration et l'inference prennent du temps. Memoire moderee. Pas de GPU.

**Risque de fuite.** Les attributs **au niveau classe** sont des metadonnees autorisees. Les attributs **au niveau image des images Unseen** sont des labels et ne doivent jamais etre utilises. Les noms d'attributs peuvent encoder l'identite de l'espece ; il faut verifier qu'ils ne servent pas de raccourci. Ne pas regler les seuils sur les labels zero-shot.

**Verdict.** **Non recommandee pour la Phase 5** en l'etat : annotations manquantes, cout eleve, performance attendue inferieure. A conserver comme baseline interpretable future si un telechargement d'annotations est explicitement approuve.

### 5.2 Methode B — descriptions textuelles locales

**Principe.** Apprendre une fonction de compatibilite image-texte sur les paires Seen (image, captions), puis l'appliquer aux noms de classes Unseen : encoder le nom de classe dans un espace textuel, encoder l'image, comparer par cosinus ou par regression. Variantes : image_v576 -> moyenne GloVe des captions ; image_v576 -> TF-IDF ; couche cachee E2 ; projection lineaire.

**Donnees necessaires.** Captions Seen (disponibles), noms de classes Unseen (disponibles), descriptions de classe (absentes). Les 10 captions de test sont disponibles, mais les utiliser pour construire des prototypes de classe serait transductif et doit rester un protocole separe.

**Modeles et dependances.** MobileNetV3 existant + projection lineaire/MLP ; GloVe 50-d ou TF-IDF ; aucun telechargement. Entrainement sur Seen train uniquement, en quelques secondes/minutes.

**Avantages.** 100 % local ; reproductible ; pas de modele externe ; cout CPU faible ; permet une ablation interpretable ; peut reutiliser les features deja calculees.

**Limites.** GloVe 50-d, 50 % OOV, 0/50 noms complets ; TF-IDF 0/50 noms avec underscores, 34/50 avec espaces et 1,26 feature en moyenne ; noms courts et ambigus ; captions generiques et repetitives ; la couche cachee E2 est un classifieur 150 classes, pas un encodeur semantique ; la projection 576 -> 50 peut etre tres faible ; performance attendue basse. Un classifieur text-only utilisant les captions de test serait un autre protocole, transductif.

**Faisabilite hardware.** Tres bonne : entrainement d'une projection sur 6 197×576 en quelques secondes/minutes ; inference 2 933 images tres rapide ; memoire < 2 Go.

**Risque de fuite.** Ajuster le vectorizer ou la projection sur Seen train uniquement ; ne jamais utiliser les captions ou labels Unseen ; ne pas utiliser le Test interne Seen ; si les captions de test sont utilisees, le declarer comme protocole transductif separe ; les doublons de captions entre splits peuvent transporter du vocabulaire, mais pas les labels.

**Verdict.** **Faisable comme ablation a faible cout, non recommandee comme methode principale.** Elle est dominee par CLIP en disponibilite de donnees et en performance attendue.

### 5.3 Methode C — CLIP-like

**Principe.** Un encodeur vision-langage pre-entraine (CLIP) projette images et textes dans un espace commun. On encode les 2 933 images et les 50 noms de classes (avec plusieurs prompts), puis on classe par similarite cosinus. Aucun entrainement sur les donnees du projet.

**Donnees necessaires.** Les 2 933 images (tenseur 256×256) et les 50 noms de classes. Les captions sont optionnelles pour le protocole secondaire ZS-1.

**Modeles et dependances.** OpenAI CLIP ViT-B/32 via `open_clip_torch` ou `transformers` ; environ 350 Mo de poids ; installation de packages ; inference CPU. Pas de GPU necessaire.

**Avantages.** Standard zero-shot ; gere les mots hors vocabulaire via BPE ; n'utilise que les noms de classes ; fort transfert ; aucun entrainement projet ; reproductible ; faisable sur CPU ; permet une extension multimodale avec les captions.

**Limites.** Contamination possible par le pre-entrainement web ; passage 256 -> 224 ; especes fines difficiles ; sensibilite aux prompts ; temps CPU ; ambiguite des noms ; confusion probable entre especes proches ; accuracy probablement inferieure au supervise 150 classes, mais les protocoles ne sont pas comparables.

**Faisabilite hardware.** Bonne : environ 0,08 s/image, soit environ 4 min pour 2 933 images ; text encoder negligeable ; memoire < 3 Go ; disque 350 Mo ; CPU 6 threads.

**Risque de fuite.** CLIP a pu voir des images CUB ou des especes proches pendant son pre-entrainement ; ce risque ne peut pas etre audite completement. Utiliser un modele general, pas un modele fine-tune sur CUB. Ne jamais utiliser les labels zero-shot. Choisir modele et prompts sur Seen validation uniquement, puis figer. Les captions de test, si utilisees, sont des entrees, pas des labels ; deux noms complets y apparaissent.

**Verdict.** **Recommande comme methode principale.**

### 5.4 Matrice de decision

| Critere | Attributs CUB | Texte local | CLIP |
|---|---|---|---|
| Donnees disponibles localement | Non (annotations absentes) | Oui, partiellement | Oui apres telechargement |
| Preparation / ingenierie | Elevee | Moyenne | Faible |
| Cout CPU | Moyen a eleve | Faible | Moyen |
| Performance attendue | Moyenne | Faible | Elevee |
| Risque de fuite | Moyen | Moyen | Moyen (pre-entrainement) |
| Compatible 50 classes | Oui si annotations | Oui mais faible | Oui |
| **Recommandation** | Non | Ablation | **Oui** |

### 5.5 Pourquoi ne pas reutiliser F2, Image-only ou E2

- Les trois modeles sortent **150 logits Seen** et n'ont aucune classe Unseen.
- Les features F2 sont discriminatives pour les 150 classes Seen ; elles ne sont pas alignees avec un espace semantique de classes.
- La couche cachee E2 est la representation d'un classifieur 150 classes, pas un encodeur de texte general ; le TF-IDF est ajuste sur Seen et ne couvre pas les noms Unseen.
- Appliquer F2 aux images Unseen forcerait une classe Seen : ce n'est pas du zero-shot.
- Reutiliser Image-only avec une projection textuelle locale est exactement la methode B, qui est faible.
- Un nouveau modele vision-langage est donc justifie ; aucun modele supervise existant n'est modifie.

## 6. Architecture recommandee

### 6.1 Vue d'ensemble : ZS-CLIP-B/32

**Modele :** OpenAI CLIP ViT-B/32, **gele**, en float32, sur CPU. Aucun entrainement, aucun fine-tuning.

```text
Image 256x256
  -> resize 224 (bicubique)
  -> normalisation CLIP
  -> encodeur image CLIP
  -> embedding 512-d
  -> normalisation L2

Nom de classe
  -> 7 prompts fixes
  -> tokenizer CLIP
  -> encodeur texte CLIP
  -> moyenne des 7 embeddings
  -> normalisation L2

Similarite cosinus (2933 x 50)
  -> logits = 100 * cosinus
  -> softmax sur 50 classes
  -> top-1 / top-3 / top-5
```

Le modele ne produit pas de logits Seen ; il produit uniquement un score pour chacune des 50 classes Unseen. Aucune fusion avec F2 n'est effectuee.

### 6.2 Protocole principal ZS-0 (strict)

- Image + **noms de classes uniquement** ; aucune caption de test.
- 50 prompts, un par classe, avec un ensemble fixe de 7 templates.
- Similarite cosinus, softmax sur 50 classes.
- C'est le resultat zero-shot de reference, comparable aux protocoles standards de la litterature.
- Aucun reglage sur les donnees Unseen.

### 6.3 Protocole secondaire ZS-1 (optionnel, multimodal)

- Utilise les **10 captions par image** comme entrees textuelles, sans labels.
- **ZS-I :** image CLIP vs noms de classes (identique a ZS-0).
- **ZS-T :** moyenne des embeddings CLIP des 10 captions vs noms de classes.
- **ZS-F :** fusion tardive des scores ZS-I et ZS-T (moyenne ponderee ou moyenne de logits) ; le poids est choisi **uniquement sur Seen validation**, puis fige.
- Meme espace de 50 classes, memes images, memes metriques ; les trois resultats sont comparables **entre eux**.
- ZS-1 ne doit pas servir a choisir ZS-0. Les captions sont generiques et deux noms complets y apparaissent ; elles restent des entrees, jamais des labels.
- ZS-1 est une extension alignee sur l'esprit image/texte/fusion des Phases 3–4, mais elle n'est pas comparable aux resultats supervises 150 classes.

### 6.4 Justification de l'architecture

- C'est la seule famille qui utilise des donnees **disponibles** (images + noms) sans annotation manquante.
- Elle est standard, forte et reproductible.
- Elle ne necessite aucun entrainement sur Seen ni sur Unseen.
- Elle gere les noms de classes hors vocabulaire.
- Elle est faisable sur le CPU existant.
- Elle permet une extension multimodale optionnelle avec les captions.
- Ses limites (contamination, resolution, granularite fine) sont documentees.

### 6.5 Ce qui est exclu

- Fine-tuning de CLIP.
- Entrainement d'attributs CUB.
- Pseudo-labels, self-training, clustering transductif.
- Utilisation des labels zero-shot pour choisir le modele, les prompts ou les seuils.
- Utilisation d'un modele fine-tune sur CUB.
- Modification de F2, Image-only, E2 ou des artefacts Phase 1–4.

## 7. Protocole experimental

### 7.1 Pre-enregistrement

Avant toute inference, creer un fichier `protocol.json` contenant :

- identifiant du modele, version du package, hash SHA-256 des poids ;
- liste exacte des 7 prompts ;
- ordre des 50 classes (`class_order.csv`) et mapping `species_id -> target` ;
- preprocessing image (256 -> 224, bicubique, normalisation CLIP) ;
- batch size, nombre de threads, dtype ;
- type de similarite, temperature, mode de softmax ;
- metriques, nombre de bootstraps, seed ;
- chemins de sortie et politique de failure handling.

Le protocole est fige avant l'inference. Toute modification invalide le run et doit etre documentee comme un nouveau run.

### 7.2 Donnees de developpement autorisees

- Seen **train** : 6 197 images, 150 classes.
- Seen **validation** : 1 328 images, 150 classes.
- Le Test interne Seen (1 329 images) reste **scelle** et n'est pas utilise pour le zero-shot.
- Les donnees Unseen ne sont **jamais** utilisees pour choisir un prompt, un modele, un seuil ou une analyse d'erreur.
- Si une selection de prompt ou de variante CLIP est necessaire, elle se fait **uniquement sur Seen validation**, avec des candidats pre-enregistres. Sinon, utiliser l'ensemble de prompts fixe et ne rien selectionner.

### 7.3 Donnees d'evaluation reservees

- 50 classes Unseen, 2 933 images.
- **Toutes** les images sont evaluees ; aucun sous-ensemble, aucune exclusion selective.
- Les labels sont scelles ; seul le script de scoring les lit, apres que les predictions ont ete ecrites et hashees.
- Si une image echoue au chargement, la politique doit etre pre-enregistree : exclure et rapporter le nombre et les IDs, ou arreter le run. Aucune exclusion apres avoir vu les resultats.

### 7.4 Representation visuelle

- Source : `imgs_test_256x256.pth` (et non le 128, pour eviter un sur-echantillonnage).
- RGB, resize **224×224 bicubique**, center crop 224 (l'image est carree ; le crop est identitaire apres resize).
- Normalisation CLIP : moyenne `[0,48145466, 0,4578275, 0,40821073]`, ecart-type `[0,26862954, 0,26130258, 0,27577711]`.
- Float32, batch 32, 6 threads, `torch.inference_mode()`, `model.eval()`, aucun dropout, aucune augmentation.
- Aucune TTA (test-time augmentation) dans le protocole principal.

### 7.5 Representation textuelle

- Noms de classes : underscores -> espaces ; casse conservee ou normalisee selon le tokenizer CLIP ; pas de synonymes ajoutes.
- Ensemble fixe de 7 prompts :
  1. `a photo of a {}.`
  2. `a photo of a bird species, {}.`
  3. `a close-up photo of a {}.`
  4. `a photo of a {} in the wild.`
  5. `a photograph of a {}.`
  6. `a photo of a bird, a {}.`
  7. `a {} in its natural habitat.`
- Encoder chaque prompt, moyenner les embeddings, normaliser L2.
- Ne pas selectionner les prompts sur les donnees Unseen. Si une ablation de prompts est souhaitee, elle est pre-enregistree et rapporte separement.
- Pour ZS-1 : encoder les 10 captions par image, moyenner, normaliser L2 ; aucun label.

### 7.6 Similarite et classement 50 classes

- Similarite cosinus entre embedding image normalise et embedding classe normalise.
- Logits = `100 * cosinus` (temperature CLIP standard) ; softmax sur les 50 classes.
- Classement top-1, top-3, top-5.
- Sauvegarder les 50 scores par image, pas seulement le top-1.
- L'ordre des classes est fige et verifie (50 lignes, aucune classe manquante, aucun doublon).

### 7.7 Metriques

- **Accuracy** top-1.
- **Precision, rappel et F1 macro** sur les 50 classes.
- **Precision, rappel et F1 ponderes** par le support.
- **Top-3** et **Top-5**.
- **Matrice de confusion 50×50** brute et normalisee par ligne.
- **Rapport par espece** : support, precision, rappel, F1, top-3, top-5, accuracy.
- **Intervalles de confiance bootstrap 95 %** : 1 000 reechantillonnages au niveau image, seed fixe (par exemple 20261207).
- **Calibration** : ECE, diagramme de fiabilite, accuracy par bin de confiance.
- **Risk-coverage** : accuracy en fonction de la couverture par seuil de confiance.
- Macro sur les 50 classes, y compris les classes rares ; pas de sous-ensemble strict, car les 50 classes sont toutes presentes.
- Tests apparies : McNemar pour ZS-I vs ZS-T vs ZS-F sur les memes images ; bootstrap pour les IC.

### 7.8 Analyses supplementaires

- Ablation de l'ensemble de prompts (ensembles pre-enregistres, sans selection sur Unseen).
- Comparaison ViT-B/32 vs ViT-B/16 si le telechargement et le temps le permettent ; runs separes.
- ZS-I / ZS-T / ZS-F dans le meme espace 50 classes.
- Paires de confusion les plus frequentes ; analyse des especes visuellement proches (sparrows, warblers, flycatchers, etc.).
- Accuracy par classe vs support ; identification des classes rares et des classes difficiles.
- Calibration et risk-coverage.
- Eventuelle sanity check zero-shot sur les 150 classes Seen (protocole separe, non comparable a F2).
- Eventuelle ablation texte local (methode B) sur les 50 classes, avec protocole separe.

### 7.9 Prevention des fuites

1. **Labels scelles** : predictions ecrites et hashees avant lecture des labels ; seul le scorer lit les labels.
2. **Aucun reglage zero-shot** : pas de choix de prompt, de modele, de seuil ou de variante sur les 50 classes.
3. **Developpement Seen uniquement** : train/validation Seen ; Test interne Seen scelle.
4. **Pas de transform fit sur Unseen** : TF-IDF, GloVe, scalers, PCA, etc. sont ajustes sur Seen train uniquement ; ZS-0 ne les utilise pas.
5. **Pas de prototypes a partir des captions Unseen** : ZS-0 n'utilise pas les captions ; ZS-1 les traite comme entrees, pas comme prototypes de classe.
6. **Pas d'attributs image Unseen** : si la methode attributs est un jour utilisee, seuls les attributs de classe et les images Seen servent a l'entrainement.
7. **Pas de doublons** : verification exacte 0 doublon zero-shot / Seen ; 2 933 hash uniques.
8. **Pas de modele fine-tune CUB** : utiliser un CLIP general ; documenter le modele et sa licence.
9. **Contamination CLIP documentee** : rapportee comme limite ; eventuellement reproduire avec un second modele independant.
10. **Pas d'exclusion selective** : politique pre-enregistree ; rapporter toutes les images et toutes les classes.
11. **Pas de tests multiples non controles** : metrique principale pre-enregistree ; analyses secondaires clairement etiquetees.
12. **Artefacts immuables** : hashes des predictions, des metriques et du manifeste ; aucun ecrasement des rapports Phase 1–4.

### 7.10 Reproducibilite et gestion des echecs

- Seed fixe, mode eval, aucune augmentation, CPU.
- Sauvegarder versions Python/PyTorch/package, hash des poids, hash des donnees, hash du protocole.
- Ecrire un `run_manifest.json` avec duree, mémoire, machine, commandes, sorties.
- En cas d'echec de telechargement : arreter, ne pas substituer silencieusement un autre modele.
- En cas d'echec d'image : appliquer la politique pre-enregistree et rapporter.
- En cas de classe sans prediction : la macro inclut la classe ; le rapport doit le signaler.

## 8. Comparaison avec Image-only, Text-only E2 et F2

Les resultats suivants sont des resultats **supervises fermes a 150 classes** sur le Test interne Seen. Ils sont rappeles pour situer le projet, pas pour comparer au zero-shot.

| Modele | Supervision | Classes | Jeu d'evaluation | n | Accuracy | F1 macro | Top-3 | Top-5 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Image-only | Supervisee fermee | 150 | Test interne Seen | 1 329 | 44,70 % | 44,40 % | 64,71 % | 72,69 % |
| Text-only E2 | Supervisee fermee | 150 | Test interne Seen | 1 329 | 68,70 % | 67,98 % | 86,00 % | 90,37 % |
| F2 seed 44 | Supervisee fermee | 150 | Test interne Seen | 1 329 | 71,48 % | 70,71 % | 88,64 % | 91,95 % |
| ZS-CLIP-B/32 (a venir) | Zero-shot | 50 | Unseen officiel | 2 933 | en attente | en attente | en attente | en attente |

**Avertissement de comparabilite.** Ces quatre lignes ne sont pas directement comparables :

- espaces de classes differents : 150 Seen vs 50 Unseen ;
- jeux d'images differents : Test interne Seen vs test officiel Unseen ;
- supervision differente : classifieur ferme entraine sur les classes cibles vs zero-shot sans labels Unseen ;
- hasard different : 1/150 = 0,67 % vs 1/50 = 2,00 % ;
- F2 ne peut pas produire de classe Unseen ; son accuracy 71,48 % n'est pas un resultat zero-shot.

Les comparaisons valides sont **intra-protocole** :

- Image-only vs Text-only E2 vs F2 sur le meme Test interne Seen 150 classes ;
- ZS-I vs ZS-T vs ZS-F sur le meme jeu Unseen 50 classes.

Il ne faut pas calculer un « gap zero-shot » comme F2 moins CLIP, ni classer les modeles sur des accuracies de pools differents.

| Paire | Memes classes ? | Memes images ? | Meme supervision ? | Comparable ? |
|---|---|---|---|---|
| Image-only vs Text-only vs F2 | Oui (150) | Oui (Test Seen) | Oui (ferme) | Oui, intra-Phase 3/4 |
| ZS-I vs ZS-T vs ZS-F | Oui (50) | Oui (Unseen) | Oui (zero-shot) | Oui, intra-zero-shot |
| F2 vs ZS-CLIP | Non | Non | Non | **Non** |
| Image-only/Text-only vs ZS-CLIP | Non | Non | Non | **Non** |

## 9. Dependances, hardware et cout

### 9.1 Nouvelles dependances

- Option recommandee : `open_clip_torch`, modele `ViT-B-32`, poids `openai`.
- Option alternative : `transformers`, modele `openai/clip-vit-base-patch32`.
- Installer sans modifier PyTorch si possible ; verifier l'import et la compatibilite CPU.
- Telecharger environ **350 Mo** de poids ; verifier le SHA-256 ; mettre en cache local ; ne pas committer les poids.
- Licence : verifier la licence du modele et des poids (CLIP OpenAI est generalement distribue sous licence permissive, mais la verification est requise).
- Ne pas utiliser de poids fine-tunes sur CUB.

### 9.2 Hardware

- CPU 6 coeurs / 12 threads ; RAM 14,88 Go ; fermer les applications lourdes ; viser au moins 6 Go libres.
- Disque 51 Go libres ; les poids et les sorties representent moins de 1 Go.
- Batch 32 ; 6 threads ; float32 ; memoire < 3 Go.
- Pas de GPU ; aucune dependance CUDA.

### 9.3 Cout estime

- Encodeur image : environ 0,08 s/image, soit environ **4 min** pour 2 933 images.
- Encodeur texte : 50 classes × 7 prompts, negligeable.
- Metriques, matrice de confusion, bootstrap et figures : quelques minutes.
- Total estime : **5–15 min** pour ZS-0, hors installation/telechargement.
- Variante ViT-B/16 : environ 2,5× plus lente, 10–20 min, poids environ 600 Mo.

### 9.4 Risques operationnels

- Compatibilite package/PyTorch : tester l'import avant le run complet.
- Memoire insuffisante : reduire le batch a 16 ou 8.
- Telechargement interrompu : verifier le hash et reprendre ; ne pas substituer un modele different.
- Licence : documenter.
- Contamination : documenter et, si possible, reproduire avec un second modele.

## 10. Risques de fuite et prevention

| Risque | Mecanisme | Impact | Prevention | Risque residuel |
|---|---|---|---|---|
| Utiliser les labels Unseen pour choisir | Selection du modele/prompt/seuil sur les 50 classes | Biais optimiste | Labels scelles ; predictions hashees avant scoring ; aucun reglage Unseen | Faible si discipline respectee |
| Utiliser les captions Unseen comme prototypes | Construire des centroides de classe a partir des captions de test | Transductif, fuite de distribution | ZS-0 sans captions ; ZS-1 entrees seulement ; pas de prototypes | Moyen si ZS-1 mal utilise |
| Ajuster TF-IDF/GloVe sur Unseen | Fit du vectorizer ou des embeddings sur le test | Fuite de vocabulaire | Artefacts Seen train figes ; ZS-0 ne les utilise pas | Faible |
| Reutiliser le Test interne Seen | Choisir des prompts sur le Test | Fuite du test final | Test scelle ; Seen validation uniquement | Faible |
| Doublons d'images | Meme image dans Seen et Unseen | Fuite directe | 0 doublon exact verifie ; 2 933 hash uniques | Faible (quasi-doublons non testes) |
| Noms d'especes dans les captions | Captions contenant le nom de l'espece | Fuite de label | ZS-0 sans captions ; ZS-1 entrees seulement ; 2 noms signales | Moyen pour ZS-1 |
| Contamination CLIP | Images CUB vues pendant le pre-entrainement | Performance optimiste | Modele general ; pas de fine-tune CUB ; documenter ; second modele si possible | **Eleve et non eliminable** |
| Selection de prompt sur Unseen | Tester plusieurs prompts sur les 50 classes | Biais de selection | Prompts fixes ; selection sur Seen validation uniquement | Faible |
| Exclusion selective | Retirer des images/classes apres les resultats | Biais | Politique pre-enregistree ; rapport de toutes les images | Faible |
| Tests multiples | Multiplier les variantes et choisir la meilleure | Inflation du risque alpha | Metrique principale pre-enregistree ; analyses secondaires etiquetees | Moyen |
| Modification d'artefacts | Ecraser un checkpoint/rapport | Perte de tracabilite | Lecture seule ; nouveaux fichiers uniquement ; hashes | Faible |
| Erreur de mapping | Mapper species_id vers 0..49 incorrectement | Metriques fausses | Class order fige ; verification 50 classes ; hash | Faible |

**Conclusion sur les fuites.** Les fuites controlables (labels, captions, doublons, test Seen, mapping) sont evitees par le protocole. La contamination CLIP reste un risque residuel eleve et doit etre explicitee dans le rapport final : le resultat est une **baseline zero-shot empirique**, pas une estimation garantie sans contamination.

## 11. Prochaines etapes

1. **Validation de l'audit** par l'utilisateur.
2. **Approbation explicite** de l'installation `open_clip_torch` ou `transformers` et du telechargement des poids CLIP (~350 Mo).
3. **Creation du paquet d'evaluation scelle** : `class_order.csv`, `labels_sealed.csv`, `protocol.json`, hashes.
4. **Implementation du script** `scripts/evaluate_zero_shot_clip.py` en lecture seule, avec garde-fous : refuse d'ecraser une sortie, refuse de lire les labels avant les predictions, verifie les hashes.
5. **Smoke test** sur 20–50 images pour verifier le pipeline, les formes, les scores et le mapping.
6. **Sanity check optionnel sur Seen validation** (150 classes) pour verifier le pipeline et, si necessaire, choisir entre variantes pre-enregistrees ; pas de selection sur Unseen.
7. **Run ZS-0** sur les 2 933 images ; ecrire les predictions (50 scores par image), hasher, puis seulement ensuite lire les labels scelles.
8. **Scoring** : metriques, matrice de confusion, rapport par espece, bootstrap, calibration, figures.
9. **Analyses optionnelles** : ZS-1, ablation de prompts, ViT-B/16, ablation texte local ; runs separes et manifestes separes.
10. **Rapport final zero-shot** et manifeste ; arret ; aucune modification des artefacts Phase 1–4.

**Portes de validation :**

- Aucune etape 3+ avant l'approbation de l'etape 2.
- Aucun label Unseen lu avant l'etape 7 terminee.
- Aucun changement de prompt/modele/seuil apres le debut de l'etape 7.
- Aucune conclusion zero-shot avant le scoring de l'etape 8.

## 12. Justification finale

- Les donnees zero-shot sont completes, alignees et protegees ; les 50 classes et les 2 933 images sont verifiees.
- Les attributs CUB sont absents ; la methode attributs exigerait des annotations et un entrainement supplementaire, pour une performance probablement inferieure.
- Les ressources textuelles locales (TF-IDF 15 073 features, GloVe 50-d) ne couvrent pas les noms des classes Unseen ; la methode texte locale est une ablation faible.
- Les modeles supervises F2, Image-only et E2 sont des classifieurs fermes a 150 classes ; ils ne peuvent pas produire de classe Unseen.
- CLIP est la seule famille qui utilise les donnees disponibles, sans annotation manquante, avec une performance zero-shot reconnue, une execution CPU realiste et aucun entrainement projet.
- Le protocole ZS-0 est strict, pre-enregistre, sans utilisation des labels Unseen, avec des comparaisons intra-protocole clairement definies.
- Le protocole ZS-1 est une extension multimodale optionnelle, separee, qui exploite les captions comme entrees et permet une comparaison image/texte/fusion dans le meme espace de 50 classes.
- La contamination CLIP est le principal risque residuel ; elle est documentee et ne peut pas etre eliminee.
- **Recommandation finale :** approuver CLIP ViT-B/32 gele, protocole ZS-0 principal, ZS-1 optionnel, puis implementer apres validation explicite.

## Annexe A — Les 50 classes Unseen et leurs effectifs

| ID | Espece | Images | Captions | Note |
|---:|---|---:|---:|---|
| 0 | Black footed Albatross | 60 | 600 | |
| 3 | Groove billed Ani | 60 | 600 | |
| 5 | Least Auklet | 41 | 410 | < 60 |
| 7 | Rhinoceros Auklet | 48 | 480 | < 60 |
| 8 | Brewers Blackbird | 59 | 590 | < 60 |
| 13 | Indigo Bunting | 60 | 600 | |
| 22 | Brandts Cormorant | 59 | 590 | < 60 |
| 28 | American Crow | 60 | 600 | |
| 30 | Black billed Cuckoo | 60 | 600 | |
| 32 | Yellow billed Cuckoo | 59 | 590 | < 60 |
| 33 | Gray crowned Rosy Finch | 59 | 590 | < 60 |
| 34 | Purple Finch | 60 | 600 | |
| 35 | Northern Flicker | 60 | 600 | |
| 36 | Acadian Flycatcher | 59 | 590 | < 60 |
| 37 | Great Crested Flycatcher | 60 | 600 | |
| 42 | Yellow bellied Flycatcher | 59 | 590 | < 60 |
| 48 | Boat tailed Grackle | 60 | 600 | |
| 50 | Horned Grebe | 60 | 600 | |
| 52 | Western Grebe | 60 | 600 | |
| 65 | Western Gull | 60 | 600 | |
| 71 | Pomarine Jaeger | 60 | 600 | |
| 78 | Belted Kingfisher | 60 | 600 | |
| 82 | White breasted Kingfisher | 60 | 600 | |
| 83 | Red legged Kittiwake | 53 | 530 | < 60 |
| 85 | Pacific Loon | 60 | 600 | |
| 90 | Mockingbird | 60 | 600 | |
| 94 | Baltimore Oriole | 60 | 600 | |
| 95 | Hooded Oriole | 60 | 600 | |
| 97 | Scotts Oriole | 60 | 600 | |
| 100 | White Pelican | 50 | 500 | < 60 |
| 101 | Western Wood Pewee | 60 | 600 | |
| 102 | Sayornis | 60 | 600 | |
| 111 | Great Grey Shrike | 60 | 600 | |
| 113 | Black throated Sparrow | 60 | 600 | |
| 118 | Field Sparrow | 59 | 590 | < 60 |
| 120 | Grasshopper Sparrow | 60 | 600 | |
| 129 | Tree Sparrow | 60 | 600 | |
| 134 | Bank Swallow | 59 | 590 | < 60 |
| 137 | Tree Swallow | 60 | 600 | |
| 146 | Least Tern | 60 | 600 | |
| 155 | White eyed Vireo | 60 | 600 | |
| 162 | Cape May Warbler | 60 | 600 | |
| 164 | Chestnut sided Warbler | 60 | 600 | |
| 165 | Golden winged Warbler | 59 | 590 | < 60 |
| 179 | Wilsons Warbler | 60 | 600 | |
| 182 | Northern Waterthrush | 60 | 600 | |
| 184 | Bohemian Waxwing | 60 | 600 | |
| 185 | Cedar Waxwing | 60 | 600 | |
| 186 | American Three toed Woodpecker | 50 | 500 | < 60 |
| 196 | Marsh Wren | 60 | 600 | |
| **Total** | **50 classes** | **2 933** | **29 330** | |

## Annexe B — Hashes SHA-256 des ressources cles

Chemins relatifs a la racine du projet ; l'archive est dans `../archive (2)`.

| Fichier | Taille (octets) | SHA-256 |
|---|---:|---|
| `data/processed/splits/zero_shot_images.csv` | 359 177 | `dd591c49f960770565dc98a862967d192e585e37bb11d353994a4b5787c37e5b` |
| `data/processed/splits/zero_shot_captions.csv` | 8 557 691 | `e3df44de2fa9bde49a3166369f5279e4d717b982e6a727b0d13e39e481025761` |
| `data/processed/splits/zero_shot_image_ids.npy` | 23 592 | `718a8ee0e2b511eb3f24e9db0435ef3f33ecf8c77abe136ce3100afd1a8fad57` |
| `data/processed/splits/zero_shot_image_rows.npy` | 23 592 | `2d322ba6fec83b193ff37c981d3a4a0769ca5bf511526328f9cba0dc372a1df5` |
| `data/processed/splits/zero_shot_caption_rows.npy` | 234 768 | `ba53469f105899339f896f1f1b3fa2b98cb66bd75b911d745b3bc033e6e90084` |
| `data/processed/metadata/class_mapping.csv` | 6 902 | `f560321e5b60a6c648c1d0d9eb45d1865885ff6ecb45f2ea30345e5f0c248c68` |
| `data/processed/metadata/label_encoder.json` | 11 822 | `80e84e68c9216bef6ee502b4977d9f961a173305af0374025479a8f338ec92cd` |
| `../archive (2)/metadata.pth` | 5 530 081 | `916a57ace3db14ac6b89b8238ccd97464d9050dae0c02221a9891a36ae5e1732` |
| `../archive (2)/imgs_test_128x128.pth` | 144 163 160 | `a62a237155a0b4864229cb4002649dc49613a56c781280b2fdce00251a2ddaf6` |
| `../archive (2)/imgs_test_256x256.pth` | 576 651 617 | `40d2d7b53ef5291470f34f1d49f1f4d76f506b696a54e29da5e35aac77264cc1` |
| `../archive (2)/glove_relevant_embeddings.pth` | 350 335 | `79bc6646ad64e1f203a81a920f704f43ad20b40f92992e8f96f2ab3e9ed60079` |
| `data/processed/text/caption_tfidf_vectorizer.joblib` | 567 899 | `0b745ebe3ad69e7341b9b696f156f1ccac433323ffac01a86aad01fbf986570c` |
| `models/phase3/image_only/best.pt` | 13 033 447 | `c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68` |
| `models/phase3/text_only/best.pt` | 46 784 241 | `966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f` |
| `models/phase4/fusion/f2/seed44.pt` | 2 857 885 | `0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57` |
| `models/phase4/fusion/selection.json` | 3 276 | `b76b77882aa7362de1665871ca829389bcdcf687b4047d27a01a78389c1b7568` |
| `data/reports/05_final_test_evaluation/metrics.json` | 17 982 | `c8047ade39d668d2acd9263675f9c78deae48969e3371431ec4f94f2c1e87d1e` |
| `data/reports/06_error_analysis/error_analysis_report.md` | 25 766 | `9119d63b6d2c98aad90c65ce027040cb2c0ba73a82db5ee0ddd9f847b31d3d06` |

## Annexe C — Verifications d'integrite

| ID | Statut | Verification | Detail |
|---|---|---|---|
| C01 | **OK** | Comptages zero-shot | 50 classes, 2 933 images, 29 330 captions ; 10 captions/image. |
| C02 | **OK** | Labels du CSV | Toutes les lignes ont `label = -1` ; `species_id` porte la vraie classe. |
| C03 | **OK** | Ordre metadata / CSV | `metadata.test_img_ids` est identique, dans le meme ordre, aux IDs du CSV. |
| C04 | **OK** | Classes metadata / CSV | `metadata.test_class_ids` est identique aux 50 `species_id` du CSV. |
| C05 | **OK** | Unicite des images | 2 933 `image_id` et 2 933 `image_ref` uniques ; aucun doublon interne. |
| C06 | **OK** | Fichiers d index | `zero_shot_image_ids.npy`, `zero_shot_image_rows.npy` et `zero_shot_caption_rows.npy` correspondent aux CSV. |
| C07 | **OK** | Captions | 29 330 lignes, 10 par image, `caption_id` unique. |
| C08 | **OK** | Captions vides | 0 caption vide apres nettoyage ; 4,34 % contiennent `<UNKNOWN>`. |
| C09 | **OK** | Tenseur 128 | `[2933, 3, 128, 128]`, `uint8`, min 0, max 255. |
| C10 | **OK** | Tenseur 256 | `[2933, 3, 256, 256]`, `uint8`, min 0, max 255. |
| C11 | **OK** | Alignement 256/128 | MAE moyenne 2,87 ; mediane 2,25 ; p99 10,52 ; max 22,24 ; 41 images > 10 (re-echantillonnage). |
| C12 | **OK** | Qualite des images | Aucune image quasi vide ; ecart-type minimal 0,048 ; statistiques pixel finies. |
| C13 | **OK** | Doublons zero-shot | 2 933 empreintes MD5 distinctes. |
| C14 | **OK** | Doublons zero-shot / Seen | 0 empreinte commune avec le pool Seen. |
| C15 | **OK** | Chevauchement des classes | 0 espece et 0 nom communs entre Seen et Unseen. |
| C16 | **OK** | Reconciliation Seen | 8 855 images officielles, 8 854 traitees ; 40 339 retiree ; 40 195 dans le Test Seen ; aucune des deux dans le zero-shot. |
| C17 | **OK** | Non-utilisation Phase 4 | Le manifeste des features indique `zero_shot_used: false` ; aucun feature zero-shot dans le cache. |
| C18 | **OK** | Compatibilite des tetes | F2, Image-only et E2 sortent 150 classes ; intersection avec les 50 noms Unseen = 0 (incompatibles par conception). |
| C19 | **WARN** | Couverture TF-IDF des noms | 0/50 noms Unseen avec underscores ; 34/50 avec espaces ; 1,26 feature en moyenne. |
| C20 | **WARN** | Couverture GloVe des noms | 50 % de tokens Unseen OOV ; 0/50 noms complets dans le vocabulaire. |
| C21 | **WARN** | Attributs CUB | Aucun fichier d'attributs CUB local ; methode attributs non realisable sans annotation supplementaire. |
| C22 | **WARN** | CLIP | Aucun poids CLIP local ; `transformers`, `open_clip`, `clip`, `timm` absents. |
| C23 | **WARN** | Captions et fuite | 18,6 % des captions zero-shot ont une correspondance exacte dans Seen train ; 2 noms complets Unseen apparaissent. |
| C24 | **INFO** | Hardware | CPU 6C/12T, RAM 14,88 Go, disque 51,3 Go libres, aucune CUDA ; benchmark CLIP aleatoire 0,076-0,088 s/image. |
| C25 | **OK** | Artefacts proteges | Les hashes F2, selection, Image-only, Text-only, metriques Test et rapport d'erreurs correspondent aux valeurs enregistrees. |
| C26 | **OK** | Actions de l audit | Aucun entrainement, aucune inference sur les donnees du projet, aucun telechargement, aucune modification des artefacts Phase 1-4. |

## References

- Wah, C., Branson, S., Welinder, P., Perona, P., Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. California Institute of Technology.
- Radford, A., Kim, J. W., Hallacy, C., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML.
- OpenCLIP : https://github.com/mlfoundations/open_clip
- CLIP (OpenAI) : https://github.com/openai/CLIP
