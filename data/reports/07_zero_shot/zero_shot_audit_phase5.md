# Audit Phase 5 — pool Unseen officiel

**Date :** 2026-12-08T16:15:40Z
**Nature :** audit en lecture seule, sans entraînement, sans inférence CLIP, sans modification des Phases 1–4.
**Statut :** **PASS** — 50 OK, 0 WARN, 0 FAIL, 2 INFO.

## 1. Résumé

- **2933 images** Unseen, **50 espèces**, **29330 descriptions**.
- Images par espèce : min **41**, max **60**, médiane **60.0**, moyenne **58.66**.
- Aucun chevauchement d'`image_id` avec Train, Validation ou Test Seen.
- Aucun `species_id` ni nom d'espèce commun avec les 150 classes Seen.
- Tenseur 128×128 : `(2933, 3, 128, 128)`, `torch.uint8` ; tenseur 256×256 : `(2933, 3, 256, 256)`, `torch.uint8`.
- Alignement 256/128 : MAE par image **3.15**, p99 **10.07**, maximum **20.41** (32/2933 images > 10 ; niveau de ré-échantillonnage, pas de désalignement).
- Aucun doublon exact interne ; aucun doublon exact avec le pool Seen.

## 2. Utilisation prévue

- **Source image CLIP :** tenseur 256×256, plus proche de la résolution native que le 128×128.
- **Prompts :** uniquement les 50 noms officiels d'espèces (underscores remplacés par des espaces), avec 7 templates anglais figés.
- **Captions Unseen :** non utilisées pour construire, sélectionner ou ajuster les prompts. Elles ne servent pas non plus à l'évaluation principale.
- **Labels Unseen :** scellés ; lus uniquement après écriture et hachage des prédictions, pour calculer les métriques.

## 3. Contrôles détaillés

| ID | Contrôle | Statut | Détail |
|---|---|---|---|
| `file_zero_shot_images.csv` | Présence du fichier zero_shot_images.csv | **OK** | C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\data\processed\splits\zero_shot_images.csv |
| `file_zero_shot_captions.csv` | Présence du fichier zero_shot_captions.csv | **OK** | C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\data\processed\splits\zero_shot_captions.csv |
| `file_zero_shot_image_ids.npy` | Présence du fichier zero_shot_image_ids.npy | **OK** | C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\data\processed\splits\zero_shot_image_ids.npy |
| `file_class_mapping.csv` | Présence du fichier class_mapping.csv | **OK** | C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\data\processed\metadata\class_mapping.csv |
| `file_label_encoder.json` | Présence du fichier label_encoder.json | **OK** | C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\data\processed\metadata\label_encoder.json |
| `file_imgs_test_128x128.pth` | Présence du fichier imgs_test_128x128.pth | **OK** | C:\Users\21624\Downloads\projetmultimodal\archive (2)\imgs_test_128x128.pth |
| `file_imgs_test_256x256.pth` | Présence du fichier imgs_test_256x256.pth | **OK** | C:\Users\21624\Downloads\projetmultimodal\archive (2)\imgs_test_256x256.pth |
| `file_metadata.pth` | Présence du fichier metadata.pth | **OK** | C:\Users\21624\Downloads\projetmultimodal\archive (2)\metadata.pth |
| `images_rows` | 2 933 images Unseen attendues | **OK** | 2933 lignes |
| `images_unique` | Unicité des image_id Unseen | **OK** | 2933 identifiants uniques |
| `images_species_n` | 50 espèces Unseen attendues | **OK** | 50 espèces |
| `images_labels` | label = -1 pour toutes les images Unseen | **OK** | Aucun label supervisé |
| `images_pool` | pool = zero_shot uniquement | **OK** | ['zero_shot'] |
| `images_split` | split = zero_shot uniquement | **OK** | ['zero_shot'] |
| `per_species_min` | Chaque espèce Unseen a au moins une image | **OK** | min=41, max=60, median=60.0 |
| `mapping_n` | 50 classes zero_shot dans class_mapping.csv | **OK** | 50 lignes |
| `mapping_sets` | Correspondance exacte des espèces CSV <-> mapping | **OK** | intersection=50 |
| `mapping_names` | Correspondance exacte des noms d'espèces | **OK** | Noms cohérents |
| `encoder_ids` | zero_shot_class_ids cohérents avec le CSV | **OK** | 50 ids |
| `encoder_order` | Ordre species_id identique (CSV, mapping, label_encoder) | **OK** | Ordre trié par species_id |
| `encoder_names` | zero_shot_species_names cohérents | **OK** | Ordre et noms identiques |
| `class_id_overlap` | Aucun species_id commun Seen / Unseen | **OK** | Intersection = 0 |
| `class_name_overlap` | Aucun nom d'espèce commun Seen / Unseen | **OK** | Intersection = 0 |
| `dataset_train_n` | Nombre d'images Seen train conforme | **OK** | 6197 images |
| `image_overlap_train` | Aucun image_id commun Unseen / train | **OK** | Intersection = 0 |
| `dataset_val_n` | Nombre d'images Seen val conforme | **OK** | 1328 images |
| `image_overlap_val` | Aucun image_id commun Unseen / val | **OK** | Intersection = 0 |
| `dataset_test_n` | Nombre d'images Seen test conforme | **OK** | 1329 images |
| `image_overlap_test` | Aucun image_id commun Unseen / test | **OK** | Intersection = 0 |
| `image_overlap_all_seen` | Aucune image Unseen dans Train+Val+Test Seen | **OK** | Intersection = 0 |
| `captions_rows` | 29 330 descriptions Unseen attendues | **OK** | 29330 lignes |
| `captions_ids_unique` | caption_id unique | **OK** | 29330 identifiants |
| `captions_image_set` | Toutes les captions référencent les 2 933 images | **OK** | 2933 images |
| `captions_10_per_image` | Exactement 10 descriptions par image | **OK** | min=10, max=10 |
| `captions_nonempty` | Aucune description vide après nettoyage | **OK** | Toutes non vides |
| `captions_not_used` | Captions non utilisées pour les prototypes ZS-1/ZS-2 | **OK** | Les prompts utilisent uniquement les noms officiels d'espèces |
| `tensor128_shape` | Tenseur 128 : forme attendue | **OK** | (2933, 3, 128, 128) |
| `tensor256_shape` | Tenseur 256 : forme attendue | **OK** | (2933, 3, 256, 256) |
| `tensor128_dtype` | Tenseur 128 : dtype uint8 | **OK** | torch.uint8 |
| `tensor256_dtype` | Tenseur 256 : dtype uint8 | **OK** | torch.uint8 |
| `tensor128_range` | Tenseur 128 : valeurs 0-255 | **OK** | [0, 255] |
| `tensor256_range` | Tenseur 256 : valeurs 0-255 | **OK** | [0, 255] |
| `tensor_index_order` | tensor_index = 0..2932 dans l'ordre | **OK** | Ordre séquentiel exact |
| `metadata_order` | Ordre CSV = metadata.pth::test_img_ids | **OK** | 2933 identifiants |
| `npy_order` | Ordre CSV = zero_shot_image_ids.npy | **OK** | 2933 identifiants |
| `metadata_species` | species_id cohérent avec metadata.pth | **OK** | Correspondance image -> classe exacte |
| `tensor_alignment` | Alignement 256/128 (écart de ré-échantillonnage par image) | **OK** | MAE/image moyenne=3.15, médiane=2.63, p99=10.07, max=20.41, images>10=32/2933 |
| `images_not_constant` | Aucune image quasi constante | **OK** | std min=12.3371, max=103.4029 |
| `images_no_duplicates` | Aucun doublon exact interne Unseen | **OK** | 0 doublons |
| `images_no_cross_pool_duplicates` | Aucun doublon exact Unseen / Seen (128×128) | **OK** | 0 doublons |
| `resolution_note` | Résolution disponible | **INFO** | Tenseurs 128×128 et 256×256 déjà ré-échantillonnés en carré ; les images originales CUB ne sont pas utilisées. CLIP recevra le tenseur 256×256, redimensionné/croppé à 224×224 par le processor officiel. |
| `aspect_ratio_note` | Géométrie des tenseurs | **INFO** | Le ré-échantillonnage carré des tenseurs a pu modifier le ratio d'aspect des images originales ; cette limite est documentée et identique pour ZS-1 et ZS-2. |

## 4. Distribution par espèce

| species_id | Espèce | Images |
|---:|---|---:|
| 0 | Black_footed_Albatross | 60 |
| 3 | Groove_billed_Ani | 60 |
| 5 | Least_Auklet | 41 |
| 7 | Rhinoceros_Auklet | 48 |
| 8 | Brewers_Blackbird | 59 |
| 13 | Indigo_Bunting | 60 |
| 22 | Brandts_Cormorant | 59 |
| 28 | American_Crow | 60 |
| 30 | Black_billed_Cuckoo | 60 |
| 32 | Yellow_billed_Cuckoo | 59 |
| 33 | Gray_crowned_Rosy_Finch | 59 |
| 34 | Purple_Finch | 60 |
| 35 | Northern_Flicker | 60 |
| 36 | Acadian_Flycatcher | 59 |
| 37 | Great_Crested_Flycatcher | 60 |
| 42 | Yellow_bellied_Flycatcher | 59 |
| 48 | Boat_tailed_Grackle | 60 |
| 50 | Horned_Grebe | 60 |
| 52 | Western_Grebe | 60 |
| 65 | Western_Gull | 60 |
| 71 | Pomarine_Jaeger | 60 |
| 78 | Belted_Kingfisher | 60 |
| 82 | White_breasted_Kingfisher | 60 |
| 83 | Red_legged_Kittiwake | 53 |
| 85 | Pacific_Loon | 60 |
| 90 | Mockingbird | 60 |
| 94 | Baltimore_Oriole | 60 |
| 95 | Hooded_Oriole | 60 |
| 97 | Scotts_Oriole | 60 |
| 100 | White_Pelican | 50 |
| 101 | Western_Wood_Pewee | 60 |
| 102 | Sayornis | 60 |
| 111 | Great_Grey_Shrike | 60 |
| 113 | Black_throated_Sparrow | 60 |
| 118 | Field_Sparrow | 59 |
| 120 | Grasshopper_Sparrow | 60 |
| 129 | Tree_Sparrow | 60 |
| 134 | Bank_Swallow | 59 |
| 137 | Tree_Swallow | 60 |
| 146 | Least_Tern | 60 |
| 155 | White_eyed_Vireo | 60 |
| 162 | Cape_May_Warbler | 60 |
| 164 | Chestnut_sided_Warbler | 60 |
| 165 | Golden_winged_Warbler | 59 |
| 179 | Wilsons_Warbler | 60 |
| 182 | Northern_Waterthrush | 60 |
| 184 | Bohemian_Waxwing | 60 |
| 185 | Cedar_Waxwing | 60 |
| 186 | American_Three_toed_Woodpecker | 50 |
| 196 | Marsh_Wren | 60 |

## 5. Limites identifiées

- Les images sont des tenseurs carrés 128×128 / 256×256 déjà ré-échantillonnés ; le ratio d'aspect original a pu être modifié.
- CLIP utilise son prétraitement officiel (redimensionnement 224 + recadrage central 224), qui peut retirer une partie des bords.
- Le pool Unseen ne contient pas d'images originales haute résolution dans ce dépôt.
- Aucune annotation d'attributs CUB n'est disponible localement.
- CLIP a été pré-entraîné sur des données web externes : le risque de contamination par pré-entraînement ne peut pas être exclu.

## 6. Décision

**Audit validé : le protocole ZS-1 / ZS-2 peut être exécuté dans le répertoire Phase 5 isolé.**
