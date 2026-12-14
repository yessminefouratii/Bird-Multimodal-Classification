# Phase 3 — Modèle Image-only : classification de 150 espèces d'oiseaux

**Modèle :** MobileNetV3-Small (poids ImageNet) + tête personnalisée  
**Date du rapport :** 2026-12-05 22:49:53  
**Checkpoint évalué :** `C:\Users\21624\Downloads\projetmultimodal\bird_multimodal_project\models\phase3\image_only\best.pt`  
**Étape du checkpoint :** finetune (époque globale 19)  
**Meilleur F1 macro Validation :** 44,41 %  
**F1 macro Test interne :** 44,40 %

> Ce rapport ne décrit pas une architecture théorique : il synthétise un modèle réellement entraîné, sélectionné sur Validation et évalué une seule fois sur le Test interne. Aucune donnée textuelle, aucun caption, aucun TF-IDF et aucun GloVe n'ont été utilisés. Le split zero-shot n'a jamais été chargé.

## 1. Objectif et périmètre

L'objectif est de prédire l'espèce d'un oiseau à partir de sa seule photographie, parmi les 150 classes supervisées du projet. Le modèle doit apprendre des indices visuels — morphologie, bec, plumage, couleurs, forme de la tête et des ailes — sans aucune description textuelle. Il s'agit donc d'un classifieur **image-only** strict.

Le modèle n'utilise ni les 2 933 images zero-shot, ni les 50 classes non supervisées. Le Test interne est un split supervisé distinct, utilisé uniquement pour l'évaluation finale. Il n'a servi ni à choisir les hyperparamètres, ni à sélectionner le checkpoint.

## 2. Données et splits

| Split | Images | Classes | Rôle |
|---|---|---|---|
| Train | 6 197 | 150 | Apprentissage des paramètres |
| Validation | 1 328 | 150 | Sélection du meilleur checkpoint (F1 macro) |
| Test interne | 1 329 | 150 | Évaluation finale, une seule fois |
| Zero-shot | 2 933 | 50 | Non utilisé pour ce modèle |

Les trois splits supervisés proviennent du tenseur `imgs_train_val_128x128.pth` `(8 855, 3, 128, 128)`, en `uint8`. Les images sont RGB, de taille 128×128. Le préflight a vérifié que les effectifs sont exactement 6 197 / 1 328 / 1 329, que chaque split couvre les labels 0–149, que les `image_id` ne se recoupent pas et que le mapping `class_mapping.csv` est cohérent (aucun écart de `species_id` ni de `species_name`).

Les 150 classes supervisées comptent 44 à 60 images au total (moyenne 59,03). Le Train en contient 31 à 42 par classe, la Validation 7 à 9 et le Test interne 6 à 9. Le doublon exact 40339 a été retiré en Phase 2 ; l'image 40195 est conservée dans le Test interne. Les classes sont donc raisonnablement équilibrées, ce qui justifie l'usage du F1 macro.

Le tenseur `imgs_test_128x128.pth` ne contient que les images zero-shot ; il n'a jamais été ouvert par les scripts de cette phase. Le Test interne est bien le split `test` du tenseur train/val, et non le tenseur zero-shot.

## 3. Architecture

MobileNetV3-Small pré-entraîné sur ImageNet, suivi d'un Global Average Pooling (576 dimensions), d'un Dropout 0,2, d'une couche Linear 576→512, d'une activation Hardswish, d'un Dropout 0,3 et d'une couche Linear 512→150.

| Élément | Configuration |
|---|---|
| Entrée | image RGB 128 × 128, normalisation ImageNet |
| Backbone | MobileNetV3-Small, poids `IMAGENET1K_V1` |
| Sortie backbone | 576 × 4 × 4 |
| Global Average Pooling | 576 dimensions |
| Dropout 1 | 0,2 |
| Couche intermédiaire | Linear 576 → 512 |
| Activation | Hardswish |
| Dropout 2 | 0,3 |
| Couche finale | Linear 512 → 150 |
| Sortie | 150 logits, une probabilité par espèce |

| Composant | Paramètres |
|---|---|
| Total | 1 299 382 |
| Tête de classification | 372 374 |
| Warm-up : paramètres entraînables | 372 374 |
| Fine-tuning : paramètres entraînables | 960 566 |
| Blocs dégelés | `features[10]` et `features[11]` |
| `features[12]` | gelé |

Le choix de MobileNetV3-Small est adapté à un environnement CPU : le modèle reste léger (environ 1,3 million de paramètres) tout en bénéficiant de représentations pré-entraînées sur ImageNet. Les poids ImageNet ne sont pas des poids CUB : le modèle doit donc transférer des représentations visuelles génériques vers les oiseaux.

## 4. Transfer learning et stratégie en deux étapes

Le transfer learning consiste à réutiliser un réseau entraîné sur un grand jeu d'images générique (ImageNet) et à l'adapter à une nouvelle tâche. Les premières couches apprennent des motifs visuels génériques (contours, textures, couleurs), tandis que les couches profondes se spécialisent. Ici, le backbone extrait une représentation de 576 dimensions, et la nouvelle tête apprend la frontière entre les 150 espèces.

### Warm-up

Pendant le warm-up, tout le backbone est gelé et seule la tête est entraînée. Cela évite de détruire les poids ImageNet par de grands gradients au début, lorsque la tête est encore aléatoire. Le modèle apprend d'abord à exploiter les caractéristiques visuelles déjà présentes.

### Fine-tuning

Le fine-tuning dégèle uniquement `features[10]` et `features[11]`, les deux derniers blocs InvertedResidual. `features[12]`, la convolution finale, reste gelée. Cette adaptation partielle limite le risque de surapprentissage et le coût CPU. Le backbone utilise un learning rate plus faible que la tête, afin de préserver les représentations pré-entraînées tout en les ajustant aux oiseaux.

## 5. Paramètres d'entraînement

| Paramètre | Warm-up | Fine-tuning |
|---|---|---|
| Époques | 5 | 15 max |
| Optimiseur | AdamW | AdamW |
| Learning rate backbone | — (gelé) | 0.0001 |
| Learning rate tête | 0.001 | 0.0005 |
| Weight decay | 0.0001 | 0.0001 |
| Loss | CrossEntropy, label smoothing 0,1 | CrossEntropy, label smoothing 0,1 |
| Batch size | 16 | 16 |
| `num_workers` | 0 | 0 |
| Early stopping | non | patience 4 sur F1 macro Validation |
| Sélection | F1 macro Validation | F1 macro Validation |

Le batch size de 16 a été vérifié sur un batch réel : environ 0,35 s pour une passe avant/arrière, avec une empreinte mémoire compatible avec la machine. Les DataLoader utilisent `num_workers=0` pour éviter la duplication mémoire et rester stable sur CPU. Les checkpoints et les historiques sont sauvegardés après chaque époque. Les courbes de loss et de F1 macro sont générées à partir des historiques réels.

La sélection du meilleur modèle repose exclusivement sur le **F1 macro de Validation**. Le F1 macro traite chaque espèce avec le même poids, ce qui évite qu'une classe majoritaire masque les difficultés sur les autres. Le Test interne n'intervient jamais dans cette sélection.

## 6. Résultats sur Validation

| Étape | Époque | Loss val. | Accuracy | F1 macro | F1 weighted | Top-3 | Top-5 |
|---|---|---|---|---|---|---|---|
| Meilleur warm-up | 4 | 3,3246 | 29,74 % | 27,37 % | 27,25 % | 49,10 % | 60,17 % |
| Meilleur fine-tuning | 14 | 2,7442 | 44,95 % | 44,41 % | 44,27 % | 67,85 % | 75,60 % |
| Meilleur global (checkpoint retenu) | 14 | 2,7442 | 44,95 % | 44,41 % | 44,27 % | 67,85 % | 75,60 % |

Le meilleur F1 macro de Validation est de **44,41 %**. Le checkpoint retenu provient de l'étape **finetune**, à l'époque **14** de cette étape (époque globale **19**). Le fine-tuning apporte un gain net de 17,04 points de pourcentage sur le F1 macro par rapport au meilleur warm-up. Le dégel des deux derniers blocs permet donc au modèle d'adapter des représentations visuelles de haut niveau aux espèces d'oiseaux.

![Courbes de loss](figures/training_curves_loss.png)

![Courbes de F1 macro](figures/training_curves_macro_f1.png)

![Courbes Top-3 et Top-5](figures/training_curves_topk.png)

Les courbes permettent de distinguer le warm-up (backbone gelé) du fine-tuning. Une loss de validation qui remonte alors que la loss d'entraînement diminue serait un signe de surapprentissage ; l'early stopping surveille spécifiquement le F1 macro de Validation, pas la loss.

## 7. Résultats sur le Test interne

**Évaluation unique**, après sélection du checkpoint sur Validation.

| Métrique | Valeur |
|---|---|
| Images évaluées | 1 329 |
| Accuracy | 44,70 % |
| Precision macro | 48,94 % |
| Recall macro | 44,80 % |
| F1 macro | 44,40 % |
| F1 weighted | 44,34 % |
| Top-3 accuracy | 64,71 % |
| Top-5 accuracy | 72,69 % |
| Loss CrossEntropy (sans label smoothing) | 2,2180 |

| Split | Images | Loss | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted | Top-3 | Top-5 |
|---|---|---|---|---|---|---|---|---|---|
| Validation (meilleur checkpoint) | 1 328 | 2,7442 | 44,95 % | 48,46 % | 45,07 % | 44,41 % | 44,27 % | 67,85 % | 75,60 % |
| Test interne (évaluation unique) | 1 329 | 2,2180 | 44,70 % | 48,94 % | 44,80 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % |

> La loss de Validation est calculée avec le label smoothing 0,1 utilisé pendant l'entraînement ; la loss de Test est une CrossEntropy standard, sans label smoothing. La comparaison des losses entre les deux splits est donc indicative.

L'écart entre Validation et Test interne reste faible (inférieur à 3 points de pourcentage), ce qui suggère une bonne stabilité de la généralisation.

Le F1 macro et le F1 weighted sont très proches, ce qui est cohérent avec des classes quasi équilibrées dans le Test (environ 9 images par espèce).

Le Top-5 (72,69 %) dépasse nettement le Top-1 (44,70 %), ce qui montre que le modèle hésite souvent entre plusieurs espèces visuellement proches : la bonne espèce reste fréquemment dans les cinq meilleures probabilités.

Le modèle atteint une performance **limitée** en F1 macro sur le Test interne. Le F1 macro de 44,40 % signifie que, en moyenne harmonique, chaque espèce est classée avec ce niveau de précision et de rappel. Le score Top-5 indique la proportion d'images pour lesquelles la bonne espèce figure parmi les cinq probabilités les plus élevées.

![Matrice de confusion](figures/confusion_matrix.png)

![Matrice de confusion normalisée](figures/confusion_matrix_normalized.png)

## 8. Espèces les mieux reconnues

Parmi les 150 espèces, **2** atteignent un F1 d'au moins 0,90, **15** un F1 d'au moins 0,75, et **60** un F1 d'au moins 0,50. **6** espèce(s) ont un F1 nul sur le Test.

| Espèce | Precision | Recall | F1 | Support Test |
|---|---|---|---|---|
| Eared Grebe | 100,00 % | 88,89 % | 94,12 % | 9 |
| Rose breasted Grosbeak | 100,00 % | 88,89 % | 94,12 % | 9 |
| Hooded Merganser | 88,89 % | 88,89 % | 88,89 % | 9 |
| Pied Kingfisher | 80,00 % | 88,89 % | 84,21 % | 9 |
| Red breasted Merganser | 80,00 % | 88,89 % | 84,21 % | 9 |
| Frigatebird | 87,50 % | 77,78 % | 82,35 % | 9 |
| Horned Lark | 87,50 % | 77,78 % | 82,35 % | 9 |
| Red bellied Woodpecker | 87,50 % | 77,78 % | 82,35 % | 9 |
| Downy Woodpecker | 87,50 % | 77,78 % | 82,35 % | 9 |
| Brown Creeper | 100,00 % | 66,67 % | 80,00 % | 9 |

Les meilleures espèces incluent Eared Grebe (94,1 %), Rose breasted Grosbeak (94,1 %), Hooded Merganser (88,9 %), Pied Kingfisher (84,2 %), Red breasted Merganser (84,2 %). Leurs scores élevés indiquent que leurs caractéristiques visuelles sont suffisamment distinctes pour le modèle à 128×128. Il faut toutefois rester prudent : avec environ 9 images de Test par espèce, un F1 parfait peut aussi refléter un échantillon particulièrement favorable.

## 9. Espèces les plus difficiles

| Espèce | Precision | Recall | F1 | Support Test |
|---|---|---|---|---|
| Shiny Cowbird | 0,00 % | 0,00 % | 0,00 % | 9 |
| Fish Crow | 0,00 % | 0,00 % | 0,00 % | 9 |
| California Gull | 0,00 % | 0,00 % | 0,00 % | 9 |
| House Sparrow | 0,00 % | 0,00 % | 0,00 % | 9 |
| Orange crowned Warbler | 0,00 % | 0,00 % | 0,00 % | 9 |
| Least Flycatcher | 0,00 % | 0,00 % | 0,00 % | 8 |
| Blue Grosbeak | 16,67 % | 11,11 % | 13,33 % | 9 |
| Philadelphia Vireo | 16,67 % | 11,11 % | 13,33 % | 9 |
| Louisiana Waterthrush | 16,67 % | 11,11 % | 13,33 % | 9 |
| Tennessee Warbler | 20,00 % | 11,11 % | 14,29 % | 9 |

Les espèces les plus difficiles incluent Shiny Cowbird (0,0 %), Fish Crow (0,0 %), California Gull (0,0 %), House Sparrow (0,0 %), Orange crowned Warbler (0,0 %). Un faible F1 peut provenir de plusieurs facteurs : ressemblance visuelle entre espèces, plumage juvénile ou saisonnier, pose, occlusion, arrière-plan, ou simplement d'un nombre limité d'images de Test. Avec 9 images par espèce, une seule erreur fait varier le rappel de façon importante ; les classements individuels doivent donc être lus comme des indicateurs, pas comme des vérités définitives.

![Classes les plus difficiles](figures/worst_classes_f1.png)

## 10. Erreurs fréquentes et paires confondues

La confusion la plus fréquente est : **Caspian Tern → Elegant Tern (5 images)**.

| Espèce réelle | Espèce prédite | Images | Taux dans l'espèce réelle |
|---|---|---|---|
| Caspian Tern | Elegant Tern | 5 | 55,6 % |
| California Gull | Ring billed Gull | 3 | 33,3 % |
| Common Raven | White necked Raven | 3 | 33,3 % |
| Fish Crow | Common Raven | 3 | 33,3 % |
| Glaucous winged Gull | California Gull | 3 | 33,3 % |
| House Wren | Winter Wren | 3 | 33,3 % |
| Kentucky Warbler | Common Yellowthroat | 3 | 33,3 % |
| Laysan Albatross | Long tailed Jaeger | 3 | 33,3 % |
| Parakeet Auklet | Crested Auklet | 3 | 37,5 % |
| Pelagic Cormorant | Red faced Cormorant | 3 | 33,3 % |
| Pied billed Grebe | Gadwall | 3 | 33,3 % |
| Ruby throated Hummingbird | Annas Hummingbird | 3 | 33,3 % |
| Rufous Hummingbird | Ruby throated Hummingbird | 3 | 33,3 % |
| Vermilion Flycatcher | Cardinal | 3 | 33,3 % |
| Vesper Sparrow | Sage Thrasher | 3 | 33,3 % |

Les principales confusions sont : Caspian Tern confondue avec Elegant Tern (5 images, 55,6 % des images de l'espèce réelle); California Gull confondue avec Ring billed Gull (3 images, 33,3 % des images de l'espèce réelle); Common Raven confondue avec White necked Raven (3 images, 33,3 % des images de l'espèce réelle); Fish Crow confondue avec Common Raven (3 images, 33,3 % des images de l'espèce réelle); Glaucous winged Gull confondue avec California Gull (3 images, 33,3 % des images de l'espèce réelle).

Certaines confusions sont réciproques : Annas Hummingbird ↔ Ruby throated Hummingbird (2 et 3 images); Artic Tern ↔ Common Tern (2 et 2 images). Ces paires suggèrent une forte ressemblance visuelle ou un cadrage insuffisant pour distinguer les critères discriminants.

Ces erreurs sont cohérentes avec les limites d'un classifieur visuel : deux espèces peuvent partager la même silhouette, la même coloration ou le même type de bec. À 128×128, les détails fins du plumage et certaines marques du visage peuvent être perdus. L'arrière-plan et la posture peuvent aussi dominer la décision.

![Paires confondues](figures/top_confused_pairs.png)

## 11. Exemples de prédictions

### Prédictions correctes

![Prédictions correctes](figures/correct_predictions.png)

### Prédictions incorrectes

![Prédictions incorrectes](figures/incorrect_predictions.png)

Les exemples incorrects sont choisis parmi les erreurs les plus confiantes. Ils sont particulièrement informatifs : le modèle ne se trompe pas au hasard, il peut être très confiant sur une espèce visuellement proche. Cela justifie une analyse des paires confondues plutôt qu'une simple accuracy globale.

## 12. Limites d'un modèle image-only

1. **Résolution limitée.** Les images 128×128 conservent la silhouette et les couleurs principales, mais perdent des détails fins (barres alaires, motifs du bec, anneaux oculaires) parfois nécessaires à la distinction d'espèces proches.
2. **Une seule image par décision.** Le modèle ne voit ni plusieurs poses, ni plusieurs individus, ni le contexte de la scène. Une image atypique peut suffire à provoquer une erreur.
3. **Ressemblance visuelle.** Certaines espèces partagent morphologie, plumage et habitat. Sans texte, le modèle ne peut pas s'appuyer sur une description explicite du bec, de la queue ou du comportement.
4. **Biais de contexte.** L'arrière-plan, la lumière, la saison et le cadrage peuvent être corrélés avec certaines classes dans les données d'entraînement. Le modèle peut apprendre ces régularités plutôt que les seuls traits de l'oiseau.
5. **Données limitées.** Environ 41 images d'entraînement par espèce et 9 images de Test. Les métriques par espèce sont donc sensibles à quelques erreurs.
6. **Pas de calibration probabiliste.** La confiance brute d'un réseau peut être surconfiante ; elle n'a pas été calibrée.
7. **Pas de test-time augmentation.** L'évaluation utilise une seule transformation déterministe, sans moyenne de plusieurs vues.
8. **Fine-tuning partiel.** Seuls `features[10]` et `features[11]` sont dégelés. Une adaptation plus profonde pourrait aider, mais coûterait plus de temps CPU et risquerait le surapprentissage.
9. **Pas de données zero-shot.** Le modèle ne peut pas reconnaître les 50 espèces non supervisées ; il est strictement limité aux 150 classes apprises.
10. **Pas de texte.** Le modèle ne peut pas exploiter les captions, qui pourraient pourtant décrire des traits discriminants absents ou peu visibles sur une photo.

## 13. Interprétation générale

Le modèle obtient **44,70 %** d'accuracy et **44,40 %** de F1 macro sur le Test interne. Le F1 weighted est de 44,34 %. L'écart entre Validation et Test interne reste faible (inférieur à 3 points de pourcentage), ce qui suggère une bonne stabilité de la généralisation. Le fine-tuning apporte un gain net de 17,04 points de pourcentage sur le F1 macro par rapport au meilleur warm-up. Le dégel des deux derniers blocs permet donc au modèle d'adapter des représentations visuelles de haut niveau aux espèces d'oiseaux.

Le Top-5 (72,69 %) dépasse nettement le Top-1 (44,70 %), ce qui montre que le modèle hésite souvent entre plusieurs espèces visuellement proches : la bonne espèce reste fréquemment dans les cinq meilleures probabilités. Les espèces les mieux reconnues sont Eared Grebe (94,1 %), Rose breasted Grosbeak (94,1 %), Hooded Merganser (88,9 %), Pied Kingfisher (84,2 %), Red breasted Merganser (84,2 %). Les plus difficiles sont Shiny Cowbird (0,0 %), Fish Crow (0,0 %), California Gull (0,0 %), House Sparrow (0,0 %), Orange crowned Warbler (0,0 %). Les confusions les plus fréquentes (Caspian Tern → Elegant Tern (5 images)) indiquent que le modèle dispose de représentations visuelles utiles, mais qu'il reste sensible aux espèces morphologiquement proches.

La comparaison warm-up / fine-tuning est importante : elle montre si le dégel des deux derniers blocs apporte une adaptation réelle ou si la tête seule suffit. Le fait que le checkpoint retenu provienne de l'étape **finetune** est une information concrète : la sélection n'a pas été faite par défaut, mais bien selon le F1 macro de Validation.

Enfin, le Test interne n'a été utilisé qu'une seule fois. Aucune décision de modèle, aucun réglage d'hyperparamètre et aucune sélection de checkpoint ne repose sur ce split. Les chiffres du Test sont donc une estimation honnête de la performance de généralisation, avec la réserve de la taille limitée de l'échantillon.

## 14. Conclusion et suites

Le modèle Image-only est réellement entraîné, sélectionné sur Validation et évalué sur le Test interne. Il respecte les contraintes : MobileNetV3-Small ImageNet, aucune donnée textuelle, aucun zero-shot, splits inchangés, sélection uniquement sur le F1 macro de Validation, sauvegarde après chaque époque.

Les prochaines étapes prévues du projet — modèle Text-only puis modèle Multimodal — ne sont pas lancées dans cette phase. Le présent rapport s'arrête au modèle visuel. Les artefacts produits peuvent servir de base de comparaison pour mesurer l'apport des descriptions textuelles et de la fusion multimodale.

## 15. Fichiers produits

| Fichier | Contenu |
|---|---|
| `models/phase3/image_only/best.pt` | Meilleur checkpoint selon le F1 macro Validation |
| `models/phase3/image_only/warmup_best.pt` | Meilleur checkpoint du warm-up |
| `models/phase3/image_only/finetune_best.pt` | Meilleur checkpoint du fine-tuning |
| `models/phase3/image_only/last.pt` | Dernier checkpoint, pour reprise |
| `models/phase3/image_only/history_warmup.csv` | Historique du warm-up |
| `models/phase3/image_only/history_finetune.csv` | Historique du fine-tuning |
| `models/phase3/image_only/config.json` | Configuration complète de l'entraînement |
| `models/phase3/image_only/model_summary.txt` | Résumé de l'architecture |
| `data/reports/03_model_training/image_only/preflight.json` | Contrôles préalables |
| `data/reports/03_model_training/image_only/smoke_test.json` | Test court avant entraînement |
| `data/reports/03_model_training/image_only/metrics.json` | Métriques Validation/Test |
| `data/reports/03_model_training/image_only/metrics_table.csv` | Tableau comparatif |
| `data/reports/03_model_training/image_only/classification_report.csv` | Rapport par espèce |
| `data/reports/03_model_training/image_only/confusion_matrix.csv` | Matrice de confusion |
| `data/reports/03_model_training/image_only/confusion_matrix_normalized.csv` | Matrice normalisée |
| `data/reports/03_model_training/image_only/predictions_test.csv` | Prédictions détaillées du Test |
| `data/reports/03_model_training/image_only/top_confused_pairs.csv` | Paires confondues |
| `data/reports/03_model_training/image_only/figures/` | Courbes, matrices et exemples |
| `data/reports/03_model_training/image_only/03_image_only_report.md` | Le présent rapport |

## 16. Reproductibilité

| Élément | Valeur |
|---|---|
| Graine | 42 |
| Python | 3.11.0 |
| PyTorch | 2.15.0+cpu |
| Torchvision | 0.29.2+cpu |
| Device | CPU |
| Threads | 6 |
| Batch size | 16 |
| `num_workers` | 0 |
| Tensor | `imgs_train_val_128x128.pth` |

Commandes utilisées :

```bash
python -m src.phase3.preflight
python -m src.phase3.train_image_only --smoke-test
python -m src.phase3.train_image_only --stage all
python -m src.phase3.evaluate_image_only --confirm-test
python -m src.phase3.report_image_only
```

L'évaluation du Test interne est protégée par le drapeau `--confirm-test` et par un marqueur `test_evaluated.json`. Une réévaluation nécessiterait explicitement `--overwrite`, ce qui rappelle qu'elle doit rester exceptionnelle.

---

*Rapport généré automatiquement à partir des artefacts réels d'entraînement et d'évaluation. Les valeurs numériques proviennent des historiques, de `metrics.json`, de `predictions_test.csv` et de `classification_report.csv`.*
