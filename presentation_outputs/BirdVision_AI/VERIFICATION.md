# Contrôle qualité — BirdVision AI

## Fichiers livrés

- **PowerPoint modifiable 16:9 :** `BirdVision_AI_presentation.pptx`
- **Contenu + notes orales :** `presentation_content.md`
- **Métriques + sources :** `metrics_used.csv`, `metrics_used.md`
- **Inventaire des sources :** `source_inventory.md`
- **Figures générées :** `charts/`
- **Figures retravaillées :** `reworked_figures/`
- **Figures existantes réutilisées :** `reused_figures/`, `reused_figures.txt`
- **Rendu de vérification :** `rendered_check/`, `BirdVision_AI_presentation_rendered_check.pdf`

## Vérifications automatiques effectuées

| Contrôle | Résultat |
|---|---:|
| Diapositives | **41** |
| Notes du présentateur | **41 / 41** |
| Diapositives avec sources | **41 / 41** |
| Format | PowerPoint `.pptx`, 16:9 |
| Métriques documentées | **358** entrées sourcées |
| Graphiques générés | **25** |
| Figures existantes réutilisées | **21** |
| Images embarquées valides | **40** |
| Limites des formes | **0 dépassement** |
| Texte rendu tronqué / débordant | **0 détection** |
| Tableaux incohérents | **0** |
| Liens d'images du projet | **0 manquant** |
| Originaux modifiés | **0** |
| Originaux ajoutés | **0** |
| Originaux supprimés | **0** |
| Originaux ajoutés + supprimés + modifiés + déplacés | **0** |

### Couverture exigée

- Six phases + application.
- `dataset_images.csv`, `dataset_captions.csv`, colonnes réelles et jointures.
- Image + texte préprocessing, TF-IDF, GloVe.
- Image-only, E1, E2, E3, E4.
- Toutes les métriques disponibles ; les absences sont marquées `non calculé / non sauvegardé`.
- Validation / test interne / strict subset.
- Validation strict vs classes présentes vs 150 classes.
- F1 / F2 / F3, seeds 42/43/44, F2 seed 44.
- F2 checkpoint SHA-256.
- Test scellé, 163 contrôles.
- Bootstrap, McNemar, Holm, ECE.
- Analyse par espèce, confusion, erreurs très confiantes.
- CLIP ViT-B/32, ZS-1 / ZS-2, prompts, cosinus, scellement, 12 contrôles, 415 artefacts inchangés.
- `Sayornis`, `Acadian_Flycatcher`, `Scotts_Oriole`, `Brewers_Blackbird`.
- Streamlit F2, validation, limites.
- Limites, contradictions, perspectives.
- Notes orales pour chaque diapositive.

### Corrections scientifiques de vérification

- `f1_weighted` est distinct de `precision_weighted`.
- `precision_weighted`, `recall_weighted`, `f1_weighted` ne sont pas confondus avec les versions macro.
- Validation, test interne, strict subset et 50 classes Unseen restent séparés.
- F2 moyenne trois seeds n'est pas F2 seed 44.
- Test strict `n=373` n'est pas validation strict `n=369`.
- F1 classes présentes, F1 sur 150 classes et F1 strict val/test sont explicitement distingués.
- Le zéro-shot CLIP n'est pas comparable directement à F2.
- L'ECE Validation n'est pas présenté comme ECE Test.
- Confiance correcte / incorrecte (Test interne) n'est pas mélangée avec calibration (Validation).
- `Sayornis` est un genre, pas une espèce.
- CLIP reçoit une source 256×256 et applique une entrée CLIP 224×224.
- Image-only reçoit des images 128×128.
- Le `README` obsolète n'a pas été modifié.

## Métriques ou figures introuvables / non calculées

### Métriques
- **E1 / E3 / E4 test interne :** non évalués.
- **E1 Loss CE Validation :** non sauvegardée.
- **E1 `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **E2 `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **E3 `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **E4 `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **Image-only `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **F1 tardive `precision_weighted` / `recall_weighted` Validation :** non sauvegardées.
- **F2 / F3 moyennes `precision_macro` :** non publiées dans `seed_metrics.csv`.
- **Image-only test strict :** non calculé.
- **E2 test strict `precision_weighted` / `recall_weighted` :** non sauvegardés.
- **F1 macro strict test + Loss etc. non applicables :** marqués absents.
- **ECE test interne :** non calculé.
- **Variance de re-run F2 / CLIP :** non mesurée.
- **Sensibilité aux prompts CLIP :** non mesurée.

La liste exacte est produite par le filtre `non calculé / non sauvegardé` dans `metrics_used.csv`
et synthétisée dans `missing_metrics.csv`.

### Figures
- Aucune figure existante demandée n'a été introuvable.
- Aucune capture d'écran Streamlit n'existe dans le dépôt ; aucune n'a été inventée.
- L'image CUB `hero_goldfinch.png` n'est pas présentée comme capture d'écran de l'application.
- L'inspection **humaine** du rendu reste recommandée. Cette mission dispose d'une vérification automatique et d'un rendu PowerPoint, mais pas d'une inspection visuelle par le modèle.

## Intégrité
Snapshot SHA-256 de **540 fichiers originaux** avant / après création de la présentation :
- `added: []`
- `removed: []`
- `modified: []`
- Aucun original n'a été renommé.
- Tous les nouveaux fichiers sont confinés à `presentation_outputs/BirdVision_AI/`.
