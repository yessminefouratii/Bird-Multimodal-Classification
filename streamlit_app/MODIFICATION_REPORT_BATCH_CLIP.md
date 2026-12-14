# Rapport de modification — Extensions Batch + Zero-Shot CLIP

## Périmètre
Ajout de **deux nouvelles sections indépendantes**, sans remplacement de la prédiction individuelle existante ni des pages « À propos ». Aucun checkpoint, dataset, résultat expérimental, notebook ou script des Phases 1–5 n'a été modifié. Aucun modèle n'a été entraîné ni fine-tuned.

---

## Fichiers créés

1. `streamlit_app/pages/3_Prediction_par_lot.py`
   - Page **Prédiction par lot — Classification d'un dataset**.
   - Import CSV, aperçu, sélection des colonnes, validation, images ZIP ou multiples, progression, tableau, erreurs, statistiques, distribution, export CSV.
2. `streamlit_app/services/batch_prediction.py`
   - Lecture CSV robuste (UTF-8/Latin-1, virgule/point-virgule).
   - Association sécurisée par nom ou chemin relatif ; pas de lecture arbitraire sur disque.
   - Archive ZIP en mémoire, sans extraction ; chemins ZIP protégés par accès à membre explicite ; doublons / images manquantes / erreurs par observation.
   - Classification **F2 seed 44** ; prétraitement image + TF-IDF + `h256` + `v512` + `EarlyFusion`.
   - Mini-batches techniques (1–64, défaut 8) ; `model.eval()`, poids gelés, `torch.inference_mode`.
   - Top-1 / Top-3 / Top-5, confiance top-1, erreurs ; `phase4_softmax` float64 ; ordre des classes inchangé.
   - Export UTF-8-BOM `CSV`.
3. `streamlit_app/pages/4_Zero_Shot_CLIP.py`
   - Page **Zero-Shot Bird Classification — CLIP**.
   - Une image JPG/JPEG/PNG ; image originale ; Top-5 ; scores cosinus ; graphique horizontal ; note non calibrée ; provenance.
4. `streamlit_app/services/clip_zero_shot.py`
   - **CLIP ViT-B/32** `openai/clip-vit-base-patch32`, révision Phase 5 exacte, gelé.
   - 50 classes `pool == zero_shot`, noms officiels, `_` → espace.
   - Sept prompts Phase 5 inchangés ; protocole **ZS-2** ; prototypes `clip_text_zs2.npy` lu en lecture seule ou recalculé en mémoire ; cache `unseen_classes.csv` lu en lecture seule.
   - CLIP processor officiel ; image RGB ; embeddings L2 ; similarité cosinus ; `argsort` stable ; aucun softmax ; aucune probabilité calibrée ; aucune caption ni label Unseen exploité pour prédire.
   - `st.cache_resource`.
5. `MODIFICATION_REPORT_BATCH_CLIP.md` — ce rapport.

---

## Fichiers modifiés

1. `streamlit_app/components/layout.py`
   - Conservation des liens existants ; ajout de deux liens sidebar : **Prédiction par lot**, **Zero-Shot CLIP**.
2. `requirements.txt`
   - Ajout `transformers>=4.30`, `huggingface_hub>=0.20` pour CLIP.
   - Aucune autre dépendance ajoutée.
3. Fichiers `__pycache__` Python peuvent avoir été créés / rafraîchis par les tests ; ils ne sont pas des artefacts scientifiques.

---

## Colonnes CSV exactes

### CSV d'entrée
Aucun nom précis n'est imposé. L'utilisateur choisit explicitement les colonnes réelles.

Rôles obligatoires pour F2 :

| Rôle interne | Contenu |
|---|---|
| `observation_id` | Identifiant d'origine. Sélection de la colonne ; contenu non inventé. Doublons signalés. |
| `image` | Nom ou chemin relatif. Sélection de la colonne. Correspondance insensible à la casse, `/` et `\` normalisés. |
| `description` | Texte anglais, 1 à 10 lignes, non vide. Sélection de la colonne. Aucune description inventée. |

Contraintes du texte héritées de `preprocessing.parse_descriptions` : une description par ligne, 800 caractères max / ligne, 5 000 caractères total, mots vides / termes inconnus ignorés seulement s'au moins une représentation TF-IDF exploitable reste.

Contraintes d'image héritées : JPG, JPEG, PNG ; 15 Mo / image ; 30 Mpx ; min 32×32 ; RGB ; transparence sur fond crème ; EXIF.

### CSV de sortie exact

```text
ID
Image
Description
Espèce prédite
Confiance
Top-3
Top-5
Statut
Erreur
```

- `Confiance` : score softmax top-1 brut, non calibré (vide en erreur).
- `Top-3`, `Top-5` : classes + scores, format `Espèce (score); ...` avec séparateur `; `.
- `Statut` : `succès` / `erreur`.
- `Erreur` : message par observation.
- `ID`, `Image`, `Description`, identifiant d'origine non perdu.
- Lignes en erreur conservées ; traitement des autres observations poursuivi.
- Statistiques : total, réussites, erreurs, images / observations non abouties, temps, doublons, distribution.

---

## Navigation
Navigation existante conservée. Ajouts :

1. Classification individuelle F2 existante — inchangée.
2. `pages/3_Prediction_par_lot.py` — Batch.
3. `pages/4_Zero_Shot_CLIP.py` — CLIP.
4. `pages/2_A_propos.py` — inchangée.

---

## Lancer

Depuis `bird_multimodal_project/` :

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app/app.py
```

Windows CPU compatible. Les checkpoints F2 / Image-only / E2, TF-IDF, mapping 150 classes, cache Phase 5 CLIP et prototypes ZS-2 doivent être présents. CLIP peut nécessiter un téléchargement de poids Hugging Face si le cache local est absent ; sinon cache local utilisé. Le cache `unseen_classes.csv` et `clip_text_zs2.npy` peut être recalculé **en mémoire** si absent, sans écrire de nouvel artefact.

---

# Tests effectués

## Intégrité du code
- `python -m py_compile ...` sur app, page individuelle, pages 3/4, services Batch/CLIP, layout.
- `python -m pip check` : aucune incompatibilité.
- `git` indisponible / dépôt non git ; intégrité vérifiée par snapshot **SHA-256 avant / après**.

## Test A — prédiction individuelle
Application `AppTest`, app → `pages/1_Classification.py`, image PNG 96×96, description anglaise.
- Sans exception.
- Résultat `PredictionResult`, Top-5, checkpoint F2 seed 44, `checkpoint_epoch=2`.
- Code individuel `1_Classification.py`, `inference.predict_bird`, prétraitement, checkpoints inchangés.

## Test B — Batch Prediction
Application `AppTest`, CSV temporaire en mémoire + archive ZIP temporaire en mémoire + image PNG. Aucun fichier utilisateur écrit dans le dépôt.
CSV test : `id`, `image`, `caption`.
Lignes : image valide, image manquante, description manquante, deux observations valides ; IDs + données d'origine vérifiés.
- CSV lecture + colonnes + aperçu.
- ZIP association.
- Un seul bouton lance le dataset.
- **3 succès / 2 erreurs** sur 5 observations dans le test construit ; erreurs `Image introuvable`, `Description manquante`.
- Succès Top-3 / Top-5 + confiance + espèce.
- Erreurs isolées ; observations valides traitées.
- Export `output_csv_bytes`.
- Mini-batches.
- Recherche `ID`, `Image`, `Description`, `Espèce prédite`, `Confiance`, `Top-3`, `Top-5`, `Statut`, `Erreur`.
- Une recherche de reproduction sur un cas vérifie que l'inférence batch rend les mêmes classes et scores que le pipeline F2 individuel lorsque image + description sont identiques (test technique, pas une nouvelle évaluation du Test scellé).

## Test C — Zero-Shot CLIP
Application `AppTest`, image PNG synthétique 96×96. Ce test vérifie la pipeline, **pas la précision**.
- Modèle CLIP chargé en local ; 398 tensors chargés par Transformers.
- Aucun exception applicative.
- 50 classes Unseen ; Top-5 ; scores + margin ; variante ZS-2.
- Scores non probabilités.

### Reproduction exacte Phase 5 — première image Unseen
Première image réelle `imgs_test_256x256.pth[0]`, transformée PNG en mémoire ; prototypes `clip_text_zs2.npy`.
- App Top-1/Top-5 **identiques** au `scores_zs2.npy[0]` sauvegardé.
- Écart numérique maximal sur les scores Top-5 : **5,96e-8** (précision float / PNG round trip), classes identiques.
- Aucune métrique nouvelle sur le dataset complet ; **pas de re-évaluation du zéro-shot**.

## Test D — intégrité
Snapshot SHA-256 de **647 fichiers** avant modification ; revérification après implémentation + tests.
- Checkpoint : 0 modification.
- `models/` : 0 ajout / suppression / modification.
- `data/` : 0 ajout / suppression / modification.
- `notebooks/`, `src/`, `scripts/` : 0 ajout / suppression / modification d'artefact original.
- Résultats expérimentaux : inchangés.
- Les seuls fichiers projet créés / modifiés concernent pages, services, navigation, dépendances, caches Python et ce rapport.

---

# Métriques / figures introuvables et limitations restantes
- Aucune nouvelle métrique d'accuracy calculée sur un dataset utilisateur sans labels.
- Scores batch **non calibrés**.
- Scores CLIP **cosinus, non probabilités**.
- CLIP **ZS-2** utilisé dans l'application ; ZS-1 reste disponible dans `get_clip_zero_shot_bundle` mais non exposé en UI, pour éviter un choix post hoc.
- CLIP Unseen exclusif ; aucune comparaison directe avec F2 150 classes.
- Descriptions batch en **anglais**, 1 à 10 lignes.
- F2 ne détecte pas si l'image contient un oiseau ni si l'espèce est hors des 150 classes Seen.
- CLIP ne détecte pas une image hors distribution ni l'absence d'oiseau ; il choisit toujours une des 50 classes Unseen.
- `Image introuvable`, `Image illisible`, format, taille, description, doublons : signalés sans perte des autres observations.
- Ambiguïtés ZIP si plusieurs membres partagent le même basename ; indiquer le chemin interne complet.
- CPU ; grands datasets limités par temps, mémoire pour l'archive ZIP importée par Streamlit, et taille d'upload ; mini-batches réduisent la mémoire d'inférence, pas le coût CPU total.
- Application non rendue visuellement inspectée dans cette mission ; tests AppTest + rendu de code, pas screenshot.
- `Sayornis`, `Acadian_Flycatcher`, erreurs taxonomiques Phase 5 restent des limites scientifiques.
- Aucune recalibration, aucun rejet d'Unseen, aucun fine-tuning.
