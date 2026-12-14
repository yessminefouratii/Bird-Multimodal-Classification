# 07 — Application Streamlit « Avifaune »

**Nom affiché :** Avifaune — classification multimodale des oiseaux
**Modèle servi :** F2 seed 44 (`models/phase4/fusion/f2/seed44.pt`)
**Périmètre :** 150 classes Seen, image + 1 à 10 descriptions anglaises
**Sources :** `streamlit_app/`, `streamlit_app/README.md`

---

## 1. Objectif de l'application

L'application transforme le modèle F2 en **démonstrateur interactif** :

1. l'utilisateur téléverse une photographie JPG/JPEG/PNG ;
2. il saisit une ou plusieurs descriptions en anglais (une par ligne) ;
3. l'application exécute **le vrai pipeline F2**, sans approximation ;
4. elle affiche un Top-5, les scores softmax et les détails du calcul.

Elle ne réentraîne rien, ne modifie aucun artefact et ne télécharge aucun modèle
au moment de l'inférence.

> **Ce n'est pas un système de production.** Les scores ne sont pas calibrés,
> les 50 espèces Unseen ne sont pas reconnues, et l'avis d'un ornithologue reste
> nécessaire.

---

## 2. Architecture du code

```mermaid
flowchart TD
    A[app.py<br/>Accueil] --> B[pages/1_Classification.py]
    A --> C[pages/2_A_propos.py]
    B --> D[services/runtime.py<br/>cache_resource]
    D --> E[services/prediction.py<br/>chargement vérifié]
    B --> F[services/preprocessing.py<br/>image + texte]
    F --> G[services/inference.py<br/>pipeline F2]
    E --> G
    G --> H[components/results.py<br/>Top-5 + détails]
    B --> I[components/charts.py<br/>graphique Altair]
    A --> J[components/layout.py<br/>thème + sidebar]
    K[services/project_data.py] --> A
    K --> B
```

| Dossier | Fichier | Rôle |
|---|---|---|
| `streamlit_app/` | `app.py` | Page d'accueil, KPI, argumentaire |
| `pages/` | `1_Classification.py` | Upload, saisie, analyse |
| `pages/` | `2_A_propos.py` | Contexte, méthodologie, limites |
| `components/` | `layout.py` | Thème, sidebar, cartes, KPI |
| `components/` | `results.py` | Résultat, Top-5, détails, état vide |
| `components/` | `charts.py` | Barres horizontales Altair |
| `components/` | `visuals.py` | Hero, collage, schéma pipeline |
| `services/` | `config.py` | Chemins, hashes, contraintes |
| `services/` | `prediction.py` | Chargement strict des 3 checkpoints |
| `services/` | `runtime.py` | Bundle en `st.cache_resource` |
| `services/` | `preprocessing.py` | Validation image + texte |
| `services/` | `inference.py` | Pipeline F2 réel |
| `services/` | `project_data.py` | Catalogue de classes, métriques |
| `styles/` | `main.css` | Thème vert forêt / sage / beige |
| `assets/` | 4 PNG | Favicon et images réelles CUB |

---

## 3. Chargement vérifié des artefacts

### 3.1 Chemins

```python
# streamlit_app/services/config.py
F2_CHECKPOINT      = PROJECT_ROOT / "models/phase4/fusion/f2/seed44.pt"
IMAGE_CHECKPOINT   = PROJECT_ROOT / "models/phase3/image_only/best.pt"
TEXT_CHECKPOINT    = PROJECT_ROOT / "models/phase3/text_only/best.pt"
TFIDF_VECTORIZER   = PROJECT_ROOT / "data/processed/text/caption_tfidf_vectorizer.joblib"
CLASS_MAPPING      = PROJECT_ROOT / "data/processed/metadata/class_mapping.csv"
```

### 3.2 Empreintes SHA-256

| Artefact | SHA-256 attendu |
|---|---|
| F2 seed 44 | `0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57` |
| Image-only | `c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68` |
| Text-only E2 | `966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f` |

Au démarrage, `prediction.py` recalcule le hash de chaque fichier. Si un hash
diffère, une `ArtifactError` est levée : l'application refuse de servir un
modèle inconnu. C'est une garantie d'intégrité, pas une simple hygiène.

### 3.3 Reconstruction exacte des architectures

Les classes utilisées sont **celles du code source**, pas des copies :

```python
from src.phase3.model import build_model as build_image_model
from src.phase3_text.model import TFIDFMLP
from src.phase4.fusion import EarlyFusion, expected_parameter_count
```

Le chargement vérifie aussi le nombre de paramètres attendu (236 950 pour F2).
Une architecture reconstruite approximativement produirait des prédictions
silencieusement fausses ; ce contrôle l'empêche.

---

## 4. Pipeline d'inférence réel

### 4.1 Image

```text
JPG/PNG
  └─ EXIF transpose (orientation)
       └─ conversion RGB (fond crème si alpha)
            └─ Resize 128×128
                 └─ ToTensor
                      └─ Normalize(ImageNet)
                           └─ (1, 3, 128, 128)
```

Puis :

```text
MobileNetV3-Small gelé
  └─ GAP 576
       └─ Linear(576→512) + Hardswish
            └─ v512 (512)
```

### 4.2 Texte

```text
1 à 10 lignes
  └─ clean_text (minuscules, ponctuation, <UNKNOWN>)
       └─ text_for_tfidf (stop words retirées)
            └─ TF-IDF ajusté sur Train (15 073)
                 └─ moyenne des lignes
                      └─ normalisation L2
                           └─ E2 gelé
                                └─ Linear(15073→256) + ReLU
                                     └─ h256 (256)
```

```python
# streamlit_app/services/preprocessing.py
tfidf = vectorizer.transform(tfidf_texts)      # matrice (n, 15073)
mean = np.asarray(tfidf.mean(axis=0))            # moyenne des descriptions
mean = mean / max(np.linalg.norm(mean), 1e-12)   # L2
```

### 4.3 Fusion

```text
LayerNorm(512) + LayerNorm(256)
  └─ concat 768
       └─ Linear(768→256)
            └─ GELU
                 └─ Dropout(0.3)  [inactif en eval]
                      └─ Linear(256→150)
                           └─ softmax float64
                                └─ Top-5
```

Le softmax est calculé en **float64**, comme dans l'évaluation Phase 4, pour
éviter les différences d'arrondi entre l'application et les métriques.

```python
# streamlit_app/services/inference.py
logits = model(v512, h256)
scores = phase4_softmax(logits.numpy().astype(np.float64))
```

### 4.4 Ce que l'application ne fait pas

- elle n'applique **aucune augmentation** ;
- elle n'utilise **pas** le tenseur 256×256 ni CLIP ;
- elle ne recalibre pas les scores ;
- elle ne modifie pas le checkpoint ;
- elle ne fait pas de zero-shot.

---

## 5. Validation des entrées

### 5.1 Image

| Contrainte | Valeur |
|---|---|
| Extensions | `jpg`, `jpeg`, `png` |
| MIME | `image/jpeg`, `image/png` |
| Taille max | **15 Mo** |
| Pixels max | **30 000 000** (30 Mpx) |
| Taille min | 32×32 |
| Canaux | 3 (RGB) |
| EXIF | Orientation appliquée |
| Transparence | Fond crème, pas de noir |
| Image uniforme | Avertissement si écart-type < 1,5 |

```python
if width < 32 or height < 32:
    raise InputError("L'image est trop petite (minimum 32 × 32 pixels).")
if width * height > 30_000_000:
    raise InputError("L'image est trop grande. Utilisez une image de moins de 30 mégapixels.")
```

### 5.2 Texte

| Contrainte | Valeur |
|---|---|
| Nombre de descriptions | 1 à 10 |
| Langue | Anglais (le modèle a appris sur CUB anglais) |
| Découpage | Une description par ligne |
| Lignes vides | Ignorées |
| Termes reconnus | Au moins 1, sinon erreur |
| Stop words seules | Refusées |

```python
if not descriptions:
    raise InputError("Ajoutez une description de l'oiseau avant de lancer l'analyse.")
```

### 5.3 Pourquoi ces limites ?

- **15 Mo** : au-delà, le décodage et le redimensionnement peuvent saturer la
  mémoire d'un CPU modeste.
- **30 Mpx** : protège contre les « decompression bombs ».
- **10 descriptions** : le modèle a été entraîné avec exactement 10 descriptions
  par image ; au-delà, la moyenne TF-IDF sort de la distribution apprise.
- **Anglais** : les descriptions CUB sont anglaises ; un texte français produit
  des tokens hors vocabulaire et une prédiction peu fiable.

---

## 6. Interface et expérience utilisateur

### 6.1 Page d'accueil (`app.py`)

- hero avec collage d'oiseaux réels ;
- 4 KPI : 200 espèces, 2 modalités, 11 787 images, accuracy F2 71,48 % ;
- explication des deux modalités ;
- présentation de F2 (236 950 paramètres) ;
- résultats du Test interne ;
- périmètre « couvert / hors périmètre » ;
- appel à l'action vers la classification.

### 6.2 Page Classification

- upload d'image avec aperçu ;
- exemples de descriptions pré-remplies (petit oiseau jaune, grand oiseau blanc,
  colibri iridescent) ;
- bouton « Analyser » ;
- affichage du Top-5 sous forme de barres et de cartes ;
- scores softmax bruts, sans qualification de « probabilité calibrée » ;
- bouton de réinitialisation ;
- messages d'erreur clairs, sans trace technique.

### 6.3 Page À propos

- contexte CUB-200-2011 ;
- méthodologie des phases ;
- résultats et limites ;
- avertissement scientifique.

### 6.4 Gestion des erreurs

| Exception | Origine | Comportement |
|---|---|---|
| `InputError` | Entrée invalide | Message utilisateur |
| `ArtifactError` | Hash/architecture invalide | Blocage, message |
| `ProjectDataError` | CSV/JSON absent | Message, valeurs de secours |
| `InferenceError` | Erreur interne | Message générique |
| `UnidentifiedImageError` | Fichier corrompu | Message clair |

Aucune stack trace n'est affichée à l'utilisateur.

---

## 7. Lancement et vérification

### 7.1 Commande

```bash
streamlit run streamlit_app/app.py
```

Depuis la racine `bird_multimodal_project/`.

### 7.2 Test de fumée

```bash
python -c "from streamlit.testing.v1 import AppTest; AppTest.from_file('streamlit_app/app.py').run()"
```

### 7.3 Ce qui a été vérifié pendant cette documentation

| Élément | Statut |
|---|---|
| Code présent et cohérent | Oui, lu intégralement |
| Hashes déclarés | Oui, cohérents avec les rapports |
| Checkpoints présents | Oui |
| Application démarrée pendant la mission | **Non** (mission en lecture seule) |
| Test `AppTest` exécuté pendant la mission | **Non** |

> Le démarrage de l'application n'était pas nécessaire pour documenter son
> fonctionnement. Le code et les artefacts ont été vérifiés statiquement.

---

## 8. Dépendances

| Paquet | Version installée | Déclaré dans `requirements.txt` |
|---|---|---|
| streamlit | 1.68.0 | `>=1.68` ✅ |
| altair | 6.3.0 | `>=5.0` ✅ |
| torch | 2.15.0+cpu | `>=2.0` ✅ |
| torchvision | 0.29.2+cpu | `>=0.15` ✅ |
| numpy | 2.4.6 | `>=1.26` ✅ |
| pandas | 3.1.1 | `>=2.0` ✅ |
| Pillow | 13.0.0 | `>=10.0` ✅ |
| joblib | 1.6.0 | `>=1.3` ✅ |
| transformers | 5.27.0 | ❌ **absent** |
| huggingface_hub | 2.6.0 | ❌ **absent** |
| psutil | 7.2.2 | ❌ **absent** |

`transformers` n'est pas requis par l'application Streamlit elle-même, mais il
est requis par la Phase 5. Il devrait figurer dans les dépendances du projet.

---

## 9. Limites de l'application

| Limite | Impact |
|---|---|
| 150 classes Seen seulement | Les 50 Unseen ne sont jamais proposées |
| Texte anglais | Un texte français dégrade la prédiction |
| Scores non calibrés | La confiance affichée n'est pas une probabilité fiable |
| Pas de rejet | Toute image reçoit une classe, même hors distribution |
| Pas de détection d'oiseau | Une photo sans oiseau produit quand même un Top-5 |
| 128×128 | Détails fins perdus |
| CPU | Latence de quelques secondes |
| Pas de persistance | Aucun historique des analyses |
| Pas d'authentification | Démonstrateur local, pas un service public |
| Pas de tests automatisés complets | Seul le test de fumée est documenté |

---

## 10. Ce qui reste à vérifier

- Le test `AppTest` n'a pas été relancé ; son résultat n'est pas consigné dans
  un fichier de rapport.
- La latence exacte sur la machine cible n'est pas mesurée dans un fichier.
- Les captures d'écran de l'interface ne sont pas archivées dans `data/reports/`.
- Le comportement sur un texte français est dégradé par construction, mais aucun
  test quantitatif n'a été réalisé.
- L'application ne vérifie pas que l'image contient réellement un oiseau.

---

## 11. Diagramme de séquence utilisateur

```mermaid
sequenceDiagram
    actor U as Utilisateur
    participant UI as Streamlit
    participant P as preprocessing
    participant R as runtime
    participant I as inference
    U->>UI: upload image + descriptions
    UI->>P: load_image_bytes + parse_descriptions
    P-->>UI: tenseur 1x3x128x128 + h256
    UI->>R: get_model_bundle()
    R-->>UI: F2 + E2 + Image-only + TF-IDF
    UI->>I: predict_bird(image, text)
    I->>I: v512, h256, concat, F2, softmax
    I-->>UI: Top-5 + scores
    UI-->>U: cartes + barres + détails
```
