# Avifaune — Interface de classification multimodale des oiseaux

Interface Streamlit professionnelle du projet académique de classification
multimodale des espèces d'oiseaux (Master Data Science &amp; Engineering),
basé sur le dataset **CUB-200-2011**.

L'application permet de **téléverser une photographie** d'un oiseau au format
**JPG, JPEG ou PNG** et de la **croiser avec une ou plusieurs descriptions en
anglais**, puis de lancer l'analyse réelle du modèle de fusion **F2**.

---

## 1. Démarrage

### Commande exacte

```bash
streamlit run streamlit_app/app.py
```

La commande doit être exécutée depuis la racine du dépôt, à savoir depuis
`bird_multimodal_project/`.

### Prérequis

- Python 3.10 ou 3.11
- Dépendances : voir [`requirements.txt`](../requirements.txt)

Installation recommandée dans un environnement virtuel :

```bash
python -m venv .venv
source .venv/bin/activate  # Linux / macOS
# .venv\\Scripts\\activate    # Windows

python -m pip install -r requirements.txt
# Installation PyTorch CPU recommandée :
# python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Vérification rapide

```bash
python -c "from streamlit.testing.v1 import AppTest; AppTest.from_file('streamlit_app/app.py').run()"
```

L'application est ensuite accessible sur l'adresse affichée par Streamlit
généralement `http://localhost:8501`.

---

## 2. Architecture du code

```text
streamlit_app/
├── app.py                          # Page Accueil
├── pages/
│   ├── 1_Classification.py        # Page Classification multimodale
│   └── 2_A_propos.py               # Page À propos
├── components/
│   ├── layout.py                   # Page config, thème, sidebar, cartes, KPI
│   ├── visuals.py                  # Hero, collage d'images, schéma pipeline
│   ├── charts.py                   # Graphique horizontal Top-5 (Altair)
│   └── results.py                  # Résultat, Top-5, détails, état vide
├── services/
│   ├── config.py                   # Chemins, hash des artefacts, contraintes
│   ├── prediction.py               # Chargement strict des checkpoints F2 / E2 / Image-only
│   ├── runtime.py                  # Accès au bundle via st.cache_resource
│   ├── preprocessing.py           # Validation image + prétraitement textuel exact
│   ├── inference.py                # Pipeline F2 réel et scores softmax
│   └── project_data.py             # Métriques et catalogue de classes
├── styles/
│   └── main.css                    # Thème clair, vert forêt / sage / beige
├── assets/                         # Images réelles du validation CUB-200-2011
└── README.md
```

Séparation claire : **interface** (`pages/`, `components/`, `styles/`) /
**prétraitement** (`services/preprocessing.py`) / **inférence** (`services/inference.py`,
`services/prediction.py`) / **données statiques** (`services/project_data.py`).

Le modèle est chargé **une seule fois par session serveur** grâce à
`@st.cache_resource` et les checkpoints sont vérifiés par **empreinte SHA-256**
avant exécution.

---

## 3. Le pipeline d'inférence réel (F2 seed 44)

Le code de l'interface **réutilise les classes et fonctions** du projet
(`src.phase3`, `src.phase3_text`, `src.phase4`) ; aucun modèle n'est répliqué ni
approximé.

### 3.1 Entrée image

- Formats acceptés : **JPG, JPEG, PNG** (extension et type MIME contrôlés).
- Taille maximale : **15 Mo** et **30 millions de pixels** ; dimension minimale :
  **32 × 32 px**.
- Décodage via Pillow, transposition EXIF, conversion RGB (fond beige pour les
  PNG avec transparence), puis **transform de validation officiel** : **RGB 128 ×
  128**, normalisation ImageNet, **aucune augmentation**.
- Tensor : `(1, 3, 128, 128)` flottant.

### 3.2 Entrée textuelle

- L'utilisateur saisit **1 à 10 descriptions**, une par ligne, en anglais.
- Nettoyage via `src.text_preprocessing` (`clean_text`, `text_for_tfidf`) et
  vectorisation avec le **TF-IDF ajusté** (vocabulaire de **15 073 termes**) sur le
  train des Seen.
- Les lignes ne contenant que des mots vides sont ignorées (avec avertissement) ;
  si aucune ligne exploitable ne reste, une erreur lisible est affichée.
- Représentation : **moyenne des vecteurs TF-IDF** puis **normalisation L2**
  (identique à la direction utilisée pendant l'entraînement, les descriptions
  étant moyennées puis normalisées).
- Projection E2 gelée : `Linear(15 073 → 256)` + `ReLU`.

### 3.3 Fusion F2

1. Branche image gelée : MobileNetV3-Small → GAP **576** → `Linear(576 → 512)` →
   Hardswish → vecteur **512** (image), normalisé.
2. Branche texte gelée : E2 → `ReLU` → vecteur **256**, normalisé.
3. Fusion `EarlyFusion` : `LayerNorm(512) + LayerNorm(256) → concat 768 → Linear
   (768 → 256) → GELU → Dropout (0,30) → Linear (256 → 150).
4. Softmax (float64) sur les **150 classes Seen** → Top-5.

Le checkpoint F2 (`models/phase4/fusion/f2/seed44.pt`) charge ses branches
Image-only et Text-only E2 **en gel** pendant la fusion.

---

## 4. Résultats du modèle F2

Le modèle utilisé par l'interface est le checkpoint F2 `seed44.pt`, évalué une
seule fois sur le **Test interne** après sélection sur la validation.

| Modèle | Accuracy | Macro F1 | Weighted F1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|---:|
| Image-only · MobileNetV3 | 44,70 % | 44,40 % | 44,34 % | 64,71 % | 72,69 % |
| Text-only · E2 TF-IDF | 68,70 % | 67,98 % | 68,07 % | 86,00 % | 90,37 % |
| **F2 · Early Fusion** | **71,48 %** | **70,71 %** | **70,81 %** | **88,64 %** | **91,95 %** |

- Accuracy F2 : **71,48 %**
- Macro F1 : **70,71 %**
- Weighted F1 : **70,81 %**
- Top-3 : **88,64 %**
- Top-5 : **91,95 %**
- **Test interne : 1 329 images, 150 classes Seen**

Ces chiffres sont ceux du rapport de test interne du projet et ne sont pas une
validation externe.

> **Important :** les scores affichés par l'interface sont des **scores softmax
> bruts** du modèle, **non calibrés**. Ils servent à ordonner les hypothèses, pas à
> exprimer une probabilité certaine.

> Les **50 espèces Unseen** ne sont pas prises en charge : le modèle les classe
> toujours parmi les 150 classes Seen.

---

## 5. Utilisation de l'interface

1. **Accueil** : présentation du projet, des deux modalités, de F2 et des résultats.
2. **Classification** :
   - Import d'une image (JPG/JPEG/PNG) avec aperçu, nom, dimensions et taille.
   - Saisie d'une description en anglais, un sujet par ligne, de 1 à 10 lignes.
   - Bouton **« Analyser l'oiseau »** avec indicateur de chargement.
   - Affichage de l'espèce prédite, du score softmax brut, de l'écart avec le
     2e et du Top-5.
   - Graphique horizontal des scores du Top-5 (Altair) et liste détaillée.
   - Bouton **« Nouvelle analyse »** pour repartir d'entrées propres.
3. **À propos** : dataset, modalités, architecture F2, résultats, protocole sans
   fuite du Test, limites.

### États et messages

- Aucune image → `Ajoutez une photographie de l'oiseau.`
- Image invalide / illisible / trop petite / dépassant les formats → message
  explicite, sans trace technique.
- Aucune description → `Ajoutez au moins une description en anglais.`
- Description sans terme exploitable → message de guidance.
- Plus de 10 descriptions → refus avec message lisible.
- Le modèle F2 ne peut pas être chargé → message utilisateur, sans trace interne.

---

## 6. Vérifications effectuées

- **Imports et chargement** : les modules de l'interface se chargent sans erreur ;
  le checkpoint F2 charge en **0,6 seconde** en mémoire froide ; époque **2**, **150
  classes**, **236 950** paramètres F2 attendus ; empreinte SHA-256 vérifiée.
- **Fidélité du pipeline** : prétraitements, transformations, TF-IDF, fusion et
  softmax reproduits fidèlement des phases 2–4 (différences numériques subtiles
  uniquement, < 1e-5).
- **Inférence contrôlée** : image `hero_goldfinch.png` + descriptions anglaises →
  **American Goldfinch**, score **51,20 %**, Top-5 cohérent, écart au 2e **45,40
  points**.
- **Top-5** : scores décroissants, somme ~1, classement ordonné, labels et pourcentages
  français correctement formatés.
- **Interface** : `AppTest` Streamlit sans exception sur les trois pages ; erreurs
  attendues pour les entrées vides ; absence d'erreurs Python après analyse,
  invalide, exemples, réinitialisation.
- **Démarrage** : serveur Streamlit démarré en mode headless sur `/_stcore/health`
  → `200 ok`.
- **Qualité visuelle** : contrôles navigateur (desktop) sans fuites de blocs code,
  layout responsive, tableau KPI/tableau modèles non scrollable à 1000 px de large.

---

## 7. Limitations connues

- Scores **non calibrés** (softmax brut).
- Seule la partie **Seen** (150 classes) est supportée.
- Test interne non externe : performance limitée en généralisation.
- Résolution image de **128 × 128** : indices fins potentiellement perdus.
- Texte : vocabulaire TF-IDF fixé, pas de généralisation lexicale hors vocabulaire.
- Aucun entraînement, aucun fine-tuning, aucun téléchargement de modèle effectué
  par l'interface.

---

## 8. Droit d'utilisation et honnêteté académique

L'application est un **outil de démonstration**. Elle ne remplace pas un avis
ornithologique et ne doit pas servir de décision sensible.
