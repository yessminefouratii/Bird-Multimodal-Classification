"""Configuration partagée de l'application BirdVision AI.

Tous les chemins sont résolus à partir de l'emplacement du fichier, jamais du
répertoire courant. L'application lit les artefacts des Phases 3 et 4 en
lecture seule ; elle ne réentraîne ni ne modifie aucun modèle.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ASSETS_DIR = APP_DIR / "assets"
STYLES_DIR = APP_DIR / "styles"

# Artefacts gelés (lecture seule).
F2_CHECKPOINT = PROJECT_ROOT / "models" / "phase4" / "fusion" / "f2" / "seed44.pt"
IMAGE_CHECKPOINT = PROJECT_ROOT / "models" / "phase3" / "image_only" / "best.pt"
TEXT_CHECKPOINT = PROJECT_ROOT / "models" / "phase3" / "text_only" / "best.pt"
TFIDF_VECTORIZER = (
    PROJECT_ROOT / "data" / "processed" / "text" / "caption_tfidf_vectorizer.joblib"
)
CLASS_MAPPING = PROJECT_ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
F2_METRICS = PROJECT_ROOT / "data" / "reports" / "05_final_test_evaluation" / "metrics.json"
IMAGE_METRICS = (
    PROJECT_ROOT / "data" / "reports" / "03_model_training" / "image_only" / "metrics.json"
)
TEXT_METRICS = (
    PROJECT_ROOT / "data" / "reports" / "03_model_training" / "text_only" / "metrics.json"
)
PREPROCESSING_SUMMARY = PROJECT_ROOT / "data" / "reports" / "preprocessing_summary.json"

# Empreintes des artefacts réellement utilisés par l'interface.
EXPECTED_SHA256 = {
    "f2": "0fba0586ae23f0324f58a2983bd30f63995df536d4b76ba23b3fd524c7db9a57",
    "image_only": "c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68",
    "text_only": "966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f",
}

# Dimensions et contraintes du pipeline d'inférence.
NUM_CLASSES = 150
IMAGE_SIZE = 128
TFIDF_VOCAB_SIZE = 15_073
TEXT_HIDDEN_DIM = 256
MAX_DESCRIPTIONS = 10
MAX_UPLOAD_MB = 15
MAX_IMAGE_PIXELS = 30_000_000
ALLOWED_EXTENSIONS = ("jpg", "jpeg", "png")
ALLOWED_MIME_TYPES = ("image/jpeg", "image/png")
NUM_THREADS = 6

# Identité visuelle.
COLORS = {
    "forest": "#1F3D2E",
    "forest_dark": "#162D22",
    "sage": "#8FA98C",
    "cream": "#F7F3E9",
    "paper": "#FCFAF4",
    "gold": "#B8925A",
}
