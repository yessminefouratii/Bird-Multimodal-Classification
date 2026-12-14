"""
Configuration centrale du projet.

Le dossier brut n'est pas copié dans le projet : l'archive originale reste
à sa place (environ 3,8 Go). On peut la déplacer et indiquer son chemin avec
la variable d'environnement BIRD_DATA_DIR.
"""

from __future__ import annotations

import os
from pathlib import Path

# Racine du projet : .../bird_multimodal_project
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dossier contenant les fichiers bruts (archive ZIP décompressée)
_RAW_ENV = os.environ.get("BIRD_DATA_DIR")
if _RAW_ENV:
    RAW_DATA_DIR = Path(_RAW_ENV).expanduser().resolve()
else:
    # Par défaut : dossier voisin "archive (2)"
    RAW_DATA_DIR = (PROJECT_ROOT.parent / "archive (2)").resolve()

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_SPLITS_DIR = PROCESSED_DIR / "splits"
PROCESSED_IMAGES_DIR = PROCESSED_DIR / "images"
PROCESSED_TEXT_DIR = PROCESSED_DIR / "text"
PROCESSED_METADATA_DIR = PROCESSED_DIR / "metadata"
REPORTS_DIR = DATA_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Reproductibilité et paramètres validés en Phase 1
SEED = 42
IMAGE_SIZE = 128
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
N_TRAIN_VAL_CLASSES = 150
N_ZERO_SHOT_CLASSES = 50

# Doublon exact identifié pendant l'audit (images strictement identiques).
# On conserve 40195 et on retire 40339 du dataset supervisé.
KEEP_DUPLICATE_ID = 40195
DROPPED_DUPLICATE_ID = 40339
DUPLICATE_IDS = (KEEP_DUPLICATE_ID, DROPPED_DUPLICATE_ID)

# Noms des fichiers attendus
METADATA_FILE = "metadata.pth"
GLOVE_FILE = "glove_relevant_embeddings.pth"
CAPTIONS_TXT_FILE = "cub_200_2011_all_caps.txt"
FID_DIR = "cub_200_2011_64x64_for_fid_10k"

IMAGE_FILES = {
    "imgs_64x64.pth": "Toutes les images 64x64 (11 788)",
    "imgs_128x128.pth": "Toutes les images 128x128 (11 788)",
    "imgs_train_val_64x64.pth": "Images train_val 64x64 (8 855)",
    "imgs_train_val_128x128.pth": "Images train_val 128x128 (8 855)",
    "imgs_train_val_256x256.pth": "Images train_val 256x256 (8 855)",
    "imgs_test_64x64.pth": "Images test 64x64 (2 933)",
    "imgs_test_128x128.pth": "Images test 128x128 (2 933)",
    "imgs_test_256x256.pth": "Images test 256x256 (2 933)",
}
