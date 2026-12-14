"""Configuration du modèle Image-only de Phase 3.

Tous les chemins sont résolus en absolu afin d'éviter les erreurs liées au
répertoire courant. Le tenseur zero-shot n'est volontairement jamais utilisé.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Racine du projet : .../bird_multimodal_project
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Données brutes : archive (2), déplaçable via BIRD_DATA_DIR
_RAW_ENV = os.environ.get("BIRD_DATA_DIR")
if _RAW_ENV:
    RAW_DATA_DIR = Path(_RAW_ENV).expanduser().resolve()
else:
    RAW_DATA_DIR = (PROJECT_ROOT.parent / "archive (2)").resolve()

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
IMAGES_CSV = PROCESSED_DIR / "dataset_images.csv"
CLASS_MAPPING_CSV = PROCESSED_DIR / "metadata" / "class_mapping.csv"

# Seul tenseur ouvert par ce modèle : il contient train, validation et test interne.
TRAIN_VAL_TENSOR = RAW_DATA_DIR / "imgs_train_val_128x128.pth"
TRAIN_VAL_TENSOR_FILE = "imgs_train_val_128x128.pth"
TRAIN_VAL_TENSOR_LENGTH = 8855

# Ce tenseur contient uniquement les 2 933 images zero-shot.
# Il est documenté ici mais ne doit jamais être chargé par la Phase 3 Image-only.
ZERO_SHOT_TENSOR = RAW_DATA_DIR / "imgs_test_128x128.pth"

MODEL_DIR = PROJECT_ROOT / "models" / "phase3" / "image_only"
REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "03_model_training" / "image_only"
FIGURE_DIR = REPORT_DIR / "figures"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "03_image_only.ipynb"

CHECKPOINT_WARMUP = MODEL_DIR / "warmup_best.pt"
CHECKPOINT_FINETUNE = MODEL_DIR / "finetune_best.pt"
CHECKPOINT_BEST = MODEL_DIR / "best.pt"
CHECKPOINT_LAST = MODEL_DIR / "last.pt"
HISTORY_WARMUP_CSV = MODEL_DIR / "history_warmup.csv"
HISTORY_FINETUNE_CSV = MODEL_DIR / "history_finetune.csv"
CONFIG_JSON = MODEL_DIR / "config.json"
MODEL_SUMMARY_TXT = MODEL_DIR / "model_summary.txt"

PREFLIGHT_JSON = REPORT_DIR / "preflight.json"
SMOKE_TEST_JSON = REPORT_DIR / "smoke_test.json"
METRICS_JSON = REPORT_DIR / "metrics.json"
METRICS_TABLE_CSV = REPORT_DIR / "metrics_table.csv"
CLASSIFICATION_REPORT_CSV = REPORT_DIR / "classification_report.csv"
CONFUSION_MATRIX_CSV = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_MATRIX_NORMALIZED_CSV = REPORT_DIR / "confusion_matrix_normalized.csv"
PREDICTIONS_TEST_CSV = REPORT_DIR / "predictions_test.csv"
TEST_PROBABILITIES_NPY = REPORT_DIR / "test_probabilities.npy"
TEST_TRUE_LABELS_NPY = REPORT_DIR / "test_true_labels.npy"
TOP_CONFUSED_CSV = REPORT_DIR / "top_confused_pairs.csv"
TEST_EVALUATED_JSON = REPORT_DIR / "test_evaluated.json"
REPORT_MD = REPORT_DIR / "03_image_only_report.md"
SUMMARY_JSON = REPORT_DIR / "summary.json"
TRAINING_SUMMARY_JSON = REPORT_DIR / "training_summary.json"

# Reproductibilité et données
SEED = 42
NUM_CLASSES = 150
IMAGE_SIZE = 128
BATCH_SIZE = 16
NUM_WORKERS = 0
NUM_THREADS = 6
EXPECTED_SPLIT_COUNTS = {"train": 6197, "val": 1328, "test": 1329}

# Entraînement
WARMUP_EPOCHS = 5
FINETUNE_EPOCHS = 15
WARMUP_LR = 1e-3
BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
EARLY_STOPPING_PATIENCE = 4
EVAL_BATCH_SIZE = 32

# Blocs MobileNetV3-Small dégelés pendant le fine-tuning.
# features[10] et features[11] sont les deux derniers InvertedResidual.
# features[12] (convolution finale) reste gelée, conformément au plan validé.
UNFREEZE_FEATURE_INDICES = (10, 11)
