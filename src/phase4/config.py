"""Configuration de la Phase 4 Multimodal.

Regles :
  - les splits train / validation / test interne sont figes ;
  - seuls train et validation sont lus pendant le developpement ;
  - le Test interne et le zero-shot ne sont jamais ouverts ;
  - les branches Image-only et Text-only sont gelées et lues en lecture seule.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
TEXT_DIR = PROCESSED_DIR / "text"
METADATA_DIR = PROCESSED_DIR / "metadata"
REPORTS_DIR = DATA_DIR / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Artefacts Phase 2, lus en lecture seule.
IMAGES_CSV = PROCESSED_DIR / "dataset_images.csv"
CLASS_MAPPING_CSV = METADATA_DIR / "class_mapping.csv"
TRAIN_VAL_TENSOR = (PROJECT_ROOT.parent / "archive (2)" / "imgs_train_val_128x128.pth").resolve()

SPLIT_IMAGES_CSV = {
    split: SPLITS_DIR / f"{split}_images.csv" for split in ("train", "val")
}
SPLIT_CAPTIONS_CSV = {
    split: SPLITS_DIR / f"{split}_captions.csv" for split in ("train", "val")
}
SPLIT_TFIDF_MATRIX = {
    split: TEXT_DIR / f"image_tfidf_{split}.npz" for split in ("train", "val")
}

# Checkpoints Phase 3 figes.
IMAGE_ONLY_CHECKPOINT = MODELS_DIR / "phase3" / "image_only" / "best.pt"
TEXT_ONLY_CHECKPOINT = MODELS_DIR / "phase3" / "text_only" / "best.pt"
TEXT_E2_CHECKPOINT = MODELS_DIR / "phase3" / "text_only" / "experiments" / "tfidf_mlp" / "best.pt"
IMAGE_ONLY_REPORT_DIR = REPORTS_DIR / "03_model_training" / "image_only"
TEXT_ONLY_REPORT_DIR = REPORTS_DIR / "03_model_training" / "text_only"

# Sorties Phase 4.
PHASE4_DIR = PROCESSED_DIR / "phase4"
FEATURE_DIR = PHASE4_DIR / "features"
MODEL_DIR = MODELS_DIR / "phase4" / "fusion"
REPORT_DIR = REPORTS_DIR / "04_multimodal"
FIGURE_DIR = REPORT_DIR / "figures"
NOTEBOOK_PATH = NOTEBOOKS_DIR / "05_multimodal.ipynb"

PREFLIGHT_JSON = REPORT_DIR / "preflight.json"
FEATURE_MANIFEST_JSON = FEATURE_DIR / "features_manifest.json"
FEATURE_VERIFICATION_JSON = FEATURE_DIR / "verification.json"
SMOKE_DIR = MODEL_DIR / "smoke"
SELECTION_JSON = MODEL_DIR / "selection.json"
SELECTION_REPORT_JSON = REPORT_DIR / "selection.json"
METRICS_JSON = REPORT_DIR / "metrics.json"
METRICS_TABLE_CSV = REPORT_DIR / "metrics_table.csv"
SEED_METRICS_CSV = REPORT_DIR / "seed_metrics.csv"
LATE_GRID_CSV = REPORT_DIR / "late_fusion_grid.csv"
PREDICTIONS_VAL_CSV = REPORT_DIR / "predictions_val.csv"
STRICT_PREDICTIONS_VAL_CSV = REPORT_DIR / "predictions_val_strict.csv"
CLASSIFICATION_REPORT_CSV = REPORT_DIR / "classification_report.csv"
STRICT_CLASSIFICATION_REPORT_CSV = REPORT_DIR / "classification_report_strict.csv"
CONFUSION_MATRIX_CSV = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_MATRIX_NORMALIZED_CSV = REPORT_DIR / "confusion_matrix_normalized.csv"
STRICT_CONFUSION_MATRIX_CSV = REPORT_DIR / "confusion_matrix_strict.csv"
TOP_CONFUSED_CSV = REPORT_DIR / "top_confused_pairs.csv"
SELECTED_CLASS_EXTREMES_JSON = REPORT_DIR / "selected_class_extremes.json"
PER_CLASS_F1_CSV = REPORT_DIR / "per_class_f1_comparison.csv"
GATE_STATS_CSV = REPORT_DIR / "gate_stats.csv"
GATE_VALUES_VAL_CSV = REPORT_DIR / "gate_values_val.csv"
STATISTICAL_ANALYSIS_JSON = REPORT_DIR / "statistical_analysis.json"
REPORT_MD = REPORT_DIR / "05_multimodal_report.md"
REPORT_SUMMARY_JSON = REPORT_DIR / "report_summary.json"
SUMMARY_JSON = REPORT_DIR / "summary.json"
TRAINING_SUMMARY_JSON = REPORT_DIR / "training_summary.json"
SMOKE_TEST_JSON = REPORT_DIR / "smoke_test.json"

# Dimensions et classes.
SEED = 42
SEEDS = (42, 43, 44)
NUM_CLASSES = 150
NUM_CAPTIONS = 10
IMAGE_SIZE = 128
TFIDF_VOCAB_SIZE = 15073
NUM_THREADS = 6
NUM_WORKERS = 0

# Dimensions des representations gelees.
IMAGE_V512_DIM = 512
IMAGE_V576_DIM = 576
TEXT_HIDDEN_DIM = 256

# Lots d'inference : 32 pour Image-only (comme la Phase 3) et 64 pour E2.
IMAGE_EVAL_BATCH_SIZE = 32
TEXT_EVAL_BATCH_SIZE = 64

EXPECTED_SPLIT_COUNTS = {"train": 6197, "val": 1328}
EXPECTED_CAPTION_COUNTS = {"train": 61970, "val": 13280}
EXPECTED_TRAIN_VAL_TENSOR_LENGTH = 8855

# Sous-ensemble strict Validation : images sans aucune description dont le
# texte original exact existe dans Train avec le meme label.
EXPECTED_STRICT_VAL_IMAGES = 369
EXPECTED_STRICT_VAL_CLASSES = 136

# Metriques de controle : reproduction exacte des branches gelees.
EXPECTED_IMAGE_VAL_F1 = 0.4441085742719668
EXPECTED_TEXT_VAL_F1 = 0.6941200494868148
METRIC_TOLERANCE = 1e-12

# Hashes des artefacts Phase 3 attendus, verifies par le preflight.
EXPECTED_IMAGE_ONLY_SHA256 = "c50876827d7f6ce59cd86268eff3491d1a44ae1fa28dddb8f6834ac4045a4c68"
EXPECTED_TEXT_ONLY_SHA256 = "966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f"
EXPECTED_TEXT_E2_SHA256 = "966675e6c54271db1a4e5e3864a1788ccedccbcafa8397c8e86564697845149f"

# Hyperparametres de fusion.
FUSION_BATCH_SIZE = 64
FUSION_EVAL_BATCH_SIZE = 128
FUSION_MAX_EPOCHS = 40
FUSION_LR = 1e-3
FUSION_WEIGHT_DECAY = 1e-4
FUSION_LABEL_SMOOTHING = 0.1
FUSION_GRAD_CLIP = 5.0
FUSION_PATIENCE = 8
FUSION_DROPOUT = 0.3
MODALITY_DROPOUT = 0.0  # desactive par defaut ; ablation possible

# Selection : marge de 1 point, tolerance strict de 2 points.
SELECTION_TIE_MARGIN = 0.01
STRICT_DEGRADATION_TOLERANCE = 0.02
ALPHA_GRID = tuple(round(0.05 * index, 2) for index in range(11))  # 0.00 a 0.50

# Ressources : pic mesure de l'extraction complete = 975 Mo (batch 32).
# Le minimum est fixe sous ce pic avec une marge ; un avertissement est emis
# sous 1,2 Go, valeur utilisee dans la proposition initiale.
RAM_MIN_GB = 1.0
RAM_WARN_GB = 1.2
MEASURED_EXTRACTION_PEAK_MB = 975.0

# Petites experiences de smoke test, ecrites dans un dossier temporaire.
SMOKE_TRAIN_IMAGES = 128
SMOKE_VAL_IMAGES = 64
SMOKE_EPOCHS = 2
SMOKE_BATCHES = 2

# Noms de fichiers de cache.
FEATURE_FILES = {
    "train": {
        "image_v512": FEATURE_DIR / "train_image_v512.npy",
        "image_v576": FEATURE_DIR / "train_image_v576.npy",
        "image_logits": FEATURE_DIR / "train_image_logits.npy",
        "text_h256": FEATURE_DIR / "train_text_h256.npy",
        "text_logits": FEATURE_DIR / "train_text_logits.npy",
        "ids": FEATURE_DIR / "train_ids.npy",
        "labels": FEATURE_DIR / "train_labels.npy",
    },
    "val": {
        "image_v512": FEATURE_DIR / "val_image_v512.npy",
        "image_v576": FEATURE_DIR / "val_image_v576.npy",
        "image_logits": FEATURE_DIR / "val_image_logits.npy",
        "text_h256": FEATURE_DIR / "val_text_h256.npy",
        "text_logits": FEATURE_DIR / "val_text_logits.npy",
        "ids": FEATURE_DIR / "val_ids.npy",
        "labels": FEATURE_DIR / "val_labels.npy",
    },
}


def experiment_dir(key: str) -> Path:
    return MODEL_DIR / key.lower()


def ensure_directories(*directories: Path) -> None:
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
