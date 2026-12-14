"""Configuration de la Phase 3 Text-only.

Le modèle texte n'utilise que les descriptions, le TF-IDF et les embeddings
GloVe préparés en Phase 2. Aucun tenseur d'images n'est référencé ici.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Racine du projet : .../bird_multimodal_project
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

# Artefacts de Phase 2, toujours lus en lecture seule.
CAPTIONS_CSV = PROCESSED_DIR / "dataset_captions.csv"
IMAGES_CSV = PROCESSED_DIR / "dataset_images.csv"
CLASS_MAPPING_CSV = METADATA_DIR / "class_mapping.csv"

TFIDF_CONFIG_JSON = TEXT_DIR / "tfidf_config.json"
GLOVE_CONFIG_JSON = TEXT_DIR / "glove_config.json"
TFIDF_VECTORIZER = TEXT_DIR / "caption_tfidf_vectorizer.joblib"
CAPTION_TFIDF_MATRIX = TEXT_DIR / "caption_tfidf_matrix.npz"
CAPTION_TOKEN_IDS = TEXT_DIR / "caption_token_ids.npy"
CAPTION_LENGTHS = TEXT_DIR / "caption_lengths.npy"
CAPTION_GLOVE_MEAN = TEXT_DIR / "caption_glove_mean.npy"
IMAGE_GLOVE_MEAN = TEXT_DIR / "image_glove_mean.npy"
GLOVE_EMBEDDINGS = TEXT_DIR / "glove_embeddings.npy"
GLOVE_VOCABULARY = TEXT_DIR / "glove_vocabulary.json"

SPLIT_IMAGES_CSV = {
    split: SPLITS_DIR / f"{split}_images.csv"
    for split in ("train", "val", "test")
}
SPLIT_CAPTIONS_CSV = {
    split: SPLITS_DIR / f"{split}_captions.csv"
    for split in ("train", "val", "test")
}
SPLIT_TFIDF_MATRIX = {
    split: TEXT_DIR / f"image_tfidf_{split}.npz"
    for split in ("train", "val", "test")
}
SPLIT_CAPTION_TFIDF_MATRIX = {
    split: TEXT_DIR / f"caption_tfidf_{split}.npz"
    for split in ("train", "val", "test")
}

# Sorties Text-only, strictement séparées de Image-only.
MODEL_DIR = MODELS_DIR / "phase3" / "text_only"
EXPERIMENTS_DIR = MODEL_DIR / "experiments"
REPORT_DIR = REPORTS_DIR / "03_model_training" / "text_only"
FIGURE_DIR = REPORT_DIR / "figures"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "04_text_only.ipynb"

BEST_TORCH_CHECKPOINT = MODEL_DIR / "best.pt"
BEST_LINEAR_MODEL = MODEL_DIR / "best_model.joblib"
SELECTION_JSON = MODEL_DIR / "selection.json"
SELECTION_REPORT_JSON = REPORT_DIR / "selection.json"

PREFLIGHT_JSON = REPORT_DIR / "preflight.json"
SMOKE_TEST_JSON = REPORT_DIR / "smoke_test.json"
EXPERIMENTS_CSV = REPORT_DIR / "experiments.csv"
METRICS_JSON = REPORT_DIR / "metrics.json"
METRICS_TABLE_CSV = REPORT_DIR / "metrics_table.csv"
CLASSIFICATION_REPORT_CSV = REPORT_DIR / "classification_report.csv"
CONFUSION_MATRIX_CSV = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_MATRIX_NORMALIZED_CSV = REPORT_DIR / "confusion_matrix_normalized.csv"
PREDICTIONS_TEST_CSV = REPORT_DIR / "predictions_test.csv"
TOP_CONFUSED_CSV = REPORT_DIR / "top_confused_pairs.csv"
TEST_PROBABILITIES_NPY = REPORT_DIR / "test_probabilities.npy"
TEST_TRUE_LABELS_NPY = REPORT_DIR / "test_true_labels.npy"
TEST_EVALUATED_JSON = REPORT_DIR / "test_evaluated.json"
STRICT_SUBSET_METRICS_JSON = REPORT_DIR / "strict_subset_metrics.json"
STRICT_SUBSET_PREDICTIONS_CSV = REPORT_DIR / "strict_subset_predictions.csv"
STRICT_SUBSET_CLASSIFICATION_REPORT_CSV = REPORT_DIR / "strict_subset_classification_report.csv"
STRICT_SUBSET_CONFUSION_MATRIX_CSV = REPORT_DIR / "strict_subset_confusion_matrix.csv"
REPORT_MD = REPORT_DIR / "04_text_only_report.md"
SUMMARY_JSON = REPORT_DIR / "summary.json"
TRAINING_SUMMARY_JSON = REPORT_DIR / "training_summary.json"

# Reproductibilité et dimensions attendues.
SEED = 42
NUM_CLASSES = 150
NUM_CAPTIONS = 10
MAX_LEN = 32
TFIDF_VOCAB_SIZE = 15073
GLOVE_VOCAB_SIZE = 1750
GLOVE_DIM = 50
NUM_WORKERS = 0
NUM_THREADS = 6

EXPECTED_SPLIT_COUNTS = {"train": 6197, "val": 1328, "test": 1329}
EXPECTED_CAPTION_COUNTS = {"train": 61970, "val": 13280, "test": 13290}
EXPECTED_TOTAL_IMAGES = 11787
EXPECTED_TOTAL_CAPTIONS = 117870
EXPECTED_ZERO_SHOT_IMAGES = 2933
EXPECTED_ZERO_SHOT_CAPTIONS = 29330
EXPECTED_ZERO_SHOT_CLASSES = 50

# Audit des répétitions Train/Test, utilisé comme garde-fou du préflight.
EXPECTED_STRICT_TEST_IMAGES = 373
EXPECTED_STRICT_TEST_CLASSES = 142
EXPECTED_TEST_ROWS_WITH_ANY_TRAIN_MATCH = 2547
EXPECTED_TEST_ROWS_WITH_SAME_LABEL_MATCH = 1599
EXPECTED_TEST_IMAGES_WITH_SAME_LABEL_MATCH = 956

# Hyperparamètres communs aux modèles PyTorch.
COMMON_TORCH = {
    "optimizer": "AdamW",
    "weight_decay": 1e-4,
    "label_smoothing": 0.1,
    "grad_clip": 5.0,
    "early_stopping_patience": 5,
    "eval_batch_size": 64,
}

# Les clés E1–E4 sont utilisées dans les tableaux et les noms de fichiers.
EXPERIMENTS = {
    "E1": {
        "key": "E1",
        "dir_name": "tfidf_linear_svm",
        "display_name": "TF-IDF image + LinearSVC",
        "kind": "linear_svm",
        "complexity_rank": 0,
        "C_GRID": (0.001, 0.01, 0.1, 1.0, 10.0),
        "max_iter": 5000,
        "tol": 1e-3,
        "dual": True,
        "expected_parameters": 2_261_100,
    },
    "E2": {
        "key": "E2",
        "dir_name": "tfidf_mlp",
        "display_name": "TF-IDF image + MLP",
        "kind": "tfidf_mlp",
        "complexity_rank": 1,
        "batch_size": 32,
        "eval_batch_size": 64,
        "epochs": 30,
        "lr": 1e-3,
        "hidden_dim": 256,
        "dropout": 0.3,
        "expected_parameters": 3_897_494,
    },
    "E3": {
        "key": "E3",
        "dir_name": "glove_mean_mlp",
        "display_name": "GloVe moyen image + MLP",
        "kind": "glove_mean_mlp",
        "complexity_rank": 2,
        "batch_size": 64,
        "eval_batch_size": 128,
        "epochs": 30,
        "lr": 1e-3,
        "hidden_dim": 256,
        "dropout": 0.3,
        "expected_parameters": 51_606,
    },
    "E4": {
        "key": "E4",
        "dir_name": "glove_cnn_attention",
        "display_name": "GloVe + TextCNN + attention sur 10 descriptions",
        "kind": "textcnn_attention",
        "complexity_rank": 3,
        "batch_size": 16,
        "eval_batch_size": 32,
        "epochs": 25,
        "lr": 1e-3,
        "hidden_dim": 128,
        "conv_filters": 64,
        "kernel_sizes": (2, 3, 4),
        "dropout": 0.3,
        "caption_dropout": 0.1,
        "freeze_embeddings": True,
        "expected_parameters": 168_867,
        "expected_trainable_parameters": 81_367,
    },
}
EXPERIMENT_ORDER = ("E1", "E2", "E3", "E4")

# Le smoke test ne doit jamais écrire dans les dossiers d'expériences finales.
SMOKE_TEST_BATCHES = 2
SMOKE_TEST_TORCH_TRAIN_IMAGES = 64
SMOKE_TEST_TORCH_VAL_IMAGES = 64
SMOKE_TEST_E1_TRAIN_IMAGES = 512
SMOKE_TEST_E1_VAL_IMAGES = 256
SMOKE_TEST_E1_C_GRID = (0.01, 1.0)
SMOKE_TEST_MAX_SECONDS = 1800

# Sélection : à moins d'un point de F1 macro, le modèle le plus simple gagne.
SELECTION_TIE_MARGIN = 0.01

# Fichiers du modèle Image-only dont l'intégrité est enregistrée par le préflight.
IMAGE_ONLY_MODEL_DIR = MODELS_DIR / "phase3" / "image_only"
IMAGE_ONLY_REPORT_DIR = REPORTS_DIR / "03_model_training" / "image_only"


def experiment_dir(experiment_key: str) -> Path:
    """Dossier de sortie d'une expérience E1–E4."""
    if experiment_key not in EXPERIMENTS:
        raise KeyError(f"Expérience inconnue : {experiment_key}")
    return EXPERIMENTS_DIR / EXPERIMENTS[experiment_key]["dir_name"]
