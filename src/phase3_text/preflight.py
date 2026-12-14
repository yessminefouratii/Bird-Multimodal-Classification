"""Préflight obligatoire avant l'entraînement Text-only.

Le script ne modifie aucune donnée de Phase 1/2 ni aucun artefact Image-only.
Il écrit uniquement `data/reports/03_model_training/text_only/preflight.json`
et quitte avec un code non nul si un contrôle échoue.
"""

from __future__ import annotations

import argparse
import gc
import traceback
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from . import config
from .data import (
    compute_duplicate_audit,
    load_full_captions_table,
    load_full_images_table,
    load_split_tables,
    load_text_data,
    split_disjointness,
)
from .model import (
    build_model,
    masked_global_max_pool,
    window_valid_mask,
)
from .utils import (
    artifact_manifest,
    configure_threads,
    count_parameters,
    ensure_directories,
    environment_info,
    now_string,
    set_seed,
    sha256_file,
    write_json,
)

FORBIDDEN_IMPLEMENTATION_LITERALS = (
    "imgs_train_val_128x128.pth",
    "imgs_test_128x128.pth",
    "imgs_64x64.pth",
    "imgs_128x128.pth",
    "torchvision",
    "PIL",
    "Image.open",
)
SOURCE_FILES = (
    "config.py",
    "data.py",
    "metrics.py",
    "model.py",
    "utils.py",
    "train_text_only.py",
    "select_text_model.py",
    "evaluate_text_only.py",
    "report_text_only.py",
    "build_notebook.py",
    "run_text_only.py",
)


def _check_required_files() -> dict[str, Any]:
    required = [
        config.CAPTIONS_CSV,
        config.IMAGES_CSV,
        config.CLASS_MAPPING_CSV,
        config.TFIDF_CONFIG_JSON,
        config.GLOVE_CONFIG_JSON,
        config.TFIDF_VECTORIZER,
        config.CAPTION_TFIDF_MATRIX,
        config.CAPTION_TOKEN_IDS,
        config.CAPTION_LENGTHS,
        config.CAPTION_GLOVE_MEAN,
        config.IMAGE_GLOVE_MEAN,
        config.GLOVE_EMBEDDINGS,
        *config.SPLIT_IMAGES_CSV.values(),
        *config.SPLIT_CAPTIONS_CSV.values(),
        *config.SPLIT_TFIDF_MATRIX.values(),
        *config.SPLIT_CAPTION_TFIDF_MATRIX.values(),
    ]
    missing = [str(path) for path in required if not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Fichiers manquants :\n- " + "\n- ".join(missing))
    if config.TEST_EVALUATED_JSON.exists():
        raise RuntimeError(
            "Un marqueur d'évaluation Text-only existe déjà : "
            f"{config.TEST_EVALUATED_JSON}. Le préflight refuse de relancer "
            "un entraînement après une évaluation du Test."
        )
    return {
        "n_required_files": len(required),
        "test_evaluated_marker_absent": True,
        "paths": [str(path) for path in required],
    }


def _check_code_scope() -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent
    violations: list[dict[str, str]] = []
    scanned: list[str] = []
    for filename in SOURCE_FILES:
        path = package_dir / filename
        if not path.exists():
            continue
        scanned.append(filename)
        text = path.read_text(encoding="utf-8")
        for literal in FORBIDDEN_IMPLEMENTATION_LITERALS:
            if literal in text:
                violations.append({"file": filename, "literal": literal})
    if violations:
        raise RuntimeError(
            "Le code Text-only contient des références interdites aux images : "
            f"{violations}"
        )
    return {"scanned_files": scanned, "forbidden_literals": list(FORBIDDEN_IMPLEMENTATION_LITERALS)}


def _check_full_tables() -> dict[str, Any]:
    captions = load_full_captions_table()
    images = load_full_images_table()

    if len(captions) != config.EXPECTED_TOTAL_CAPTIONS:
        raise ValueError(
            f"dataset_captions.csv : {len(captions)} lignes au lieu de "
            f"{config.EXPECTED_TOTAL_CAPTIONS}."
        )
    if len(images) != config.EXPECTED_TOTAL_IMAGES:
        raise ValueError(
            f"dataset_images.csv : {len(images)} lignes au lieu de "
            f"{config.EXPECTED_TOTAL_IMAGES}."
        )
    if images["image_id"].duplicated().any():
        raise ValueError("dataset_images.csv : image_id dupliqué.")
    if images["image_row"].duplicated().any():
        raise ValueError("dataset_images.csv : image_row dupliqué.")
    if len(set(images["image_row"].astype(int))) != config.EXPECTED_TOTAL_IMAGES:
        raise ValueError("dataset_images.csv : image_row non unique.")
    if sorted(images["image_row"].astype(int).tolist()) != list(range(config.EXPECTED_TOTAL_IMAGES)):
        raise ValueError("dataset_images.csv : image_row ne couvre pas 0..11786.")

    counts = captions.groupby("image_row").size()
    if len(counts) != config.EXPECTED_TOTAL_IMAGES or not (counts == config.NUM_CAPTIONS).all():
        raise ValueError("dataset_captions.csv : chaque image doit avoir 10 descriptions.")
    if captions["caption_row"].duplicated().any():
        raise ValueError("dataset_captions.csv : caption_row dupliqué.")
    if sorted(captions["caption_row"].astype(int).tolist()) != list(range(config.EXPECTED_TOTAL_CAPTIONS)):
        raise ValueError("dataset_captions.csv : caption_row ne couvre pas 0..117869.")
    if not set(captions["caption_index"].astype(int).unique()).issubset(set(range(10))):
        raise ValueError("dataset_captions.csv : caption_index hors 0–9.")

    supervised = captions[captions["split"].isin(["train", "val", "test"])]
    zero_shot = captions[captions["split"] == "zero_shot"]
    if len(supervised) != sum(config.EXPECTED_CAPTION_COUNTS.values()):
        raise ValueError("Nombre de descriptions supervisées inattendu.")
    if len(zero_shot) != config.EXPECTED_ZERO_SHOT_CAPTIONS:
        raise ValueError("Nombre de descriptions zero-shot inattendu.")
    if sorted(supervised["label"].astype(int).unique().tolist()) != list(range(config.NUM_CLASSES)):
        raise ValueError("Les descriptions supervisées ne couvrent pas 0–149.")
    if sorted(zero_shot["label"].astype(int).unique().tolist()) != [-1]:
        raise ValueError("Les descriptions zero-shot doivent avoir le label -1.")
    if zero_shot["species_name"].nunique() != config.EXPECTED_ZERO_SHOT_CLASSES:
        raise ValueError("Le holdout zero-shot ne contient pas 50 espèces.")
    if supervised["species_name"].nunique() != config.NUM_CLASSES:
        raise ValueError("Le supervised ne contient pas 150 espèces.")

    per_split = {
        split: int((captions["split"] == split).sum())
        for split in ("train", "val", "test", "zero_shot")
    }
    if per_split != {**config.EXPECTED_CAPTION_COUNTS, "zero_shot": config.EXPECTED_ZERO_SHOT_CAPTIONS}:
        raise ValueError(f"Effectifs de descriptions inattendus : {per_split}")

    n_less_than_10_unique = int((images["n_unique_captions"] < 10).sum())
    min_unique = int(images["n_unique_captions"].min())
    return {
        "n_images": int(len(images)),
        "n_captions": int(len(captions)),
        "captions_per_split": per_split,
        "n_supervised_classes": int(supervised["species_name"].nunique()),
        "n_zero_shot_classes": int(zero_shot["species_name"].nunique()),
        "n_images_less_than_10_unique_captions": n_less_than_10_unique,
        "min_unique_captions_per_image": min_unique,
    }


def _check_splits() -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    details: dict[str, Any] = {"splits": {}}
    for split in ("train", "val", "test"):
        images, captions, caption_rows = load_split_tables(split)
        frames[split] = images
        details["splits"][split] = {
            "n_images": int(len(images)),
            "n_captions": int(len(captions)),
            "caption_rows_shape": list(caption_rows.shape),
            "n_classes": int(images["label"].nunique()),
            "image_row_min": int(images["image_row"].min()),
            "image_row_max": int(images["image_row"].max()),
        }
    combined = pd.concat(frames.values(), ignore_index=True)
    intersections = split_disjointness(combined)
    if any(value != 0 for value in intersections.values()):
        raise ValueError(f"Intersections d'image_id entre splits : {intersections}")
    if combined["image_id"].duplicated().any():
        raise ValueError("Un image_id apparaît dans plusieurs splits supervisés.")
    details["image_id_intersections"] = intersections
    details["caption_row_ranges"] = {
        split: [
            int(frames[split].iloc[0]["image_row"]),
            int(frames[split].iloc[-1]["image_row"]),
        ]
        for split in frames
    }
    return details


def _check_tfidf() -> dict[str, Any]:
    import json

    tfidf_config = json.loads(config.TFIDF_CONFIG_JSON.read_text(encoding="utf-8"))
    if "train" not in str(tfidf_config.get("fit_split", "")).lower():
        raise ValueError("Le TF-IDF n'a pas été ajusté sur le train uniquement.")
    if int(tfidf_config["vocabulary_size"]) != config.TFIDF_VOCAB_SIZE:
        raise ValueError("Taille de vocabulaire TF-IDF inattendue.")
    if list(tfidf_config["matrix_shape"]) != [config.EXPECTED_TOTAL_CAPTIONS, config.TFIDF_VOCAB_SIZE]:
        raise ValueError("Forme de la matrice TF-IDF globale inattendue.")

    vectorizer = joblib.load(config.TFIDF_VECTORIZER)
    if len(vectorizer.vocabulary_) != config.TFIDF_VOCAB_SIZE:
        raise ValueError("Le vectorizer TF-IDF n'a pas 15 073 termes.")
    if vectorizer.idf_.shape != (config.TFIDF_VOCAB_SIZE,):
        raise ValueError("idf_ du vectorizer a une forme inattendue.")
    if not np.isfinite(vectorizer.idf_).all():
        raise ValueError("idf_ contient des valeurs non finies.")

    details: dict[str, Any] = {
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "ngram_range": list(vectorizer.ngram_range),
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "sublinear_tf": bool(vectorizer.sublinear_tf),
        "fit_split": tfidf_config.get("fit_split"),
        "splits": {},
    }

    for split in ("train", "val", "test"):
        image_matrix = sparse.load_npz(config.SPLIT_TFIDF_MATRIX[split]).tocsr()
        caption_matrix = sparse.load_npz(config.SPLIT_CAPTION_TFIDF_MATRIX[split]).tocsr()
        n_images = config.EXPECTED_SPLIT_COUNTS[split]
        n_captions = config.EXPECTED_CAPTION_COUNTS[split]
        if image_matrix.shape != (n_images, config.TFIDF_VOCAB_SIZE):
            raise ValueError(f"Matrice image {split} de forme inattendue : {image_matrix.shape}.")
        if caption_matrix.shape != (n_captions, config.TFIDF_VOCAB_SIZE):
            raise ValueError(f"Matrice description {split} de forme inattendue : {caption_matrix.shape}.")
        norms = np.sqrt(np.asarray(image_matrix.multiply(image_matrix).sum(axis=1)).ravel())
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError(f"Matrice image {split} non normalisée L2.")
        if not np.isfinite(image_matrix.data).all() or not np.isfinite(caption_matrix.data).all():
            raise ValueError(f"Matrice TF-IDF {split} non finie.")

        # Vérifie que la matrice image est bien la moyenne normalisée des
        # 10 vecteurs de description de chaque image.
        captions = pd.read_csv(
            config.SPLIT_CAPTIONS_CSV[split],
            usecols=["image_row", "caption_row", "caption_index"],
        ).sort_values(["image_row", "caption_index"]).reset_index(drop=True)
        if len(captions) != n_captions:
            raise ValueError(f"Descriptions {split} désalignées.")
        image_index_per_caption = np.repeat(
            np.arange(n_images, dtype=np.int64), config.NUM_CAPTIONS
        )
        averager = sparse.csr_matrix(
            (
                np.full(n_captions, 1.0 / config.NUM_CAPTIONS, dtype=np.float32),
                (image_index_per_caption, np.arange(n_captions, dtype=np.int64)),
            ),
            shape=(n_images, n_captions),
        )
        averaged = averager @ caption_matrix
        avg_norms = np.sqrt(np.asarray(averaged.multiply(averaged).sum(axis=1)).ravel())
        avg_norms[avg_norms == 0] = 1.0
        normalized = sparse.diags(1.0 / avg_norms) @ averaged
        max_diff = float(abs(normalized - image_matrix).max())
        if max_diff > 1e-5:
            raise ValueError(
                f"Matrice image {split} non alignée avec les descriptions (diff {max_diff})."
            )

        details["splits"][split] = {
            "image_matrix_shape": list(image_matrix.shape),
            "caption_matrix_shape": list(caption_matrix.shape),
            "image_nnz": int(image_matrix.nnz),
            "caption_nnz": int(caption_matrix.nnz),
            "image_norm_min": float(norms.min()),
            "image_norm_max": float(norms.max()),
            "image_vs_caption_max_diff": max_diff,
        }

    # Contrôle direct : transformer les 5 premières descriptions du train avec
    # le vectorizer sauvegardé doit reproduire les 5 premières lignes de la
    # matrice description du train.
    train_captions = pd.read_csv(
        config.SPLIT_CAPTIONS_CSV["train"], usecols=["caption_row", "description_tfidf"]
    ).sort_values("caption_row").reset_index(drop=True)
    sample_texts = train_captions["description_tfidf"].head(5).fillna("")
    transformed = vectorizer.transform(sample_texts).toarray()
    stored = sparse.load_npz(config.SPLIT_CAPTION_TFIDF_MATRIX["train"]).tocsr()[:5].toarray()
    transform_diff = float(np.abs(transformed - stored).max())
    if transform_diff > 1e-6:
        raise ValueError(
            f"Le vectorizer ne reproduit pas la matrice description train (diff {transform_diff})."
        )
    details["vectorizer_transform_max_diff"] = transform_diff
    return details


def _check_glove() -> dict[str, Any]:
    import json

    glove_config = json.loads(config.GLOVE_CONFIG_JSON.read_text(encoding="utf-8"))
    if int(glove_config["max_len"]) != config.MAX_LEN:
        raise ValueError("max_len GloVe inattendu.")
    if int(glove_config["padding_id"]) != 0:
        raise ValueError("Le padding GloVe doit être 0.")

    token_ids = np.load(config.CAPTION_TOKEN_IDS)
    lengths = np.load(config.CAPTION_LENGTHS)
    embeddings = np.load(config.GLOVE_EMBEDDINGS).astype(np.float32)
    caption_mean = np.load(config.CAPTION_GLOVE_MEAN).astype(np.float32)
    image_mean = np.load(config.IMAGE_GLOVE_MEAN).astype(np.float32)

    if token_ids.shape != (config.EXPECTED_TOTAL_CAPTIONS, config.MAX_LEN):
        raise ValueError(f"caption_token_ids de forme inattendue : {token_ids.shape}.")
    if token_ids.dtype != np.int32:
        raise ValueError(f"caption_token_ids doit être int32, reçu {token_ids.dtype}.")
    if lengths.shape != (config.EXPECTED_TOTAL_CAPTIONS,):
        raise ValueError("caption_lengths de forme inattendue.")
    if embeddings.shape != (config.GLOVE_VOCAB_SIZE, config.GLOVE_DIM):
        raise ValueError("glove_embeddings de forme inattendue.")
    if caption_mean.shape != (config.EXPECTED_TOTAL_CAPTIONS, config.GLOVE_DIM):
        raise ValueError("caption_glove_mean de forme inattendue.")
    if image_mean.shape != (config.EXPECTED_TOTAL_IMAGES, config.GLOVE_DIM):
        raise ValueError("image_glove_mean de forme inattendue.")

    if token_ids.min() < 0 or token_ids.max() > 1746:
        raise ValueError("caption_token_ids contient un identifiant hors 0–1746.")
    if any(int(value) in set(range(1747, 1750)) for value in np.unique(token_ids)):
        raise ValueError("caption_token_ids contient un token spécial non retiré.")
    if not np.allclose(embeddings[0], 0.0):
        raise ValueError("La ligne PAD des embeddings GloVe n'est pas nulle.")
    if not np.isfinite(embeddings).all():
        raise ValueError("glove_embeddings contient des valeurs non finies.")
    if not np.isfinite(caption_mean).all() or not np.isfinite(image_mean).all():
        raise ValueError("Les moyennes GloVe contiennent des valeurs non finies.")

    computed_lengths = (token_ids > 0).sum(axis=1)
    if not np.array_equal(computed_lengths.astype(np.int16), lengths.astype(np.int16)):
        raise ValueError("caption_lengths ne correspond pas aux tokens non-PAD.")
    if int(lengths.min()) <= 0:
        raise ValueError("Au moins une description a une longueur nulle.")
    if int(lengths.max()) > config.MAX_LEN:
        raise ValueError("caption_lengths dépasse max_len.")

    # Vérifie que le padding est bien à droite (aucun token réel après un PAD).
    zero_mask = token_ids == 0
    first_zero = np.where(zero_mask.any(axis=1), zero_mask.argmax(axis=1), config.MAX_LEN)
    positions = np.arange(config.MAX_LEN, dtype=np.int64)[None, :]
    internal_pad_violation = bool(
        ((~zero_mask) & (positions >= first_zero[:, None])).any()
    )
    if internal_pad_violation:
        raise ValueError("caption_token_ids contient un token réel après un PAD.")

    # Vérifie l'alignement image_glove_mean = moyenne des 10 descriptions.
    captions = load_full_captions_table()
    image_rows = captions["image_row"].to_numpy(dtype=np.int64)
    caption_rows = captions["caption_row"].to_numpy(dtype=np.int64)
    sums = np.zeros((config.EXPECTED_TOTAL_IMAGES, config.GLOVE_DIM), dtype=np.float64)
    counts = np.zeros(config.EXPECTED_TOTAL_IMAGES, dtype=np.int64)
    np.add.at(sums, image_rows, caption_mean[caption_rows].astype(np.float64))
    np.add.at(counts, image_rows, 1)
    if not (counts == config.NUM_CAPTIONS).all():
        raise ValueError("Chaque image doit avoir 10 moyennes GloVe.")
    expected_mean = sums / counts[:, None]
    mean_diff = float(np.abs(expected_mean - image_mean.astype(np.float64)).max())
    if mean_diff > 1e-5:
        raise ValueError(
            f"image_glove_mean n'est pas la moyenne des descriptions (diff {mean_diff})."
        )

    return {
        "token_ids_shape": list(token_ids.shape),
        "token_ids_dtype": str(token_ids.dtype),
        "length_mean": float(lengths.mean()),
        "length_min": int(lengths.min()),
        "length_max": int(lengths.max()),
        "n_zero_length": int((lengths == 0).sum()),
        "max_token_id": int(token_ids.max()),
        "padding_right": True,
        "embedding_pad_row_zero": True,
        "image_glove_mean_max_diff": mean_diff,
        "n_captions_truncated_config": int(glove_config.get("n_captions_truncated", -1)),
    }


def _check_duplicate_audit() -> dict[str, Any]:
    _, train_captions, _ = load_split_tables("train")
    _, test_captions, _ = load_split_tables("test")
    audit = compute_duplicate_audit(train_captions, test_captions)

    expected = {
        "n_test_rows_any_train_match": config.EXPECTED_TEST_ROWS_WITH_ANY_TRAIN_MATCH,
        "n_test_rows_same_label_match": config.EXPECTED_TEST_ROWS_WITH_SAME_LABEL_MATCH,
        "n_test_images_with_same_label_match": config.EXPECTED_TEST_IMAGES_WITH_SAME_LABEL_MATCH,
        "n_test_images_without_same_label_match": config.EXPECTED_STRICT_TEST_IMAGES,
        "n_test_classes_without_same_label_match": config.EXPECTED_STRICT_TEST_CLASSES,
    }
    mismatches = {
        key: {"expected": value, "observed": audit[key]}
        for key, value in expected.items()
        if int(audit[key]) != int(value)
    }
    if mismatches:
        raise ValueError(f"Audit des répétitions modifié : {mismatches}")

    full = load_full_captions_table()
    full["description_original"] = full["description_original"].fillna("").astype(str)
    grouped = full.groupby("description_original")["split"].nunique()
    n_cross_split_texts = int((grouped > 1).sum())
    train_texts = set(
        full.loc[full["split"] == "train", "description_original"].tolist()
    )
    test_texts = set(
        full.loc[full["split"] == "test", "description_original"].tolist()
    )
    n_train_test_texts = int(len(train_texts & test_texts))

    return {
        **{key: value for key, value in audit.items() if key not in ("strict_image_ids", "strict_labels")},
        "n_texts_in_multiple_splits": n_cross_split_texts,
        "n_texts_train_and_test": n_train_test_texts,
        "strict_image_ids_preview": audit["strict_image_ids"][:10],
        "strict_labels_count": len(audit["strict_labels"]),
    }


def _check_models() -> dict[str, Any]:
    embeddings = np.load(config.GLOVE_EMBEDDINGS).astype(np.float32)
    details: dict[str, Any] = {"models": {}}

    for key in ("E2", "E3"):
        model = build_model(key)
        counts = count_parameters(model)
        expected = int(config.EXPERIMENTS[key]["expected_parameters"])
        if counts["total"] != expected:
            raise ValueError(
                f"{key} : {counts['total']} paramètres au lieu de {expected}."
            )
        model.eval()
        if key == "E2":
            dummy = torch.zeros((2, config.TFIDF_VOCAB_SIZE), dtype=torch.float32)
        else:
            dummy = torch.zeros((2, config.GLOVE_DIM), dtype=torch.float32)
        with torch.inference_mode():
            logits = model(dummy)
        if tuple(logits.shape) != (2, config.NUM_CLASSES):
            raise ValueError(f"{key} : sortie {tuple(logits.shape)} au lieu de (2, 150).")
        if not bool(torch.isfinite(logits).all()):
            raise ValueError(f"{key} : logits non finis.")
        details["models"][key] = counts

    model = build_model("E4", glove_embeddings=embeddings)
    counts = count_parameters(model)
    expected_total = int(config.EXPERIMENTS["E4"]["expected_parameters"])
    expected_trainable = int(config.EXPERIMENTS["E4"]["expected_trainable_parameters"])
    if counts["total"] != expected_total:
        raise ValueError(
            f"E4 : {counts['total']} paramètres au lieu de {expected_total}."
        )
    if counts["trainable"] != expected_trainable:
        raise ValueError(
            f"E4 : {counts['trainable']} paramètres entraînables au lieu de "
            f"{expected_trainable}."
        )
    if model.encoder.embedding.weight.requires_grad:
        raise ValueError("E4 : les embeddings GloVe devraient être gelés.")
    if not torch.allclose(model.encoder.embedding.weight[0], torch.zeros(config.GLOVE_DIM)):
        raise ValueError("E4 : la ligne PAD de l'embedding n'est pas nulle.")

    # Test 1 : masque de fenêtre pour une séquence de longueur 5, noyau 4.
    token_mask = torch.zeros((1, config.MAX_LEN), dtype=torch.bool)
    token_mask[0, :5] = True
    valid = window_valid_mask(token_mask, kernel_size=4, padding=2)[0]
    valid_positions = torch.nonzero(valid, as_tuple=False).flatten().tolist()
    if valid_positions != [2, 3]:
        raise ValueError(
            f"Masque de fenêtre PAD incorrect : positions {valid_positions} au lieu de [2, 3]."
        )

    # Test 2 : une valeur énorme sur une position PAD ne doit jamais être poolée.
    # La convolution à noyau 4 et padding 2 produit ici une sortie de longueur 6.
    values = torch.zeros((1, 1, valid.numel()), dtype=torch.float32)
    values[0, 0, 0] = 1e9
    pooled = masked_global_max_pool(values, valid.unsqueeze(0))
    if not torch.allclose(pooled, torch.zeros_like(pooled)):
        raise ValueError("Le max pooling n'ignore pas les positions PAD.")

    # Test 3 : modifier le contenu des positions PAD, en fournissant le masque
    # original, ne doit pas changer la sortie du modèle.
    tokens_a = torch.zeros((1, config.NUM_CAPTIONS, config.MAX_LEN), dtype=torch.long)
    tokens_a[:, :, :5] = torch.arange(1, 6, dtype=torch.long).view(1, 1, 5)
    token_mask_a = tokens_a != 0
    tokens_b = tokens_a.clone()
    tokens_b[:, :, 5:] = 123
    model.eval()
    with torch.inference_mode():
        logits_a = model(tokens_a, token_mask=token_mask_a)
        logits_b = model(tokens_b, token_mask=token_mask_a)
    max_logit_diff = float((logits_a - logits_b).abs().max())
    if max_logit_diff > 1e-6:
        raise ValueError(
            f"Les positions PAD influencent la sortie du TextCNN (diff {max_logit_diff})."
        )
    if tuple(logits_a.shape) != (1, config.NUM_CLASSES):
        raise ValueError("E4 : sortie de forme inattendue.")
    if not bool(torch.isfinite(logits_a).all()):
        raise ValueError("E4 : logits non finis.")

    details["models"]["E4"] = {
        **counts,
        "embedding_frozen": True,
        "pad_window_positions": valid_positions,
        "pad_content_logit_max_diff": max_logit_diff,
    }
    return details


def _check_image_only_manifest() -> dict[str, Any]:
    if not config.IMAGE_ONLY_MODEL_DIR.exists():
        raise FileNotFoundError(f"Dossier Image-only introuvable : {config.IMAGE_ONLY_MODEL_DIR}")
    if not config.IMAGE_ONLY_REPORT_DIR.exists():
        raise FileNotFoundError(f"Rapport Image-only introuvable : {config.IMAGE_ONLY_REPORT_DIR}")
    key_files = [
        config.IMAGE_ONLY_MODEL_DIR / "best.pt",
        config.IMAGE_ONLY_MODEL_DIR / "finetune_best.pt",
        config.IMAGE_ONLY_REPORT_DIR / "metrics.json",
        config.IMAGE_ONLY_REPORT_DIR / "03_image_only_report.md",
    ]
    missing = [str(path) for path in key_files if not path.exists()]
    if missing:
        raise FileNotFoundError("Artefacts Image-only manquants : " + ", ".join(missing))
    manifest = artifact_manifest(
        config.IMAGE_ONLY_MODEL_DIR,
        hash_files=("best.pt",),
    )
    report_manifest = artifact_manifest(
        config.IMAGE_ONLY_REPORT_DIR,
        hash_files=("metrics.json", "03_image_only_report.md"),
    )
    hashes = {
        path.name: sha256_file(path)
        for path in key_files
        if path.name in {"best.pt", "metrics.json", "03_image_only_report.md"}
    }
    return {
        "model_dir": str(config.IMAGE_ONLY_MODEL_DIR),
        "report_dir": str(config.IMAGE_ONLY_REPORT_DIR),
        "n_model_files": len(manifest),
        "n_report_files": len(report_manifest),
        "key_hashes": hashes,
        "note": "Lecture seule ; aucun fichier Image-only n'est modifié.",
    }


def _check_environment() -> dict[str, Any]:
    info = environment_info()
    if info.get("cuda_available"):
        raise RuntimeError("CUDA est disponible : le protocole validé est CPU-only.")
    if int(info.get("torch_threads", 0)) != config.NUM_THREADS:
        raise ValueError(
            f"{info.get('torch_threads')} threads PyTorch au lieu de {config.NUM_THREADS}."
        )
    available = info.get("ram_available_gb")
    if available is not None and float(available) < 0.30:
        raise MemoryError(
            f"RAM disponible trop faible : {available} Go. Fermez des applications."
        )
    return {
        **info,
        "ram_warning": bool(available is not None and float(available) < 0.75),
        "recommendation": (
            "Fermer les applications lourdes avant le smoke test."
            if available is not None and float(available) < 0.75
            else "RAM disponible suffisante pour le smoke test."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Préflight Text-only")
    parser.add_argument("--num-threads", type=int, default=config.NUM_THREADS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_threads(args.num_threads)
    set_seed(args.seed)
    ensure_directories(config.REPORT_DIR)

    checks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    def run(name: str, function: Callable[[], dict[str, Any]]) -> None:
        print(f"[préflight] {name} ...", end=" ", flush=True)
        try:
            details = function()
            checks.append({"name": name, "status": "ok", "details": details})
            print("OK")
        except Exception as exc:  # noqa: BLE001 - on veut tout consigner
            message = f"{type(exc).__name__}: {exc}"
            checks.append(
                {
                    "name": name,
                    "status": "failed",
                    "error": message,
                    "traceback": traceback.format_exc(),
                }
            )
            errors.append({"check": name, "error": message})
            print("ÉCHEC")
            print(f"  {message}")

    print("=" * 78)
    print("PHASE 3 TEXT-ONLY — PRÉFLIGHT")
    print("=" * 78)

    run("fichiers_requis", _check_required_files)
    run("perimetre_code_sans_images", _check_code_scope)
    run("tables_completes", _check_full_tables)
    run("splits_figes", _check_splits)
    run("tfidf_train_only", _check_tfidf)
    run("glove_et_alignement", _check_glove)
    run("audit_repetitions", _check_duplicate_audit)
    run("modeles_et_masquage_pad", _check_models)
    run("integrite_image_only", _check_image_only_manifest)
    run("environnement", _check_environment)

    gc.collect()
    payload = {
        "phase": 3,
        "model": "text_only",
        "timestamp": now_string(),
        "status": "ok" if not errors else "failed",
        "checks": checks,
        "errors": errors,
        "environment": environment_info(),
        "note": (
            "Préflight lecture seule. Aucun entraînement n'a été lancé. "
            "Le Test interne n'est pas utilisé."
        ),
    }
    write_json(config.PREFLIGHT_JSON, payload)

    print("-" * 78)
    if errors:
        print(f"PRÉFLIGHT ÉCHOUÉ : {len(errors)} contrôle(s) en erreur.")
        print(f"Rapport : {config.PREFLIGHT_JSON}")
        return 1
    print("PRÉFLIGHT RÉUSSI : tous les contrôles sont passés.")
    print(f"Rapport : {config.PREFLIGHT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
