"""
Prétraitement du texte et représentations numériques (Phase 2).

Deux représentations sont préparées, sans entraîner aucun modèle :

1. **TF-IDF** appris uniquement sur les descriptions du split `train`.
   - niveau description (une ligne par caption) ;
   - niveau image, obtenu en moyennant les 10 vecteurs de ses descriptions.
   Les vocabulaires de validation, test et zero-shot ne sont jamais utilisés
   pour ajuster le vectoriseur.

2. **Séquences GloVe** : identifiants de tokens alignés sur la matrice
   `glove_relevant_embeddings.pth`, tronqués à une longueur fixe et complétés
   par `<PAD>`. On sauvegarde aussi la moyenne des embeddings par description
   et par image, utilisable comme baseline simple.

Aucune donnée brute n'est modifiée.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

try:
    from .config import PROCESSED_TEXT_DIR, SEED
except ImportError:  # exécution directe
    from config import PROCESSED_TEXT_DIR, SEED

# Tokens spéciaux du vocabulaire CUB (vérifiés en Phase 1).
PAD_ID = 0
START_ID = 1747
END_ID = 1748
UNKNOWN_ID = 1749
SPECIAL_IDS = {PAD_ID, START_ID, END_ID, UNKNOWN_ID}

DEFAULT_MAX_LEN = 32


# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Nettoyage léger, sans supprimer les informations descriptives.

    - minuscules ;
    - suppression du marqueur ``<UNKNOWN>`` ;
    - ponctuation remplacée par un espace ;
    - espaces multiples compactés.

    Les stop words ne sont pas retirés ici : cette version sert à la lecture
    humaine et aux embeddings GloVe. Une seconde version, ``text_for_tfidf``,
    les retire pour la vectorisation.
    """
    text = text.lower()
    text = text.replace("<unknown>", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_for_tfidf(clean: str) -> str:
    """Version TF-IDF : retire les stop words anglais et les tokens d'un caractère."""
    tokens = [w for w in clean.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# GloVe : séquences et moyennes
# ---------------------------------------------------------------------------
def caption_to_glove_ids(
    encoded_caption: Iterable[int], max_len: int
) -> tuple[list[int], int, bool, int]:
    """Convertit une caption tokenisée en identifiants GloVe.

    Les tokens spéciaux (PAD, START, END, UNKNOWN) sont retirés : ils ne
    décrivent pas l'oiseau et leurs embeddings ne sont pas utiles à une
    moyenne sémantique.

    Returns:
        (ids_tronqués, nombre_de_tokens_inconnus_retirés, tronquée_ou_non,
         longueur_originale_avant_troncature)
    """
    ids: list[int] = []
    n_unknown = 0
    for raw in encoded_caption:
        token = int(raw)
        if token == PAD_ID or token == START_ID or token == END_ID:
            continue
        if token == UNKNOWN_ID:
            n_unknown += 1
            continue
        ids.append(token)
    original_length = len(ids)
    truncated = original_length > max_len
    return ids[:max_len], n_unknown, truncated, original_length


def build_glove_arrays(
    meta: dict[str, Any],
    captions: pd.DataFrame,
    max_len: int = DEFAULT_MAX_LEN,
) -> dict[str, Any]:
    """Construit les séquences GloVe dans l'ordre de ``caption_row``."""
    encoded_caps = meta["img_id_to_encoded_caps"]
    n = len(captions)
    token_ids = np.zeros((n, max_len), dtype=np.int32)
    lengths = np.zeros(n, dtype=np.int16)
    original_lengths = np.zeros(n, dtype=np.int16)
    n_unknown = 0
    n_truncated = 0

    for row in captions.itertuples(index=False):
        ids, unknown, truncated, original_length = caption_to_glove_ids(
            encoded_caps[int(row.image_id)][int(row.caption_index)],
            max_len=max_len,
        )
        n_unknown += unknown
        n_truncated += int(truncated)
        lengths[int(row.caption_row)] = len(ids)
        original_lengths[int(row.caption_row)] = original_length
        if ids:
            token_ids[int(row.caption_row), : len(ids)] = ids

    return {
        "token_ids": token_ids,
        "lengths": lengths,
        "original_lengths": original_lengths,
        "n_unknown_removed": int(n_unknown),
        "n_truncated": int(n_truncated),
        "max_len": int(max_len),
    }


def glove_mean_vectors(token_ids: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Calcule la moyenne des embeddings de chaque séquence (hors PAD)."""
    out = np.zeros((len(token_ids), embeddings.shape[1]), dtype=np.float32)
    for i, row in enumerate(token_ids):
        valid = row[row > 0]
        if len(valid) > 0:
            out[i] = embeddings[valid].mean(axis=0)
    return out


def aggregate_caption_vectors_by_image(
    caption_vectors: np.ndarray,
    captions: pd.DataFrame,
    n_images: int,
) -> np.ndarray:
    """Moyenne les 10 vecteurs de description de chaque image."""
    out = np.zeros((n_images, caption_vectors.shape[1]), dtype=np.float32)
    counts = np.zeros(n_images, dtype=np.int32)
    np.add.at(out, captions["image_row"].to_numpy(np.int64), caption_vectors)
    np.add.at(counts, captions["image_row"].to_numpy(np.int64), 1)
    counts[counts == 0] = 1
    return out / counts[:, None]


def save_glove_assets(
    meta: dict[str, Any],
    captions: pd.DataFrame,
    n_images: int,
    embeddings_path: Path,
    out_dir: Path,
    max_len: int = DEFAULT_MAX_LEN,
) -> dict[str, Any]:
    """Sauvegarde les séquences, les moyennes et le vocabulaire GloVe."""
    out_dir.mkdir(parents=True, exist_ok=True)
    glove = torch.load(embeddings_path, map_location="cpu", weights_only=False)
    embeddings = glove.numpy().astype(np.float32)

    arrays = build_glove_arrays(meta, captions, max_len=max_len)
    token_ids = arrays["token_ids"]
    lengths = arrays["lengths"]
    original_lengths = arrays["original_lengths"]

    caption_mean = glove_mean_vectors(token_ids, embeddings)
    image_mean = aggregate_caption_vectors_by_image(caption_mean, captions, n_images)

    np.save(out_dir / "caption_token_ids.npy", token_ids)
    np.save(out_dir / "caption_lengths.npy", lengths)
    np.save(out_dir / "caption_lengths_original.npy", original_lengths)
    np.save(out_dir / "caption_glove_mean.npy", caption_mean)
    np.save(out_dir / "image_glove_mean.npy", image_mean)
    np.save(out_dir / "glove_embeddings.npy", embeddings)

    vocab = {
        "size": int(embeddings.shape[0]),
        "dimension": int(embeddings.shape[1]),
        "id_to_word": list(meta["word_id_to_word"]),
        "special_ids": {
            "pad": PAD_ID,
            "start": START_ID,
            "end": END_ID,
            "unknown": UNKNOWN_ID,
        },
        "note": (
            "La ligne i de glove_embeddings.npy correspond au mot i de "
            "id_to_word. Les identifiants spéciaux sont retirés des séquences."
        ),
    }
    (out_dir / "glove_vocabulary.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    p95 = float(np.percentile(original_lengths, 95))
    config = {
        "max_len": int(max_len),
        "source": "metadata.pth → img_id_to_encoded_caps",
        "special_tokens_removed": sorted(SPECIAL_IDS),
        "padding_id": PAD_ID,
        "length_mean": round(float(original_lengths.mean()), 3),
        "length_median": int(np.median(original_lengths)),
        "length_p95": round(p95, 2),
        "length_max_original": int(original_lengths.max()),
        "length_max_after_padding": int(lengths.max()),
        "coverage_at_max_len_pct": round(float((original_lengths <= max_len).mean() * 100), 2),
        "truncation_rate_pct": round(float((original_lengths > max_len).mean() * 100), 2),
        "n_captions_truncated": arrays["n_truncated"],
        "n_unknown_tokens_removed": arrays["n_unknown_removed"],
        "n_zero_length_captions": int((original_lengths == 0).sum()),
        "files": {
            "caption_token_ids": "caption_token_ids.npy (N_captions × max_len, int32)",
            "caption_lengths": "caption_lengths.npy (N_captions, longueurs après troncature)",
            "caption_lengths_original": "caption_lengths_original.npy (N_captions, avant troncature)",
            "caption_glove_mean": "caption_glove_mean.npy (N_captions × 50)",
            "image_glove_mean": "image_glove_mean.npy (N_images × 50)",
            "glove_embeddings": "glove_embeddings.npy (1750 × 50)",
            "vocabulary": "glove_vocabulary.json",
        },
    }
    (out_dir / "glove_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "max_features": 30000,
    "sublinear_tf": True,
    "strip_accents": "unicode",
    "dtype": np.float32,
}


def _top_terms(vectorizer: TfidfVectorizer, matrix: sparse.spmatrix, n: int = 30) -> list[dict[str, Any]]:
    """Retourne les termes au poids TF-IDF moyen le plus élevé."""
    names = vectorizer.get_feature_names_out()
    mean_weights = np.asarray(matrix.mean(axis=0)).ravel()
    order = np.argsort(mean_weights)[::-1][:n]
    return [
        {"term": str(names[i]), "mean_tfidf": round(float(mean_weights[i]), 6)}
        for i in order
        if mean_weights[i] > 0
    ]


def fit_tfidf_caption(
    captions: pd.DataFrame,
    train_mask: pd.Series,
    out_dir: Path,
    params: dict[str, Any] | None = None,
) -> tuple[TfidfVectorizer, sparse.csr_matrix, dict[str, Any]]:
    """Ajuste le TF-IDF sur les descriptions train uniquement.

    Returns:
        (vectoriseur, matrice de toutes les descriptions, statistiques)
    """
    params = dict(TFIDF_PARAMS if params is None else params)
    vectorizer = TfidfVectorizer(**params)
    train_texts = captions.loc[train_mask, "description_tfidf"].fillna("")
    vectorizer.fit(train_texts)
    matrix = vectorizer.transform(captions["description_tfidf"].fillna("")).tocsr()

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, out_dir / "caption_tfidf_vectorizer.joblib")
    sparse.save_npz(out_dir / "caption_tfidf_matrix.npz", matrix)
    (out_dir / "caption_tfidf_feature_names.json").write_text(
        json.dumps([str(v) for v in vectorizer.get_feature_names_out()], ensure_ascii=False),
        encoding="utf-8",
    )

    stats = {
        "fit_split": "train uniquement",
        "params": {
            "ngram_range": list(params["ngram_range"]),
            "min_df": int(params["min_df"]),
            "max_df": float(params["max_df"]),
            "max_features": int(params["max_features"]),
            "sublinear_tf": bool(params["sublinear_tf"]),
        },
        "n_train_texts": int(len(train_texts)),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "n_nonzero": int(matrix.nnz),
        "density_pct": round(100.0 * matrix.nnz / (matrix.shape[0] * matrix.shape[1]), 4),
        "n_empty_rows": int((np.asarray(matrix.sum(axis=1)).ravel() == 0).sum()),
        "top_terms": _top_terms(vectorizer, matrix),
    }
    return vectorizer, matrix, stats


def aggregate_caption_tfidf_by_image(
    caption_matrix: sparse.spmatrix,
    captions: pd.DataFrame,
    n_images: int,
) -> sparse.csr_matrix:
    """Moyenne les 10 vecteurs TF-IDF de chaque image et normalise en L2."""
    rows = captions["image_row"].to_numpy(np.int64)
    data = np.full(len(captions), 1.0 / 10.0, dtype=np.float32)
    weights = sparse.csr_matrix((data, (rows, np.arange(len(captions)))), shape=(n_images, len(captions)))
    image_matrix = (weights @ caption_matrix).tocsr()

    norms = np.sqrt(np.asarray(image_matrix.multiply(image_matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    image_matrix = sparse.diags(1.0 / norms) @ image_matrix
    return image_matrix.tocsr()


def save_tfidf_split_matrices(
    caption_matrix: sparse.spmatrix,
    image_matrix: sparse.spmatrix,
    captions: pd.DataFrame,
    images: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    """Sauvegarde les matrices TF-IDF par split (ordre caption_row / image_row)."""
    result: dict[str, Any] = {}
    for split in ["train", "val", "test", "zero_shot"]:
        cap_rows = captions.loc[captions["split"] == split].sort_values("caption_row")["caption_row"].to_numpy(np.int64)
        img_rows = images.loc[images["split"] == split].sort_values("image_row")["image_row"].to_numpy(np.int64)
        sparse.save_npz(out_dir / f"caption_tfidf_{split}.npz", caption_matrix[cap_rows])
        sparse.save_npz(out_dir / f"image_tfidf_{split}.npz", image_matrix[img_rows])
        result[split] = {
            "n_captions": int(len(cap_rows)),
            "n_images": int(len(img_rows)),
            "caption_matrix_shape": [int(len(cap_rows)), int(caption_matrix.shape[1])],
            "image_matrix_shape": [int(len(img_rows)), int(image_matrix.shape[1])],
        }
    sparse.save_npz(out_dir / "image_tfidf_matrix.npz", image_matrix)
    return result


def count_empty_tfidf(captions: pd.DataFrame) -> int:
    """Compte les descriptions devenues vides après retrait des stop words."""
    return int((captions["description_tfidf"].fillna("").str.strip() == "").sum())


def top_word_frequencies(captions: pd.DataFrame, n: int = 30) -> dict[str, list[dict[str, Any]]]:
    """Calcule les mots les plus fréquents, avec et sans stop words."""
    raw = Counter()
    content = Counter()
    for text in captions["description_clean"]:
        raw.update(text.split())
    for text in captions["description_tfidf"]:
        content.update(text.split())
    return {
        "raw_top": [{"word": w, "count": int(c)} for w, c in raw.most_common(n)],
        "content_top": [{"word": w, "count": int(c)} for w, c in content.most_common(n)],
    }


def build_tfidf_assets(
    captions: pd.DataFrame,
    images: pd.DataFrame,
    out_dir: Path,
) -> dict[str, Any]:
    """Pipeline TF-IDF complet, ajusté sur le train uniquement."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_mask = captions["split"].eq("train")
    vectorizer, caption_matrix, stats = fit_tfidf_caption(captions, train_mask, out_dir)

    n_images = len(images)
    image_matrix = aggregate_caption_tfidf_by_image(caption_matrix, captions, n_images)
    sparse.save_npz(out_dir / "image_tfidf_matrix.npz", image_matrix)

    split_stats = save_tfidf_split_matrices(
        caption_matrix, image_matrix, captions, images, out_dir
    )

    stats["image_level"] = {
        "method": "moyenne des 10 vecteurs TF-IDF de l'image, puis normalisation L2",
        "matrix_shape": [int(image_matrix.shape[0]), int(image_matrix.shape[1])],
        "n_nonzero": int(image_matrix.nnz),
        "density_pct": round(
            100.0 * image_matrix.nnz / (image_matrix.shape[0] * image_matrix.shape[1]), 4
        ),
        "n_empty_rows": int((np.asarray(image_matrix.sum(axis=1)).ravel() == 0).sum()),
    }
    stats["splits"] = split_stats
    stats["n_empty_tfidf_texts"] = count_empty_tfidf(captions)
    stats["vocabulary_source"] = "descriptions du split train uniquement"
    stats["vectorizer_file"] = "caption_tfidf_vectorizer.joblib"

    (out_dir / "tfidf_config.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats
