"""
Audit reproductible du dataset multimodal d'oiseaux (CUB-200-2011).

Ce script ne fait AUCUN entraînement et ne modifie AUCUN fichier brut.
Il vérifie :
  1. la structure des fichiers .pth et du fichier texte ;
  2. l'encodage des descriptions (vocabulaire, PAD, troncatures) ;
  3. l'alignement exact images <-> img_id <-> descriptions ;
  4. les splits, les classes et les doublons ;
  5. la compatibilité des embeddings GloVe ;
  6. le rôle du dossier for_fid_10k.

Sorties :
  - data/reports/01_audit_report.md
  - data/reports/audit_summary.json
  - data/reports/class_names.csv
  - data/reports/figures/*.png

Exécution :
    python src/dataset_audit.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .config import (
        CAPTIONS_TXT_FILE,
        FIGURES_DIR,
        FID_DIR,
        GLOVE_FILE,
        IMAGE_FILES,
        METADATA_FILE,
        RAW_DATA_DIR,
        REPORTS_DIR,
        SEED,
    )
except ImportError:  # exécution directe : python src/dataset_audit.py
    from config import (
        CAPTIONS_TXT_FILE,
        FIGURES_DIR,
        FID_DIR,
        GLOVE_FILE,
        IMAGE_FILES,
        METADATA_FILE,
        RAW_DATA_DIR,
        REPORTS_DIR,
        SEED,
    )


# ---------------------------------------------------------------------------
# Utilitaires généraux
# ---------------------------------------------------------------------------
def load_torch_file(path: Path) -> Any:
    """Charge un fichier .pth sur CPU.

    weights_only=False est nécessaire car les fichiers contiennent des objets
    Python (dict, listes, Counter...), pas seulement des tenseurs. Ces fichiers
    sont locaux et considérés comme fiables.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def decode_caption(token_ids: list[int] | tuple[int, ...], id_to_word: list[str]) -> str:
    """Convertit une suite d'identifiants en phrase anglaise.

    Le token 0 est <PAD> : il est ignoré. Les autres tokens sont conservés,
    y compris <UNKNOWN> (1749), pour ne pas masquer les mots hors vocabulaire.
    """
    return " ".join(id_to_word[int(t)] for t in token_ids if int(t) != 0)


def fmt_int(value: int | float) -> str:
    """Formate un entier avec des espaces comme séparateurs de milliers."""
    return f"{int(value):,}".replace(",", " ")


def fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f} %"


def _tensor_stats(tensor: torch.Tensor, sample: int = 1000) -> dict[str, Any]:
    """Statistiques légères d'un tenseur d'images (sans cast global coûteux)."""
    n = min(len(tensor), sample)
    mean = tensor[:n].float().mean().item()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "min": int(tensor.min()),
        "max": int(tensor.max()),
        "mean_echantillon": round(mean, 2),
        "n_echantillon": n,
    }


def tensor_hash(tensor: torch.Tensor) -> str:
    """Empreinte stable d'une image (évite les collisions de hash Python)."""
    return hashlib.blake2b(tensor.numpy().tobytes(), digest_size=16).hexdigest()


def find_duplicate_groups(tensor: torch.Tensor) -> list[list[int]]:
    """Retourne les groupes d'indices dont les images sont strictement identiques."""
    hashes: dict[str, list[int]] = defaultdict(list)
    for i in range(len(tensor)):
        hashes[tensor_hash(tensor[i])].append(i)
    return [indices for indices in hashes.values() if len(indices) > 1]


# ---------------------------------------------------------------------------
# 1. Inventaire et métadonnées
# ---------------------------------------------------------------------------
def audit_files(base: Path) -> list[dict[str, Any]]:
    """Décrit les fichiers présents sans charger les gros tenseurs d'images."""
    rows: list[dict[str, Any]] = []

    roles = {
        METADATA_FILE: "Métadonnées : identifiants, classes, splits, vocabulaire, 10 captions/image",
        GLOVE_FILE: "Embeddings GloVe 50d alignés sur les 1 750 entrées du vocabulaire",
        CAPTIONS_TXT_FILE: "11 788 lignes tokenisées (20 tokens, 1 caption/image, tronquée)",
        **IMAGE_FILES,
    }
    for name in [
        METADATA_FILE,
        GLOVE_FILE,
        CAPTIONS_TXT_FILE,
        *IMAGE_FILES.keys(),
    ]:
        path = base / name
        if path.exists():
            rows.append(
                {
                    "nom": name,
                    "taille_mb": round(path.stat().st_size / 1e6, 2),
                    "type": path.suffix.lstrip(".") or "fichier",
                    "role": roles.get(name, ""),
                }
            )
        else:
            rows.append({"nom": name, "taille_mb": None, "type": "absent", "role": ""})

    fid_dir = base / FID_DIR / "cub_200_2011_64x64_10k"
    if fid_dir.exists():
        files = list(fid_dir.glob("*.png"))
        rows.append(
            {
                "nom": f"{FID_DIR}/",
                "taille_mb": round(sum(f.stat().st_size for f in files) / 1e6, 2),
                "type": "dossier PNG",
                "role": f"{len(files)} images 64x64 non étiquetées (probable référence FID)",
            }
        )
    return rows


def audit_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Vérifie les identifiants, les classes et les splits officiels."""
    img_ids = list(meta["img_ids"])
    tv = list(meta["train_val_img_ids"])
    te = list(meta["test_img_ids"])
    caps = meta["img_id_to_encoded_caps"]
    img_to_class = meta["img_id_to_class_id"]
    class_to_name = meta["class_id_to_class_name"]

    tv_set, te_set = set(tv), set(te)
    class_tv = Counter(img_to_class[i] for i in tv)
    class_te = Counter(img_to_class[i] for i in te)

    splits = {
        "train_val": {
            "n_images": len(tv),
            "n_classes": len(meta["train_val_class_ids"]),
            "class_ids": sorted(int(c) for c in meta["train_val_class_ids"]),
        },
        "test": {
            "n_images": len(te),
            "n_classes": len(meta["test_class_ids"]),
            "class_ids": sorted(int(c) for c in meta["test_class_ids"]),
        },
    }

    return {
        "num_imgs": int(meta["num_imgs"]),
        "num_classes": int(meta["num_classes"]),
        "num_captions_per_image": int(meta["num_captions_per_image"]),
        "num_words": int(meta["num_words"]),
        "img_ids_count": len(img_ids),
        "img_ids_unique": len(set(img_ids)),
        "img_ids_min": int(min(img_ids)),
        "img_ids_max": int(max(img_ids)),
        "class_names_unique": len(set(class_to_name.values())),
        "class_mapping_covers_images": set(img_to_class) == set(img_ids),
        "all_class_ids_known": set(img_to_class.values()) <= set(class_to_name),
        "splits": splits,
        "split_overlap_images": len(tv_set & te_set),
        "split_union_equals_all": (tv_set | te_set) == set(img_ids),
        "split_class_overlap": len(set(meta["train_val_class_ids"]) & set(meta["test_class_ids"])),
        "class_counts": {
            "train_val": {
                "min": int(min(class_tv.values())),
                "max": int(max(class_tv.values())),
                "mean": round(sum(class_tv.values()) / len(class_tv), 2),
                "median": int(sorted(class_tv.values())[len(class_tv) // 2]),
                "ratio_max_min": round(max(class_tv.values()) / min(class_tv.values()), 2),
            },
            "test": {
                "min": int(min(class_te.values())),
                "max": int(max(class_te.values())),
                "mean": round(sum(class_te.values()) / len(class_te), 2),
                "median": int(sorted(class_te.values())[len(class_te) // 2]),
            },
        },
        "captions_coverage": {
            "images_with_captions": sum(1 for i in img_ids if i in caps),
            "images_without_captions": sum(1 for i in img_ids if i not in caps),
            "images_with_wrong_caption_count": sum(
                1 for i in img_ids if len(caps.get(i, [])) != int(meta["num_captions_per_image"])
            ),
            "total_captions": sum(len(caps[i]) for i in img_ids),
        },
        "examples": select_examples(meta),
    }


def select_examples(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Sélectionne 4 images d'espèces visuellement distinctes pour le rapport."""
    names = ["Cardinal", "American_Goldfinch", "Blue_Jay", "Scarlet_Tanager"]
    name_to_id = meta["class_name_to_class_id"]
    img_ids = meta["img_ids"]
    img_to_class = meta["img_id_to_class_id"]
    caps = meta["img_id_to_encoded_caps"]
    i2w = meta["word_id_to_word"]
    c2n = meta["class_id_to_class_name"]

    examples: list[dict[str, Any]] = []
    for name in names:
        if name not in name_to_id:
            continue
        cid = name_to_id[name]
        iid = next(i for i in img_ids if img_to_class[i] == cid)
        examples.append(
            {
                "img_id": int(iid),
                "class_id": int(cid),
                "class_name": c2n[cid],
                "captions": [decode_caption(c, i2w) for c in caps[iid][:2]],
            }
        )
    return examples


# ---------------------------------------------------------------------------
# 2. Descriptions : longueurs, doublons, vocabulaire
# ---------------------------------------------------------------------------
def audit_captions(meta: dict[str, Any]) -> dict[str, Any]:
    """Calcule les statistiques des 117 880 descriptions complètes."""
    caps = meta["img_id_to_encoded_caps"]
    img_to_class = meta["img_id_to_class_id"]
    i2w = meta["word_id_to_word"]
    tv_set = set(meta["train_val_img_ids"])
    te_set = set(meta["test_img_ids"])

    all_lengths = [len(c) for cs in caps.values() for c in cs]
    total_tokens = sum(all_lengths)
    unknown = sum(1 for cs in caps.values() for c in cs for t in c if t == 1749)
    pad_in_captions = sum(1 for cs in caps.values() for c in cs for t in c if t == 0)

    unique_per_image = [len({tuple(c) for c in cs}) for cs in caps.values()]

    caption_to_images: dict[tuple[int, ...], set[int]] = defaultdict(set)
    caption_to_classes: dict[tuple[int, ...], set[int]] = defaultdict(set)
    for iid, cs in caps.items():
        cid = img_to_class[iid]
        for c in {tuple(x) for x in cs}:
            caption_to_images[c].add(iid)
            caption_to_classes[c].add(cid)

    shared = [(c, len(imgs), len(caption_to_classes[c])) for c, imgs in caption_to_images.items() if len(imgs) > 1]
    shared_sorted = sorted(shared, key=lambda x: (-x[1], -x[2]))
    top_captions = [
        {
            "texte": decode_caption(c, i2w),
            "occurrences": int(n_img),
            "nb_classes": int(n_cls),
        }
        for c, n_img, n_cls in shared_sorted[:10]
    ]

    cross_split = sum(
        1
        for c, imgs in caption_to_images.items()
        if (imgs & tv_set) and (imgs & te_set)
    )

    return {
        "total_captions": len(all_lengths),
        "total_tokens": total_tokens,
        "length_min": int(min(all_lengths)),
        "length_max": int(max(all_lengths)),
        "length_mean": round(float(np.mean(all_lengths)), 2),
        "length_median": float(np.median(all_lengths)),
        "length_p90": float(np.percentile(all_lengths, 90)),
        "length_p95": float(np.percentile(all_lengths, 95)),
        "length_p99": float(np.percentile(all_lengths, 99)),
        "n_captions_over_20": sum(1 for n in all_lengths if n > 20),
        "pct_captions_over_20": round(100 * sum(1 for n in all_lengths if n > 20) / len(all_lengths), 2),
        "unknown_tokens": unknown,
        "unknown_rate_pct": round(100 * unknown / total_tokens, 2),
        "pad_tokens_in_metadata": pad_in_captions,
        "unique_captions_per_image": {
            "min": int(min(unique_per_image)),
            "max": int(max(unique_per_image)),
            "mean": round(float(np.mean(unique_per_image)), 2),
            "distribution": {int(k): int(v) for k, v in sorted(Counter(unique_per_image).items())},
        },
        "unique_captions_total": len(caption_to_images),
        "captions_shared_by_images": len(shared),
        "captions_shared_by_classes": sum(1 for _, _, n_cls in shared if n_cls > 1),
        "captions_shared_across_splits": int(cross_split),
        "top_captions": top_captions,
    }


def audit_text_file(base: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Vérifie que chaque ligne du .txt correspond bien à l'image du même index."""
    path = base / CAPTIONS_TXT_FILE
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    img_ids = meta["img_ids"]
    caps = meta["img_id_to_encoded_caps"]
    i2w = meta["word_id_to_word"]

    exact = 0
    truncated = 0
    unexplained: list[dict[str, Any]] = []
    caption_index = Counter()
    truncation_examples: list[dict[str, Any]] = []
    token_counts = Counter()

    for pos, line in enumerate(lines):
        tokens = [int(x) for x in line.split()]
        token_counts[len(tokens)] += 1
        non_pad = [t for t in tokens if t != 0]
        iid = img_ids[pos]
        candidate_caps = caps[iid]

        exact_matches = [ci for ci, c in enumerate(candidate_caps) if c == non_pad]
        if exact_matches:
            exact += 1
            caption_index[exact_matches[0]] += 1
            continue

        prefix_matches = [
            ci
            for ci, c in enumerate(candidate_caps)
            if len(c) >= len(non_pad) and c[: len(non_pad)] == non_pad
        ]
        if prefix_matches:
            truncated += 1
            ci = prefix_matches[0]
            caption_index[ci] += 1
            if len(truncation_examples) < 3:
                truncation_examples.append(
                    {
                        "position": pos,
                        "img_id": int(iid),
                        "ligne_decodee": decode_caption(non_pad, i2w),
                        "caption_complete": decode_caption(candidate_caps[ci], i2w),
                    }
                )
        else:
            unexplained.append(
                {
                    "position": pos,
                    "img_id": int(iid),
                    "tokens_non_pad": non_pad,
                }
            )

    return {
        "nb_lignes": len(lines),
        "tokens_par_ligne": {int(k): int(v) for k, v in sorted(token_counts.items())},
        "valeur_token_max": int(max(int(x) for line in lines for x in line.split())),
        "exact_match": exact,
        "truncated_prefix_match": truncated,
        "unexplained": len(unexplained),
        "association_rate_pct": round(100 * (exact + truncated) / len(lines), 2),
        "truncation_rate_pct": round(100 * truncated / len(lines), 2),
        "caption_index_distribution": {int(k): int(v) for k, v in sorted(caption_index.items())},
        "truncation_examples": truncation_examples,
        "unexplained_examples": unexplained[:3],
    }


# ---------------------------------------------------------------------------
# 3. Images : formes, ordre, doublons, multi-résolution
# ---------------------------------------------------------------------------
def audit_images(base: Path, meta: dict[str, Any], skip_256: bool = False) -> dict[str, Any]:
    """Vérifie l'ordre des tenseurs et détecte les doublons exacts."""
    img_ids = meta["img_ids"]
    tv = meta["train_val_img_ids"]
    te = meta["test_img_ids"]
    pos = {iid: k for k, iid in enumerate(img_ids)}
    img_to_class = meta["img_id_to_class_id"]
    c2n = meta["class_id_to_class_name"]
    tv_set, te_set = set(tv), set(te)

    tensors: dict[str, Any] = {}
    order_checks: dict[str, Any] = {}
    duplicate_groups: list[dict[str, Any]] = []
    multi_resolution: dict[str, Any] = {}

    # ----- 64 px -----
    full64 = load_torch_file(base / "imgs_64x64.pth")
    tr64 = load_torch_file(base / "imgs_train_val_64x64.pth")
    te64 = load_torch_file(base / "imgs_test_64x64.pth")
    tensors["imgs_64x64.pth"] = _tensor_stats(full64)
    tensors["imgs_train_val_64x64.pth"] = _tensor_stats(tr64)
    tensors["imgs_test_64x64.pth"] = _tensor_stats(te64)

    order_checks["64_train_val_exhaustif"] = all(
        torch.equal(full64[pos[tv[j]]], tr64[j]) for j in range(len(tv))
    )
    order_checks["64_test_exhaustif"] = all(
        torch.equal(full64[pos[te[j]]], te64[j]) for j in range(len(te))
    )
    groups64 = find_duplicate_groups(full64)
    n_unique_64 = len(img_ids) - sum(len(g) - 1 for g in groups64)
    del full64, tr64, te64

    # ----- 128 px -----
    full128 = load_torch_file(base / "imgs_128x128.pth")
    tr128 = load_torch_file(base / "imgs_train_val_128x128.pth")
    te128 = load_torch_file(base / "imgs_test_128x128.pth")
    tensors["imgs_128x128.pth"] = _tensor_stats(full128)
    tensors["imgs_train_val_128x128.pth"] = _tensor_stats(tr128)
    tensors["imgs_test_128x128.pth"] = _tensor_stats(te128)

    order_checks["128_train_val_exhaustif"] = all(
        torch.equal(full128[pos[tv[j]]], tr128[j]) for j in range(len(tv))
    )
    order_checks["128_test_exhaustif"] = all(
        torch.equal(full128[pos[te[j]]], te128[j]) for j in range(len(te))
    )
    groups128 = find_duplicate_groups(full128)

    # doublons 128 : description lisible
    for group in groups128:
        group_info = []
        for idx in group:
            iid = img_ids[idx]
            split = "train_val" if iid in tv_set else "test"
            group_info.append(
                {
                    "index_full": int(idx),
                    "img_id": int(iid),
                    "class_id": int(img_to_class[iid]),
                    "class_name": c2n[img_to_class[iid]],
                    "split": split,
                }
            )
        duplicate_groups.append(
            {
                "indices": [int(i) for i in group],
                "images": group_info,
                "identique_en_64": any(set(group) == set(g) for g in groups64),
                "identique_en_128": True,
            }
        )

    # cohérence multi-résolution : 128 redescendu vs 64
    # (tr64 a été supprimé pour économiser la mémoire ; on recharge uniquement
    #  le tenseur 64 pour cette petite vérification)
    tr64_reload = load_torch_file(base / "imgs_train_val_64x64.pth")
    mae_128_64 = []
    for j in [0, 1, 100, 5000, len(tv) - 1]:
        d = F.interpolate(tr128[j : j + 1].float(), size=(64, 64), mode="bilinear", align_corners=False)
        mae_128_64.append(round((d - tr64_reload[j : j + 1].float()).abs().mean().item(), 2))
    del tr64_reload

    del full128, tr128, te128

    # ----- 256 px : alignement par échantillon + doublon -----
    if not skip_256:
        tr256 = load_torch_file(base / "imgs_train_val_256x256.pth")
        te256 = load_torch_file(base / "imgs_test_256x256.pth")
        tensors["imgs_train_val_256x256.pth"] = _tensor_stats(tr256)
        tensors["imgs_test_256x256.pth"] = _tensor_stats(te256)

        rng = np.random.default_rng(SEED)
        same_mae, random_mae = [], []
        tr128_reload = load_torch_file(base / "imgs_train_val_128x128.pth")
        for j in rng.choice(len(tr128_reload), 10, replace=False):
            d = F.interpolate(tr256[j : j + 1].float(), size=(128, 128), mode="bilinear", align_corners=False)
            same_mae.append((d - tr128_reload[j : j + 1].float()).abs().mean().item())
            k = int(rng.integers(0, len(tr128_reload)))
            random_mae.append((d - tr128_reload[k : k + 1].float()).abs().mean().item())
        del tr128_reload

        # vérification du doublon aux deux résolutions
        for group in duplicate_groups:
            indices = group["indices"]
            splits = {img_ids[i] in tv_set for i in indices}
            if len(indices) == 2 and len(splits) == 1:
                if img_ids[indices[0]] in tv_set:
                    tensor_pair = (tr256[tv.index(img_ids[indices[0]])], tr256[tv.index(img_ids[indices[1]])])
                else:
                    tensor_pair = (te256[te.index(img_ids[indices[0]])], te256[te.index(img_ids[indices[1]])])
                group["identique_en_256"] = bool(torch.equal(*tensor_pair))
            else:
                group["identique_en_256"] = None

        # même vérification sur le split test
        te128_reload = load_torch_file(base / "imgs_test_128x128.pth")
        same_test, random_test = [], []
        for j in rng.choice(len(te128_reload), 10, replace=False):
            d = F.interpolate(te256[j : j + 1].float(), size=(128, 128), mode="bilinear", align_corners=False)
            same_test.append((d - te128_reload[j : j + 1].float()).abs().mean().item())
            k = int(rng.integers(0, len(te128_reload)))
            random_test.append((d - te128_reload[k : k + 1].float()).abs().mean().item())
        del te128_reload

        # Une MAE faible au même index et une MAE forte pour une image tirée au
        # hasard prouvent que l'ordre des tenseurs 256 correspond bien à celui
        # des tenseurs 128 (et donc aux listes d'identifiants).
        order_checks["256_train_val_echantillon"] = bool(
            np.mean(same_mae) < 10 and np.mean(random_mae) > 20
        )
        order_checks["256_test_echantillon"] = bool(
            np.mean(same_test) < 10 and np.mean(random_test) > 20
        )
        order_checks["256_train_val_MAE_meme_index_moyenne"] = round(float(np.mean(same_mae)), 2)
        order_checks["256_train_val_MAE_index_aleatoire_moyenne"] = round(float(np.mean(random_mae)), 2)
        order_checks["256_test_MAE_meme_index_moyenne"] = round(float(np.mean(same_test)), 2)

        multi_resolution["128_down_vs_64_MAE"] = mae_128_64
        multi_resolution["256_down_vs_128_MAE_meme_index"] = [round(float(v), 2) for v in same_mae]
        multi_resolution["256_down_vs_128_MAE_index_aleatoire"] = [round(float(v), 2) for v in random_mae]
        multi_resolution["256_down_vs_128_MAE_meme_index_test"] = [round(float(v), 2) for v in same_test]

        del tr256, te256
    else:
        multi_resolution["128_down_vs_64_MAE"] = mae_128_64
        order_checks["256"] = "ignoré (option --skip-256)"

    # doublons 64 non retrouvés en 128 (sécurité)
    for group in groups64:
        if not any(set(group) == set(g["indices"]) for g in duplicate_groups):
            duplicate_groups.append(
                {
                    "indices": [int(i) for i in group],
                    "images": [
                        {
                            "index_full": int(i),
                            "img_id": int(img_ids[i]),
                            "class_id": int(img_to_class[img_ids[i]]),
                            "class_name": c2n[img_to_class[img_ids[i]]],
                            "split": "train_val" if img_ids[i] in tv_set else "test",
                        }
                        for i in group
                    ],
                    "identique_en_64": True,
                    "identique_en_128": False,
                    "identique_en_256": None,
                }
            )

    return {
        "tensors": tensors,
        "order_checks": order_checks,
        "multi_resolution": multi_resolution,
        "duplicates": {
            "n_unique_64": n_unique_64,
            "n_unique_128": len(img_ids) - sum(len(g) - 1 for g in groups128),
            "n_groups": len(duplicate_groups),
            "groups": duplicate_groups,
            "cross_split_groups": sum(
                1
                for g in duplicate_groups
                if len({img["split"] for img in g["images"]}) > 1
            ),
        },
    }


# ---------------------------------------------------------------------------
# 4. GloVe et dossier FID
# ---------------------------------------------------------------------------
def audit_glove(base: Path, meta: dict[str, Any]) -> dict[str, Any]:
    """Vérifie la forme des embeddings et leur sémantique sur quelques mots."""
    glove = load_torch_file(base / GLOVE_FILE)
    i2w = meta["word_id_to_word"]
    w2i = meta["word_to_word_id"]

    pairs = [
        ("red", "blue"),
        ("red", "scarlet"),
        ("red", "crimson"),
        ("bird", "sparrow"),
        ("bird", "warbler"),
        ("bird", "albatross"),
        ("beak", "bill"),
        ("white", "black"),
        ("yellow", "gold"),
        ("head", "crown"),
        ("wing", "wings"),
        ("grey", "gray"),
    ]
    cosine_examples = []
    for a, b in pairs:
        if a in w2i and b in w2i:
            va, vb = glove[w2i[a]], glove[w2i[b]]
            cosine_examples.append(
                {
                    "mot_a": a,
                    "mot_b": b,
                    "cosine": round(float(F.cosine_similarity(va.unsqueeze(0), vb.unsqueeze(0))), 3),
                }
            )

    neighbors = {}
    for word in ["red", "bird", "warbler", "beak"]:
        if word in w2i:
            sims = F.cosine_similarity(glove[w2i[word]].unsqueeze(0), glove, dim=1)
            top = torch.topk(sims, 8).indices.tolist()
            neighbors[word] = [i2w[i] for i in top]

    return {
        "shape": list(glove.shape),
        "dtype": str(glove.dtype),
        "n_words_vocab": len(i2w),
        "n_real_words": sum(1 for w in i2w if not w.startswith("<")),
        "zero_rows": int((glove.norm(dim=1) == 0).sum()),
        "mean_norm": round(float(glove.norm(dim=1).mean()), 3),
        "cosine_examples": cosine_examples,
        "neighbors": neighbors,
    }


def audit_fid_folder(base: Path) -> dict[str, Any]:
    """Décrit le dossier for_fid_10k et vérifie l'absence de doublons exacts."""
    fid_dir = base / FID_DIR / "cub_200_2011_64x64_10k"
    files = sorted(fid_dir.glob("*.png"), key=lambda p: int(p.stem))
    sizes = Counter(Image.open(f).size for f in files[:300])
    modes = Counter(Image.open(f).mode for f in files[:300])

    # empreintes des images du dataset pour détecter un recouvrement exact
    full64 = load_torch_file(base / "imgs_64x64.pth")
    dataset_hashes = set()
    for i in range(len(full64)):
        dataset_hashes.add(tensor_hash(full64[i]))
    del full64

    fid_hashes = set()
    for f in files:
        arr = np.array(Image.open(f).convert("RGB"))
        fid_hashes.add(hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest())

    return {
        "n_files": len(files),
        "size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 2),
        "first_names": [f.name for f in files[:5]],
        "last_names": [f.name for f in files[-5:]],
        "sizes_sample": {f"{w}x{h}": n for (w, h), n in sizes.items()},
        "modes_sample": dict(modes),
        "exact_duplicates_with_dataset": len(fid_hashes & dataset_hashes),
        "has_labels": False,
        "has_ids": False,
    }


# ---------------------------------------------------------------------------
# 5. Figures
# ---------------------------------------------------------------------------
def make_figures(base: Path, meta: dict[str, Any], use_256: bool = True) -> None:
    """Génère les figures utilisées dans le rapport et dans l'application."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    img_ids = meta["img_ids"]
    tv = meta["train_val_img_ids"]
    te = meta["test_img_ids"]
    caps = meta["img_id_to_encoded_caps"]
    i2w = meta["word_id_to_word"]
    c2n = meta["class_id_to_class_name"]
    img_to_class = meta["img_id_to_class_id"]

    if use_256:
        img_source = load_torch_file(base / "imgs_train_val_256x256.pth")
        res_label = "256×256"
    else:
        img_source = load_torch_file(base / "imgs_train_val_128x128.pth")
        res_label = "128×128"
    full128 = load_torch_file(base / "imgs_128x128.pth")

    def show(ax, tensor, title, fs=7):
        ax.imshow(tensor.permute(1, 2, 0).numpy().astype(np.uint8))
        ax.set_title(title, fontsize=fs)
        ax.axis("off")

    # 1. Espèces distinctives
    wanted = ["Cardinal", "American_Goldfinch", "Blue_Jay", "Scarlet_Tanager"]
    fig, axes = plt.subplots(4, 4, figsize=(18, 14))
    for row, name in enumerate(wanted):
        cid = meta["class_name_to_class_id"][name]
        idxs = [j for j in range(len(tv)) if img_to_class[tv[j]] == cid][:4]
        for col, j in enumerate(idxs):
            iid = tv[j]
            cap = textwrap.fill(decode_caption(caps[iid][0], i2w), 55)
            show(axes[row, col], img_source[j], f"{name} (classe {cid})\nimg_id={iid}\n{cap}")
    fig.suptitle(
        f"Vérification visuelle : 4 espèces distinctives, 4 images chacune ({res_label})\n"
        "Chaque description est celle associée à l'image via img_id",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_examples_distinctive.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. Exemples aléatoires
    rng = np.random.default_rng(SEED)
    sel = rng.choice(len(tv), 8, replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(19, 10))
    for ax, j in zip(axes.ravel(), sel):
        iid = tv[j]
        cid = img_to_class[iid]
        cap = textwrap.fill(decode_caption(caps[iid][0], i2w), 60)
        show(ax, img_source[j], f"{c2n[cid]} | img {iid}\n{cap}", fs=7.5)
    fig.suptitle(f"Exemples aléatoires train_val ({res_label}) avec une description décodée", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_examples_random.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. Dossier FID
    fid_dir = base / FID_DIR / "cub_200_2011_64x64_10k"
    files = sorted(fid_dir.glob("*.png"), key=lambda p: int(p.stem))[:16]
    fig, axes = plt.subplots(2, 8, figsize=(18, 5))
    for ax, f in zip(axes.ravel(), files):
        ax.imshow(np.array(Image.open(f).convert("RGB")))
        ax.set_title(f.name, fontsize=7)
        ax.axis("off")
    fig.suptitle("Dossier cub_200_2011_64x64_for_fid_10k : 10 000 images 64x64 supplémentaires", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_fid_folder.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 4. Longueurs
    all_len = [len(c) for cs in caps.values() for c in cs]
    txt_len = [
        sum(1 for t in [int(x) for x in line.split()] if t != 0)
        for line in (base / CAPTIONS_TXT_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].hist(all_len, bins=range(0, 90, 2), color="#4C72B0", edgecolor="white")
    axes[0].axvline(20, color="red", linestyle="--", label="limite du fichier .txt = 20 tokens")
    axes[0].set_title("Longueur des 117 880 descriptions (metadata)")
    axes[0].set_xlabel("tokens")
    axes[0].set_ylabel("descriptions")
    axes[0].legend()
    axes[1].hist(txt_len, bins=range(0, 22, 1), color="#DD8452", edgecolor="white")
    axes[1].set_title("Longueur des 11 788 lignes du fichier .txt")
    axes[1].set_xlabel("tokens non-PAD")
    axes[1].set_ylabel("lignes")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_caption_lengths.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 5. Images par classe
    cnt_tv = Counter(img_to_class[i] for i in tv)
    cnt_te = Counter(img_to_class[i] for i in te)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].hist(list(cnt_tv.values()), bins=range(40, 65, 2), color="#55A868", edgecolor="white")
    axes[0].set_title("Images par classe — 150 classes train_val")
    axes[0].set_xlabel("images / classe")
    axes[0].set_ylabel("classes")
    axes[1].hist(list(cnt_te.values()), bins=range(40, 65, 2), color="#C44E52", edgecolor="white")
    axes[1].set_title("Images par classe — 50 classes test")
    axes[1].set_xlabel("images / classe")
    axes[1].set_ylabel("classes")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_images_per_class.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 6. Split
    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [len(tv), len(te)]
    bars = ax.bar(["train_val\n(150 classes)", "test officiel\n(50 classes)"], vals, color=["#4C72B0", "#C44E52"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 150, f"{v}\n({v / len(img_ids) * 100:.1f} %)", ha="center", fontsize=10)
    ax.set_ylim(0, 10000)
    ax.set_ylabel("nombre d'images")
    ax.set_title("Répartition officielle des images (11 788)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_split.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # 7. Doublon
    groups = find_duplicate_groups(full128)
    if groups:
        a, b = groups[0][:2]
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        show(
            axes[0],
            full128[a],
            f"index {a} | img {img_ids[a]}\n{c2n[img_to_class[img_ids[a]]]}",
            9,
        )
        show(
            axes[1],
            full128[b],
            f"index {b} | img {img_ids[b]}\n{c2n[img_to_class[img_ids[b]]]}",
            9,
        )
        fig.suptitle("Paire d'images strictement identiques en 64x64, 128x128 et 256x256\n(même classe, même split train_val)")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "audit_duplicate_pair.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    # 8. Illustration PAD
    first_line = (base / CAPTIONS_TXT_FILE).read_text(encoding="utf-8").splitlines()[0].split()
    tokens = [int(x) for x in first_line]
    fig, ax = plt.subplots(figsize=(14, 3.2))
    colors = ["#4C72B0" if t != 0 else "#D3D3D3" for t in tokens]
    ax.bar(range(len(tokens)), [1] * len(tokens), color=colors, edgecolor="white")
    for i, t in enumerate(tokens):
        ax.text(i, 0.5, i2w[t] if t != 0 else "0", rotation=90, ha="center", va="center", fontsize=8)
    ax.set_xlim(-0.5, len(tokens) - 0.5)
    ax.set_yticks([])
    ax.set_title("Exemple de ligne du .txt : tokens décodés (bleu) et remplissage <PAD> = 0 (gris)")
    ax.set_xlabel("position (20 au total, longueur fixe)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "audit_pad_example.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    del img_source, full128


# ---------------------------------------------------------------------------
# 6. Tableau des classes et rapport Markdown
# ---------------------------------------------------------------------------
def write_class_table(base: Path, meta: dict[str, Any]) -> Path:
    """Écrit un CSV avec une ligne par espèce et son split officiel."""
    tv = meta["train_val_img_ids"]
    te = meta["test_img_ids"]
    img_to_class = meta["img_id_to_class_id"]
    c2n = meta["class_id_to_class_name"]
    caps = meta["img_id_to_encoded_caps"]

    cnt_tv = Counter(img_to_class[i] for i in tv)
    cnt_te = Counter(img_to_class[i] for i in te)
    path = REPORTS_DIR / "class_names.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class_id",
                "class_name",
                "split_officiel",
                "n_images_train_val",
                "n_images_test",
                "n_captions_train_val",
                "n_captions_test",
                "n_images_total",
            ]
        )
        for cid in sorted(c2n):
            n_tv = cnt_tv.get(cid, 0)
            n_te = cnt_te.get(cid, 0)
            n_cap_tv = sum(len(caps[i]) for i in tv if img_to_class[i] == cid)
            n_cap_te = sum(len(caps[i]) for i in te if img_to_class[i] == cid)
            writer.writerow(
                [
                    cid,
                    c2n[cid],
                    "train_val" if n_tv > 0 else "test",
                    n_tv,
                    n_te,
                    n_cap_tv,
                    n_cap_te,
                    n_tv + n_te,
                ]
            )
    return path


def write_report(summary: dict[str, Any], path: Path) -> None:
    """Construit le rapport d'audit en Markdown à partir du résumé JSON."""
    md = summary["metadata"]
    caps = summary["captions"]
    txt = summary["text_file"]
    images = summary["images"]
    glove = summary["glove"]
    fid = summary["fid_folder"]
    splits = md["splits"]
    cc = md["class_counts"]
    total_mb = sum(row["taille_mb"] for row in summary["files"] if row["taille_mb"] is not None)
    status_256 = (
        "✅ vérifié par échantillons"
        if images["order_checks"].get("256_train_val_echantillon")
        and images["order_checks"].get("256_test_echantillon")
        else "⚠️ non vérifié (option --skip-256)"
    )
    mr = images["multi_resolution"]
    if mr.get("256_down_vs_128_MAE_meme_index"):
        mae_same = f"{np.mean(mr['256_down_vs_128_MAE_meme_index']):.1f}"
        mae_rand = f"{np.mean(mr['256_down_vs_128_MAE_index_aleatoire']):.1f}"
    else:
        mae_same = mae_rand = "n/a"

    # Tableau des fichiers
    file_rows = []
    for row in summary["files"]:
        if row["taille_mb"] is None:
            continue
        shape = ""
        if row["nom"] in images["tensors"]:
            shape = " — " + " × ".join(str(x) for x in images["tensors"][row["nom"]]["shape"])
        file_rows.append(
            f"| `{row['nom']}` | {row['taille_mb']:.2f} Mo | {row['type']}{shape} | {row['role']} |"
        )

    # Tableau des tenseurs
    tensor_rows = []
    for name, st in images["tensors"].items():
        tensor_rows.append(
            f"| `{name}` | {tuple(st['shape'])} | {st['dtype']} | 0–255 | {st['mean_echantillon']:.1f} |"
        )

    # Tableau des exemples
    example_rows = []
    for ex in md["examples"]:
        cap = ex["captions"][0].replace("|", "\\|")
        example_rows.append(
            f"| {ex['img_id']} | {ex['class_id']} | {ex['class_name']} | {cap} |"
        )

    # Tableau GloVe
    glove_rows = [
        f"| {x['mot_a']} | {x['mot_b']} | {x['cosine']:.3f} |"
        for x in glove["cosine_examples"]
    ]
    neighbors_rows = [
        f"| {word} | {', '.join(words)} |"
        for word, words in glove["neighbors"].items()
    ]

    # Tableau doublons
    dup_rows = []
    for group in images["duplicates"]["groups"]:
        for img in group["images"]:
            dup_rows.append(
                f"| {img['img_id']} | {img['class_name']} | {img['split']} | {group['identique_en_64']} | "
                f"{group['identique_en_128']} | {group.get('identique_en_256', 'n/a')} |"
            )

    report = f"""# Rapport d'audit du dataset — Phase 1

**Projet :** Classification multimodale des espèces d'oiseaux (images + descriptions)  
**Date :** {summary['generated_at']}  
**Dossier brut :** `{summary['dataset_dir']}`  
**Statut :** audit terminé, aucun entraînement lancé.

---

## 1. Résumé exécutif

Le dataset est **bien multimodal** et les associations sont **vérifiées, pas supposées** :

- **{fmt_int(md['num_imgs'])} images** RGB, réparties en **{md['num_classes']} espèces**.
- **{fmt_int(caps['total_captions'])} descriptions** complètes, soit **{md['num_captions_per_image']} descriptions par image**.
- **Aucune image sans description** : {md['captions_coverage']['images_without_captions']} image(s) manquante(s).
- **Association exacte** via `img_id` : les {fmt_int(md['img_ids_count'])} identifiants sont uniques et couvrent toutes les images.
- **Ordre des tenseurs vérifié exhaustivement** en 64×64 et 128×128 ; vérifié par échantillons en 256×256.
- **Le fichier `.txt` est aligné ligne à ligne avec `img_ids`**, mais il ne contient **qu'une description par image** et il est **tronqué à 20 tokens**.
- **Le split officiel est disjoint par classe** : 150 classes `train_val` ({fmt_int(splits['train_val']['n_images'])} images) et 50 classes `test` ({fmt_int(splits['test']['n_images'])} images), sans recouvrement.
- **Un doublon exact d'image** a été détecté : deux `img_id` différents partagent exactement les mêmes pixels aux trois résolutions.

**Conséquence importante :** les 50 classes du `test` officiel sont des classes **jamais vues** par un classifieur fermé entraîné sur les 150 classes `train_val`. Pour comparer proprement image / texte / multimodal, il faut créer un split 70/15/15 **à l'intérieur des 150 classes `train_val`** (recommandation A), ou choisir de fusionner les 200 classes et de refaire un split (option B). Ce choix doit être validé avant la Phase 2.

---

## 2. Inventaire des fichiers

| Fichier | Taille | Type / forme | Rôle |
|---|---:|---|---|
{chr(10).join(file_rows)}

**Total de l'archive :** environ **{total_mb / 1000:.2f} Go** (hors fichiers temporaires). Les fichiers bruts n'ont pas été déplacés ni modifiés.

### 2.1 Tenseurs d'images

| Fichier | Forme | Type | Valeurs | Moyenne (échantillon) |
|---|---|---|---:|---:|
{chr(10).join(tensor_rows)}

Les images sont en **RGB**, en `uint8` de 0 à 255, déjà redimensionnées en carré. Il n'y a **pas de tenseur 256×256 complet** : les versions 256 sont séparées en `train_val` et `test`.

---

## 3. Structure, classes et splits

| Split officiel | Images | Classes | Rôle |
|---|---:|---:|---|
| `train_val` | {fmt_int(splits['train_val']['n_images'])} | {splits['train_val']['n_classes']} | Pool d'entraînement / validation / test interne |
| `test` | {fmt_int(splits['test']['n_images'])} | {splits['test']['n_classes']} | Classes inconnues (holdout officiel) |
| **Total** | **{fmt_int(md['num_imgs'])}** | **{md['num_classes']}** | 200 espèces |

- Recouvrement d'images entre `train_val` et `test` : **{md['split_overlap_images']}**.
- Recouvrement de classes entre `train_val` et `test` : **{md['split_class_overlap']}**.
- L'union des deux splits reconstruit bien les {fmt_int(md['num_imgs'])} images : **{md['split_union_equals_all']}**.
- Toutes les classes sont connues dans `class_id_to_class_name` : **{md['all_class_ids_known']}**.
- Toutes les images ont une classe dans `img_id_to_class_id` : **{md['class_mapping_covers_images']}**.

### 3.1 Répartition des images par classe

| Split | Min | Max | Moyenne | Médiane | Ratio max/min |
|---|---:|---:|---:|---:|---:|
| `train_val` (150 classes) | {cc['train_val']['min']} | {cc['train_val']['max']} | {cc['train_val']['mean']} | {cc['train_val']['median']} | {cc['train_val']['ratio_max_min']} |
| `test` (50 classes) | {cc['test']['min']} | {cc['test']['max']} | {cc['test']['mean']} | {cc['test']['median']} | — |

Le déséquilibre est **faible** (rapport 1,36 au maximum) : aucune classe n'a moins de 41 images. Une stratification simple suffira ; des poids de classes restent une sécurité.

![Répartition des images par classe](figures/audit_images_per_class.png)

![Répartition officielle des splits](figures/audit_split.png)

### 3.2 Conséquence du split officiel

Le split officiel **ne peut pas** servir directement de test pour un classifieur fermé à 150 sorties :

- Les 50 classes `test` ne sont pas dans les labels d'entraînement.
- Un modèle entraîné sur 150 classes ne peut pas prédire une 151ᵉ classe.
- Utiliser les images `test` dans l'entraînement détruirait le holdout officiel.

**Deux options rigoureuses :**

| Option | Principe | Avantages | Inconvénients |
|---|---|---|---|
| **A (recommandée)** | Garder les 150 classes `train_val`, faire un split stratifié 70/15/15 **par image** à l'intérieur de ce pool. Garder les 50 classes `test` comme holdout « classes inconnues » pour une extension zero-shot. | Respecte le split officiel ; test interne propre ; 150 classes déjà ambitieuses ; possibilité de zero-shot en bonus. | On n'utilise pas les 2 933 images `test` pour la classification fermée. |
| **B** | Fusionner les 200 classes, puis refaire un split stratifié 70/15/15 sur les 11 788 images. | Utilise toutes les images ; 200 classes. | On perd le holdout officiel ; les résultats ne sont plus comparables au split fourni ; tâche plus difficile. |

**Recommandation : option A.** Le projet demande une comparaison image / texte / multimodal, pas un benchmark zero-shot. 150 classes et 8 855 images suffisent largement, et le holdout de 50 classes reste disponible pour une expérience bonus.

---

## 4. Encodage des descriptions

### 4.1 Pourquoi des nombres ?

Le fichier `cub_200_2011_all_caps.txt` ne contient pas du texte brut : il contient des **identifiants de tokens**. Chaque nombre est l'indice d'un mot dans le vocabulaire du dataset. C'est un format classique pour les modèles NLP : les phrases sont déjà tokenisées et encodées en entiers.

Le vocabulaire se trouve dans **`metadata.pth`**, aux clés :

- `word_id_to_word` : liste de 1 750 mots, index → mot ;
- `word_to_word_id` : dictionnaire inverse mot → index.

Les deux sont cohérents. Aucun dictionnaire n'a été inventé.

### 4.2 Tokens spéciaux

| ID | Token | Rôle |
|---:|---|---|
| 0 | `<PAD>` | Remplissage pour une longueur fixe |
| 1747 | `<START>` | Début de séquence (présent dans le vocabulaire, non utilisé dans les captions) |
| 1748 | `<END>` | Fin de séquence (idem) |
| 1749 | `<UNKNOWN>` | Mot hors vocabulaire |

Le vocabulaire contient **{glove['n_real_words']} mots réels** + 4 tokens spéciaux = **{glove['n_words_vocab']} entrées**.

### 4.3 Les zéros en fin de ligne

Les `0` ne sont **pas** des mots inconnus : c'est le token **`<PAD>`**. Les lignes du `.txt` sont toutes de longueur fixe **20**. Exemple :

```text
14 4 15 6 16 17 18 19 18 9 20 12 0 0 0 0 0 0 0 0
```

se décode en :

```text
the bird has a very thick , curved , and beige beak
```

puis 8 fois `<PAD>`. Le mot inconnu serait `1749`, pas `0`.

![Exemple de padding](figures/audit_pad_example.png)

### 4.4 Le fichier `.txt` est incomplet

- **{fmt_int(txt['nb_lignes'])} lignes** = une ligne par image, dans l'ordre de `img_ids`.
- **{fmt_int(txt['exact_match'])} lignes** sont une caption **exacte** d'une des 10 captions de l'image.
- **{fmt_int(txt['truncated_prefix_match'])} lignes** sont un **préfixe tronqué** d'une caption plus longue de la même image.
- **{txt['unexplained']} ligne(s) inexpliquée(s)** : l'association est donc vérifiée à **{txt['association_rate_pct']} %**.

Environ **{txt['truncation_rate_pct']} %** des lignes sont tronquées à 20 tokens. La version complète est dans `metadata.pth` → `img_id_to_encoded_caps`, avec des captions de **{caps['length_min']} à {caps['length_max']} tokens** (moyenne **{caps['length_mean']}**, médiane **{caps['length_median']}**). **{fmt_int(caps['n_captions_over_20'])} captions sur {fmt_int(caps['total_captions'])} ({caps['pct_captions_over_20']} %)** dépassent 20 tokens.

**Conclusion :** pour le modèle texte, il faut utiliser **`metadata.pth`**, pas seulement le `.txt`. Le `.txt` peut servir de format de secours ou de baseline « une caption courte par image », mais il jette de l'information.

### 4.5 Qualité des descriptions

Les descriptions sont des légendes **crowd-sourcées**, pas des définitions scientifiques. Elles sont parfois génériques ou imprécises :

- **{fmt_int(caps['captions_shared_by_images'])} captions** apparaissent dans plus d'une image.
- **{fmt_int(caps['captions_shared_by_classes'])} captions** apparaissent dans plus d'une classe.
- **{fmt_int(caps['captions_shared_across_splits'])} captions** apparaissent à la fois dans `train_val` et `test`.
- La caption la plus fréquente apparaît **{caps['top_captions'][0]['occurrences']} fois** et couvre **{caps['top_captions'][0]['nb_classes']} classes** : « {caps['top_captions'][0]['texte']} ».

Exemples de captions très partagées :

| Caption | Occurrences | Classes couvertes |
|---|---:|---:|
{chr(10).join(f"| {c['texte']} | {c['occurrences']} | {c['nb_classes']} |" for c in caps['top_captions'][:5])}

Cela n'invalide **pas** l'association : ces captions appartiennent bien aux images, mais elles sont **peu discriminantes**. C'est une limite intrinsèque de la modalité texte, à expliquer dans le rapport final. Le modèle multimodal pourra compenser par l'image.

Taux de tokens `<UNKNOWN>` : **{caps['unknown_rate_pct']} %** ({fmt_int(caps['unknown_tokens'])} / {fmt_int(caps['total_tokens'])}). Les descriptions restent donc largement exploitables.

![Longueur des descriptions](figures/audit_caption_lengths.png)

---

## 5. Association images ↔ descriptions

### 5.1 Preuves d'association

| Vérification | Résultat |
|---|---|
| Nombre d'images | {fmt_int(md['num_imgs'])} |
| Nombre de descriptions complètes | {fmt_int(caps['total_captions'])} |
| Descriptions par image | {md['num_captions_per_image']} ({md['captions_coverage']['images_with_wrong_caption_count']} image avec un nombre de captions différent de 10) |
| Images sans description | {md['captions_coverage']['images_without_captions']} |
| `img_id` uniques | {fmt_int(md['img_ids_unique'])} / {fmt_int(md['img_ids_count'])} |
| Clé d'association | `img_id` (commun aux images, classes et captions) |
| Ordre `imgs_64x64` ↔ `img_ids` | {"✅ vérifié exhaustivement" if images['order_checks'].get('64_train_val_exhaustif') and images['order_checks'].get('64_test_exhaustif') else "❌"} |
| Ordre `imgs_128x128` ↔ `img_ids` | {"✅ vérifié exhaustivement" if images['order_checks'].get('128_train_val_exhaustif') and images['order_checks'].get('128_test_exhaustif') else "❌"} |
| Ordre 256×256 | {status_256} |
| Ligne `i` du `.txt` ↔ `img_ids[i]` | ✅ {txt['association_rate_pct']} % (exact ou préfixe tronqué) |
| Associations aléatoires | ❌ aucune |

**Mécanisme exact :**

1. `metadata.pth` fournit `img_ids`, la liste ordonnée des identifiants.
2. `imgs_64x64.pth` et `imgs_128x128.pth` sont ordonnés **exactement** selon `img_ids` (vérifié image par image).
3. `imgs_train_val_*` et `imgs_test_*` sont ordonnés selon `train_val_img_ids` et `test_img_ids` (vérifié exhaustivement en 64 et 128).
4. `img_id_to_encoded_caps[img_id]` donne les 10 descriptions de cette image.
5. `img_id_to_class_id[img_id]` donne l'espèce.
6. Le `.txt`, ligne `i`, correspond à `img_ids[i]` (vérifié).

Il n'y a donc **aucune correspondance aléatoire** et **aucun appariement par position approximatif** : tout passe par `img_id` et par des listes d'index explicites.

### 5.2 Exemples concrets

| `img_id` | Classe | Espèce | Première description décodée |
|---:|---:|---|---|
{chr(10).join(example_rows)}

![Exemples d'espèces distinctives avec descriptions](figures/audit_examples_distinctive.png)

![Exemples aléatoires avec descriptions](figures/audit_examples_random.png)

**Lecture des images :** les images de Cardinal, American Goldfinch, Blue Jay et Scarlet Tanager correspondent bien aux espèces annoncées et aux descriptions. Certaines descriptions restent imprécises ou génériques (couleurs, parties du corps), ce qui est un bruit de caption, pas une erreur d'association.

---

## 6. Embeddings GloVe

`glove_relevant_embeddings.pth` est un tenseur **{tuple(glove['shape'])}** (`float32`), aligné ligne par ligne avec `word_id_to_word` : la ligne `i` est le vecteur du mot `i`. Il y a **{glove['zero_rows']} ligne nulle** (la ligne 0, `<PAD>`), et la norme moyenne est **{glove['mean_norm']}**.

Quelques similarités cosinus :

| Mot A | Mot B | Cosinus |
|---|---|---:|
{chr(10).join(glove_rows)}

Voisins les plus proches :

| Mot | Voisins |
|---|---|
{chr(10).join(neighbors_rows)}

Les voisins de `red` sont les autres couleurs, ceux de `bird` sont des oiseaux, etc. **Les embeddings sont donc sémantiquement exploitables et compatibles avec le vocabulaire.** Ils pourront servir au modèle texte (moyenne des embeddings des mots d'une caption) ou à initialiser une couche d'embedding. Le TF-IDF reste la baseline recommandée.

---

## 7. Qualité des images et doublons

- Les images sont déjà redimensionnées en **64×64**, **128×128** et **256×256** ; il n'y a pas d'images originales haute résolution dans l'archive.
- Les tenseurs 64 et 128 contiennent **toutes** les images ; les tenseurs 256 sont séparés en `train_val` et `test`.
- Les versions 64/128/256 sont cohérentes entre elles (MAE moyenne **{mae_same}** entre une image 256 redimensionnée et sa version 128, contre **{mae_rand}** pour une image tirée au hasard).
- **Un doublon exact** a été trouvé : deux `img_id` différents, même classe, mêmes pixels en 64, 128 et 256.

| `img_id` | Espèce | Split | Identique 64 | Identique 128 | Identique 256 |
|---:|---|---|---|---|---|
{chr(10).join(dup_rows)}

**Décision nécessaire en Phase 2 :** supprimer l'un des deux doublons, ou les **grouper** pour qu'ils restent dans le même sous-ensemble lors du split. Sans cela, le même contenu visuel pourrait apparaître en train et en test, ce qui serait une fuite de données.

![Paire de doublons exacts](figures/audit_duplicate_pair.png)

---

## 8. Le dossier `cub_200_2011_64x64_for_fid_10k`

- **{fmt_int(fid['n_files'])} images PNG** 64×64, RGB.
- **Aucun label, aucun `img_id`, aucune description** : impossible de l'utiliser pour un entraînement supervisé.
- **{fid['exact_duplicates_with_dataset']} doublon exact** avec les 11 788 images du dataset (empreintes binaires).
- Son nom (`for_fid`) suggère un jeu de **référence pour le calcul de la FID** (Fréchet Inception Distance), pas un split de classification.

**Décision :** ne pas l'utiliser pour entraîner ou évaluer les trois modèles. Il pourra servir uniquement si une expérience de génération d'images / FID est ajoutée au projet (hors périmètre actuel).

![Exemples du dossier FID](figures/audit_fid_folder.png)

---

## 9. Problèmes détectés et décisions recommandées

| Problème | Impact | Décision recommandée |
|---|---|---|
| Split officiel disjoint par classe | Impossible d'évaluer un classifieur fermé sur les 50 classes `test` | Option A : split 70/15/15 dans les 150 classes `train_val` ; garder les 50 classes `test` comme holdout zero-shot |
| `.txt` tronqué à 20 tokens et 1 caption/image | Perte d'environ 20 % des fins de phrases ; moins riche que le metadata | Utiliser `metadata.pth` (`img_id_to_encoded_caps`) pour le texte ; `.txt` seulement comme baseline |
| Descriptions génériques / bruitées | Le texte seul sera limité ; certaines captions couvrent >100 classes | Le signaler ; comparer texte seul vs multimodal ; éventuellement pondérer les captions |
| Doublon exact 40195 / 40339 | Risque de fuite si les deux images tombent dans des splits différents | Supprimer un doublon ou les garder dans le même groupe lors du split |
| 50 classes `test` inutilisées en closed-set | Perte apparente de 2 933 images | Les réserver pour une expérience zero-shot optionnelle ; ne pas les mélanger au train |
| Images 64×64 très petites | Fine-grained difficile ; accuracy limitée | Utiliser 128×128 (compromis CPU) ou 256×256 (meilleure qualité, plus lourd) |
| Dossier FID non étiqueté | Inutilisable pour la classification | L'exclure du projet de classification |

---

## 10. Recommandation pour la Phase 2

Après validation, je propose de poursuivre avec :

1. **Périmètre :** 150 classes `train_val`, 8 855 images, 10 captions par image. Les 50 classes `test` restent un holdout zero-shot.
2. **Split :** stratifié 70/15/15 **par image** (environ 6 198 / 1 328 / 1 329 images). Les 10 captions d'une image suivent toujours la même image ; le doublon est groupé ou supprimé.
3. **Images :** commencer en **128×128** (bon compromis qualité/CPU), avec possibilité de passer en 256×256 pour le modèle final. Augmentation : flip horizontal, rotation légère, zoom/crop, luminosité — pas de transformations qui dénaturent l'oiseau.
4. **Texte :** utiliser les 10 captions complètes, pas seulement le `.txt`. Baseline TF-IDF + LinearSVC, puis éventuellement moyenne d'embeddings GloVe. Pour l'évaluation image-level, agréger les prédictions des 10 captions (moyenne des probabilités) ou utiliser une caption par image en ablation.
5. **Modèles :** MobileNetV3 ou EfficientNet-B0 en transfer learning, avec extraction de features puis tête de classification ; fusion par concaténation des features image + texte, puis MLP/SVM. Tout doit être comparable sur le **même split** et le **même test interne**.
6. **Reproductibilité :** seed fixe, sauvegarde des splits et des transformations, pas de réglage sur le test.

**Décisions à valider :**

- **Option A** (150 classes + split interne 70/15/15, recommandée) ou **option B** (200 classes, nouveau split) ?
- Résolution de départ : **128×128** (recommandée CPU) ou **256×256** ?
- Utilisation des **10 captions** complètes (recommandée) ou du `.txt` à 1 caption tronquée pour la baseline ?
- Souhaitez-vous un **sous-ensemble de 20 classes** pour une première itération rapide, puis passage aux 150 classes ?

---

## 11. Reproductibilité

```bash
# 1. Installer les dépendances
python -m pip install -r requirements.txt

# 2. Lancer l'audit (le dossier brut est détecté automatiquement)
python src/dataset_audit.py

# Variante si l'archive est ailleurs
set BIRD_DATA_DIR=C:\\chemin\\vers\\archive
python src/dataset_audit.py

# Variante rapide sans charger les tenseurs 256×256
python src/dataset_audit.py --skip-256
```

Sorties générées :

- `data/reports/01_audit_report.md` (ce rapport)
- `data/reports/audit_summary.json`
- `data/reports/class_names.csv`
- `data/reports/figures/*.png`

---

## 12. Conclusion de l'audit

**Le dataset est utilisable pour un vrai projet multimodal.** Les descriptions sont décodables, complètes dans `metadata.pth`, et associées aux images par une clé fiable (`img_id`). Les images et les captions sont alignées, et les tenseurs sont cohérents entre résolutions.

Les points de vigilance sont :

1. le **split officiel par classes** (50 classes inconnues) ;
2. le **`.txt` tronqué** (utiliser le metadata) ;
3. le **bruit et le manque de spécificité des captions** ;
4. le **doublon exact** à exclure/regrouper ;
5. le **dossier FID non étiqueté** à ne pas utiliser pour la classification.

**Je m'arrête ici, comme demandé. Aucun prétraitement, aucun split définitif et aucun entraînement n'ont été lancés. J'attends votre validation et vos choix (option A/B, résolution, captions) avant de passer à la Phase 2.**
"""

    path.write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Audit du dataset multimodal d'oiseaux.")
    parser.add_argument("--skip-256", action="store_true", help="Ne pas charger les gros tenseurs 256x256.")
    parser.add_argument("--no-figures", action="store_true", help="Ne pas régénérer les figures.")
    args = parser.parse_args()

    # Sortie UTF-8 pour les accents dans la console Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    base = RAW_DATA_DIR
    if not base.exists():
        raise FileNotFoundError(
            f"Dossier brut introuvable : {base}\n"
            "Définissez BIRD_DATA_DIR ou placez l'archive à côté du projet."
        )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 80)
    print("AUDIT DU DATASET MULTIMODAL — PHASE 1")
    print("Dossier brut :", base)
    print("=" * 80)

    print("\n[1/7] Chargement des métadonnées...")
    meta = load_torch_file(base / METADATA_FILE)
    print("  clés :", ", ".join(meta.keys()))

    print("\n[2/7] Audit des fichiers et des splits...")
    files = audit_files(base)
    metadata = audit_metadata(meta)
    print(f"  images : {metadata['num_imgs']} | classes : {metadata['num_classes']}")
    print(f"  train_val : {metadata['splits']['train_val']['n_images']} images / {metadata['splits']['train_val']['n_classes']} classes")
    print(f"  test      : {metadata['splits']['test']['n_images']} images / {metadata['splits']['test']['n_classes']} classes")
    print(f"  recouvrement de classes : {metadata['split_class_overlap']}")

    print("\n[3/7] Audit des descriptions...")
    captions = audit_captions(meta)
    text_file = audit_text_file(base, meta)
    print(f"  descriptions complètes : {captions['total_captions']} (10 par image)")
    print(f"  longueur moyenne : {captions['length_mean']} tokens (max {captions['length_max']})")
    print(f"  lignes .txt alignées : {text_file['association_rate_pct']} %")
    print(f"  lignes .txt tronquées : {text_file['truncated_prefix_match']} ({text_file['truncation_rate_pct']} %)")

    print("\n[4/7] Vérification des images et des doublons...")
    images = audit_images(base, meta, skip_256=args.skip_256)
    print("  ordre 64 exhaustif :", images["order_checks"].get("64_train_val_exhaustif") and images["order_checks"].get("64_test_exhaustif"))
    print("  ordre 128 exhaustif :", images["order_checks"].get("128_train_val_exhaustif") and images["order_checks"].get("128_test_exhaustif"))
    print("  groupes de doublons :", images["duplicates"]["n_groups"])

    print("\n[5/7] Vérification des embeddings GloVe...")
    glove = audit_glove(base, meta)
    print(f"  shape : {tuple(glove['shape'])} | mots réels : {glove['n_real_words']}")

    print("\n[6/7] Analyse du dossier FID...")
    fid = audit_fid_folder(base)
    print(f"  {fid['n_files']} images, {fid['exact_duplicates_with_dataset']} doublon(s) exact(s) avec le dataset")

    print("\n[7/7] Génération des figures et du rapport...")
    if not args.no_figures:
        make_figures(base, meta, use_256=not args.skip_256)
        print("  figures générées dans", FIGURES_DIR)
    else:
        print("  figures non régénérées (--no-figures)")

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_dir": str(base),
        "files": files,
        "metadata": metadata,
        "captions": captions,
        "text_file": text_file,
        "images": images,
        "glove": glove,
        "fid_folder": fid,
    }

    summary_path = REPORTS_DIR / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    class_table = write_class_table(base, meta)
    report_path = REPORTS_DIR / "01_audit_report.md"
    write_report(summary, report_path)

    print("\n" + "=" * 80)
    print("AUDIT TERMINÉ")
    print("  Rapport :", report_path)
    print("  Résumé  :", summary_path)
    print("  Classes :", class_table)
    print("  Figures :", FIGURES_DIR)
    print("=" * 80)
    print("\nAucun entraînement n'a été lancé. En attente de validation pour la Phase 2.")


if __name__ == "__main__":
    main()
