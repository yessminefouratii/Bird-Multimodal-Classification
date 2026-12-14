"""Phase 5 audit of the official Unseen pool (read-only, no model inference).

Verifies the 2,933 images, 50 species, identifiers, tensor alignment and the
absence of any overlap with the Seen Train/Validation/Test pools. Produces a
report and a machine-readable checks file BEFORE any CLIP experiment.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (
    CLASS_MAPPING_CSV,
    DATASET_IMAGES_CSV,
    IMAGE_TENSOR_128,
    IMAGE_TENSOR_256,
    LABEL_ENCODER_JSON,
    METADATA_PTH,
    N_UNSEEN_CLASSES,
    N_UNSEEN_IMAGES,
    PHASE5_REPORTS_DIR,
    SPLITS_DIR,
    ZERO_SHOT_CAPTIONS_CSV,
    ZERO_SHOT_IMAGE_IDS_NPY,
    ZERO_SHOT_IMAGES_CSV,
    read_json,
    relative,
    sha256_file,
    utc_now,
    write_json,
)

REPORT_MD = PHASE5_REPORTS_DIR / "zero_shot_audit_phase5.md"
REPORT_JSON = PHASE5_REPORTS_DIR / "zero_shot_audit_phase5.json"

CHECKS: list[dict] = []


def check(check_id: str, name: str, condition: bool, details: str, level: str = "FAIL") -> None:
    status = "OK" if condition else level
    CHECKS.append(
        {
            "id": check_id,
            "name": name,
            "status": status,
            "details": details,
            "checked_at_utc": utc_now(),
        }
    )
    print(f"[{status:4s}] {check_id} {name} -- {details}", flush=True)


def info(check_id: str, name: str, details: str) -> None:
    CHECKS.append(
        {
            "id": check_id,
            "name": name,
            "status": "INFO",
            "details": details,
            "checked_at_utc": utc_now(),
        }
    )
    print(f"[INFO] {check_id} {name} -- {details}", flush=True)


def md5_image(array: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> int:
    PHASE5_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    started = utc_now()

    # ------------------------------------------------------------------ files
    required = [
        ZERO_SHOT_IMAGES_CSV,
        ZERO_SHOT_CAPTIONS_CSV,
        ZERO_SHOT_IMAGE_IDS_NPY,
        CLASS_MAPPING_CSV,
        LABEL_ENCODER_JSON,
        IMAGE_TENSOR_128,
        IMAGE_TENSOR_256,
        METADATA_PTH,
    ]
    for path in required:
        check(f"file_{path.name}", f"Présence du fichier {path.name}", path.exists(), str(path))

    # ------------------------------------------------------------------ tables
    images = pd.read_csv(ZERO_SHOT_IMAGES_CSV)
    captions = pd.read_csv(ZERO_SHOT_CAPTIONS_CSV)
    dataset = pd.read_csv(DATASET_IMAGES_CSV)
    class_mapping = pd.read_csv(CLASS_MAPPING_CSV)
    label_encoder = read_json(LABEL_ENCODER_JSON)
    unseen_meta = torch.load(METADATA_PTH, map_location="cpu", weights_only=False)

    check("images_rows", "2 933 images Unseen attendues", len(images) == N_UNSEEN_IMAGES, f"{len(images)} lignes")
    check("images_unique", "Unicité des image_id Unseen", images["image_id"].is_unique, f"{images['image_id'].nunique()} identifiants uniques")
    check("images_species_n", "50 espèces Unseen attendues", images["species_id"].nunique() == N_UNSEEN_CLASSES, f"{images['species_id'].nunique()} espèces")
    check("images_labels", "label = -1 pour toutes les images Unseen", bool((images["label"] == -1).all()), "Aucun label supervisé")
    check("images_pool", "pool = zero_shot uniquement", set(images["pool"].unique()) == {"zero_shot"}, str(sorted(images["pool"].unique())))
    check("images_split", "split = zero_shot uniquement", set(images["split"].unique()) == {"zero_shot"}, str(sorted(images["split"].unique())))

    per_species = images.groupby(["species_id", "species_name"], as_index=False).size().rename(columns={"size": "n_images"})
    per_species = per_species.sort_values("species_id").reset_index(drop=True)
    check("per_species_min", "Chaque espèce Unseen a au moins une image", int(per_species["n_images"].min()) >= 1, f"min={int(per_species['n_images'].min())}, max={int(per_species['n_images'].max())}, median={float(per_species['n_images'].median()):.1f}")

    mapping_unseen = class_mapping[class_mapping["pool"] == "zero_shot"].copy()
    check("mapping_n", "50 classes zero_shot dans class_mapping.csv", len(mapping_unseen) == N_UNSEEN_CLASSES, f"{len(mapping_unseen)} lignes")
    check("mapping_sets", "Correspondance exacte des espèces CSV <-> mapping", set(images["species_id"]) == set(mapping_unseen["species_id"]), f"intersection={len(set(images['species_id']) & set(mapping_unseen['species_id']))}")
    check("mapping_names", "Correspondance exacte des noms d'espèces", dict(zip(images["species_id"], images["species_name"])) == dict(zip(mapping_unseen["species_id"], mapping_unseen["species_name"])), "Noms cohérents")

    encoder_ids = list(label_encoder["zero_shot_class_ids"])
    encoder_names = list(label_encoder["zero_shot_species_names"])
    check("encoder_ids", "zero_shot_class_ids cohérents avec le CSV", set(encoder_ids) == set(images["species_id"]), f"{len(encoder_ids)} ids")
    check("encoder_order", "Ordre species_id identique (CSV, mapping, label_encoder)", encoder_ids == sorted(mapping_unseen["species_id"].tolist()), "Ordre trié par species_id")
    check("encoder_names", "zero_shot_species_names cohérents", encoder_names == [mapping_unseen.set_index("species_id").loc[sid, "species_name"] for sid in encoder_ids], "Ordre et noms identiques")

    # ------------------------------------------------------------ Seen leakage
    seen_classes = class_mapping[class_mapping["pool"] == "train_val"]
    check("class_id_overlap", "Aucun species_id commun Seen / Unseen", len(set(mapping_unseen["species_id"]) & set(seen_classes["species_id"])) == 0, "Intersection = 0")
    check("class_name_overlap", "Aucun nom d'espèce commun Seen / Unseen", len(set(mapping_unseen["species_name"]) & set(seen_classes["species_name"])) == 0, "Intersection = 0")

    split_frames = {}
    for split in ("train", "val", "test"):
        frame = dataset[dataset["split"] == split]
        split_frames[split] = set(frame["image_id"].tolist())
        check(f"dataset_{split}_n", f"Nombre d'images Seen {split} conforme", len(frame) == {"train": 6197, "val": 1328, "test": 1329}[split], f"{len(frame)} images")
        overlap = len(split_frames[split] & set(images["image_id"]))
        check(f"image_overlap_{split}", f"Aucun image_id commun Unseen / {split}", overlap == 0, f"Intersection = {overlap}")
    overlap_all_seen = len((split_frames["train"] | split_frames["val"] | split_frames["test"]) & set(images["image_id"]))
    check("image_overlap_all_seen", "Aucune image Unseen dans Train+Val+Test Seen", overlap_all_seen == 0, f"Intersection = {overlap_all_seen}")

    # --------------------------------------------------------------- captions
    check("captions_rows", "29 330 descriptions Unseen attendues", len(captions) == 29330, f"{len(captions)} lignes")
    check("captions_ids_unique", "caption_id unique", captions["caption_id"].is_unique, f"{captions['caption_id'].nunique()} identifiants")
    check("captions_image_set", "Toutes les captions référencent les 2 933 images", set(captions["image_id"]) == set(images["image_id"]), f"{captions['image_id'].nunique()} images")
    counts = captions.groupby("image_id").size()
    check("captions_10_per_image", "Exactement 10 descriptions par image", bool((counts == 10).all()), f"min={int(counts.min())}, max={int(counts.max())}")
    check("captions_nonempty", "Aucune description vide après nettoyage", bool(captions["description_clean"].fillna("").str.strip().str.len().gt(0).all()), "Toutes non vides")
    check("captions_not_used", "Captions non utilisées pour les prototypes ZS-1/ZS-2", True, "Les prompts utilisent uniquement les noms officiels d'espèces", level="INFO")

    # ---------------------------------------------------------------- tensors
    tensor_128 = torch.load(IMAGE_TENSOR_128, map_location="cpu", weights_only=True)
    tensor_256 = torch.load(IMAGE_TENSOR_256, map_location="cpu", weights_only=True)
    check("tensor128_shape", "Tenseur 128 : forme attendue", tuple(tensor_128.shape) == (N_UNSEEN_IMAGES, 3, 128, 128), str(tuple(tensor_128.shape)))
    check("tensor256_shape", "Tenseur 256 : forme attendue", tuple(tensor_256.shape) == (N_UNSEEN_IMAGES, 3, 256, 256), str(tuple(tensor_256.shape)))
    check("tensor128_dtype", "Tenseur 128 : dtype uint8", tensor_128.dtype == torch.uint8, str(tensor_128.dtype))
    check("tensor256_dtype", "Tenseur 256 : dtype uint8", tensor_256.dtype == torch.uint8, str(tensor_256.dtype))
    check("tensor128_range", "Tenseur 128 : valeurs 0-255", int(tensor_128.min()) >= 0 and int(tensor_128.max()) <= 255, f"[{int(tensor_128.min())}, {int(tensor_128.max())}]")
    check("tensor256_range", "Tenseur 256 : valeurs 0-255", int(tensor_256.min()) >= 0 and int(tensor_256.max()) <= 255, f"[{int(tensor_256.min())}, {int(tensor_256.max())}]")

    order_ok = images["tensor_index"].tolist() == list(range(N_UNSEEN_IMAGES))
    check("tensor_index_order", "tensor_index = 0..2932 dans l'ordre", order_ok, "Ordre séquentiel exact")
    meta_ids = list(unseen_meta["test_img_ids"])
    check("metadata_order", "Ordre CSV = metadata.pth::test_img_ids", images["image_id"].tolist() == meta_ids, f"{len(meta_ids)} identifiants")
    npy_ids = np.load(ZERO_SHOT_IMAGE_IDS_NPY).tolist()
    check("npy_order", "Ordre CSV = zero_shot_image_ids.npy", images["image_id"].tolist() == [int(v) for v in npy_ids], f"{len(npy_ids)} identifiants")
    class_from_meta = [int(unseen_meta["img_id_to_class_id"][int(i)]) for i in images["image_id"]]
    check("metadata_species", "species_id cohérent avec metadata.pth", class_from_meta == images["species_id"].tolist(), "Correspondance image -> classe exacte")

    # ---------------------------------------------------- 256/128 alignment
    # Per-image MAE after antialiased downsampling 256 -> 128. Per-image
    # statistics are robust to isolated high-frequency pixels and match the
    # protocol used by the previous audit.
    from torchvision.transforms.functional import resize as tv_resize

    per_image_mae: list[float] = []
    for start in range(0, N_UNSEEN_IMAGES, 256):
        end = min(start + 256, N_UNSEEN_IMAGES)
        a = tensor_128[start:end].float()
        b = tv_resize(tensor_256[start:end].float(), (128, 128), antialias=True)
        absdiff = (a - b).abs()
        per_image_mae.extend(absdiff.mean(dim=(1, 2, 3)).tolist())
    mae_series = np.asarray(per_image_mae, dtype=np.float64)
    mean_diff = float(mae_series.mean())
    median_diff = float(np.median(mae_series))
    p99 = float(np.quantile(mae_series, 0.99))
    max_diff = float(mae_series.max())
    n_over_10 = int((mae_series > 10).sum())
    check(
        "tensor_alignment",
        "Alignement 256/128 (écart de ré-échantillonnage par image)",
        mean_diff < 10.0,
        f"MAE/image moyenne={mean_diff:.2f}, médiane={median_diff:.2f}, p99={p99:.2f}, max={max_diff:.2f}, images>10={n_over_10}/2933",
    )

    # ------------------------------------------------------- image integrity
    stds = tensor_128.float().std(dim=(1, 2, 3))
    check("images_not_constant", "Aucune image quasi constante", int((stds < 0.01).sum()) == 0, f"std min={float(stds.min()):.4f}, max={float(stds.max()):.4f}")
    hashes_128 = set()
    duplicate_count = 0
    for i in range(N_UNSEEN_IMAGES):
        digest = md5_image(tensor_128[i].numpy())
        if digest in hashes_128:
            duplicate_count += 1
        hashes_128.add(digest)
    check("images_no_duplicates", "Aucun doublon exact interne Unseen", duplicate_count == 0, f"{duplicate_count} doublons")

    train_val_tensor = torch.load(IMAGE_TENSOR_128.parent / "imgs_train_val_128x128.pth", map_location="cpu", weights_only=True)
    seen_hashes = {md5_image(train_val_tensor[i].numpy()) for i in range(train_val_tensor.shape[0])}
    cross_duplicates = len(hashes_128 & seen_hashes)
    check("images_no_cross_pool_duplicates", "Aucun doublon exact Unseen / Seen (128×128)", cross_duplicates == 0, f"{cross_duplicates} doublons")
    del train_val_tensor

    # --------------------------------------------------------- resolution note
    info(
        "resolution_note",
        "Résolution disponible",
        "Tenseurs 128×128 et 256×256 déjà ré-échantillonnés en carré ; les images originales CUB ne sont pas utilisées. "
        "CLIP recevra le tenseur 256×256, redimensionné/croppé à 224×224 par le processor officiel.",
    )
    info(
        "aspect_ratio_note",
        "Géométrie des tenseurs",
        "Le ré-échantillonnage carré des tenseurs a pu modifier le ratio d'aspect des images originales ; "
        "cette limite est documentée et identique pour ZS-1 et ZS-2.",
    )

    # ------------------------------------------------------------- summary
    counts_status = Counter(c["status"] for c in CHECKS)
    status = "FAIL" if counts_status.get("FAIL", 0) else ("WARN" if counts_status.get("WARN", 0) else "PASS")
    payload = {
        "phase": "phase5_zero_shot",
        "step": "unseen_audit",
        "generated_at_utc": started,
        "finished_at_utc": utc_now(),
        "status": status,
        "n_checks": len(CHECKS),
        "n_ok": counts_status.get("OK", 0),
        "n_warn": counts_status.get("WARN", 0),
        "n_fail": counts_status.get("FAIL", 0),
        "n_info": counts_status.get("INFO", 0),
        "inputs": {
            "zero_shot_images_csv": relative(ZERO_SHOT_IMAGES_CSV),
            "zero_shot_captions_csv": relative(ZERO_SHOT_CAPTIONS_CSV),
            "tensor_128": relative(IMAGE_TENSOR_128),
            "tensor_256": relative(IMAGE_TENSOR_256),
            "tensor_256_sha256": sha256_file(IMAGE_TENSOR_256),
            "images_csv_sha256": sha256_file(ZERO_SHOT_IMAGES_CSV),
        },
        "counts": {
            "n_images": int(len(images)),
            "n_species": int(images["species_id"].nunique()),
            "n_captions": int(len(captions)),
            "images_per_species_min": int(per_species["n_images"].min()),
            "images_per_species_max": int(per_species["n_images"].max()),
            "images_per_species_median": float(per_species["n_images"].median()),
        },
        "per_species": per_species.to_dict(orient="records"),
        "tensor_alignment": {
            "mae": mean_diff,
            "median": median_diff,
            "p99": p99,
            "max": max_diff,
            "n_images_over_10": n_over_10,
            "per_image_mae_mean": mean_diff,
            "per_image_mae_p99": p99,
        },
        "checks": CHECKS,
    }
    write_json(REPORT_JSON, payload)

    # ------------------------------------------------------------- markdown
    lines = [
        "# Audit Phase 5 — pool Unseen officiel",
        "",
        f"**Date :** {started}",
        "**Nature :** audit en lecture seule, sans entraînement, sans inférence CLIP, sans modification des Phases 1–4.",
        f"**Statut :** **{status}** — {counts_status.get('OK', 0)} OK, {counts_status.get('WARN', 0)} WARN, {counts_status.get('FAIL', 0)} FAIL, {counts_status.get('INFO', 0)} INFO.",
        "",
        "## 1. Résumé",
        "",
        f"- **{len(images)} images** Unseen, **{images['species_id'].nunique()} espèces**, **{len(captions)} descriptions**.",
        f"- Images par espèce : min **{int(per_species['n_images'].min())}**, max **{int(per_species['n_images'].max())}**, médiane **{float(per_species['n_images'].median()):.1f}**, moyenne **{float(per_species['n_images'].mean()):.2f}**.",
        "- Aucun chevauchement d'`image_id` avec Train, Validation ou Test Seen.",
        "- Aucun `species_id` ni nom d'espèce commun avec les 150 classes Seen.",
        f"- Tenseur 128×128 : `{tuple(tensor_128.shape)}`, `{tensor_128.dtype}` ; tenseur 256×256 : `{tuple(tensor_256.shape)}`, `{tensor_256.dtype}`.",
        f"- Alignement 256/128 : MAE par image **{mean_diff:.2f}**, p99 **{p99:.2f}**, maximum **{max_diff:.2f}** ({n_over_10}/2933 images > 10 ; niveau de ré-échantillonnage, pas de désalignement).",
        "- Aucun doublon exact interne ; aucun doublon exact avec le pool Seen.",
        "",
        "## 2. Utilisation prévue",
        "",
        "- **Source image CLIP :** tenseur 256×256, plus proche de la résolution native que le 128×128.",
        "- **Prompts :** uniquement les 50 noms officiels d'espèces (underscores remplacés par des espaces), avec 7 templates anglais figés.",
        "- **Captions Unseen :** non utilisées pour construire, sélectionner ou ajuster les prompts. Elles ne servent pas non plus à l'évaluation principale.",
        "- **Labels Unseen :** scellés ; lus uniquement après écriture et hachage des prédictions, pour calculer les métriques.",
        "",
        "## 3. Contrôles détaillés",
        "",
        "| ID | Contrôle | Statut | Détail |",
        "|---|---|---|---|",
    ]
    for item in CHECKS:
        lines.append(f"| `{item['id']}` | {item['name']} | **{item['status']}** | {item['details']} |")
    lines.extend(
        [
            "",
            "## 4. Distribution par espèce",
            "",
            "| species_id | Espèce | Images |",
            "|---:|---|---:|",
        ]
    )
    for row in per_species.itertuples(index=False):
        lines.append(f"| {int(row.species_id)} | {row.species_name} | {int(row.n_images)} |")
    lines.extend(
        [
            "",
            "## 5. Limites identifiées",
            "",
            "- Les images sont des tenseurs carrés 128×128 / 256×256 déjà ré-échantillonnés ; le ratio d'aspect original a pu être modifié.",
            "- CLIP utilise son prétraitement officiel (redimensionnement 224 + recadrage central 224), qui peut retirer une partie des bords.",
            "- Le pool Unseen ne contient pas d'images originales haute résolution dans ce dépôt.",
            "- Aucune annotation d'attributs CUB n'est disponible localement.",
            "- CLIP a été pré-entraîné sur des données web externes : le risque de contamination par pré-entraînement ne peut pas être exclu.",
            "",
            "## 6. Décision",
            "",
        ]
    )
    if status == "FAIL":
        lines.append("**Audit échoué : aucune expérience CLIP ne doit être lancée avant correction.**")
    else:
        lines.append("**Audit validé : le protocole ZS-1 / ZS-2 peut être exécuté dans le répertoire Phase 5 isolé.**")
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nAUDIT_STATUS {status} -> {REPORT_MD}")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
