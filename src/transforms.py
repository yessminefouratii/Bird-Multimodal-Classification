"""
Transformations d'images pour la Phase 2 et les phases suivantes.

Les tenseurs bruts sont des images RGB `uint8` au format NCHW :
    (N, 3, 128, 128)

Règles :
  - augmentation uniquement pour l'entraînement ;
  - validation et test reçoivent une transformation déterministe ;
  - la normalisation est paramétrable : statistiques du train ou ImageNet.

Les transformations sont sauvegardées sous forme de configuration JSON par
`src/preprocess.py`, afin que l'inférence (Streamlit) utilise exactement le
même prétraitement.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torchvision import transforms

# Statistiques ImageNet, utiles pour le transfert learning (ResNet, etc.).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = 128,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Augmentation + normalisation pour l'entraînement.

    L'augmentation reste modérée : les oiseaux sont déjà centrés et cadrés,
    un recadrage trop agressif pourrait supprimer des indices discriminants
    (bec, plumage, tête).
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            # Pas de rotation : elle crée des coins noirs qui pourraient être
            # appris comme artefact. Le recadrage, le flip et la jitter suffisent.
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                ratio=(0.9, 1.1),
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.20,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_eval_transform(
    image_size: int = 128,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Transformation déterministe pour validation et test.

    Les images font déjà 128×128 ; le `Resize` est conservé pour rendre le
    pipeline robuste si une résolution différente est utilisée plus tard.
    """
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def denormalize(tensor: torch.Tensor, mean: Iterable[float], std: Iterable[float]) -> torch.Tensor:
    """Inverse la normalisation pour afficher une image.

    Args:
        tensor: tenseur CHW normalisé.
        mean: moyenne par canal utilisée à la normalisation.
        std: écart-type par canal utilisé à la normalisation.

    Returns:
        Tenseur CHW dans [0, 1].
    """
    mean_t = torch.as_tensor(list(mean), dtype=tensor.dtype).view(-1, 1, 1)
    std_t = torch.as_tensor(list(std), dtype=tensor.dtype).view(-1, 1, 1)
    return (tensor * std_t + mean_t).clamp(0.0, 1.0)


def describe_transforms(
    image_size: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> dict:
    """Décrit les pipelines pour la configuration sauvegardée."""
    return {
        "image_size": int(image_size),
        "input_layout": "NCHW",
        "input_dtype": "uint8",
        "normalization": {
            "mean": [round(float(v), 6) for v in mean],
            "std": [round(float(v), 6) for v in std],
        },
        "train": [
            "ToPILImage",
            "RandomResizedCrop(scale=(0.75, 1.0), ratio=(0.9, 1.1))",
            "RandomHorizontalFlip(p=0.5)",
            "ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)",
            "ToTensor",
            "Normalize",
        ],
        "val_test": [
            "ToPILImage",
            "Resize((image_size, image_size))",
            "ToTensor",
            "Normalize",
        ],
        "augmentation_on_val_test": False,
    }
