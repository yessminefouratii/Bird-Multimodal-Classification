"""Modèle Image-only : MobileNetV3-Small + tête de classification à 150 classes."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from . import config


def build_model(pretrained: bool = True, num_classes: int = config.NUM_CLASSES) -> nn.Module:
    """Construit MobileNetV3-Small avec les poids ImageNet et la tête demandée.

    La tête remplace le classifieur ImageNet d'origine :
        Dropout(0.2) -> Linear(576, 512) -> Hardswish
        -> Dropout(0.3) -> Linear(512, 150)
    """
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = int(model.classifier[0].in_features)
    if in_features != 576:
        raise ValueError(f"Dimension inattendue en sortie du backbone : {in_features} (attendu 576).")
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 512),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(512, num_classes),
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Gèle toutes les couches convolutives du backbone."""
    for parameter in model.features.parameters():
        parameter.requires_grad = False


def unfreeze_last_blocks(model: nn.Module, indices: Iterable[int] = config.UNFREEZE_FEATURE_INDICES) -> None:
    """Dégèle uniquement les blocs InvertedResidual demandés.

    Tous les autres blocs, y compris `features[12]`, restent gelés.
    """
    freeze_backbone(model)
    indices = tuple(int(i) for i in indices)
    for index in indices:
        if not 0 <= index < len(model.features):
            raise IndexError(f"Bloc de features inexistant : {index}")
        for parameter in model.features[index].parameters():
            parameter.requires_grad = True


def configure_stage(model: nn.Module, stage: str) -> None:
    """Prépare le modèle pour `warmup` ou `finetune` et vérifie l'état obtenu."""
    if stage == "warmup":
        freeze_backbone(model)
    elif stage == "finetune":
        unfreeze_last_blocks(model)
    else:
        raise ValueError(f"Étape inconnue : {stage}")
    assert_trainable_state(model, stage)


def assert_trainable_state(model: nn.Module, stage: str) -> None:
    """Contrôle strict des paramètres entraînables selon l'étape."""
    feature_states = {
        index: any(parameter.requires_grad for parameter in block.parameters())
        for index, block in enumerate(model.features)
    }
    head_trainable = any(parameter.requires_grad for parameter in model.classifier.parameters())

    if stage == "warmup":
        if any(feature_states.values()):
            raise RuntimeError("Warm-up : au moins un paramètre du backbone est encore entraînable.")
        if not head_trainable:
            raise RuntimeError("Warm-up : la tête de classification n'est pas entraînable.")
    elif stage == "finetune":
        expected = set(config.UNFREEZE_FEATURE_INDICES)
        actual = {index for index, state in feature_states.items() if state}
        if actual != expected:
            raise RuntimeError(
                f"Fine-tuning : blocs dégelés {sorted(actual)} au lieu de {sorted(expected)}."
            )
        if feature_states.get(12, False):
            raise RuntimeError("Fine-tuning : features[12] doit rester gelé.")
        if not head_trainable:
            raise RuntimeError("Fine-tuning : la tête de classification n'est pas entraînable.")


def build_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float = config.WEIGHT_DECAY,
) -> torch.optim.AdamW:
    """AdamW avec deux groupes de paramètres (backbone / tête)."""
    backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("features.") and parameter.requires_grad
    ]
    head_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("features.") and parameter.requires_grad
    ]
    if not head_parameters:
        raise RuntimeError("Aucun paramètre de tête entraînable.")
    groups: list[dict] = []
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": float(backbone_lr), "name": "backbone"})
    groups.append({"params": head_parameters, "lr": float(head_lr), "name": "head"})
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay))


def parameter_counts(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": int(total), "trainable": int(trainable), "frozen": int(total - trainable)}


def block_parameter_counts(model: nn.Module) -> dict[int, int]:
    return {
        index: int(sum(parameter.numel() for parameter in block.parameters()))
        for index, block in enumerate(model.features)
    }


def final_output_dimension(model: nn.Module, image_size: int = config.IMAGE_SIZE) -> int:
    """Vérifie la dimension de sortie sur un batch factice."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(2, 3, image_size, image_size))
    model.train(was_training)
    return int(output.shape[1])


def model_summary(model: nn.Module, class_names: list[str]) -> str:
    """Résumé texte de l'architecture et des paramètres."""
    blocks = block_parameter_counts(model)
    counts = parameter_counts(model)
    lines = [
        "Modèle Image-only — MobileNetV3-Small (ImageNet) + tête personnalisée",
        "=" * 72,
        "",
        "Entrée : image RGB 128 × 128 (NCHW, normalisation ImageNet)",
        "Backbone : MobileNetV3-Small, poids ImageNet IMAGENET1K_V1",
        "Pooling : Global Average Pooling → 576 dimensions",
        "Tête : Dropout(0.2) → Linear(576→512) → Hardswish → Dropout(0.3) → Linear(512→150)",
        "",
        "Paramètres :",
        f"  total           : {counts['total']:,}",
        f"  entraînables    : {counts['trainable']:,}",
        f"  gelés           : {counts['frozen']:,}",
        "",
        "Paramètres par bloc du backbone :",
    ]
    for index, value in blocks.items():
        marker = " [dégelé fine-tuning]" if index in config.UNFREEZE_FEATURE_INDICES else ""
        lines.append(f"  features[{index:02d}] : {value:>9,}{marker}")
    head_params = sum(parameter.numel() for parameter in model.classifier.parameters())
    lines.append(f"  classifier    : {head_params:>9,}")
    lines.append("")
    lines.append(f"Classes : {len(class_names)} (labels 0–{len(class_names) - 1})")
    lines.append("")

    lines.append("Blocs dégelés pendant le fine-tuning : "
                 f"{list(config.UNFREEZE_FEATURE_INDICES)} ; features[12] reste gelé.")
    lines.append("Aucune entrée textuelle : le modèle ne reçoit que des images.")
    return "\n".join(lines) + "\n"
