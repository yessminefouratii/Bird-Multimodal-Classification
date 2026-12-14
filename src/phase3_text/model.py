"""Modèles Text-only E2–E4 et helpers de masquage PAD."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .utils import count_parameters


def window_valid_mask(
    token_mask: torch.Tensor,
    kernel_size: int,
    padding: int,
    output_length: int | None = None,
) -> torch.Tensor:
    """Masque des sorties de convolution dont toute la fenêtre est valide.

    Args:
        token_mask: tenseur booléen (N, L), True pour un token réel.
        kernel_size: taille du noyau 1D.
        padding: padding utilisé par la convolution.
        output_length: longueur de sortie de la convolution. Si None, elle est
            déduite de la formule stride=1. Les noyaux pairs avec
            `padding=k//2` produisent une sortie de longueur L+1.

    Returns:
        Tenseur booléen (N, output_length). Une position est True si la fenêtre
        de convolution ne contient que des tokens réels, sans aucun PAD.
    """
    if token_mask.dim() != 2:
        raise ValueError("token_mask doit avoir la forme (N, L).")
    n, length = token_mask.shape
    if kernel_size <= 0:
        raise ValueError("kernel_size doit être positif.")
    if padding < 0:
        raise ValueError("padding doit être positif ou nul.")

    expected_length = length + 2 * int(padding) - int(kernel_size) + 1
    if expected_length <= 0:
        return torch.zeros((n, 0), dtype=torch.bool, device=token_mask.device)
    if output_length is None:
        output_length = expected_length
    if int(output_length) != expected_length:
        raise ValueError(
            f"output_length={output_length} incompatible avec la convolution "
            f"attendue ({expected_length})."
        )

    prefix = torch.zeros((n, length + 1), dtype=torch.int64, device=token_mask.device)
    prefix[:, 1:] = token_mask.to(torch.int64).cumsum(dim=1)
    positions = torch.arange(int(output_length), device=token_mask.device)
    starts = positions - int(padding)
    ends = starts + int(kernel_size)
    starts_clamped = starts.clamp(0, length)
    ends_clamped = ends.clamp(0, length)
    window_sum = prefix[:, ends_clamped] - prefix[:, starts_clamped]
    return (starts >= 0) & (ends <= length) & (window_sum == int(kernel_size))


def masked_global_max_pool(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Global max pooling qui ignore explicitement les positions PAD.

    Args:
        values: (N, C, L) sorties de convolution.
        valid_mask: (N, L) booléen, True pour les positions autorisées.

    Returns:
        (N, C). Si une séquence n'a aucune position valide (description plus
        courte que le noyau), le vecteur de cette branche vaut zéro.
    """
    if values.dim() != 3:
        raise ValueError("values doit avoir la forme (N, C, L).")
    if valid_mask.dim() != 2 or valid_mask.shape != (values.shape[0], values.shape[2]):
        raise ValueError("valid_mask doit avoir la forme (N, L) compatible avec values.")
    fill_value = torch.finfo(values.dtype).min
    masked = values.masked_fill(~valid_mask.unsqueeze(1), fill_value)
    pooled = masked.max(dim=2).values
    any_valid = valid_mask.any(dim=1, keepdim=True)
    return torch.where(any_valid, pooled, torch.zeros_like(pooled))


def caption_dropout_mask(
    batch_size: int,
    num_captions: int,
    probability: float,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Masque d'augmentation : conserve au moins une description par image."""
    if probability <= 0:
        return torch.ones((batch_size, num_captions), dtype=torch.bool, device=device)
    keep = torch.rand((batch_size, num_captions), device=device) >= float(probability)
    empty_rows = ~keep.any(dim=1)
    if bool(empty_rows.any()):
        n_empty = int(empty_rows.sum().item())
        forced = torch.randint(0, num_captions, (n_empty,), device=device)
        keep[empty_rows, forced] = True
    return keep


class TextCNNEncoder(nn.Module):
    """Encodeur partagé d'une description : convolutions 1D + max pooling masqué."""

    def __init__(
        self,
        vocab_size: int = config.GLOVE_VOCAB_SIZE,
        embedding_dim: int = config.GLOVE_DIM,
        conv_filters: int = 64,
        kernel_sizes: Iterable[int] = (2, 3, 4),
        hidden_dim: int = 128,
        dropout: float = 0.3,
        embeddings: np.ndarray | None = None,
        freeze_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embeddings is not None:
            weights = torch.as_tensor(np.asarray(embeddings), dtype=torch.float32)
            if weights.shape != (vocab_size, embedding_dim):
                raise ValueError(
                    f"Embeddings {tuple(weights.shape)} au lieu de "
                    f"({vocab_size}, {embedding_dim})."
                )
            self.embedding.weight.data.copy_(weights)
        self.embedding.weight.requires_grad = not freeze_embeddings

        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    embedding_dim,
                    conv_filters,
                    kernel_size=k,
                    padding=k // 2,
                )
                for k in self.kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(conv_filters * len(self.kernel_sizes), hidden_dim)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tokens.dim() != 2:
            raise ValueError("tokens doit avoir la forme (N, L).")
        if token_mask is None:
            token_mask = tokens != 0
        if token_mask.shape != tokens.shape:
            raise ValueError("token_mask doit avoir la même forme que tokens.")

        embedded = self.embedding(tokens).transpose(1, 2)  # (N, D, L)
        pooled: list[torch.Tensor] = []
        for conv, kernel_size in zip(self.convs, self.kernel_sizes):
            conv_out = conv(embedded)  # (N, C, L_out)
            valid = window_valid_mask(
                token_mask,
                kernel_size,
                kernel_size // 2,
                output_length=conv_out.shape[-1],
            )
            pooled.append(masked_global_max_pool(conv_out, valid))
        features = torch.cat(pooled, dim=1)
        features = self.dropout(features)
        return F.relu(self.projection(features))


class TextCNNClassifier(nn.Module):
    """TextCNN partagé sur les 10 descriptions + attention au niveau image."""

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        vocab_size: int = config.GLOVE_VOCAB_SIZE,
        embedding_dim: int = config.GLOVE_DIM,
        conv_filters: int = 64,
        kernel_sizes: Iterable[int] = (2, 3, 4),
        hidden_dim: int = 128,
        dropout: float = 0.3,
        embeddings: np.ndarray | None = None,
        freeze_embeddings: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = TextCNNEncoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            conv_filters=conv_filters,
            kernel_sizes=kernel_sizes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            embeddings=embeddings,
            freeze_embeddings=freeze_embeddings,
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(
        self,
        tokens: torch.Tensor,
        caption_mask: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """tokens : (B, 10, 32) ; caption_mask : (B, 10) ; token_mask : (B, 10, 32)."""
        if tokens.dim() != 3:
            raise ValueError("tokens doit avoir la forme (B, 10, 32).")
        batch_size, n_captions, length = tokens.shape
        if n_captions != config.NUM_CAPTIONS:
            raise ValueError(
                f"Le modèle attend {config.NUM_CAPTIONS} descriptions, reçu {n_captions}."
            )

        flat_tokens = tokens.reshape(batch_size * n_captions, length)
        flat_token_mask = (
            token_mask.reshape(batch_size * n_captions, length)
            if token_mask is not None
            else None
        )
        descriptions = self.encoder(flat_tokens, flat_token_mask).reshape(
            batch_size, n_captions, -1
        )

        if caption_mask is None:
            caption_mask = torch.ones(
                (batch_size, n_captions), dtype=torch.bool, device=tokens.device
            )
        else:
            caption_mask = caption_mask.to(dtype=torch.bool, device=tokens.device)
            if caption_mask.shape != (batch_size, n_captions):
                raise ValueError("caption_mask doit avoir la forme (B, 10).")
            # Sécurité : une image doit conserver au moins une description.
            empty_rows = ~caption_mask.any(dim=1)
            if bool(empty_rows.any()):
                caption_mask = caption_mask.clone()
                caption_mask[empty_rows, 0] = True

        attention_logits = self.attention(descriptions).squeeze(-1)
        attention_logits = attention_logits.masked_fill(~caption_mask, -1e9)
        weights = torch.softmax(attention_logits, dim=1)
        image_embedding = torch.sum(descriptions * weights.unsqueeze(-1), dim=1)
        return self.classifier(self.dropout(image_embedding))


class TFIDFMLP(nn.Module):
    """E2 : MLP sur le vecteur TF-IDF image (15 073 dimensions)."""

    def __init__(
        self,
        input_dim: int = config.TFIDF_VOCAB_SIZE,
        hidden_dim: int = 256,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class GloveMeanMLP(nn.Module):
    """E3 : MLP sur la moyenne GloVe des 10 descriptions."""

    def __init__(
        self,
        input_dim: int = config.GLOVE_DIM,
        hidden_dim: int = 256,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def build_model(
    experiment_key: str,
    glove_embeddings: np.ndarray | None = None,
) -> nn.Module:
    """Construit le modèle PyTorch d'une expérience E2–E4."""
    if experiment_key not in config.EXPERIMENTS:
        raise KeyError(f"Expérience inconnue : {experiment_key}")
    cfg = config.EXPERIMENTS[experiment_key]
    kind = cfg["kind"]

    if kind == "tfidf_mlp":
        return TFIDFMLP(
            input_dim=config.TFIDF_VOCAB_SIZE,
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=config.NUM_CLASSES,
            dropout=float(cfg["dropout"]),
        )
    if kind == "glove_mean_mlp":
        return GloveMeanMLP(
            input_dim=config.GLOVE_DIM,
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=config.NUM_CLASSES,
            dropout=float(cfg["dropout"]),
        )
    if kind == "textcnn_attention":
        return TextCNNClassifier(
            num_classes=config.NUM_CLASSES,
            vocab_size=config.GLOVE_VOCAB_SIZE,
            embedding_dim=config.GLOVE_DIM,
            conv_filters=int(cfg["conv_filters"]),
            kernel_sizes=cfg["kernel_sizes"],
            hidden_dim=int(cfg["hidden_dim"]),
            dropout=float(cfg["dropout"]),
            embeddings=glove_embeddings,
            freeze_embeddings=bool(cfg["freeze_embeddings"]),
        )
    raise ValueError(f"Type de modèle non géré : {kind}")


def model_summary(model: nn.Module, name: str) -> str:
    counts = count_parameters(model)
    lines = [
        f"Modèle : {name}",
        f"Paramètres totaux     : {counts['total']:,}",
        f"Paramètres entraînables: {counts['trainable']:,}",
        f"Paramètres gelés      : {counts['frozen']:,}",
        "",
        str(model),
    ]
    return "\n".join(lines)
