"""Baselines neuronales : Deep Sets et CNN locale (inspirée BiCNN, sans la copier).

Ces modèles servent de comparaison dans le rapport ; ils partagent la même tête de
sortie que le transformer axial (moyenne par ligne/colonne + logit).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..datasets.preprocessing import normalize_batch_torch
from .axial_transformer import GameOutputHeads

__all__ = ["DeepSetsBaseline", "CNNBaseline"]


class DeepSetsBaseline(nn.Module):
    """Deep Sets : phi par case puis agrégation moyenne par ligne / colonne.

    Aucune interaction entre cases au-delà de l'agrégation : c'est un point de
    comparaison « sans attention », qui teste si les interactions globales comptent.
    """

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 2,
        dropout: float = 0.0,
        output_mode: str = "separate",
        normalize_inputs: bool = True,
    ):
        super().__init__()
        self.normalize_inputs = normalize_inputs
        layers = []
        in_dim = 2
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, d_model), nn.GELU(), nn.Dropout(dropout)]
            in_dim = d_model
        self.phi = nn.Sequential(*layers)
        self.heads = GameOutputHeads(d_model, output_mode=output_mode)

    def forward(self, A: torch.Tensor, B: torch.Tensor):
        if self.normalize_inputs:
            A, B = normalize_batch_torch(A, B)
        tokens = self.phi(torch.stack([A, B], dim=-1))
        return self.heads(tokens)


class CNNBaseline(nn.Module):
    """CNN locale 3x3 (inspirée de la BiCNN de la thèse).

    La convolution ne voit qu'un voisinage 3x3 : elle capture mal les comparaisons
    globales nécessaires à la meilleure réponse, ce qui justifie a contrario
    l'attention axiale (argument à développer dans le rapport).
    """

    def __init__(
        self,
        d_model: int = 96,
        n_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
        output_mode: str = "separate",
        normalize_inputs: bool = True,
    ):
        super().__init__()
        self.normalize_inputs = normalize_inputs
        self.embed = nn.Conv2d(2, d_model, kernel_size=1)
        padding = kernel_size // 2
        self.convs = nn.ModuleList(
            nn.Conv2d(d_model, d_model, kernel_size, padding=padding) for _ in range(n_layers)
        )
        self.norms = nn.ModuleList(nn.GroupNorm(1, d_model) for _ in range(n_layers))
        self.dropout = nn.Dropout(dropout)
        self.heads = GameOutputHeads(d_model, output_mode=output_mode)

    def forward(self, A: torch.Tensor, B: torch.Tensor):
        if self.normalize_inputs:
            A, B = normalize_batch_torch(A, B)
        x = torch.stack([A, B], dim=1)  # (B, 2, m, n)
        x = self.embed(x)               # (B, d, m, n)
        for conv, norm in zip(self.convs, self.norms):
            h = F.gelu(norm(conv(x)))
            x = x + self.dropout(h)
        tokens = x.permute(0, 2, 3, 1)  # (B, m, n, d)
        return self.heads(tokens)
