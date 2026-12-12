"""Transformer à attention axiale pour prédire un équilibre de Nash.

Représentation : chaque case (i, j) du jeu est un token de dimension d_model,
initialisé par [a_ij, b_ij] (gains normalisés), plus éventuellement (a_ij - b_ij)/2.

Chaque bloc alterne :
  1. attention multi-têtes le long des LIGNES   (les n tokens d'une ligne),
  2. attention multi-têtes le long des COLONNES (les m tokens d'une colonne),
  3. MLP point par point,
avec connexions résiduelles et LayerNorm en pré-normalisation.

Propriétés garanties par construction :
  - équivariance aux permutations de lignes / colonnes (attention + agrégation) ;
  - aucun encodage de position absolu ;
  - aucune couche dépendant de (m, n) : le même modèle traite toute taille ;
  - tête de sortie partageable entre joueurs (option `output_mode='shared'`) ;
    la symétrie complète (A, B) -> (B^T, A^T) n'est PAS garantie par construction,
    c'est pourquoi l'augmentation « échange des joueurs » est appliquée en
    entraînement (voir src/training/augment.py).

Lecture de sortie « hybride » (readout='hybrid') :
  pour chaque ligne, on agrège ses n tokens par moyenne, MAX et attention pooling,
  on ajoute un contexte global (moyenne de tous les tokens), puis un petit MLP
  produit un logit par stratégie. Le MAX est un biais inductif fort : une meilleure
  réponse est un maximum sur les stratégies. Idem par colonne pour ŷ.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..datasets.preprocessing import normalize_batch_torch

__all__ = [
    "AxialTransformer",
    "count_parameters",
    "AxialBlock",
    "AxialAttention",
    "HybridReadout",
    "GameOutputHeads",
]


class AxialAttention(nn.Module):
    """Attention multi-têtes sur le dernier axe d'un tenseur (N, S, d)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model doit être divisible par n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_tokens, seq_len, _ = x.shape
        qkv = self.qkv(x)  # (N, S, 3d)
        q, k, v = qkv.chunk(3, dim=-1)
        # (N, h, S, d_h)
        q = q.view(n_tokens, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(n_tokens, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(n_tokens, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(n_tokens, seq_len, self.d_model)
        return self.out(attn)


class AxialBlock(nn.Module):
    """Bloc axial : attention lignes -> attention colonnes -> MLP."""

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(round(d_model * mlp_ratio))
        self.ln_row = nn.LayerNorm(d_model)
        self.row_attn = AxialAttention(d_model, n_heads, dropout)
        self.ln_col = nn.LayerNorm(d_model)
        self.col_attn = AxialAttention(d_model, n_heads, dropout)
        self.ln_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor, m: int, n: int) -> torch.Tensor:
        """tokens : (B, m, n, d)."""
        B, mm, nn_, d = tokens.shape
        assert (mm, nn_) == (m, n), "incohérence de taille dans le bloc axial"

        # 1) Attention le long des colonnes pour chaque ligne : (B*m, n, d).
        h = self.ln_row(tokens).reshape(B * m, n, d)
        h = self.row_attn(h).reshape(B, m, n, d)
        tokens = tokens + h

        # 2) Attention le long des lignes pour chaque colonne : (B*n, m, d).
        h = self.ln_col(tokens).permute(0, 2, 1, 3).reshape(B * n, m, d)
        h = self.col_attn(h).reshape(B, n, m, d).permute(0, 2, 1, 3)
        tokens = tokens + h

        # 3) MLP point par point.
        tokens = tokens + self.mlp(self.ln_mlp(tokens))
        return tokens

    def zero_init_residual(self) -> None:
        """Initialise à zéro les projections résiduelles (départ = identité)."""
        nn.init.zeros_(self.row_attn.out.weight)
        nn.init.zeros_(self.row_attn.out.bias)
        nn.init.zeros_(self.col_attn.out.weight)
        nn.init.zeros_(self.col_attn.out.bias)
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)


class HybridReadout(nn.Module):
    """Agrégation moyenne + max + attention pooling + contexte global.

    `axis=2` agrège les colonnes pour produire un logit par LIGNE (x̂) ;
    `axis=1` agrège les lignes pour produire un logit par COLONNE (ŷ).
    Tout est invariant aux permutations sur l'axe agrégé et équivariant sur
    l'autre axe : la propriété d'équivariance est préservée.
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.score = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor, axis: int) -> torch.Tensor:
        if axis == 2:
            mean = tokens.mean(dim=2)
            mx = tokens.max(dim=2).values
            scores = self.score(tokens).squeeze(-1)  # (B, m, n)
            weights = torch.softmax(scores, dim=2)
            pooled = (tokens * weights.unsqueeze(-1)).sum(dim=2)
        elif axis == 1:
            t = tokens.transpose(1, 2)  # (B, n, m, d)
            mean = t.mean(dim=2)
            mx = t.max(dim=2).values
            scores = self.score(t).squeeze(-1)  # (B, n, m)
            weights = torch.softmax(scores, dim=2)
            pooled = (t * weights.unsqueeze(-1)).sum(dim=2)
        else:
            raise ValueError("axis doit valoir 1 ou 2")
        glob = tokens.mean(dim=(1, 2)).unsqueeze(1).expand(-1, mean.shape[1], -1)
        feat = torch.cat([mean, mx, pooled, glob], dim=-1)
        feat = self.dropout(F.gelu(self.proj(self.norm(feat))))
        return self.out(feat).squeeze(-1)


class MeanReadout(nn.Module):
    """Ancienne lecture : moyenne par ligne/colonne + LayerNorm + linéaire."""

    def __init__(self, d_model: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor, axis: int) -> torch.Tensor:
        features = tokens.mean(dim=axis)
        return self.out(self.ln(features)).squeeze(-1)


class GameOutputHeads(nn.Module):
    """Têtes de sortie : une par joueur, ou partagées (mêmes paramètres)."""

    def __init__(
        self,
        d_model: int,
        output_mode: str = "separate",
        readout: str = "hybrid",
        dropout: float = 0.0,
    ):
        super().__init__()
        if output_mode not in ("separate", "shared"):
            raise ValueError("output_mode doit être 'separate' ou 'shared'")
        if readout not in ("hybrid", "mean"):
            raise ValueError("readout doit être 'hybrid' ou 'mean'")
        self.output_mode = output_mode
        self.readout = readout

        def make_readout():
            if readout == "hybrid":
                return HybridReadout(d_model, dropout=dropout)
            return MeanReadout(d_model)

        self.row_readout = make_readout()
        self.col_readout = self.row_readout if output_mode == "shared" else make_readout()

    def forward(self, tokens: torch.Tensor):
        logits_x = self.row_readout(tokens, axis=2)  # (B, m)
        logits_y = self.col_readout(tokens, axis=1)  # (B, n)
        return logits_x, logits_y


class AxialTransformer(nn.Module):
    """Transformer axial complet, indépendant de la taille du jeu."""

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 4,
        n_blocks: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.0,
        output_mode: str = "separate",
        normalize_inputs: bool = True,
        input_channels: int = 2,
        readout: str = "hybrid",
        zero_init_residual: bool = True,
    ):
        super().__init__()
        if input_channels not in (2, 3):
            raise ValueError("input_channels doit valoir 2 ou 3")
        self.d_model = d_model
        self.normalize_inputs = normalize_inputs
        self.input_channels = input_channels
        self.embed = nn.Linear(input_channels, d_model)
        self.blocks = nn.ModuleList(
            AxialBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(n_blocks)
        )
        self.heads = GameOutputHeads(
            d_model, output_mode=output_mode, readout=readout, dropout=dropout
        )
        self.apply(self._init_weights)
        if zero_init_residual:
            for block in self.blocks:
                block.zero_init_residual()

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, A: torch.Tensor, B: torch.Tensor):
        """A, B : (batch, m, n) gains (bruts -> normalisés si demandé).

        Retourne (logits_x (B, m), logits_y (B, n)).
        """
        if A.shape != B.shape:
            raise ValueError(f"A et B doivent avoir la même forme, reçu {A.shape} et {B.shape}")
        if A.ndim != 3:
            raise ValueError("Attendu des tenseurs (batch, m, n)")
        if self.normalize_inputs:
            A, B = normalize_batch_torch(A, B)
        feats = [A, B]
        if self.input_channels >= 3:
            feats.append(0.5 * (A - B))
        tokens = self.embed(torch.stack(feats, dim=-1))  # (B, m, n, d)
        m, n = tokens.shape[1], tokens.shape[2]
        for block in self.blocks:
            tokens = block(tokens, m, n)
        return self.heads(tokens)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
