"""Normalisation des gains (invariance affine) et augmentation des données.

Rappels du sujet :
  - aA + b (a > 0) ne change pas l'équilibre  ->  standardiser chaque matrice ;
  - permuter lignes/colonnes permute l'équilibre  ->  augmentation gratuite ;
  - échanger les joueurs (A, B) -> (B^T, A^T) échange x et y.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "normalize_game_np",
    "normalize_batch_torch",
    "permute_game_np",
    "swap_players_np",
]


def normalize_game_np(A: np.ndarray, B: np.ndarray, eps: float = 1e-8):
    """Standardise A et B séparément (moyenne 0, écart-type 1).

    Invariant à toute transformation affine aA + b (a > 0) et indépendant de la
    taille (statistiques globales = invariantes aux permutations de lignes/colonnes).
    """
    A = np.asarray(A, dtype=np.float32)
    B = np.asarray(B, dtype=np.float32)
    A_n = (A - A.mean()) / (A.std() + eps)
    B_n = (B - B.mean()) / (B.std() + eps)
    return A_n.astype(np.float32), B_n.astype(np.float32)


def normalize_batch_torch(A, B, eps: float = 1e-8):
    """Version PyTorch : A, B de forme (batch, m, n). Utilisable sous autocast.

    On calcule en float32 pour la stabilité, puis on revient au dtype d'entrée.
    """
    import torch

    dtype = A.dtype
    Af = A.float()
    Bf = B.float()
    mean_a = Af.mean(dim=(1, 2), keepdim=True)
    std_a = Af.std(dim=(1, 2), keepdim=True, unbiased=False)
    mean_b = Bf.mean(dim=(1, 2), keepdim=True)
    std_b = Bf.std(dim=(1, 2), keepdim=True, unbiased=False)
    An = (Af - mean_a) / (std_a + eps)
    Bn = (Bf - mean_b) / (std_b + eps)
    return An.to(dtype), Bn.to(dtype)


def permute_game_np(A: np.ndarray, B: np.ndarray, perm_rows=None, perm_cols=None):
    """Augmentation : permute les stratégies (lignes puis colonnes).

    Retourne (A', B', perm_rows, perm_cols) ; l'équilibre permuté s'obtient en
    appliquant les mêmes permutations à x et y.
    """
    m, n = A.shape
    pr = np.arange(m) if perm_rows is None else np.asarray(perm_rows)
    pc = np.arange(n) if perm_cols is None else np.asarray(perm_cols)
    return A[np.ix_(pr, pc)], B[np.ix_(pr, pc)], pr, pc


def swap_players_np(A: np.ndarray, B: np.ndarray):
    """Échange des joueurs : renvoie (B^T, A^T) et les stratégies échangées."""
    return B.T.copy(), A.T.copy()
