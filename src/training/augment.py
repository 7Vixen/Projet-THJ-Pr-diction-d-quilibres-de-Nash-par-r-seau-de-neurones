"""Augmentations de batch pour l'entraînement.

L'échange des joueurs est une symétrie mathématique exacte du problème :
    (A, B) -> (B^T, A^T)   et   (x, y) -> (y, x).
Le réseau n'est pas symétrique par construction (modules lignes/colonnes
distincts, canaux [a, b] ordonnés), donc on l'entraîne sur les deux orientations.
C'est une augmentation non redondante (contrairement aux permutations de
lignes/colonnes, auxquelles le modèle est déjà exactement équivariant).

Les permutations lignes/colonnes sont aussi fournies à titre d'utilitaire,
mais elles n'apportent rien à un modèle exactement équivariant.
"""

from __future__ import annotations

from typing import Dict

import torch

__all__ = ["swap_players_batch", "permute_batch"]


def swap_players_batch(batch: Dict) -> Dict:
    """Échange les deux joueurs pour tout le batch (formes (B,m,n) -> (B,n,m)).

    Le batch doit contenir A, B, x_ref, y_ref, u1_ref, u2_ref et éventuellement
    m, n. Le résultat reste un batch valide pour la perte.
    """
    out = dict(batch)
    A = batch["A"]
    B = batch["B"]
    out["A"] = B.transpose(1, 2).contiguous()
    out["B"] = A.transpose(1, 2).contiguous()
    out["x_ref"], out["y_ref"] = batch["y_ref"], batch["x_ref"]
    if "u1_ref" in batch and "u2_ref" in batch:
        out["u1_ref"], out["u2_ref"] = batch["u2_ref"], batch["u1_ref"]
    if "m" in batch and "n" in batch:
        out["m"], out["n"] = batch["n"], batch["m"]
    return out


def permute_batch(batch: Dict, generator: torch.Generator | None = None) -> Dict:
    """Permutations aléatoires (par item) des lignes et colonnes du batch.

    Utilitaire : inutile pour un modèle exactement équivariant, utile pour
    vérifier expérimentalement l'équivariance ou pour des baselines non
    équivariantes (CNN).
    """
    out = dict(batch)
    A = batch["A"]
    B = batch["B"]
    x_ref = batch["x_ref"]
    y_ref = batch["y_ref"]
    bs, m, n = A.shape
    device = A.device
    perm_rows = torch.argsort(torch.rand(bs, m, device=device, generator=generator), dim=1)
    perm_cols = torch.argsort(torch.rand(bs, n, device=device, generator=generator), dim=1)
    row_idx = perm_rows.unsqueeze(-1).expand(-1, -1, n)
    col_idx = perm_cols.unsqueeze(1).expand(-1, m, -1)
    out["A"] = A.gather(1, row_idx).gather(2, col_idx)
    out["B"] = B.gather(1, row_idx).gather(2, col_idx)
    out["x_ref"] = x_ref.gather(1, perm_rows)
    out["y_ref"] = y_ref.gather(1, perm_cols)
    return out
