"""Perte regret + gains (+ entropie optionnelle), sur jeux normalisés.

Pour un batch de jeux (A, B) de forme (b, m, n) et des stratégies x (b, m),
y (b, n) (distributions), on définit, pour chaque jeu :

    u1     = x^T A y
    u2     = x^T B y
    br1    = max_i (A y)_i
    br2    = max_j (x^T B)_j
    regret = (br1 - u1) + (br2 - u2)          >= 0, nul ssi (x, y) est un équilibre

La MSE sur les gains compare (u1, u2) aux gains d'équilibre de référence :

    gain_mse = mean( (u1 - u1*)^2 + (u2 - u2*)^2 )

IMPORTANT — normalisation : le modèle normalise chaque matrice en entrée
(moyenne 0, écart-type 1). Pour que l'objectif soit cohérent et que les familles
de gains très différentes (uniformes ~0.2, normales ~1, entiers ~10) ne se
dominent pas mutuellement, la perte est calculée sur les MÊMES jeux normalisés.
Le regret est invariant à une transformation affine positive, à un facteur
d'échelle près ; l'évaluation finale, elle, se fait sur les gains bruts.

Perte totale (pondérations à documenter dans le rapport) :

    L = w_regret * mean(regret) + w_gain * gain_mse - w_entropy * mean(H(x)+H(y))

Le terme d'entropie (désactivé par défaut) est un bonus qui évite l'effondrement
vers des stratégies pures ; il ne doit être activé qu'après justification empirique.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

__all__ = ["NashLoss", "regret_torch", "normalized_games"]


def normalized_games(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8):
    """Normalise A et B séparément (moyenne 0, écart-type 1). Retourne stats aussi."""
    Af = A.float()
    Bf = B.float()
    mean_a = Af.mean(dim=(1, 2), keepdim=True)
    std_a = Af.std(dim=(1, 2), keepdim=True, unbiased=False)
    mean_b = Bf.mean(dim=(1, 2), keepdim=True)
    std_b = Bf.std(dim=(1, 2), keepdim=True, unbiased=False)
    A_n = (Af - mean_a) / (std_a + eps)
    B_n = (Bf - mean_b) / (std_b + eps)
    return (
        A_n,
        B_n,
        mean_a.squeeze(),
        (std_a + eps).squeeze(),
        mean_b.squeeze(),
        (std_b + eps).squeeze(),
    )


def _regret_components(A: torch.Tensor, B: torch.Tensor, x: torch.Tensor, y: torch.Tensor):
    """Calcule u1, u2 et les regrets par jeu. Tout est ramené en float32."""
    A = A.float()
    B = B.float()
    x = x.float()
    y = y.float()

    u1 = torch.einsum("bi,bij,bj->b", x, A, y)
    u2 = torch.einsum("bi,bij,bj->b", x, B, y)
    br1 = torch.einsum("bij,bj->bi", A, y).max(dim=1).values
    br2 = torch.einsum("bi,bij->bj", x, B).max(dim=1).values
    regret1 = (br1 - u1).clamp_min(0.0)
    regret2 = (br2 - u2).clamp_min(0.0)
    return u1, u2, regret1, regret2


def regret_torch(A: torch.Tensor, B: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Regret total par jeu (b,) sur les gains fournis (bruts ou normalisés)."""
    _, _, r1, r2 = _regret_components(A, B, x, y)
    return r1 + r2


class NashLoss(nn.Module):
    """Perte combinée regret + gains (+ entropie optionnelle)."""

    def __init__(
        self,
        w_regret: float = 1.0,
        w_gain: float = 0.1,
        w_entropy: float = 0.0,
        eps: float = 1e-8,
        normalize_games: bool = True,
    ):
        super().__init__()
        self.w_regret = float(w_regret)
        self.w_gain = float(w_gain)
        self.w_entropy = float(w_entropy)
        self.eps = float(eps)
        self.normalize_games = bool(normalize_games)

    def forward(
        self,
        logits_x: torch.Tensor,
        logits_y: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        u1_ref: Optional[torch.Tensor] = None,
        u2_ref: Optional[torch.Tensor] = None,
        x_ref: Optional[torch.Tensor] = None,
        y_ref: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Retourne un dict avec 'loss' et les composantes (pour le logging).

        `weights` (b,) optionnel : pondération par famille/jeu (ex. majorer les
        jeux difficiles à équilibre mixte). Les moyennes regret/gains sont alors
        pondérées ; les métriques de validation restent non pondérées.
        """
        x = torch.softmax(logits_x.float(), dim=-1)
        y = torch.softmax(logits_y.float(), dim=-1)

        if self.normalize_games:
            A_n, B_n, mean_a, std_a, mean_b, std_b = normalized_games(A, B, self.eps)
        else:
            A_n, B_n = A, B
            mean_a = std_a = mean_b = std_b = None

        u1, u2, regret1, regret2 = _regret_components(A_n, B_n, x, y)
        regret = regret1 + regret2

        if weights is not None:
            w = weights.float().reshape(-1)
            w_sum = w.sum().clamp_min(self.eps)
            loss_regret = (regret * w).sum() / w_sum
        else:
            w = None
            loss_regret = regret.mean()

        zero = torch.zeros((), device=logits_x.device, dtype=torch.float32)
        loss_gain = zero
        if self.w_gain > 0.0 and u1_ref is not None and u2_ref is not None:
            u1r = u1_ref.float()
            u2r = u2_ref.float()
            if self.normalize_games:
                # Même transformation affine que les matrices pour les gains cibles.
                u1r = (u1r - mean_a) / std_a
                u2r = (u2r - mean_b) / std_b
            sq_err = (u1 - u1r) ** 2 + (u2 - u2r) ** 2
            loss_gain = (sq_err * w).sum() / w_sum if w is not None else sq_err.mean()

        loss_entropy = zero
        if self.w_entropy != 0.0:
            hx = -(x * torch.log(x + self.eps)).sum(dim=-1).mean()
            hy = -(y * torch.log(y + self.eps)).sum(dim=-1).mean()
            loss_entropy = hx + hy

        total = (
            self.w_regret * loss_regret
            + self.w_gain * loss_gain
            - self.w_entropy * loss_entropy
        )
        return {
            "loss": total,
            "regret": loss_regret,
            "regret1": regret1.mean(),
            "regret2": regret2.mean(),
            "regret_max": regret.max(),
            "gain_mse": loss_gain.detach(),
            "entropy": loss_entropy.detach(),
            "u1": u1.detach(),
            "u2": u2.detach(),
            "x": x.detach(),
            "y": y.detach(),
        }
