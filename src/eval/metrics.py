"""Métriques vectorisées : regrets, gains, taux de succès, distance entre équilibres.

On compare TOUJOURS par regret et par gains (pas vecteur contre vecteur), car un
jeu peut admettre plusieurs équilibres. La distance aux équilibres de nashpy
n'est qu'un indicateur secondaire.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = [
    "gains_np",
    "regrets_np",
    "regrets_torch",
    "success_rate",
    "map_gain_error",
    "total_variation",
    "distance_to_equilibria",
    "evaluate_predictions",
]


# --------------------------------------------------------------------------- #
# NumPy (évaluation finale)
# --------------------------------------------------------------------------- #
def _prepare(A, B, x, y):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if A.ndim == 2:
        A, B, x, y = A[None], B[None], x[None], y[None]
    return A, B, x, y


def gains_np(A, B, x, y):
    """Gains attendus (u1, u2) par jeu, tableaux de forme (N,)."""
    A, B, x, y = _prepare(A, B, x, y)
    u1 = np.einsum("bij,bi,bj->b", A, x, y)
    u2 = np.einsum("bij,bi,bj->b", B, x, y)
    return u1, u2


def regrets_np(A, B, x, y):
    """Regrets (r1, r2) par jeu, chacun >= 0."""
    A, B, x, y = _prepare(A, B, x, y)
    u1, u2 = gains_np(A, B, x, y)
    br1 = (A @ y[..., None])[..., 0].max(axis=1)
    br2 = np.einsum("bi,bij->bj", x, B).max(axis=1)
    return np.maximum(br1 - u1, 0.0), np.maximum(br2 - u2, 0.0)


def regrets_torch(A, B, x, y):
    """Version torch (validation rapide), retourne (r1, r2) en tenseurs."""
    import torch

    A = A.float()
    B = B.float()
    x = x.float()
    y = y.float()
    u1 = torch.einsum("bi,bij,bj->b", x, A, y)
    u2 = torch.einsum("bi,bij,bj->b", x, B, y)
    br1 = torch.einsum("bij,bj->bi", A, y).max(dim=1).values
    br2 = torch.einsum("bi,bij->bj", x, B).max(dim=1).values
    return (br1 - u1).clamp_min(0.0), (br2 - u2).clamp_min(0.0)


def success_rate(regret_total, eps: float = 0.01) -> float:
    """Proportion de jeux dont le regret total est <= eps (eps-équilibre)."""
    r = np.asarray(regret_total, dtype=np.float64)
    if r.size == 0:
        return float("nan")
    return float(np.mean(r <= eps))


def map_gain_error(u, u_ref, eps: float = 1e-3) -> float:
    """MAPE robuste : moyenne de |u - u_ref| / max(|u_ref|, eps)."""
    u = np.asarray(u, dtype=np.float64)
    u_ref = np.asarray(u_ref, dtype=np.float64)
    denom = np.maximum(np.abs(u_ref), eps)
    return float(np.mean(np.abs(u - u_ref) / denom))


def total_variation(p, q) -> float:
    """Distance de variation totale entre deux distributions."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return float(0.5 * np.abs(p - q).sum())


def distance_to_equilibria(
    x, y, equilibria: Sequence[tuple], metric: str = "tv"
) -> float:
    """Distance minimale (TV ou L2) de (x, y) à une liste d'équilibres candidats."""
    if not equilibria:
        return float("nan")
    best = float("inf")
    for xe, ye in equilibria:
        if metric == "tv":
            d = 0.5 * (
                0.5 * np.abs(np.asarray(x) - np.asarray(xe)).sum()
                + 0.5 * np.abs(np.asarray(y) - np.asarray(ye)).sum()
            )
        else:
            d = float(
                np.linalg.norm(np.asarray(x) - np.asarray(xe))
                + np.linalg.norm(np.asarray(y) - np.asarray(ye))
            )
        best = min(best, d)
    return float(best)


def evaluate_predictions(
    A,
    B,
    x,
    y,
    u1_ref: Optional[np.ndarray] = None,
    u2_ref: Optional[np.ndarray] = None,
    eps_thresholds: Sequence[float] = (0.01, 0.05),
) -> dict:
    """Bilan complet des prédictions sur un ensemble de jeux.

    Retourne un dict de métriques scalaires (prêtes pour un CSV).
    """
    A, B, x, y = _prepare(A, B, x, y)
    r1, r2 = regrets_np(A, B, x, y)
    regret = r1 + r2
    u1, u2 = gains_np(A, B, x, y)

    out = {
        "n_games": int(regret.size),
        "regret1_mean": float(r1.mean()),
        "regret2_mean": float(r2.mean()),
        "regret_mean": float(regret.mean()),
        "regret_max": float(regret.max()),
        "regret_p95": float(np.quantile(regret, 0.95)),
        "nash_conv_mean": float(regret.mean()),
        "u1_mean": float(u1.mean()),
        "u2_mean": float(u2.mean()),
        "support_x_mean": float((x > 1e-8).sum(axis=1).mean()),
        "support_y_mean": float((y > 1e-8).sum(axis=1).mean()),
    }
    for eps in eps_thresholds:
        out[f"success@{eps:g}"] = success_rate(regret, eps)

    if u1_ref is not None and u2_ref is not None:
        u1_ref = np.asarray(u1_ref, dtype=np.float64)
        u2_ref = np.asarray(u2_ref, dtype=np.float64)
        out["mape_u1"] = map_gain_error(u1, u1_ref)
        out["mape_u2"] = map_gain_error(u2, u2_ref)
        out["mae_u1"] = float(np.mean(np.abs(u1 - u1_ref)))
        out["mae_u2"] = float(np.mean(np.abs(u2 - u2_ref)))
    return out
