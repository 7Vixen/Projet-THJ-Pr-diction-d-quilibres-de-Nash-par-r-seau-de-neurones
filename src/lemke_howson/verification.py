"""Vérification d'équilibres : gains, regrets, NashConv. NumPy pur (CPU)."""

from __future__ import annotations

import numpy as np

__all__ = [
    "payoffs",
    "best_response_values",
    "regret_player1",
    "regret_player2",
    "regrets",
    "regret",
    "nash_conv",
    "is_equilibrium",
    "validate_equilibrium",
]


def _as_vectors(A, B, x, y):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if A.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"Formes incohérentes pour A, B : {A.shape}, {B.shape}")
    if x.shape[0] != A.shape[0] or y.shape[0] != A.shape[1]:
        raise ValueError(f"Formes incohérentes pour x, y : {x.shape}, {y.shape}")
    return A, B, x, y


def payoffs(A, B, x, y):
    """Gains attendus (u1, u2) = (x^T A y, x^T B y)."""
    A, B, x, y = _as_vectors(A, B, x, y)
    return float(x @ A @ y), float(x @ B @ y)


def best_response_values(A, B, x, y):
    """Gains de meilleure réponse (br1, br2) = (max_i (A y)_i, max_j (x^T B)_j)."""
    A, B, x, y = _as_vectors(A, B, x, y)
    return float(np.max(A @ y)), float(np.max(x @ B))


def regret_player1(A, B, x, y) -> float:
    """Regret du joueur 1 : max_i (A y)_i - x^T A y  (>= 0)."""
    u1, _ = payoffs(A, B, x, y)
    br1, _ = best_response_values(A, B, x, y)
    return max(br1 - u1, 0.0)


def regret_player2(A, B, x, y) -> float:
    """Regret du joueur 2 : max_j (x^T B)_j - x^T B y  (>= 0)."""
    _, u2 = payoffs(A, B, x, y)
    _, br2 = best_response_values(A, B, x, y)
    return max(br2 - u2, 0.0)


def regrets(A, B, x, y):
    """(regret1, regret2)."""
    u1, u2 = payoffs(A, B, x, y)
    br1, br2 = best_response_values(A, B, x, y)
    return max(br1 - u1, 0.0), max(br2 - u2, 0.0)


def regret(A, B, x, y) -> float:
    """Regret total (somme des deux joueurs). Nul ssi (x, y) est un équilibre de Nash."""
    r1, r2 = regrets(A, B, x, y)
    return r1 + r2


def nash_conv(A, B, x, y) -> float:
    """NashConv = somme des regrets (même définition que `regret`)."""
    return regret(A, B, x, y)


def is_equilibrium(A, B, x, y, tol: float = 1e-8) -> bool:
    """Vrai si (x, y) est une paire de distributions et un équilibre à `tol` près."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.min() < -tol or y.min() < -tol:
        return False
    if abs(x.sum() - 1.0) > 1e-6 or abs(y.sum() - 1.0) > 1e-6:
        return False
    return regret(A, B, x, y) <= tol


def validate_equilibrium(A, B, x, y, tol: float = 1e-6) -> dict:
    """Diagnostic complet (utilisé par le générateur de dataset)."""
    u1, u2 = payoffs(A, B, x, y)
    r1, r2 = regrets(A, B, x, y)
    ok = is_equilibrium(A, B, x, y, tol=tol)
    return {
        "valid": bool(ok),
        "regret1": float(r1),
        "regret2": float(r2),
        "regret": float(r1 + r2),
        "u1": float(u1),
        "u2": float(u2),
    }
