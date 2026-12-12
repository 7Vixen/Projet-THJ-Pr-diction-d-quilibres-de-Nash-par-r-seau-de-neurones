"""Baselines non neuronales : stratégies uniformes, aléatoires et meilleure réponse pure.

Elles servent de point de comparaison minimal dans le rapport :
  - uniforme : x = 1/m, y = 1/n ;
  - aléatoire : distributions tirées uniformément sur le simplexe ;
  - meilleure réponse pure : chaque joueur joue une stratégie pure qui maximise
    son gain contre la stratégie uniforme de l'adversaire.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from ..datasets.dataset import EquilibriumDataset
from .metrics import regrets_np

__all__ = ["uniform_strategies", "random_strategies", "pure_best_response", "evaluate_strategy_baselines"]


def uniform_strategies(m: int, n: int):
    return np.full(m, 1.0 / m), np.full(n, 1.0 / n)


def random_strategies(m: int, n: int, rng: np.random.Generator):
    x = rng.random(m)
    y = rng.random(n)
    return x / x.sum(), y / y.sum()


def pure_best_response(A: np.ndarray, B: np.ndarray):
    """Réponse pure à la stratégie uniforme de l'adversaire (un pas d'itération)."""
    m, n = A.shape
    i = int(np.argmax(A @ np.full(n, 1.0 / n)))
    j = int(np.argmax(np.full(m, 1.0 / m) @ B))
    x = np.zeros(m)
    y = np.zeros(n)
    x[i] = 1.0
    y[j] = 1.0
    return x, y


def evaluate_strategy_baselines(
    dataset: EquilibriumDataset, seed: int = 0
) -> Dict[str, dict]:
    """Évalue les baselines naïves sur tout le dataset ; renvoie {méthode: métriques}."""
    rng = np.random.default_rng(seed)
    records = {"uniform": [], "random": [], "pure_best_response": []}
    for idx in range(len(dataset)):
        A, B = dataset.raw_game(idx)
        m, n = A.shape
        x_u, y_u = uniform_strategies(m, n)
        x_r, y_r = random_strategies(m, n, rng)
        x_p, y_p = pure_best_response(A, B)
        for name, (x, y) in (
            ("uniform", (x_u, y_u)),
            ("random", (x_r, y_r)),
            ("pure_best_response", (x_p, y_p)),
        ):
            r1, r2 = regrets_np(A, B, x, y)
            records[name].append(float(r1[0] + r2[0]))

    out = {}
    for name, regrets in records.items():
        arr = np.asarray(regrets, dtype=np.float64)
        out[name] = {
            "n_games": int(arr.size),
            "regret_mean": float(arr.mean()),
            "regret_max": float(arr.max()),
            "success@0.01": float(np.mean(arr <= 0.01)),
            "success@0.05": float(np.mean(arr <= 0.05)),
        }
    return out
