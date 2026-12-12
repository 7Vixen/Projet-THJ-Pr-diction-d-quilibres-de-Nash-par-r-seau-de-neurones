"""Tests des générateurs et des équilibres analytiques."""

import numpy as np
import pytest

from src.datasets.generators import (
    CLASSIC_GAMES,
    analytic_equilibrium_weighted_mp,
    classic_game,
    random_game,
    weighted_matching_pennies,
    zero_sum_game,
)
from src.lemke_howson import regret


def test_random_game_shapes_and_finiteness():
    rng = np.random.default_rng(0)
    for dist in ("uniform", "normal", "integers", "sparse"):
        A, B = random_game(3, 5, rng, dist)
        assert A.shape == B.shape == (3, 5)
        assert np.all(np.isfinite(A)) and np.all(np.isfinite(B))


def test_zero_sum():
    rng = np.random.default_rng(1)
    A, B = zero_sum_game(4, 4, rng)
    assert np.allclose(A, -B)


def test_weighted_matching_pennies_analytic_equilibrium():
    rng = np.random.default_rng(2)
    for trial in range(10):
        k = 5
        A, B = weighted_matching_pennies(k, rng, ratio=25.0)
        x, y = analytic_equilibrium_weighted_mp(A, B)
        assert x is not None and y is not None
        assert abs(x.sum() - 1) < 1e-12 and abs(y.sum() - 1) < 1e-12
        assert np.all(x > 0) and np.all(y > 0)  # complètement mixte
        assert regret(A, B, x, y) < 1e-9
        # Probabilités ∝ 1/poids : vérifie la formule.
        a = np.diag(A)
        b = 1.0 - np.diag(B)
        assert np.allclose(y, (1 / a) / (1 / a).sum())
        assert np.allclose(x, (1 / b) / (1 / b).sum())


def test_weighted_matching_pennies_has_small_probabilities():
    rng = np.random.default_rng(3)
    A, B = weighted_matching_pennies(8, rng, ratio=50.0)
    x, y = analytic_equilibrium_weighted_mp(A, B)
    # Au moins une stratégie a une probabilité faible (jeu « difficile »).
    assert min(x.min(), y.min()) < 0.02


def test_classic_lookup():
    rng = np.random.default_rng(4)
    sample = classic_game(2, 2, rng)
    assert sample is not None
    A, B, name = sample
    assert (A.shape, B.shape) == ((2, 2), (2, 2))
    assert name in CLASSIC_GAMES
    assert classic_game(4, 2, rng) is None


@pytest.mark.parametrize("name", list(CLASSIC_GAMES))
def test_all_classic_shapes_consistent(name):
    A, B = CLASSIC_GAMES[name]
    assert A.shape == B.shape
    assert np.all(np.isfinite(A)) and np.all(np.isfinite(B))
