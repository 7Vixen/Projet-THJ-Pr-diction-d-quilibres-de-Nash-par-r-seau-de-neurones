"""Tests des métriques d'évaluation (NumPy)."""

import numpy as np

from src.datasets.generators import CLASSIC_GAMES
from src.eval.metrics import (
    distance_to_equilibria,
    evaluate_predictions,
    gains_np,
    map_gain_error,
    regrets_np,
    success_rate,
)


def test_regret_zero_at_equilibrium():
    A, B = CLASSIC_GAMES["rock_paper_scissors"]
    x = np.full(3, 1 / 3)
    y = np.full(3, 1 / 3)
    r1, r2 = regrets_np(A, B, x, y)
    assert r1[0] < 1e-10 and r2[0] < 1e-10


def test_batched_metrics_shapes():
    rng = np.random.default_rng(0)
    N, m, n = 5, 3, 4
    A = rng.normal(size=(N, m, n))
    B = rng.normal(size=(N, m, n))
    x = rng.random((N, m))
    x /= x.sum(1, keepdims=True)
    y = rng.random((N, n))
    y /= y.sum(1, keepdims=True)
    r1, r2 = regrets_np(A, B, x, y)
    u1, u2 = gains_np(A, B, x, y)
    assert r1.shape == r2.shape == u1.shape == u2.shape == (N,)
    assert np.all(r1 >= 0) and np.all(r2 >= 0)


def test_success_rate_and_mape():
    assert success_rate(np.array([0.0, 0.005, 0.02, 1.0]), 0.01) == 0.5
    assert map_gain_error(np.array([1.0]), np.array([1.0])) == 0.0
    assert abs(map_gain_error(np.array([1.1]), np.array([1.0])) - 0.1) < 1e-9


def test_evaluate_predictions_keys():
    A, B = CLASSIC_GAMES["matching_pennies"]
    x = np.array([0.5, 0.5])
    y = np.array([0.5, 0.5])
    out = evaluate_predictions(A, B, x, y, u1_ref=np.array([0.0]), u2_ref=np.array([0.0]))
    assert out["n_games"] == 1
    assert out["regret_mean"] < 1e-10
    assert out["success@0.01"] == 1.0
    assert "mape_u1" in out


def test_distance_to_equilibria():
    x = np.array([1.0, 0.0])
    y = np.array([0.0, 1.0])
    eqs = [(np.array([0.0, 1.0]), np.array([1.0, 0.0])), (x, y)]
    assert distance_to_equilibria(x, y, eqs) < 1e-12
    assert distance_to_equilibria(x, y, []) != distance_to_equilibria(x, y, [])
