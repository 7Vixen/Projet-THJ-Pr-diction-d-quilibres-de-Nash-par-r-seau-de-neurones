"""Tests de notre Lemke-Howson (NumPy pur, sans bibliothèque de résolution)."""

import numpy as np
import pytest

from src.datasets.generators import CLASSIC_GAMES
from src.lemke_howson import (
    is_equilibrium,
    lemke_howson,
    lemke_howson_multi,
    regret,
    regret_player1,
    regret_player2,
    shift_to_positive,
)


def _check_simplex(v, size):
    assert v.shape == (size,)
    assert np.all(v >= -1e-12), v
    assert abs(v.sum() - 1.0) < 1e-9


@pytest.mark.parametrize("name", list(CLASSIC_GAMES))
def test_classic_games_have_valid_equilibrium(name):
    A, B = CLASSIC_GAMES[name]
    results = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
    assert results, f"aucun équilibre trouvé pour {name}"
    for res in results:
        _check_simplex(res.x, A.shape[0])
        _check_simplex(res.y, A.shape[1])
        assert regret(A, B, res.x, res.y) < 1e-8


def test_prisoners_dilemma_equilibrium_is_defect_defect():
    A, B = CLASSIC_GAMES["prisoners_dilemma"]
    res = lemke_howson(A, B, label=0)
    assert res.success
    assert np.allclose(res.x, [0.0, 1.0], atol=1e-8)
    assert np.allclose(res.y, [0.0, 1.0], atol=1e-8)


def test_matching_pennies_uniform():
    A, B = CLASSIC_GAMES["matching_pennies"]
    res = lemke_howson(A, B, label=0)
    assert res.success
    assert np.allclose(res.x, [0.5, 0.5], atol=1e-9)
    assert np.allclose(res.y, [0.5, 0.5], atol=1e-9)


def test_battle_of_sexes_finds_two_pure_equilibria():
    A, B = CLASSIC_GAMES["battle_of_the_sexes"]
    results = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
    pure = [r for r in results if np.count_nonzero(r.x > 1e-8) == 1]
    assert len(pure) >= 2
    for res in results:
        assert regret(A, B, res.x, res.y) < 1e-8


def test_random_games_equilibria_valid():
    rng = np.random.default_rng(123)
    for trial in range(40):
        m = int(rng.integers(2, 9))
        n = int(rng.integers(2, 9))
        A = rng.normal(size=(m, n))
        B = rng.normal(size=(m, n))
        results = lemke_howson_multi(A, B, rng=np.random.default_rng(trial))
        assert results, f"échec LH sur le jeu {trial} ({m}x{n})"
        for res in results:
            _check_simplex(res.x, m)
            _check_simplex(res.y, n)
            assert regret(A, B, res.x, res.y) < 1e-7


def test_affine_shift_does_not_change_equilibrium():
    A, B = CLASSIC_GAMES["chicken"]
    res0 = lemke_howson(A, B, label=0)
    res1 = lemke_howson(A + 7.0, B * 3.0 + 2.0, label=0)
    assert res0.success and res1.success
    # Le jeu translaté/scalé a le même équilibre (à échelle de gains près).
    assert np.allclose(res0.x, res1.x, atol=1e-7)
    assert np.allclose(res0.y, res1.y, atol=1e-7)


def test_shift_to_positive():
    A = np.array([[-3.0, 0.0], [2.0, -1.0]])
    B = A.copy()
    Ap, Bp, shift = shift_to_positive(A, B)
    assert Ap.min() > 0 and Bp.min() > 0
    assert np.allclose(Ap - A, shift)


def test_regrets_are_nonnegative_and_zero_at_equilibrium():
    A, B = CLASSIC_GAMES["rock_paper_scissors"]
    x = np.full(3, 1.0 / 3.0)
    y = np.full(3, 1.0 / 3.0)
    assert regret_player1(A, B, x, y) < 1e-12
    assert regret_player2(A, B, x, y) < 1e-12
    assert is_equilibrium(A, B, x, y)
    # Stratégie hors équilibre : regret strictement positif.
    # (contre l'uniforme, toute stratégie pure est faiblement optimale à RPS,
    #  donc on prend un profil franchement mauvais.)
    assert regret_player1(A, B, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])) > 1.0


def test_invalid_shapes_raise():
    with pytest.raises(ValueError):
        lemke_howson(np.zeros((2, 3)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        lemke_howson(np.zeros((2, 2)), np.zeros((2, 2)), label=10)


def test_single_strategy_games():
    A = np.array([[1.0, 2.0, 0.0]])
    B = np.array([[0.0, 1.0, 2.0]])
    results = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
    assert results
    assert regret(A, B, results[0].x, results[0].y) < 1e-8
