"""Comparaison avec nashpy (référence indépendante), si nashpy est installé."""

import numpy as np
import pytest

pytest.importorskip("nashpy")

from src.datasets.generators import CLASSIC_GAMES  # noqa: E402
from src.eval.compare_nashpy import nashpy_available, nashpy_equilibria  # noqa: E402
from src.eval.metrics import distance_to_equilibria, regrets_np  # noqa: E402
from src.lemke_howson import lemke_howson_multi, regret  # noqa: E402

pytestmark = pytest.mark.skipif(not nashpy_available(), reason="nashpy indisponible")


def test_our_equilibria_are_valid_for_nashpy():
    rng = np.random.default_rng(0)
    for trial in range(10):
        m, n = 3, 3
        A = rng.normal(size=(m, n))
        B = rng.normal(size=(m, n))
        ours = lemke_howson_multi(A, B, rng=np.random.default_rng(trial))
        assert ours
        # nashpy trouve au moins un équilibre ; le nôtre doit avoir un regret nul.
        theirs = nashpy_equilibria(A, B)
        assert theirs
        for res in ours:
            assert regret(A, B, res.x, res.y) < 1e-7
            assert np.allclose(res.x.sum(), 1.0) and np.allclose(res.y.sum(), 1.0)


def test_unique_equilibrium_matches_nashpy():
    A, B = CLASSIC_GAMES["matching_pennies"]
    ours = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
    theirs = nashpy_equilibria(A, B)
    assert ours and theirs
    assert distance_to_equilibria(ours[0].x, ours[0].y, theirs) < 1e-6


def test_nashpy_equilibria_have_zero_regret():
    A, B = CLASSIC_GAMES["battle_of_the_sexes"]
    for xe, ye in nashpy_equilibria(A, B):
        r1, r2 = regrets_np(A, B, xe, ye)
        assert r1[0] < 1e-8 and r2[0] < 1e-8
