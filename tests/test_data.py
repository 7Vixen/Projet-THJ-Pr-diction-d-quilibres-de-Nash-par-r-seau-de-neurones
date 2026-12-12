"""Tests du cache, des splits, du batching par taille et de la normalisation."""

from pathlib import Path

import numpy as np

from src.datasets.build import build_cache, derive_seed, expand_sizes
from src.datasets.dataset import EquilibriumDataset, SizeBatchSampler, load_cache
from src.datasets.preprocessing import normalize_game_np, permute_game_np, swap_players_np
from src.lemke_howson import regret

TINY_CFG = {
    "seed": 0,
    "data": {
        "cache_dir": "",  # rempli par le test
        "generation": {
            "base_seed": 11,
            "max_labels": 4,
            "train": [
                {"family": "random_uniform", "sizes": [[2, 2], [3, 3], [4, 4]], "n_games": 4},
                {"family": "matching_pennies", "sizes": [[3, 3]], "n_games": 3,
                 "kwargs": {"ratio": 10.0}},
                {"family": "classic", "sizes": [[2, 2]], "n_games": 2},
            ],
            "val": [
                {"family": "random_normal", "sizes": [[2, 2], [3, 3]], "n_games": 3},
            ],
            "test_unseen": [
                {"family": "random_uniform", "sizes": [[5, 5], [3, 6]], "n_games": 3},
            ],
        },
    },
}


def _build(tmp_path: Path, name: str = "cache"):
    cfg = {**TINY_CFG, "data": {**TINY_CFG["data"], "cache_dir": str(tmp_path / name)}}
    build_cache(cfg, workers=1)
    return cfg["data"]["cache_dir"]


def test_expand_sizes():
    assert expand_sizes([[3, 2], [2, 3], [2, 3]]) == [(2, 3), (3, 2)]
    assert expand_sizes({"square": [2, 4], "extra": [[3, 7]]}) == [
        (2, 2), (3, 3), (3, 7), (4, 4)
    ]


def test_derive_seed_deterministic():
    assert derive_seed(1, "train", "x", 2, 3) == derive_seed(1, "train", "x", 2, 3)
    assert derive_seed(1, "train", "x", 2, 3) != derive_seed(1, "val", "x", 2, 3)


def test_cache_generation_and_labels(tmp_path):
    cache = _build(tmp_path)
    groups = load_cache(cache)
    assert groups
    splits = {g.split for g in groups}
    assert splits == {"train", "val", "test_unseen"}

    for g in groups:
        assert g.A.shape == (len(g), g.m, g.n)
        assert g.B.shape == (len(g), g.m, g.n)
        assert np.allclose(g.x.sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(g.y.sum(axis=1), 1.0, atol=1e-5)
        for k in range(len(g)):
            assert regret(g.A[k], g.B[k], g.x[k], g.y[k]) < 1e-5


def test_no_leakage_between_splits(tmp_path):
    cache = _build(tmp_path)
    groups = load_cache(cache)
    seen = {}
    for g in groups:
        for k in range(len(g)):
            key = (g.A[k].tobytes(), g.B[k].tobytes())
            assert key not in seen or seen[key] == g.split, (
                f"jeu identique présent dans {seen[key]} et {g.split}"
            )
            seen[key] = g.split


def test_cache_reproducible(tmp_path):
    cache = _build(tmp_path, "a")
    groups_a = load_cache(cache)
    cache_b = _build(tmp_path, "b")
    groups_b = load_cache(cache_b)
    assert len(groups_a) == len(groups_b)
    for ga, gb in zip(groups_a, groups_b):
        assert ga.family == gb.family and ga.split == gb.split
        assert np.array_equal(ga.A, gb.A)
        assert np.array_equal(ga.x, gb.x)


def test_size_batch_sampler_single_size_batches(tmp_path):
    cache = _build(tmp_path)
    groups = load_cache(cache, splits=["train"])
    ds = EquilibriumDataset(groups)
    sampler = SizeBatchSampler(ds, attention_budget=2000, max_batch_size=8, shuffle=True, seed=0)
    batches = list(sampler)
    assert batches
    covered = set()
    for batch in batches:
        sizes = {ds.size_of(i) for i in batch}
        assert len(sizes) == 1, "un batch doit contenir une seule taille"
        m, n = sizes.pop()
        assert len(batch) <= sampler.batch_size_for((m, n))
        covered.update(batch)
    assert covered == set(range(len(ds)))
    # Le budget réduit bien la taille du batch pour les grands jeux.
    assert sampler.batch_size_for((2, 2)) >= sampler.batch_size_for((12, 12))


def test_normalization_is_affine_invariant():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 5)).astype(np.float32)
    B = rng.normal(size=(4, 5)).astype(np.float32)
    An, Bn = normalize_game_np(A, B)
    An2, Bn2 = normalize_game_np(3.0 * A + 7.0, 0.1 * B - 2.0)
    assert np.allclose(An, An2, atol=1e-4)
    assert np.allclose(Bn, Bn2, atol=1e-4)


def test_permutation_helpers():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(3, 4))
    pr, pc = [2, 0, 1], [1, 3, 0, 2]
    Ap, Bp, pr_out, pc_out = permute_game_np(A, B, pr, pc)
    assert np.array_equal(Ap, A[np.ix_(pr, pc)])
    A2, B2 = swap_players_np(A, B)
    assert A2.shape == (4, 3) and np.array_equal(A2, B.T)
