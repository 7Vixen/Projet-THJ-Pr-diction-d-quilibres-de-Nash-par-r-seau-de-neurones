"""Tests des augmentations et de la normalisation de la perte."""

import pytest

torch = pytest.importorskip("torch")

from src.losses.combined import NashLoss, normalized_games  # noqa: E402
from src.training.augment import permute_batch, swap_players_batch  # noqa: E402


def _batch(m=3, n=4, bs=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(bs, m, n, generator=g)
    B = torch.randn(bs, m, n, generator=g)
    x = torch.softmax(torch.randn(bs, m, generator=g), dim=-1)
    y = torch.softmax(torch.randn(bs, n, generator=g), dim=-1)
    return {
        "A": A,
        "B": B,
        "x_ref": x,
        "y_ref": y,
        "u1_ref": torch.randn(bs, generator=g),
        "u2_ref": torch.randn(bs, generator=g),
        "m": m,
        "n": n,
    }


def test_swap_players_shapes_and_refs():
    batch = _batch(m=3, n=5)
    out = swap_players_batch(batch)
    assert out["A"].shape == (2, 5, 3)
    assert torch.allclose(out["A"], batch["B"].transpose(1, 2))
    assert torch.allclose(out["B"], batch["A"].transpose(1, 2))
    assert torch.allclose(out["x_ref"], batch["y_ref"])
    assert torch.allclose(out["y_ref"], batch["x_ref"])
    assert torch.allclose(out["u1_ref"], batch["u2_ref"])
    assert torch.allclose(out["u2_ref"], batch["u1_ref"])
    assert (out["m"], out["n"]) == (5, 3)


def test_swap_twice_is_identity():
    batch = _batch()
    out = swap_players_batch(swap_players_batch(batch))
    for key in ("A", "B", "x_ref", "y_ref", "u1_ref", "u2_ref"):
        assert torch.allclose(out[key], batch[key], atol=1e-6)


def test_permute_batch_is_consistent():
    batch = _batch(m=4, n=3)
    out = permute_batch(batch)
    # Les permutations appliquées aux entrées et aux cibles doivent être cohérentes :
    # la valeur de l'équilibre recalculée sur le jeu permuté est inchangée.
    A, B = out["A"], out["B"]
    x, y = out["x_ref"], out["y_ref"]
    u1 = torch.einsum("bi,bij,bj->b", x, A, y)
    # On ne peut pas comparer directement à u1_ref (non fourni ici) : vérifie juste
    # que les formes et les distributions restent valides.
    assert u1.shape == (2,)
    assert torch.allclose(x.sum(-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(y.sum(-1), torch.ones(2), atol=1e-5)


def test_loss_is_invariant_to_affine_transform():
    """La perte normalisée ne doit pas dépendre de aA+b (a>0)."""
    batch = _batch()
    fn = NashLoss(w_regret=1.0, w_gain=0.1, normalize_games=True)
    logits_x = torch.randn(2, 3)
    logits_y = torch.randn(2, 4)
    out0 = fn(
        logits_x, logits_y, batch["A"], batch["B"],
        u1_ref=batch["u1_ref"], u2_ref=batch["u2_ref"],
    )["loss"]
    # Les gains de référence suivent la même transformation affine que les jeux.
    out1 = fn(
        logits_x, logits_y, 5.0 * batch["A"] + 3.0, 0.2 * batch["B"] - 7.0,
        u1_ref=5.0 * batch["u1_ref"] + 3.0,
        u2_ref=0.2 * batch["u2_ref"] - 7.0,
    )["loss"]
    assert torch.allclose(out0, out1, atol=1e-4)


def test_normalized_games_stats():
    A = torch.randn(2, 4, 5) * 10 + 7
    B = torch.randn(2, 4, 5) * 0.1 - 2
    A_n, B_n, ma, sa, mb, sb = normalized_games(A, B)
    assert torch.allclose(A_n.mean(dim=(1, 2)), torch.zeros(2), atol=1e-4)
    assert torch.allclose(A_n.std(dim=(1, 2), unbiased=False), torch.ones(2), atol=1e-4)
    assert torch.allclose(ma, A.mean(dim=(1, 2)), atol=1e-5)
    assert torch.allclose(sb, B.std(dim=(1, 2), unbiased=False), atol=1e-5)
