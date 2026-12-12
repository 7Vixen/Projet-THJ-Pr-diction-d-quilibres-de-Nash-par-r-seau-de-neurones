"""Tests de la perte regret + gains."""

import pytest

torch = pytest.importorskip("torch")

from src.losses.combined import NashLoss, regret_torch  # noqa: E402


def _rps():
    A = torch.tensor(
        [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=torch.float32
    )
    B = -A
    return A.unsqueeze(0), B.unsqueeze(0)


def test_regret_zero_at_equilibrium():
    A, B = _rps()
    x = torch.full((1, 3), 1.0 / 3.0)
    y = torch.full((1, 3), 1.0 / 3.0)
    assert float(regret_torch(A, B, x, y).max()) < 1e-6


def test_regret_positive_off_equilibrium():
    A, B = _rps()
    x = torch.tensor([[1.0, 0.0, 0.0]])
    y = torch.tensor([[0.0, 1.0, 0.0]])
    assert float(regret_torch(A, B, x, y).max()) > 0.5


def test_loss_is_finite_and_differentiable():
    A, B = _rps()
    logits_x = torch.zeros(1, 3, requires_grad=True)
    logits_y = torch.zeros(1, 3, requires_grad=True)
    u1_ref = torch.tensor([0.0])
    u2_ref = torch.tensor([0.0])
    loss_fn = NashLoss(w_regret=1.0, w_gain=0.1, w_entropy=0.0)
    out = loss_fn(logits_x, logits_y, A, B, u1_ref=u1_ref, u2_ref=u2_ref)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert logits_x.grad is not None and torch.isfinite(logits_x.grad).all()


def test_uniform_prediction_is_exact_equilibrium_for_rps():
    A, B = _rps()
    # logits nuls -> softmax uniforme -> équilibre exact de RPS.
    logits = torch.zeros(1, 3)
    loss_fn = NashLoss(w_regret=1.0, w_gain=0.0)
    out = loss_fn(logits, logits, A, B)
    assert float(out["regret"]) < 1e-6


def test_gain_term_penalizes_wrong_reference():
    A, B = _rps()
    logits = torch.zeros(1, 3)
    # Gains d'équilibre de RPS = 0 ; une référence fausse doit ajouter un coût.
    loss_without = NashLoss(w_regret=0.0, w_gain=1.0)(
        logits, logits, A, B, u1_ref=torch.zeros(1), u2_ref=torch.zeros(1)
    )["loss"]
    loss_with = NashLoss(w_regret=0.0, w_gain=1.0)(
        logits, logits, A, B, u1_ref=torch.ones(1), u2_ref=torch.ones(1)
    )["loss"]
    assert float(loss_without) < 1e-8
    assert float(loss_with) > 0.5


def test_entropy_sign():
    A, B = _rps()
    logits = torch.zeros(1, 3)
    fn = NashLoss(w_regret=0.0, w_gain=0.0, w_entropy=1.0)
    out = fn(logits, logits, A, B)
    # Bonus d'entropie : loss = -entropie < 0 pour une loi uniforme.
    assert float(out["loss"]) < 0


def test_weighted_regret_matches_manual_mean():
    A, B = _rps()
    A2 = A.repeat(2, 1, 1)
    B2 = B.repeat(2, 1, 1)
    # Deux profils très mauvais mais différents.
    logits_x = torch.tensor([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0]])
    logits_y = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    x = torch.softmax(logits_x, -1)
    y = torch.softmax(logits_y, -1)
    r = regret_torch(A2, B2, x, y)
    w = torch.tensor([1.0, 3.0])
    expected = float((r * w).sum() / w.sum())
    fn = NashLoss(w_regret=1.0, w_gain=0.0, normalize_games=False)
    out = fn(logits_x, logits_y, A2, B2, weights=w)
    assert abs(float(out["loss"]) - expected) < 1e-5
