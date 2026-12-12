"""Tests du modèle : tailles variables, distributions, équivariance, invariance affine."""

import pytest

torch = pytest.importorskip("torch")

from src.models import AxialTransformer, CNNBaseline, DeepSetsBaseline, build_model  # noqa: E402


def _small_axial():
    torch.manual_seed(0)
    return AxialTransformer(d_model=16, n_heads=2, n_blocks=1, dropout=0.0).eval()


@pytest.mark.parametrize("m,n", [(2, 2), (3, 7), (7, 3), (12, 12), (25, 25), (64, 64)])
def test_variable_sizes(m, n):
    model = _small_axial()
    A = torch.randn(2, m, n)
    B = torch.randn(2, m, n)
    with torch.no_grad():
        lx, ly = model(A, B)
    assert lx.shape == (2, m)
    assert ly.shape == (2, n)
    px = torch.softmax(lx, dim=-1)
    py = torch.softmax(ly, dim=-1)
    assert torch.all(px >= 0) and torch.all(py >= 0)
    assert torch.allclose(px.sum(-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(py.sum(-1), torch.ones(2), atol=1e-5)


def test_permutation_equivariance_rows():
    model = _small_axial()
    m, n = 5, 6
    A = torch.randn(1, m, n)
    B = torch.randn(1, m, n)
    perm = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        lx, ly = model(A, B)
        lx_perm, ly_perm = model(A[:, perm], B[:, perm])
    assert torch.allclose(lx_perm, lx[:, perm], atol=1e-5)
    assert torch.allclose(ly_perm, ly, atol=1e-5)


def test_permutation_equivariance_cols():
    model = _small_axial()
    m, n = 6, 5
    A = torch.randn(1, m, n)
    B = torch.randn(1, m, n)
    perm = torch.tensor([4, 2, 0, 3, 1])
    with torch.no_grad():
        lx, ly = model(A, B)
        lx_perm, ly_perm = model(A[:, :, perm], B[:, :, perm])
    assert torch.allclose(lx_perm, lx, atol=1e-5)
    assert torch.allclose(ly_perm, ly[:, perm], atol=1e-5)


def test_affine_invariance_from_internal_normalization():
    model = _small_axial()
    A = torch.randn(2, 4, 5)
    B = torch.randn(2, 4, 5)
    with torch.no_grad():
        lx0, ly0 = model(A, B)
        lx1, ly1 = model(2.5 * A + 3.0, 0.5 * B - 7.0)
    assert torch.allclose(lx0, lx1, atol=1e-4)
    assert torch.allclose(ly0, ly1, atol=1e-4)


def test_output_modes_and_factory():
    for name in ("axial", "deepsets", "cnn"):
        model = build_model(
            {"name": name, "d_model": 16, "dropout": 0.0, "output_mode": "separate",
             **({"n_heads": 2, "n_blocks": 1} if name == "axial" else {}),
             **({"n_layers": 1} if name in ("deepsets", "cnn") else {})}
        ).eval()
        A = torch.randn(2, 3, 4)
        B = torch.randn(2, 3, 4)
        with torch.no_grad():
            lx, ly = model(A, B)
        assert lx.shape == (2, 3) and ly.shape == (2, 4)
        assert model.n_parameters > 0


def test_baselines_forward():
    A = torch.randn(1, 4, 3)
    B = torch.randn(1, 4, 3)
    for model in (DeepSetsBaseline(d_model=8), CNNBaseline(d_model=8, n_layers=2)):
        model.eval()
        with torch.no_grad():
            lx, ly = model(A, B)
        assert lx.shape == (1, 4) and ly.shape == (1, 3)


def test_hybrid_readout_and_input_channels_options():
    for readout in ("hybrid", "mean"):
        for channels in (2, 3):
            model = AxialTransformer(
                d_model=16, n_heads=2, n_blocks=1,
                input_channels=channels, readout=readout, dropout=0.0,
            ).eval()
            A = torch.randn(2, 5, 7)
            B = torch.randn(2, 5, 7)
            with torch.no_grad():
                lx, ly = model(A, B)
            assert lx.shape == (2, 5) and ly.shape == (2, 7)
