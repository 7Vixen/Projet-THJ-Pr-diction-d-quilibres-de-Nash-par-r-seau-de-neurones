"""Générateurs de jeux bimatriciels.

Trois sources (cf. CLAUDE.md) :
1. jeux aléatoires de distributions variées ;
2. familles connues : jeux classiques 2x2, matching pennies pondéré (équilibre
   analytique connu), jeux à somme nulle ;
3. jeux « difficiles » à équilibre réellement mixte, inspirés de Fearnley, Igwe &
   Savani : la famille `weighted_matching_pennies` a un équilibre complètement
   mixte UNIQUE dont les probabilités peuvent être rendues arbitrairement petites,
   ce qui piège les heuristiques de meilleure réponse.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

__all__ = [
    "random_game",
    "zero_sum_game",
    "weighted_matching_pennies",
    "analytic_equilibrium_weighted_mp",
    "generalized_matching_pennies",
    "classic_game",
    "CLASSIC_GAMES",
    "generate_game",
]


# --------------------------------------------------------------------------- #
# 1) Jeux aléatoires
# --------------------------------------------------------------------------- #
RANDOM_FAMILIES = (
    "random_uniform",
    "random_normal",
    "random_integers",
    "random_sparse",
    "zero_sum_uniform",
)


def random_game(
    m: int,
    n: int,
    rng: np.random.Generator,
    dist: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """Deux matrices de gains (m, n) tirées selon `dist`.

    Distributions : uniform, normal, integers, sparse, zero_sum.
    """
    if dist == "uniform":
        A = rng.random((m, n))
        B = rng.random((m, n))
    elif dist == "normal":
        A = rng.normal(size=(m, n))
        B = rng.normal(size=(m, n))
    elif dist == "integers":
        A = rng.integers(-5, 6, size=(m, n)).astype(np.float64)
        B = rng.integers(-5, 6, size=(m, n)).astype(np.float64)
    elif dist == "sparse":
        A = (rng.random((m, n)) < 0.2) * rng.normal(size=(m, n))
        B = (rng.random((m, n)) < 0.2) * rng.normal(size=(m, n))
    else:
        raise ValueError(f"Distribution aléatoire inconnue : {dist}")
    return A, B


def zero_sum_game(
    m: int, n: int, rng: np.random.Generator, dist: str = "uniform"
) -> Tuple[np.ndarray, np.ndarray]:
    """Jeu à somme nulle : B = -A (équilibre souvent mixte, bon cas difficile)."""
    if dist == "normal":
        A = rng.normal(size=(m, n))
    elif dist == "integers":
        A = rng.integers(-3, 4, size=(m, n)).astype(np.float64)
    else:
        A = rng.random((m, n))
    return A, -A


# --------------------------------------------------------------------------- #
# 2) Familles à équilibre analytique connu
# --------------------------------------------------------------------------- #
def weighted_matching_pennies(
    k: int,
    rng: np.random.Generator,
    ratio: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Matching pennies pondéré k x k, équilibre complètement mixte et unique.

    A = diag(a), B = J - diag(b), avec a_i, b_i log-uniformes dans [1, ratio].
    Alors l'unique équilibre est x_i ∝ 1/b_i et y_i ∝ 1/a_i.
    Plus `ratio` est grand, plus certaines probabilités sont petites (jeu difficile).
    """
    if k < 2:
        raise ValueError("k >= 2 requis pour un jeu réellement mixte")
    a = np.exp(rng.uniform(0.0, np.log(ratio), size=k))
    b = np.exp(rng.uniform(0.0, np.log(ratio), size=k))
    A = np.diag(a)
    B = np.ones((k, k)) - np.diag(b)
    return A, B


def analytic_equilibrium_weighted_mp(
    A: np.ndarray, B: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Équilibre analytique de weighted_matching_pennies (None si non reconnu)."""
    k = A.shape[0]
    if A.shape != (k, k):
        return None
    diag_a = np.diag(A)
    if not np.allclose(A, np.diag(diag_a)):
        return None
    # Toutes les entrées hors diagonale de B doivent valoir 1.
    mask = ~np.eye(k, dtype=bool)
    if not np.allclose(B[mask], 1.0):
        return None
    diag_b = 1.0 - np.diag(B)
    if np.any(diag_a <= 0) or np.any(diag_b <= 0):
        return None
    inv_a = 1.0 / diag_a
    inv_b = 1.0 / diag_b
    y = inv_a / inv_a.sum()
    x = inv_b / inv_b.sum()
    return x, y


def generalized_matching_pennies(k: int) -> Tuple[np.ndarray, np.ndarray]:
    """A = I_k, B = J_k - I_k : unique équilibre uniforme (1/k, 1/k)."""
    A = np.eye(k)
    B = np.ones((k, k)) - np.eye(k)
    return A, B


# --------------------------------------------------------------------------- #
# Jeux classiques 2x2 (et RPS 3x3)
# --------------------------------------------------------------------------- #
CLASSIC_GAMES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    # Dilemme du prisonnier : (D, D) unique équilibre.
    "prisoners_dilemma": (
        np.array([[3.0, 0.0], [5.0, 1.0]]),
        np.array([[3.0, 5.0], [0.0, 1.0]]),
    ),
    # Matching pennies : unique équilibre mixte uniforme.
    "matching_pennies": (
        np.array([[1.0, -1.0], [-1.0, 1.0]]),
        np.array([[-1.0, 1.0], [1.0, -1.0]]),
    ),
    # Bataille des sexes : deux équilibres purs + un mixte.
    "battle_of_the_sexes": (
        np.array([[3.0, 0.0], [0.0, 2.0]]),
        np.array([[2.0, 0.0], [0.0, 3.0]]),
    ),
    # Chicken / faucon-colombe : deux purs + un mixte.
    "chicken": (
        np.array([[3.0, 2.0], [4.0, 1.0]]),
        np.array([[3.0, 4.0], [2.0, 1.0]]),
    ),
    # Chasse au cerf : deux purs (risque).
    "stag_hunt": (
        np.array([[4.0, 0.0], [3.0, 3.0]]),
        np.array([[4.0, 3.0], [0.0, 3.0]]),
    ),
    # Pierre-feuille-ciseaux 3x3, somme nulle, unique équilibre uniforme.
    "rock_paper_scissors": (
        np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]),
        np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]]),
    ),
}


def classic_game(
    m: int, n: int, rng: np.random.Generator
) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Tire un jeu classique de forme (m, n). None si aucun ne correspond."""
    names = [
        name
        for name, (A, B) in CLASSIC_GAMES.items()
        if A.shape == (m, n) and B.shape == (m, n)
    ]
    if not names:
        return None
    name = names[int(rng.integers(len(names)))]
    A, B = CLASSIC_GAMES[name]
    return A.copy(), B.copy(), name


# --------------------------------------------------------------------------- #
# Dispatch unifié (utilisé par le générateur de cache)
# --------------------------------------------------------------------------- #
def generate_game(
    family: str,
    m: int,
    n: int,
    rng: np.random.Generator,
    kwargs: Optional[dict] = None,
):
    """Retourne (A, B, analytic_label | None, info).

    `analytic_label` vaut (x, y) quand l'équilibre est connu analytiquement.
    """
    kwargs = dict(kwargs or {})
    family = str(family)

    if family == "random_uniform":
        A, B = random_game(m, n, rng, "uniform")
        return A, B, None, {}
    if family == "random_normal":
        A, B = random_game(m, n, rng, "normal")
        return A, B, None, {}
    if family == "random_integers":
        A, B = random_game(m, n, rng, "integers")
        return A, B, None, {}
    if family == "random_sparse":
        A, B = random_game(m, n, rng, "sparse")
        return A, B, None, {}
    if family in ("zero_sum_uniform", "zero_sum"):
        A, B = zero_sum_game(m, n, rng, kwargs.get("dist", "uniform"))
        return A, B, None, {}
    if family in ("matching_pennies", "weighted_matching_pennies", "hard_mixed"):
        if m != n:
            raise ValueError("matching_pennies exige m == n")
        ratio = float(kwargs.get("ratio", 20.0))
        A, B = weighted_matching_pennies(m, rng, ratio=ratio)
        label = analytic_equilibrium_weighted_mp(A, B)
        return A, B, label, {"ratio": ratio}
    if family == "classic":
        sampled = classic_game(m, n, rng)
        if sampled is None:
            raise ValueError(f"Aucun jeu classique de taille {m}x{n}")
        A, B, name = sampled
        return A, B, None, {"name": name}

    raise ValueError(f"Famille inconnue : {family}")
