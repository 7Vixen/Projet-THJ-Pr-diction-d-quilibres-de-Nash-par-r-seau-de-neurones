"""Comparaison avec nashpy — RÉFÉRENCE INDÉPENDANTE uniquement.

nashpy ne sert JAMAIS à fabriquer les étiquettes d'entraînement (celles-ci viennent
de notre Lemke-Howson). Ici on s'en sert pour :
  - vérifier que nos équilibres sont valides ;
  - comparer les prédictions par regret / gains (pas vecteur contre vecteur) ;
  - mesurer les temps de calcul.

Limites assumées de nashpy (important pour le rapport) :
  - `lemke_howson_enumeration` devient très lent et numériquement instable
    (débordement du tableau) au-delà de ~14 stratégies au total (rupture franche
    constatée sur 17x17) ; il produit aussi parfois des vecteurs corrompus sur
    certains jeux rectangulaires ;
  - `support_enumeration` est exponentielle (2^(m+n)).
On borne donc la référence nashpy à `max_lemke_howson_size` (m+n <= 12, jusqu'à
6x6) — et `max_support_enumeration_size` (m+n <= 8). Pour les jeux à somme nulle de
grande taille, on utilise la programmation linéaire (`Game.linear_program`), exacte
et robuste. Toutes les sorties sont vérifiées par le regret avant d'être retenues.
Les jeux hors de ces limites sont signalés comme « non comparés ».
La borne est configurable (`--nashpy-max-size`) si l'on accepte un temps plus long.
"""

from __future__ import annotations

import time
import warnings
from typing import List, Optional, Tuple

import numpy as np

__all__ = [
    "nashpy_available",
    "nashpy_equilibria",
    "comparable_with_nashpy",
    "is_nashpy_equilibrium",
    "timed_nashpy",
]

MAX_LH_SIZE = 12            # m + n <= 12 (jusqu'à 6x6) par défaut
MAX_SUPPORT_SIZE = 12       # m + n <= 12 : support enumeration exhaustive (fiable)


def nashpy_available() -> bool:
    try:
        import nashpy  # noqa: F401

        return True
    except Exception:
        return False


def _make_game(A: np.ndarray, B: np.ndarray):
    """Construit un objet Game récent (nashpy >= 0.0.42) ; None sinon."""
    try:
        import nashpy as nash

        if hasattr(nash, "Game"):
            return nash.Game(A, B)
    except Exception:
        return None
    return None


def _is_valid_profile(A, B, x, y, tol: float = 1e-6) -> bool:
    """Filtre les sorties nashpy invalides (NaN, hors simplexe, regret > tol).

    Le regret est une définition mathématique (pas celle de notre solveur) :
    l'utiliser pour valider la référence nashpy est donc légitime. Cela élimine
    notamment les sorties corrompues de nashpy sur certains jeux rectangulaires.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    # nashpy peut renvoyer des vecteurs de mauvaise longueur sur jeux corrompus.
    if x.size != A.shape[0] or y.size != A.shape[1]:
        return False
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return False
    if x.min() < -tol or y.min() < -tol:
        return False
    if abs(x.sum() - 1.0) > 1e-5 or abs(y.sum() - 1.0) > 1e-5:
        return False
    from .metrics import regrets_np

    r1, r2 = regrets_np(A, B, x, y)
    return float(r1[0] + r2[0]) <= tol


def _dedup(A, B, equilibria, tol: float = 1e-9):
    unique: List[Tuple[np.ndarray, np.ndarray]] = []
    for x, y in equilibria:
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if not _is_valid_profile(A, B, x, y):
            continue
        if not any(
            np.allclose(x, ux, atol=tol) and np.allclose(y, uy, atol=tol)
            for ux, uy in unique
        ):
            unique.append((x, y))
    return unique


def _is_zero_sum(A: np.ndarray, B: np.ndarray, atol: float = 1e-8) -> bool:
    return A.shape == B.shape and bool(np.allclose(A, -B, atol=atol))


def comparable_with_nashpy(
    A: np.ndarray,
    B: np.ndarray,
    max_lemke_howson_size: int = MAX_LH_SIZE,
) -> bool:
    """Vrai si nashpy peut fournir une référence fiable et rapide sur ce jeu."""
    m, n = A.shape
    return (m + n <= max_lemke_howson_size) or _is_zero_sum(A, B)


def nashpy_equilibria(
    A: np.ndarray,
    B: np.ndarray,
    max_support_enumeration_size: int = MAX_SUPPORT_SIZE,
    max_lemke_howson_size: int = MAX_LH_SIZE,
    seed: Optional[int] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Liste d'équilibres VALIDES trouvés par nashpy (référence indépendante).

    - m+n <= max_lemke_howson_size : Lemke-Howson (toutes étiquettes).
    - jeu à somme nulle (toute taille) : programmation linéaire.
    - m+n <= max_support_enumeration_size : ajout de support_enumeration.
    - sorties invalides (NaN, hors simplexe, regret > 1e-6) filtrées ;
    - sinon : [] (jeu non comparé ; voir `comparable_with_nashpy`).
    """
    try:
        import nashpy as nash  # noqa: F401
    except Exception:
        return []

    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if not comparable_with_nashpy(A, B, max_lemke_howson_size):
        return []

    with warnings.catch_warnings():
        # nashpy émet des RuntimeWarning (division par zéro, débordements) sur des
        # jeux dégénérés/rectangulaires ; les sorties sont filtrées ensuite.
        warnings.simplefilter("ignore", RuntimeWarning)
        found = _nashpy_equilibria_impl(
            A, B, nash, max_support_enumeration_size, max_lemke_howson_size
        )
    return _dedup(A, B, found)


def _nashpy_equilibria_impl(A, B, nash, max_support_enumeration_size, max_lemke_howson_size):
    m, n = A.shape
    game = _make_game(A, B)
    found: List[Tuple[np.ndarray, np.ndarray]] = []

    # 1) Jeu à somme nulle : programmation linéaire exacte, robuste en toute taille.
    if _is_zero_sum(A, B):
        try:
            if game is not None and hasattr(game, "linear_program"):
                x, y = game.linear_program()
            else:
                x, y = nash.linear_program(A, B)
            found.append((np.asarray(x, float).reshape(-1), np.asarray(y, float).reshape(-1)))
        except Exception:
            pass

    # 2) Support enumeration : exhaustive et fiable (0.25 s max pour 6x6).
    # On la tente AVANT Lemke-Howson, dont l'énumération peut boucler sur des
    # jeux dégénérés (constaté empiriquement).
    if m + n <= max_support_enumeration_size:
        try:
            if game is not None and hasattr(game, "support_enumeration"):
                iterator = game.support_enumeration()
            else:
                iterator = nash.support_enumeration(A, B)
            for x, y in iterator:
                found.append((np.asarray(x, float), np.asarray(y, float)))
        except Exception:
            pass

    # 3) Lemke-Howson en secours seulement (quelques étiquettes, pas l'énumération).
    if not found and m + n <= max_lemke_howson_size:
        for label in range(min(3, m + n)):
            try:
                if game is not None:
                    x, y = game.lemke_howson(initial_dropped_label=label)
                else:
                    x, y = nash.lemke_howson(A, B, initial_dropped_label=label)
                found.append((np.asarray(x, float), np.asarray(y, float)))
            except Exception:
                continue

    return found


def is_nashpy_equilibrium(A, B, x, y, tol: float = 1e-6) -> bool:
    """Vérifie la validité via support_enumeration (petites tailles seulement)."""
    try:
        import nashpy  # noqa: F401
    except Exception:
        return False
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.shape[0] + A.shape[1] > MAX_SUPPORT_SIZE:
        return False
    try:
        game = _make_game(A, B)
        if game is not None and hasattr(game, "support_enumeration"):
            iterator = game.support_enumeration()
        else:
            import nashpy as nash

            iterator = nash.support_enumeration(A, B)
        for xeq, yeq in iterator:
            if np.allclose(x, xeq, atol=1e-5) and np.allclose(y, yeq, atol=1e-5):
                return True
    except Exception:
        return False
    return False


def timed_nashpy(
    A,
    B,
    max_support_enumeration_size: int = MAX_SUPPORT_SIZE,
    max_lemke_howson_size: int = MAX_LH_SIZE,
    repeats: int = 1,
):
    """Chronomètre nashpy et retourne (équilibres, secondes moyen)."""
    if not nashpy_available():
        return [], float("nan")
    durations = []
    equilibria = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        equilibria = nashpy_equilibria(
            A,
            B,
            max_support_enumeration_size=max_support_enumeration_size,
            max_lemke_howson_size=max_lemke_howson_size,
        )
        durations.append(time.perf_counter() - t0)
    return equilibria, float(np.mean(durations))
