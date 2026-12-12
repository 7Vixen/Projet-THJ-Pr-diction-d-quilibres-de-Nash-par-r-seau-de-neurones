"""Lemke-Howson pour jeux bimatriciels (2 joueurs, somme quelconque).

Implémentation maison, SANS bibliothèque de résolution (exigence du devoir maison).

Principe (voir von Stengel, "Computing equilibria for two-person games") :
  - On rend les gains strictement positifs par translation (les équilibres sont inchangés).
  - Polytope P = { x >= 0 : B^T x <= 1 }      (variables x_i, laxités s_j)
  - Polytope Q = { y >= 0 : A y   <= 1 }      (variables y_j, laxités r_i)
  - Étiquettes : x_i=0 ou r_i=0  ->  étiquette i
                 s_j=0 ou y_j=0  ->  étiquette m+j
  - On part de (x, s) = (0, 1), (y, r) = (0, 1) : toutes les étiquettes présentes une fois.
  - On relâche une étiquette k, puis on alterne les pivots complémentaires jusqu'à ce
    que l'étiquette k réapparaisse : pairage complètement étiqueté -> équilibre de Nash.

Le test de ratio lexicographique (perturbation symbolique du second membre) rend
l'algorithme déterministe et évite les cyclages sur les jeux dégénérés.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["lemke_howson", "lemke_howson_multi", "shift_to_positive", "LHResult"]


class _UnboundedError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Pré-traitement
# --------------------------------------------------------------------------- #
def shift_to_positive(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Translate les gains pour les rendre strictement positifs.

    Ajouter une constante à TOUS les gains d'un joueur ne change pas ses meilleures
    réponses (car la somme des probabilités vaut 1), donc ne change pas les équilibres.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape != B.shape:
        raise ValueError(f"Attendu deux matrices (m, n) de même forme, reçu {A.shape}, {B.shape}")
    min_val = min(float(A.min()), float(B.min()))
    shift = 1.0 - min_val if min_val <= 0.0 else 0.0
    return A + shift, B + shift, shift


# --------------------------------------------------------------------------- #
# Pivot lexicographique
# --------------------------------------------------------------------------- #
def _lex_less(left: Tuple[float, ...], right: Tuple[float, ...], tol: float = 1e-12) -> bool:
    for a, b in zip(left, right):
        if a < b - tol:
            return True
        if a > b + tol:
            return False
    return False


def _pivot(M: np.ndarray, basis: List[int], entering: int, tol: float = 1e-12):
    """Un pivot du système M z = 1. Retourne (nouvelle base, variable sortante)."""
    Bmat = M[:, basis]
    try:
        B_inv = np.linalg.inv(Bmat)
    except np.linalg.LinAlgError as exc:  # base singulière (ne devrait pas arriver)
        raise _UnboundedError("base singulière") from exc

    a = M[:, entering]
    d = B_inv @ a                      # direction de déplacement
    z_B = B_inv @ np.ones(M.shape[0])  # valeurs courantes des variables de base

    candidates = np.flatnonzero(d > tol)
    if candidates.size == 0:
        raise _UnboundedError("rayon non borné : aucune variable sortante")

    # Test de ratio lexicographique : (z_B[p]/d_p, B_inv[p, :]/d_p) minimisé.
    best = int(candidates[0])
    best_key = (z_B[best] / d[best],) + tuple(B_inv[best, :] / d[best])
    for p in candidates[1:]:
        p = int(p)
        key = (z_B[p] / d[p],) + tuple(B_inv[p, :] / d[p])
        if _lex_less(key, best_key):
            best, best_key = p, key

    leaving = basis[best]
    basis[best] = entering
    return basis, leaving


def _values(M: np.ndarray, basis: List[int], n_vars: int) -> np.ndarray:
    z = np.zeros(n_vars, dtype=np.float64)
    if M.shape[0] > 0:
        z[basis] = np.linalg.solve(M[:, basis], np.ones(M.shape[0]))
    z[np.abs(z) < 1e-14] = 0.0
    return z


# --------------------------------------------------------------------------- #
# Résultat
# --------------------------------------------------------------------------- #
class LHResult:
    """Résultat de Lemke-Howson : stratégies + diagnostic."""

    __slots__ = ("x", "y", "label", "iterations", "success", "message")

    def __init__(self, x, y, label, iterations, success=True, message=""):
        self.x = x
        self.y = y
        self.label = label
        self.iterations = iterations
        self.success = success
        self.message = message

    def __repr__(self):
        return (
            f"LHResult(success={self.success}, label={self.label}, "
            f"iter={self.iterations}, message={self.message!r})"
        )


# --------------------------------------------------------------------------- #
# Algorithme
# --------------------------------------------------------------------------- #
def lemke_howson(
    A: np.ndarray,
    B: np.ndarray,
    label: int = 0,
    max_iter: int = 100_000,
) -> LHResult:
    """Calcule UN équilibre de Nash par Lemke-Howson en relâchant l'étiquette `label`.

    Paramètres
    ----------
    A, B : (m, n) gains joueur 1 / joueur 2 (somme quelconque).
    label : étiquette initiale relâchée dans [0, m+n).
    max_iter : garde-fou anti-boucle.

    Retour
    ------
    LHResult avec .x (m,), .y (n,) distributions, ou .success=False.
    """
    Apos, Bpos, _ = shift_to_positive(A, B)
    m, n = Apos.shape
    n_labels = m + n
    if not 0 <= label < n_labels:
        raise ValueError(f"label doit être dans [0, {n_labels}), reçu {label}")

    # Système P : [x ; s] avec B^T x + s = 1 (n équations).
    M_P = np.hstack([Bpos.T, np.eye(n)])
    # Système Q : [r ; y] avec r + A y = 1 (m équations).
    M_Q = np.hstack([np.eye(m), Apos])

    basis_P = list(range(m, m + n))  # laxités s_j de base
    basis_Q = list(range(0, m))      # laxités r_i de base

    # L'étiquette d'une variable EST son indice (x_i <-> i, s_j/y_j <-> m+j).
    # Complémentaire de l'indice v dans P : variable d'indice v dans Q, et inversement.
    if label < m:  # on relâche x_label -> entre dans P
        system, entering = "P", label
    else:          # on relâche y_{label-m} -> entre dans Q
        system, entering = "Q", label

    iterations = 0
    try:
        while iterations < max_iter:
            iterations += 1
            if system == "P":
                basis_P, leaving = _pivot(M_P, basis_P, entering)
            else:
                basis_Q, leaving = _pivot(M_Q, basis_Q, entering)

            if leaving == label:  # l'étiquette relâchée réapparaît -> terminé
                break
            # Sinon on entre la variable complémentaire dans l'autre polytope.
            entering = leaving
            system = "Q" if system == "P" else "P"
        else:
            raise RuntimeError(f"max_iter={max_iter} atteint (cyclage probable)")

        z_P = _values(M_P, basis_P, m + n)
        z_Q = _values(M_Q, basis_Q, m + n)
        x = z_P[:m].copy()
        y = z_Q[m:].copy()
        x = np.clip(x, 0.0, None)
        y = np.clip(y, 0.0, None)
        sx, sy = x.sum(), y.sum()
        if sx <= 1e-12 or sy <= 1e-12:
            raise RuntimeError("solution dégénérée (somme nulle)")
        x /= sx
        y /= sy
        return LHResult(x, y, label, iterations, True, "ok")
    except (RuntimeError, _UnboundedError) as exc:
        return LHResult(None, None, label, iterations, False, str(exc))


def lemke_howson_multi(
    A: np.ndarray,
    B: np.ndarray,
    labels: Optional[Sequence[int]] = None,
    max_iter: int = 100_000,
    dedup_tol: float = 1e-9,
    rng: Optional[np.random.Generator] = None,
    perturbations: int = 3,
) -> List[LHResult]:
    """Relâche plusieurs étiquettes pour récolter plusieurs équilibres (dédupliqués).

    Si un lancement échoue, on retente avec une très légère perturbation aléatoire des
    gains (les équilibres restent alors approchés ; l'appelant doit vérifier le regret).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    m, n = A.shape
    if labels is None:
        labels = range(m + n)

    results: List[LHResult] = []
    seen: List[Tuple[np.ndarray, np.ndarray]] = []

    def _is_new(x, y):
        return all(
            not (np.allclose(x, xx, atol=dedup_tol) and np.allclose(y, yy, atol=dedup_tol))
            for xx, yy in seen
        )

    for label in labels:
        res = lemke_howson(A, B, label=label, max_iter=max_iter)
        if (not res.success or res.x is None) and perturbations > 0 and rng is not None:
            for _ in range(perturbations):
                scale = 1e-6 * max(1.0, float(np.abs(A).max()), float(np.abs(B).max()))
                noisy = lemke_howson(
                    A + rng.normal(0.0, scale, A.shape),
                    B + rng.normal(0.0, scale, B.shape),
                    label=label,
                    max_iter=max_iter,
                )
                if noisy.success:
                    res = noisy
                    break
        if res.success and res.x is not None and _is_new(res.x, res.y):
            seen.append((res.x, res.y))
            results.append(res)
    return results
