"""Prédictions et bilan par jeu : regret, gains, succès, comparaison nashpy."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..datasets.dataset import EquilibriumDataset, SizeBatchSampler, collate_games
from ..utils import cuda_synchronize
from .metrics import gains_np, regrets_np

__all__ = [
    "predict_dataset",
    "per_game_table",
    "aggregate_results",
    "nashpy_comparison",
    "benchmark_solvers",
]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def predict_dataset(
    model,
    dataset: EquilibriumDataset,
    device,
    attention_budget: int = 200_000,
    max_batch_size: int = 128,
    max_games: Optional[int] = None,
    warmup_batches: int = 2,
) -> Dict[str, object]:
    """Prédit (x̂, ŷ) pour chaque jeu de `dataset`.

    Retourne {"x": dict index->vecteur, "y": dict, "indices": [...],
              "inference_seconds": float, "n_games": int}.
    """
    import torch

    model.eval()
    sampler = SizeBatchSampler(
        dataset,
        attention_budget=attention_budget,
        max_batch_size=max_batch_size,
        shuffle=False,
        seed=0,
    )
    chunks = list(sampler)
    if max_games is not None and max_games < len(dataset):
        # Sous-échantillon stratifié par taille (dans l'ordre, nombre max par taille).
        kept: List[List[int]] = []
        count = 0
        for chunk in chunks:
            if count >= max_games:
                break
            take = chunk[: max(1, max_games - count)]
            kept.append(list(take))
            count += len(take)
        chunks = kept

    xs: Dict[int, np.ndarray] = {}
    ys: Dict[int, np.ndarray] = {}
    n_games = 0

    # Chauffe (compile les kernels, évite un premier batch lent dans le chrono).
    with torch.no_grad():
        for chunk in chunks[:warmup_batches]:
            batch = collate_games([dataset[i] for i in chunk])
            A = batch["A"].to(device)
            B = batch["B"].to(device)
            model(A, B)
    cuda_synchronize(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        for chunk in chunks:
            batch = collate_games([dataset[i] for i in chunk])
            A = batch["A"].to(device)
            B = batch["B"].to(device)
            logits_x, logits_y = model(A, B)
            px = torch.softmax(logits_x.float(), dim=-1).cpu().numpy()
            py = torch.softmax(logits_y.float(), dim=-1).cpu().numpy()
            for row, idx in enumerate(chunk):
                xs[int(idx)] = px[row]
                ys[int(idx)] = py[row]
            n_games += len(chunk)
    cuda_synchronize(device)
    inference_seconds = time.perf_counter() - t0

    return {
        "x": xs,
        "y": ys,
        "indices": sorted(xs.keys()),
        "n_games": n_games,
        "inference_seconds": inference_seconds,
    }


def per_game_table(dataset: EquilibriumDataset, predictions: Dict[str, object]):
    """Construit un DataFrame pandas : une ligne par jeu avec toutes les métriques."""
    import pandas as pd

    xs = predictions["x"]
    ys = predictions["y"]
    rows = []
    for idx in predictions["indices"]:
        A, B = dataset.raw_game(idx)
        x, y = xs[idx], ys[idx]
        r1, r2 = regrets_np(A, B, x, y)
        u1, u2 = gains_np(A, B, x, y)
        r1, r2, u1, u2 = float(r1[0]), float(r2[0]), float(u1[0]), float(u2[0])
        x_ref, y_ref, u1_ref, u2_ref = dataset.reference(idx)
        meta = dataset.meta(idx)
        rows.append(
            {
                **meta,
                "index": int(idx),
                "regret1": r1,
                "regret2": r2,
                "regret": r1 + r2,
                "u1_pred": u1,
                "u2_pred": u2,
                "u1_ref": float(u1_ref),
                "u2_ref": float(u2_ref),
                "gain_abs_err": float(abs(u1 - u1_ref) + abs(u2 - u2_ref)),
                "support_x_pred": int(np.count_nonzero(x > 1e-8)),
                "support_y_pred": int(np.count_nonzero(y > 1e-8)),
                "success@0.01": bool(r1 + r2 <= 0.01),
                "success@0.05": bool(r1 + r2 <= 0.05),
            }
        )
    df = pd.DataFrame(rows)
    return df


def aggregate_results(df, by: Sequence[str] = ("split", "family", "size")):
    """Agrège le tableau par jeu (moyennes / max / taux de succès)."""
    import pandas as pd

    by = [c for c in by if c in df.columns]
    if df.empty:
        return pd.DataFrame()
    grouped = df.groupby(by, dropna=False).agg(
        n_games=("regret", "size"),
        regret_mean=("regret", "mean"),
        regret_p95=("regret", lambda s: float(s.quantile(0.95))),
        regret_max=("regret", "max"),
        success_001=("success@0.01", "mean"),
        success_005=("success@0.05", "mean"),
        gain_abs_err_mean=("gain_abs_err", "mean"),
        support_x_mean=("support_x_pred", "mean"),
        support_y_mean=("support_y_pred", "mean"),
    )
    return grouped.reset_index()


def nashpy_comparison(
    dataset: EquilibriumDataset,
    predictions: Dict[str, object],
    max_games: Optional[int] = None,
    max_support_enumeration_size: int = 8,
    max_lemke_howson_size: int = 12,
    seed: int = 0,
):
    """Compare les prédictions aux équilibres calculés par nashpy (référence).

    nashpy sert UNIQUEMENT ici : jamais pour les étiquettes d'entraînement.
    Les jeux trop grands pour une référence nashpy fiable (m+n > 12, hors somme
    nulle) sont ignorés et comptés. Retourne un DataFrame (vide si indisponible).
    """
    import logging

    import pandas as pd

    from .compare_nashpy import comparable_with_nashpy, nashpy_available, nashpy_equilibria

    if not nashpy_available():
        return pd.DataFrame()
    xs = predictions["x"]
    ys = predictions["y"]
    indices = predictions["indices"]
    if max_games is not None:
        rng = np.random.default_rng(seed)
        if len(indices) > max_games:
            indices = list(rng.choice(indices, size=max_games, replace=False))

    rows = []
    n_skipped = 0
    for idx in indices:
        A, B = dataset.raw_game(idx)
        if not comparable_with_nashpy(A, B, max_lemke_howson_size):
            n_skipped += 1
            continue
        x, y = xs[idx], ys[idx]
        r1, r2 = regrets_np(A, B, x, y)
        u1, u2 = gains_np(A, B, x, y)
        r1, r2, u1, u2 = float(r1[0]), float(r2[0]), float(u1[0]), float(u2[0])

        t0 = time.perf_counter()
        eqs = nashpy_equilibria(
            A,
            B,
            max_support_enumeration_size=max_support_enumeration_size,
            max_lemke_howson_size=max_lemke_howson_size,
        )
        nashpy_seconds = time.perf_counter() - t0

        nashpy_regrets = [float(np.sum(regrets_np(A, B, xe, ye))) for xe, ye in eqs]
        # Équilibre nashpy le plus proche de la prédiction (pour comparer les gains).
        if eqs:
            dists = [
                0.5
                * (
                    0.5 * np.abs(x - np.asarray(xe)).sum()
                    + 0.5 * np.abs(y - np.asarray(ye)).sum()
                )
                for xe, ye in eqs
            ]
            nearest = int(np.argmin(dists))
            xe, ye = eqs[nearest]
            u1_nash = float(np.asarray(xe) @ A @ np.asarray(ye))
            u2_nash = float(np.asarray(xe) @ B @ np.asarray(ye))
            tv = float(dists[nearest])
        else:
            u1_nash = u2_nash = tv = float("nan")

        rows.append(
            {
                **dataset.meta(idx),
                "index": int(idx),
                "n_nashpy_equilibria": len(eqs),
                "regret_model": float(r1 + r2),
                "regret_nashpy_best": min(nashpy_regrets) if nashpy_regrets else np.nan,
                "u1_model": float(u1),
                "u2_model": float(u2),
                "u1_nashpy_nearest": u1_nash,
                "u2_nashpy_nearest": u2_nash,
                "tv_to_nashpy": tv,
                "nashpy_seconds": nashpy_seconds,
            }
        )
    if n_skipped:
        logging.getLogger("projet_thj").info(
            "nashpy : %d jeux non comparés (m+n > %d, hors somme nulle).",
            n_skipped,
            max_lemke_howson_size,
        )
    return pd.DataFrame(rows)


def benchmark_solvers(
    dataset: EquilibriumDataset,
    predictions: Optional[Dict[str, object]] = None,
    max_games: int = 50,
    seed: int = 0,
):
    """Compare les temps : modèle, notre Lemke-Howson, nashpy. Par taille.

    Retourne un DataFrame avec le temps moyen par jeu pour chaque solveur.
    """
    import pandas as pd

    from ..lemke_howson import lemke_howson_multi
    from .compare_nashpy import comparable_with_nashpy, nashpy_available, nashpy_equilibria

    rng = np.random.default_rng(seed)
    indices = list(range(len(dataset)))
    if len(indices) > max_games:
        indices = list(rng.choice(indices, size=max_games, replace=False))

    rows = []
    for idx in indices:
        A, B = dataset.raw_game(idx)
        meta = dataset.meta(idx)
        t0 = time.perf_counter()
        lemke_howson_multi(A, B, labels=range(min(4, A.shape[0] + A.shape[1])), rng=rng)
        lh_seconds = time.perf_counter() - t0

        nash_seconds = np.nan
        if nashpy_available() and comparable_with_nashpy(A, B):
            t0 = time.perf_counter()
            nashpy_equilibria(A, B)
            nash_seconds = time.perf_counter() - t0

        rows.append(
            {
                **meta,
                "index": int(idx),
                "lh_seconds": lh_seconds,
                "nashpy_seconds": nash_seconds,
            }
        )
    df = pd.DataFrame(rows)
    if predictions is not None:
        df["model_inference_seconds"] = (
            float(predictions["inference_seconds"]) / max(1, int(predictions["n_games"]))
        )
    return df
