"""Construction du cache de jeux + étiquettes (Lemke-Howson maison).

Le calcul des étiquettes est le goulot d'étranglement : on génère une fois pour
toutes et on sauvegarde des `.npz` par (split, famille, taille). La boucle
d'entraînement ne fait ensuite que lire des fichiers.

Exécution typique (via scripts/generate_data.py) :
    python scripts/generate_data.py --config configs/default.yaml --workers 4
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..lemke_howson import lemke_howson_multi, regret
from .generators import generate_game

logger = logging.getLogger("projet_thj")

__all__ = ["build_cache", "derive_seed", "expand_sizes", "generate_group_task"]


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def derive_seed(base_seed: int, *parts) -> int:
    """Graine déterministe (indépendante de PYTHONHASHSEED) dérivée de plusieurs clés."""
    payload = "|".join([str(base_seed), *map(str, parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def expand_sizes(spec) -> List[Tuple[int, int]]:
    """Développe une spécification de tailles.

    Accepte :
      - une liste de paires [[2, 2], [3, 5]] ;
      - un dict {"square": [lo, hi], "extra": [[3, 7], [7, 3]]}.
    """
    if spec is None:
        return []
    if isinstance(spec, dict):
        sizes: List[Tuple[int, int]] = []
        square = spec.get("square")
        if square is not None:
            lo, hi = int(square[0]), int(square[1])
            sizes.extend((s, s) for s in range(lo, hi + 1))
        for pair in spec.get("extra", []) or []:
            sizes.append((int(pair[0]), int(pair[1])))
        return sorted(set(sizes))
    return sorted({(int(m), int(n)) for m, n in spec})


def _label_game(
    A: np.ndarray,
    B: np.ndarray,
    rng: np.random.Generator,
    max_labels: int,
    tol: float,
) -> Optional[dict]:
    """Étiquette un jeu par notre Lemke-Howson, avec vérification du regret."""
    m, n = A.shape
    n_labels = m + n
    # On échantillonne des étiquettes dans un ordre aléatoire.
    order = rng.permutation(n_labels)
    n_try = min(max_labels, n_labels)
    labels = order[:n_try].tolist()

    results = lemke_howson_multi(A, B, labels=labels, rng=rng)
    valid = [
        r for r in results if r.success and r.x is not None and regret(A, B, r.x, r.y) <= tol
    ]
    if not valid:  # dernier recours : toutes les étiquettes
        results = lemke_howson_multi(A, B, labels=list(range(n_labels)), rng=rng)
        valid = [
            r for r in results if r.success and r.x is not None and regret(A, B, r.x, r.y) <= tol
        ]
    if not valid:
        return None

    # On privilégie un équilibre mixte (plus informatif) ; à regret nul, tout
    # équilibre convient comme cible (la perte est indépendante du choix).
    def support_size(r):
        return int(np.count_nonzero(r.x > 1e-8)) + int(np.count_nonzero(r.y > 1e-8))

    chosen = max(valid, key=support_size)
    mixed_found = any(support_size(r) > 2 for r in valid) or any(
        int(np.count_nonzero(r.x > 1e-8)) > 1 and int(np.count_nonzero(r.y > 1e-8)) > 1
        for r in valid
    )
    sx = int(np.count_nonzero(chosen.x > 1e-8))
    sy = int(np.count_nonzero(chosen.y > 1e-8))
    u1 = float(chosen.x @ A @ chosen.y)
    u2 = float(chosen.x @ B @ chosen.y)
    return {
        "x": chosen.x,
        "y": chosen.y,
        "u1": u1,
        "u2": u2,
        "support_x": sx,
        "support_y": sy,
        "n_found": len(valid),
        "is_mixed": bool(sx > 1 and sy > 1),
        "mixed_found": bool(mixed_found),
    }


def _load_gamut_by_size(gamut_dir: str | Path) -> Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]]:
    """Pré-charge les .nfg GAMUT par taille (une seule fois, côté parent)."""
    from .gamut import list_nfg_files, read_nfg_2p

    by_size: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray]]] = {}
    files = list_nfg_files(gamut_dir)
    if not files:
        logger.warning(
            "Famille GAMUT demandée mais aucun .nfg dans %s (ignorée). "
            "Voir src/datasets/gamut.py pour l'export depuis gamut.jar.",
            gamut_dir,
        )
        return by_size
    for path in files:
        ab = read_nfg_2p(path)
        if ab is None:
            continue
        A, B = ab
        by_size.setdefault(A.shape, []).append((A, B))
    logger.info("GAMUT : %d tailles disponibles (%d fichiers)", len(by_size), len(files))
    return by_size


# --------------------------------------------------------------------------- #
# Worker
# --------------------------------------------------------------------------- #
def generate_group_task(task: dict) -> dict:
    """Génère un groupe (split, famille, m, n) et sauvegarde son .npz.

    Fonction de premier niveau : compatible multiprocessing 'spawn' sous Windows.
    """
    t0 = time.perf_counter()
    family = task["family"]
    split = task["split"]
    m, n = int(task["m"]), int(task["n"])
    n_games = int(task["n_games"])
    rng = np.random.default_rng(int(task["seed"]))
    kwargs = task.get("family_kwargs") or {}
    max_labels = int(task.get("max_labels", 8))
    tol = float(task.get("label_tol", 1e-7))

    gamut_games: Optional[List[Tuple[np.ndarray, np.ndarray]]] = task.get("gamut_games")
    gamut_idx = 0

    As, Bs, Xs, Ys = [], [], [], []
    U1, U2, SX, SY, NF, IM, MF = [], [], [], [], [], [], []
    n_failed = 0

    for _ in range(n_games):
        try:
            if gamut_games is not None:
                A, B = gamut_games[gamut_idx % len(gamut_games)]
                gamut_idx += 1
                analytic, info = None, {}
            else:
                A, B, analytic, info = generate_game(family, m, n, rng, kwargs)
        except ValueError:
            # Taille incompatible avec la famille (ex. classique) : groupe ignoré.
            return {
                "status": "skipped",
                "split": split,
                "family": family,
                "m": m,
                "n": n,
                "n_games": 0,
                "n_failed": 0,
                "message": f"taille {m}x{n} incompatible avec {family}",
            }

        label = None
        if analytic is not None:
            x, y = analytic
            # Un jeu à équilibre analytique n'est accepté que si notre vérification
            # du regret confirme l'équilibre (sinon on bascule sur Lemke-Howson).
            if regret(A, B, x, y) <= tol:
                sx = int(np.count_nonzero(x > 1e-8))
                sy = int(np.count_nonzero(y > 1e-8))
                label = {
                    "x": x,
                    "y": y,
                    "u1": float(x @ A @ y),
                    "u2": float(x @ B @ y),
                    "support_x": sx,
                    "support_y": sy,
                    "n_found": 1,
                    "is_mixed": bool(sx > 1 and sy > 1),
                    "mixed_found": bool(sx > 1 and sy > 1),
                }
        if label is None:
            label = _label_game(A, B, rng, max_labels=max_labels, tol=tol)
        if label is None:
            n_failed += 1
            continue

        As.append(A.astype(np.float32))
        Bs.append(B.astype(np.float32))
        Xs.append(label["x"].astype(np.float32))
        Ys.append(label["y"].astype(np.float32))
        U1.append(label["u1"])
        U2.append(label["u2"])
        SX.append(label["support_x"])
        SY.append(label["support_y"])
        NF.append(label["n_found"])
        IM.append(label["is_mixed"])
        MF.append(label["mixed_found"])

    if not As:
        return {
            "status": "failed",
            "split": split,
            "family": family,
            "m": m,
            "n": n,
            "n_games": 0,
            "n_failed": n_failed,
            "message": "aucun équilibre validé",
        }

    out_path = Path(task["out_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        A=np.stack(As),
        B=np.stack(Bs),
        x=np.stack(Xs),
        y=np.stack(Ys),
        u1=np.asarray(U1, dtype=np.float32),
        u2=np.asarray(U2, dtype=np.float32),
        support_x=np.asarray(SX, dtype=np.int16),
        support_y=np.asarray(SY, dtype=np.int16),
        n_found=np.asarray(NF, dtype=np.int16),
        is_mixed=np.asarray(IM, dtype=bool),
        mixed_found=np.asarray(MF, dtype=bool),
    )

    duration = time.perf_counter() - t0
    n_ok = len(As)
    return {
        "status": "ok",
        "split": split,
        "family": family,
        "m": m,
        "n": n,
        "n_games": n_ok,
        "n_failed": n_failed,
        "mixed_fraction": float(np.mean(IM)) if IM else 0.0,
        "pure_fraction": float(1.0 - np.mean(MF)) if MF else 0.0,
        "duration_s": duration,
        "file": out_path.name,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _iter_generation_specs(cfg: dict, splits: Optional[Sequence[str]]):
    data_cfg = cfg.get("data", {})
    gen = data_cfg.get("generation", {})
    cache_dir = Path(data_cfg.get("cache_dir", "data/cache"))
    gamut_dir = Path(data_cfg.get("gamut_dir", "data/gamut"))
    base_seed = int(gen.get("base_seed", cfg.get("seed", 0)))

    gamut_by_size = None
    # Les clés de `generation` qui sont des listes sont des splits ; les scalaires
    # (base_seed, max_labels, label_tol, ...) sont des paramètres globaux.
    list_splits = [k for k, v in gen.items() if isinstance(v, list)]
    requested_splits = [s for s in (splits or list_splits) if s in gen]
    for split in requested_splits:
        specs = gen.get(split) or []
        if not isinstance(specs, list):
            continue
        for spec_i, spec in enumerate(specs):
            family = str(spec["family"])
            sizes = expand_sizes(spec.get("sizes"))
            n_games = int(spec.get("n_games", 0))
            family_kwargs = dict(spec.get("kwargs") or {})
            for (m, n) in sizes:
                task = {
                    "split": split,
                    "family": family,
                    "m": m,
                    "n": n,
                    "n_games": n_games,
                    "seed": derive_seed(base_seed, split, family, spec_i, m, n),
                    "family_kwargs": family_kwargs,
                    "max_labels": int(spec.get("max_labels", gen.get("max_labels", 8))),
                    "label_tol": float(gen.get("label_tol", 1e-7)),
                    "out_path": str(cache_dir / f"{split}__{family}__{m}x{n}.npz"),
                }
                if family == "gamut":
                    if gamut_by_size is None:
                        gamut_by_size = _load_gamut_by_size(gamut_dir)
                    games = gamut_by_size.get((m, n), [])
                    if not games:
                        continue
                    task["gamut_games"] = games
                yield task


def build_cache(
    cfg: dict,
    workers: int = 1,
    overwrite: bool = False,
    splits: Optional[Sequence[str]] = None,
) -> List[dict]:
    """Génère tous les groupes demandés et un index.json récapitulatif."""
    tasks = list(_iter_generation_specs(cfg, splits))
    cache_dir = Path(cfg.get("data", {}).get("cache_dir", "data/cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Saut des groupes déjà présents (reprise après arrêt).
    pending = [t for t in tasks if overwrite or not Path(t["out_path"]).exists()]
    skipped_existing = len(tasks) - len(pending)
    if skipped_existing:
        logger.info("%d groupes déjà en cache (ignorés).", skipped_existing)
    logger.info(
        "Génération de %d groupes (%d jeux max par groupe), workers=%d",
        len(pending),
        int(pending[0]["n_games"]) if pending else 0,
        workers,
    )

    summaries: List[dict] = []
    t0 = time.perf_counter()
    if workers <= 1:
        for i, task in enumerate(pending, 1):
            summary = generate_group_task(task)
            summaries.append(summary)
            if i % 10 == 0 or i == len(pending):
                logger.info("  %d/%d groupes traités", i, len(pending))
    else:
        ctx = mp.get_context("spawn")  # compatible Windows
        with ctx.Pool(processes=workers) as pool:
            for i, summary in enumerate(
                pool.imap_unordered(generate_group_task, pending), 1
            ):
                summaries.append(summary)
                if i % 10 == 0 or i == len(pending):
                    logger.info("  %d/%d groupes traités", i, len(pending))

    # Groupes existants non régénérés : on récupère leurs statistiques depuis le .npz.
    for task in tasks:
        path = Path(task["out_path"])
        if not path.exists() or any(
            s.get("file") == path.name for s in summaries if s.get("status") == "ok"
        ):
            continue
        try:
            with np.load(path) as npz:
                n_ok = int(npz["A"].shape[0])
                im = npz["is_mixed"] if "is_mixed" in npz else None
            summaries.append(
                {
                    "status": "ok",
                    "split": task["split"],
                    "family": task["family"],
                    "m": task["m"],
                    "n": task["n"],
                    "n_games": n_ok,
                    "n_failed": 0,
                    "mixed_fraction": float(np.mean(im)) if im is not None else 0.0,
                    "file": path.name,
                }
            )
        except Exception:
            continue

    index = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_seed": int(cfg.get("data", {}).get("generation", {}).get("base_seed", cfg.get("seed", 0))),
        "config_path": cfg.get("_config_path"),
        "groups": sorted(summaries, key=lambda s: (s.get("split", ""), s.get("family", ""), s.get("m", 0), s.get("n", 0))),
        "total_games": int(sum(s.get("n_games", 0) for s in summaries)),
        "total_failed": int(sum(s.get("n_failed", 0) for s in summaries)),
        "duration_s": time.perf_counter() - t0,
    }
    with open(cache_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    logger.info(
        "Cache construit : %d jeux (%d échecs) en %.1f s -> %s",
        index["total_games"],
        index["total_failed"],
        index["duration_s"],
        cache_dir,
    )
    return summaries
