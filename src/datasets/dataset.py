"""Dataset PyTorch + batching par taille (un batch = une seule taille m x n).

Les jeux sont stockés bruts dans le cache ; la normalisation affine est appliquée
à la volée à l'entrée du modèle (les métriques d'évaluation utilisent les gains bruts).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocessing import normalize_game_np

logger = logging.getLogger("projet_thj")

__all__ = [
    "GameGroup",
    "load_cache",
    "EquilibriumDataset",
    "collate_games",
    "SizeBatchSampler",
]


def _torch():
    """Import paresseux de torch (le générateur de cache n'en a pas besoin)."""
    import torch

    return torch


# --------------------------------------------------------------------------- #
# Groupes de jeux
# --------------------------------------------------------------------------- #
@dataclass
class GameGroup:
    split: str
    family: str
    m: int
    n: int
    A: np.ndarray            # (N, m, n) gains bruts joueur 1
    B: np.ndarray            # (N, m, n) gains bruts joueur 2
    x: np.ndarray            # (N, m) équilibre de référence (notre Lemke-Howson)
    y: np.ndarray            # (N, n)
    u1: np.ndarray           # (N,) gains d'équilibre joueur 1
    u2: np.ndarray           # (N,)
    support_x: Optional[np.ndarray] = None
    support_y: Optional[np.ndarray] = None
    is_mixed: Optional[np.ndarray] = None
    path: Optional[Path] = None

    def __len__(self) -> int:
        return int(self.A.shape[0])


def _parse_name(path: Path) -> Tuple[str, str, int, int]:
    stem = path.stem
    try:
        split, family, size = stem.split("__")
        m, n = size.lower().split("x")
        return split, family, int(m), int(n)
    except Exception as exc:
        raise ValueError(f"Nom de fichier de cache invalide : {path.name}") from exc


def load_cache(
    cache_dir: str | Path,
    splits: Optional[Sequence[str]] = None,
    families: Optional[Sequence[str]] = None,
) -> List[GameGroup]:
    """Charge tous les groupes du cache en mémoire (petits tableaux compressés)."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        raise FileNotFoundError(
            f"Cache introuvable : {cache_dir}. Lancer d'abord scripts/generate_data.py"
        )
    index_path = cache_dir / "index.json"
    files: List[Path] = []
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        for g in index.get("groups", []):
            if g.get("status", "ok") != "ok" or not g.get("file"):
                continue
            p = cache_dir / g["file"]
            if p.exists():
                files.append(p)
    if not files:
        files = sorted(cache_dir.glob("*.npz"))

    groups: List[GameGroup] = []
    for path in files:
        split, family, m, n = _parse_name(path)
        if splits is not None and split not in splits:
            continue
        if families is not None and family not in families:
            continue
        with np.load(path) as npz:
            group = GameGroup(
                split=split,
                family=family,
                m=m,
                n=n,
                A=npz["A"],
                B=npz["B"],
                x=npz["x"],
                y=npz["y"],
                u1=npz["u1"],
                u2=npz["u2"],
                support_x=npz["support_x"] if "support_x" in npz else None,
                support_y=npz["support_y"] if "support_y" in npz else None,
                is_mixed=npz["is_mixed"] if "is_mixed" in npz else None,
                path=path,
            )
        groups.append(group)
    logger.info(
        "Cache chargé : %d groupes, %d jeux (%d splits, %d familles)",
        len(groups),
        sum(len(g) for g in groups),
        len({g.split for g in groups}),
        len({g.family for g in groups}),
    )
    return groups


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class EquilibriumDataset:
    """Accès indexé à des jeux étiquetés, avec normalisation à la volée."""

    def __init__(
        self,
        groups: Sequence[GameGroup],
        normalize: bool = False,
        loss_weights: Optional[Dict[str, float]] = None,
    ):
        # Par défaut on garde les gains bruts : le modèle applique lui-même la
        # normalisation affine (models/axial_transformer.py) et l'évaluation doit
        # calculer regret/gains sur les gains d'origine.
        self.groups = list(groups)
        self.normalize = normalize
        # Pondération optionnelle de la perte par famille (ex. matching pennies).
        self.loss_weights = dict(loss_weights or {})
        self._records: List[Tuple[int, int]] = []
        for gi, group in enumerate(self.groups):
            self._records.extend((gi, k) for k in range(len(group)))

    # -- infos ------------------------------------------------------------- #
    def __len__(self) -> int:
        return len(self._records)

    def sizes(self) -> List[Tuple[int, int]]:
        return sorted({(self.groups[gi].m, self.groups[gi].n) for gi, _ in self._records})

    def families(self) -> List[str]:
        return sorted({self.groups[gi].family for gi, _ in self._records})

    def size_of(self, index: int) -> Tuple[int, int]:
        gi, _ = self._records[index]
        g = self.groups[gi]
        return g.m, g.n

    def summary(self) -> List[dict]:
        out = []
        for g in self.groups:
            out.append(
                {
                    "split": g.split,
                    "family": g.family,
                    "size": f"{g.m}x{g.n}",
                    "n_games": len(g),
                    "mixed_fraction": float(np.mean(g.is_mixed)) if g.is_mixed is not None else None,
                }
            )
        return out

    # -- accès ------------------------------------------------------------- #
    def __getitem__(self, index: int) -> dict:
        torch = _torch()
        gi, k = self._records[index]
        g = self.groups[gi]
        A = g.A[k]
        B = g.B[k]
        if self.normalize:
            A, B = normalize_game_np(A, B)
        return {
            "A": torch.from_numpy(np.ascontiguousarray(A, dtype=np.float32)),
            "B": torch.from_numpy(np.ascontiguousarray(B, dtype=np.float32)),
            "x_ref": torch.from_numpy(g.x[k].astype(np.float32)),
            "y_ref": torch.from_numpy(g.y[k].astype(np.float32)),
            "u1_ref": torch.tensor(float(g.u1[k]), dtype=torch.float32),
            "u2_ref": torch.tensor(float(g.u2[k]), dtype=torch.float32),
            "loss_weight": torch.tensor(
                float(self.loss_weights.get(g.family, 1.0)), dtype=torch.float32
            ),
            "m": g.m,
            "n": g.n,
            "family": g.family,
            "split": g.split,
        }

    def raw_game(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        """Gains bruts (pour les métriques et la comparaison nashpy)."""
        gi, k = self._records[index]
        g = self.groups[gi]
        return g.A[k], g.B[k]

    def meta(self, index: int) -> dict:
        """Métadonnées du jeu (split, famille, taille, origine mixte)."""
        gi, k = self._records[index]
        g = self.groups[gi]
        return {
            "split": g.split,
            "family": g.family,
            "m": g.m,
            "n": g.n,
            "size": f"{g.m}x{g.n}",
            "is_mixed_ref": bool(g.is_mixed[k]) if g.is_mixed is not None else None,
        }

    def reference(self, index: int):
        gi, k = self._records[index]
        g = self.groups[gi]
        return g.x[k], g.y[k], float(g.u1[k]), float(g.u2[k])


def collate_games(batch: Sequence[dict]) -> dict:
    """Collate par défaut : un batch ne contient qu'une taille (garanti par le sampler)."""
    torch = _torch()
    out = {
        key: torch.stack([item[key] for item in batch])
        for key in ("A", "B", "x_ref", "y_ref", "u1_ref", "u2_ref", "loss_weight")
    }
    out["family"] = [item["family"] for item in batch]
    out["split"] = [item["split"] for item in batch]
    out["m"] = batch[0]["m"]
    out["n"] = batch[0]["n"]
    return out


# --------------------------------------------------------------------------- #
# Batching par taille avec budget d'attention
# --------------------------------------------------------------------------- #
class SizeBatchSampler:
    """Batch sampler dont la taille s'adapte au coût de l'attention axiale.

    Coût dominant d'un jeu : m * n * (m + n) (attention lignes + colonnes).
    On fixe un budget et on réduit la taille du batch pour les grands jeux,
    plutôt que d'utiliser un batch fixe (contrainte VRAM 8 Go).
    """

    def __init__(
        self,
        dataset: EquilibriumDataset,
        attention_budget: int = 200_000,
        max_batch_size: int = 128,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ):
        self.dataset = dataset
        self.attention_budget = int(attention_budget)
        self.max_batch_size = int(max_batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0

        self._by_size: Dict[Tuple[int, int], List[int]] = {}
        for idx in range(len(dataset)):
            self._by_size.setdefault(dataset.size_of(idx), []).append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def batch_size_for(self, size: Tuple[int, int]) -> int:
        m, n = size
        cost = max(1, m * n * (m + n))
        return max(1, min(self.max_batch_size, self.attention_budget // cost))

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        sizes = list(self._by_size.keys())
        if self.shuffle:
            rng.shuffle(sizes)
        for size in sizes:
            indices = list(self._by_size[size])
            if self.shuffle:
                rng.shuffle(indices)
            bs = self.batch_size_for(size)
            for start in range(0, len(indices), bs):
                batch = indices[start : start + bs]
                if self.drop_last and len(batch) < bs:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for size, indices in self._by_size.items():
            bs = self.batch_size_for(size)
            n_batches = len(indices) // bs if self.drop_last else (len(indices) + bs - 1) // bs
            total += n_batches
        return total
