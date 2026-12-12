"""Génération, cache, chargement et batching des jeux bimatriciels."""

from .build import build_cache, derive_seed, expand_sizes
from .dataset import EquilibriumDataset, GameGroup, SizeBatchSampler, collate_games, load_cache
from .generators import (
    CLASSIC_GAMES,
    analytic_equilibrium_weighted_mp,
    classic_game,
    random_game,
    weighted_matching_pennies,
    zero_sum_game,
)

__all__ = [
    "build_cache",
    "derive_seed",
    "expand_sizes",
    "EquilibriumDataset",
    "GameGroup",
    "SizeBatchSampler",
    "collate_games",
    "load_cache",
    "CLASSIC_GAMES",
    "analytic_equilibrium_weighted_mp",
    "classic_game",
    "random_game",
    "weighted_matching_pennies",
    "zero_sum_game",
]
