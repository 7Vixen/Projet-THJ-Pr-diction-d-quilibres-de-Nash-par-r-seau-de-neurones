"""Pertes adaptées à la prédiction d'équilibres de Nash.

Un jeu peut admettre plusieurs équilibres : comparer à UN équilibre de référence
est injuste. Le terme principal est donc le REGRET (nul ssi équilibre, indépendant
de l'équilibre de référence), complété par une MSE sur les gains d'équilibre.
"""

from .combined import NashLoss, regret_torch

__all__ = ["NashLoss", "regret_torch"]
