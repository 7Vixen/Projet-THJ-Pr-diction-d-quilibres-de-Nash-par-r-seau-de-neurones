"""Notre implémentation de Lemke-Howson (devoir maison), sans bibliothèque de résolution."""

from .core import lemke_howson, lemke_howson_multi, shift_to_positive
from .verification import (
    best_response_values,
    is_equilibrium,
    nash_conv,
    payoffs,
    regret,
    regret_player1,
    regret_player2,
    regrets,
)

__all__ = [
    "lemke_howson",
    "lemke_howson_multi",
    "shift_to_positive",
    "best_response_values",
    "is_equilibrium",
    "nash_conv",
    "payoffs",
    "regret",
    "regret_player1",
    "regret_player2",
    "regrets",
]
