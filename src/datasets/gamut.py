"""Import optionnel de GAMUT via pygambit.

GAMUT (Nudelman et al., 2004) fournit 35 classes de jeux ; l'API exacte dépend de
la version de pygambit. Ce module reste donc défensif :
  - `gamut_available()` indique si pygambit est importable ;
  - `list_nfg_files()` liste les fichiers .nfg déjà générés/exportés ;
  - `read_nfg_2p(path)` lit un jeu à 2 joueurs depuis un .nfg (pygambit) et renvoie
    les matrices (A, B) ;
  - `generate_gamut(classes, out_dir, ...)` tente `pygambit.gambit.generate_gamut`
    quand la fonction existe, sinon renvoie une erreur explicite.

Aucune étiquette d'équilibre n'est importée : les équilibres sont TOUJOURS calculés
par notre Lemke-Howson, conformément au sujet.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("projet_thj")

__all__ = ["gamut_available", "list_nfg_files", "read_nfg_2p", "generate_gamut"]


def gamut_available() -> bool:
    try:
        import pygambit  # noqa: F401

        return True
    except Exception:  # ImportError ou erreur d'initialisation
        return False


def list_nfg_files(directory: str | Path) -> List[Path]:
    return sorted(Path(directory).glob("*.nfg"))


def _game_to_matrices(game) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extrait (A, B) d'un Game pygambit à 2 joueurs, quelle que soit la version."""
    try:
        players = list(game.players)
        if len(players) != 2:
            return None
        p1, p2 = players
        m = len(list(p1.strategies))
        n = len(list(p2.strategies))
    except Exception:
        return None

    A = np.zeros((m, n), dtype=np.float64)
    B = np.zeros((m, n), dtype=np.float64)
    try:
        for outcome in game.outcomes:
            payoff = outcome.payoff
            # payoff peut être un float (somme nulle) ou un list-like par joueur
            try:
                u1, u2 = float(payoff[0]), float(payoff[1])
            except TypeError:
                u1 = float(payoff)
                u2 = -u1
            # Les contingences portent les stratégies jouées par chaque joueur.
            cont = outcome.contingency
            idx = []
            for pl in (p1, p2):
                s = cont.get(pl) if hasattr(cont, "get") else None
                idx.append(list(pl.strategies).index(s) if s is not None else None)
            i, j = idx
            if i is None or j is None:
                continue
            A[i, j] = u1
            B[i, j] = u2
        return A, B
    except Exception as exc:  # API inattendue
        logger.debug("Lecture d'outcome impossible (%s)", exc)
        return None


def read_nfg_2p(path: str | Path) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Lit un .nfg à 2 joueurs avec pygambit. None si indisponible/illisible."""
    try:
        from pygambit.gambit import read_nfg
    except Exception:
        return None
    try:
        game = read_nfg(str(path))
    except Exception:
        return None
    return _game_to_matrices(game)


def generate_gamut(
    classes: Iterable[str] | None = None,
    out_dir: str | Path = "data/gamut",
    players: int = 2,
    data: str = "payoff",
    n_instances: int = 10,
    seed: int = 0,
) -> List[Path]:
    """Génère des instances GAMUT si pygambit expose l'API ; sinon erreur explicite.

    Exemple d'appel (selon version de pygambit) :
        generate_gamut(classes=["RandomZeroSum", "BertrandOligopoly"], n_instances=5)

    Le fichier `gamut.jar` fourni avec le cours doit être accessible ; pygambit le
    localise via sa variable d'environnement habituelle (`GAMUT_JAR` selon versions).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from pygambit import gambit
    except Exception as exc:
        raise RuntimeError(
            "pygambit indisponible. Installer pygambit et fournir gamut.jar "
            "pour utiliser la famille GAMUT."
        ) from exc

    func = getattr(gambit, "generate_gamut", None)
    if func is None:
        raise RuntimeError(
            "Cette version de pygambit n'expose pas generate_gamut. "
            "Exporter les .nfg avec le jar GAMUT puis utiliser read_nfg_2p()."
        )

    kwargs = dict(
        players=players,
        data=data,
        n_instances=n_instances,
        seed=seed,
        out_dir=str(out_dir),
    )
    if classes is not None:
        kwargs["classes"] = list(classes)
    written = func(**kwargs)
    paths = [Path(p) for p in (written or [])] or list_nfg_files(out_dir)
    logger.info("GAMUT : %d fichiers générés dans %s", len(paths), out_dir)
    return paths
