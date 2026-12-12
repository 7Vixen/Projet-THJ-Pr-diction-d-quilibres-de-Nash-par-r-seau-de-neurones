"""Utilitaires communs : graines, device, config, chemins, journalisation."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import yaml

LOGGER_NAME = "projet_thj"


# --------------------------------------------------------------------------- #
# Graines et reproductibilité
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    """Fixe les graines Python / NumPy / PyTorch. Retourne rien, journalise."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch absent (tests numpy only)
        pass
    get_logger().info("Graine globale fixée à %d", seed)


def get_device(preference: str = "auto"):
    """Choisit automatiquement cuda si disponible, sinon cpu, et le journalise."""
    import torch

    if preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(preference)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        get_logger().info(
            "Device: %s (%s, %.1f Go VRAM)",
            device,
            props.name,
            props.total_memory / 1024**3,
        )
    else:
        get_logger().info("Device: %s (aucun GPU CUDA détecté)", device)
    return device


def cuda_synchronize(device) -> None:
    """Synchronise CUDA si nécessaire (pour des chronométrages honnêtes)."""
    import torch

    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


class Timer:
    """Chronomètre optionnellement synchronisé CUDA (contexte `with`)."""

    def __init__(self, device=None):
        self.device = device

    def __enter__(self):
        cuda_synchronize(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        cuda_synchronize(self.device)
        self.elapsed = time.perf_counter() - self._t0
        return False


# --------------------------------------------------------------------------- #
# Config YAML
# --------------------------------------------------------------------------- #
def load_config(path: str | Path) -> Dict[str, Any]:
    """Charge un YAML et résout récursivement les chemins relatifs simples."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        cfg = {}
    cfg.setdefault("_config_path", str(path))
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Fusion récursive d'un dict de config (utilisé par --set key=val)."""
    out = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(pairs: Iterable[str]) -> Dict[str, Any]:
    """`--set train.lr=0.001 train.epochs=3` -> dict imbriqué (valeurs YAML)."""
    result: Dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override invalide (attendu cle=valeur) : {pair}")
        key, value = pair.split("=", 1)
        value = yaml.safe_load(value)
        node = result
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return result


# --------------------------------------------------------------------------- #
# Journalisation
# --------------------------------------------------------------------------- #
def configure_console() -> None:
    """Force UTF-8 sur la console Windows (accents dans les logs et les prints)."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        # Console Windows : éviter les accents cassés (cp1252) dans les logs.
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def log_environment() -> None:
    """Journalise versions et machine (à mettre dans chaque rapport d'expérience)."""
    import platform

    logger = get_logger()
    logger.info("Python %s sur %s", platform.python_version(), platform.platform())
    logger.info("NumPy %s", np.__version__)
    try:
        import torch

        logger.info(
            "PyTorch %s (CUDA build %s, disponible=%s)",
            torch.__version__,
            torch.version.cuda,
            torch.cuda.is_available(),
        )
    except ImportError:
        logger.warning("PyTorch non installé dans cet interpréteur.")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
