"""Fabrique de modèles à partir d'un dict de config (`model` du YAML)."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from .axial_transformer import AxialTransformer, count_parameters
from .baselines import CNNBaseline, DeepSetsBaseline

__all__ = ["build_model", "MODEL_NAMES"]

MODEL_NAMES = ("axial", "deepsets", "cnn")


def build_model(model_cfg: Dict[str, Any]) -> nn.Module:
    """Construit un modèle depuis cfg["model"].

    Clés communes : name, d_model, dropout, output_mode, normalize_inputs.
    Spécifiques :
      - axial    : n_heads, n_blocks, mlp_ratio
      - deepsets : n_layers
      - cnn      : n_layers, kernel_size
    """
    cfg = dict(model_cfg or {})
    name = str(cfg.get("name", "axial")).lower()
    common = dict(
        d_model=int(cfg.get("d_model", 96)),
        dropout=float(cfg.get("dropout", 0.0)),
        output_mode=str(cfg.get("output_mode", "separate")),
        normalize_inputs=bool(cfg.get("normalize_inputs", True)),
    )

    if name == "axial":
        model = AxialTransformer(
            **common,
            n_heads=int(cfg.get("n_heads", 4)),
            n_blocks=int(cfg.get("n_blocks", 4)),
            mlp_ratio=float(cfg.get("mlp_ratio", 2.0)),
            input_channels=int(cfg.get("input_channels", 3)),
            readout=str(cfg.get("readout", "hybrid")),
            zero_init_residual=bool(cfg.get("zero_init_residual", True)),
        )
    elif name == "deepsets":
        model = DeepSetsBaseline(**common, n_layers=int(cfg.get("n_layers", 2)))
    elif name == "cnn":
        model = CNNBaseline(
            **common,
            n_layers=int(cfg.get("n_layers", 4)),
            kernel_size=int(cfg.get("kernel_size", 3)),
        )
    else:
        raise ValueError(f"Modèle inconnu : {name}. Choix : {MODEL_NAMES}")

    model.cfg = cfg  # conservé pour les checkpoints / rapports
    model.n_parameters = count_parameters(model)
    return model
