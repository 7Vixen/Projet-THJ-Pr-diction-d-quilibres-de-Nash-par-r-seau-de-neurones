"""Entraînement du modèle.

Exemples :
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --set train.epochs=10
    python scripts/train.py --config configs/default.yaml --resume checkpoints/axial_.../last.pt
    python scripts/train.py --config configs/default.yaml --set model.name=cnn train.run_name=cnn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import Trainer  # noqa: E402
from src.utils import (  # noqa: E402
    configure_console,
    deep_update,
    load_config,
    log_environment,
    parse_overrides,
)


def main() -> int:
    configure_console()
    parser = argparse.ArgumentParser(description="Entraînement du transformer axial.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="overrides YAML")
    parser.add_argument("--device", default=None, help="cuda / cpu (défaut: auto)")
    parser.add_argument("--resume", default=None, help="checkpoint .pt à reprendre")
    parser.add_argument("--run-dir", default=None, help="dossier de sortie imposé")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.set:
        cfg = deep_update(cfg, parse_overrides(args.set))
    if args.device:
        cfg["device"] = args.device
    log_environment()

    trainer = Trainer(cfg, run_dir=args.run_dir)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    result = trainer.train()
    print(f"Terminé. Meilleur regret de validation : {result['best_val_regret']:.6g}")
    print(f"Artefacts : {result['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
