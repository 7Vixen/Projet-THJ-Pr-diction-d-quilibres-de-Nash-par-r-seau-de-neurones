"""Génère le cache de jeux étiquetés par notre Lemke-Howson.

Exemples :
    python scripts/generate_data.py --config configs/default.yaml --workers 4
    python scripts/generate_data.py --config configs/debug.yaml --workers 1
    python scripts/generate_data.py --config configs/default.yaml --splits train val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.build import build_cache  # noqa: E402
from src.utils import (  # noqa: E402
    configure_console,
    deep_update,
    load_config,
    log_environment,
    parse_overrides,
    set_seed,
)


def main() -> int:
    configure_console()
    parser = argparse.ArgumentParser(description="Génération du cache de jeux (étiquettes Lemke-Howson).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--workers", type=int, default=1, help="processus CPU (spawn sous Windows)")
    parser.add_argument("--overwrite", action="store_true", help="régénérer les groupes existants")
    parser.add_argument("--splits", nargs="*", default=None, help="splits à générer (défaut: tous)")
    parser.add_argument("--set", nargs="*", default=[], help="overrides YAML, ex. data.cache_dir=data/cache2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.set:
        cfg = deep_update(cfg, parse_overrides(args.set))
    set_seed(int(cfg.get("seed", 0)))
    log_environment()

    build_cache(cfg, workers=args.workers, overwrite=args.overwrite, splits=args.splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
