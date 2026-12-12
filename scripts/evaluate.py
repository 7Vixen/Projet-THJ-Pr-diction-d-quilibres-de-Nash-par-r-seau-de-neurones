"""Évaluation d'un checkpoint : regret/gains par taille et famille, comparaison nashpy.

Exemples :
    python scripts/evaluate.py --config configs/default.yaml \
        --checkpoint checkpoints/axial_20260101_120000/best.pt --nashpy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.dataset import EquilibriumDataset, load_cache  # noqa: E402
from src.eval.evaluate import (  # noqa: E402
    benchmark_solvers,
    nashpy_comparison,
    per_game_table,
    predict_dataset,
)
from src.eval.report import make_plots, save_tables  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.utils import (  # noqa: E402
    configure_console,
    deep_update,
    get_device,
    get_logger,
    load_config,
    log_environment,
    parse_overrides,
    save_json,
    set_seed,
)

logger = get_logger()


def main() -> int:
    configure_console()
    parser = argparse.ArgumentParser(description="Évaluation et rapport.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", nargs="*", default=["val", "test_seen", "test_unseen"])
    parser.add_argument("--out-dir", default="reports")
    parser.add_argument("--prefix", default="eval")
    parser.add_argument("--max-games", type=int, default=None, help="limite par split si besoin")
    parser.add_argument(
        "--weights",
        choices=["auto", "raw", "ema"],
        default="auto",
        help="poids à évaluer : auto (EMA si présent), raw (modèle) ou ema",
    )
    parser.add_argument("--nashpy", action="store_true", help="comparer à nashpy")
    parser.add_argument("--nashpy-max-games", type=int, default=200)
    parser.add_argument(
        "--nashpy-max-size",
        type=int,
        default=12,
        help="taille max m+n pour la référence nashpy (hors somme nulle ; défaut 12)",
    )
    parser.add_argument("--benchmark", action="store_true", help="chronométrer les solveurs")
    parser.add_argument("--baselines", action="store_true", help="baselines naïves (uniforme, aléatoire, meilleure réponse pure)")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.set:
        cfg = deep_update(cfg, parse_overrides(args.set))
    log_environment()
    set_seed(int(cfg.get("seed", 0)))
    device = get_device(str(cfg.get("device", "auto")))

    import torch

    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # La config du checkpoint fait foi (les overrides CLI restent prioritaires).
    ckpt_cfg = payload.get("config")
    if isinstance(ckpt_cfg, dict):
        cfg = deep_update(ckpt_cfg, parse_overrides(args.set))

    model = build_model(cfg.get("model", {}))
    has_ema = payload.get("ema") is not None
    use_ema = args.weights == "ema" or (args.weights == "auto" and has_ema)
    if args.weights == "ema" and not has_ema:
        logger.warning("Aucun poids EMA dans le checkpoint : utilisation du modèle brut.")
        use_ema = False
    model.load_state_dict(payload["ema"] if use_ema else payload["model"])
    model.to(device)
    model.eval()
    logger.info(
        "Checkpoint chargé : epoch %s, best val regret %s, poids=%s",
        payload.get("epoch"),
        payload.get("best_val_regret"),
        "EMA" if use_ema else "modèle",
    )

    batch_cfg = cfg.get("train", {}).get("batch", {})
    budget = int(batch_cfg.get("attention_budget", 200_000))
    max_bs = int(batch_cfg.get("max_batch_size", 128))

    groups = load_cache(cfg.get("data", {}).get("cache_dir", "data/cache"), splits=args.splits)
    if not groups:
        logger.error("Aucun groupe pour les splits %s", args.splits)
        return 1
    dataset = EquilibriumDataset(groups)

    logger.info("Prédiction sur %d jeux (%s) ...", len(dataset), args.splits)
    predictions = predict_dataset(
        model,
        dataset,
        device,
        attention_budget=budget,
        max_batch_size=max_bs,
        max_games=args.max_games,
    )
    logger.info(
        "Inférence : %d jeux en %.2f s (%.2f ms/jeu)",
        predictions["n_games"],
        predictions["inference_seconds"],
        1000.0 * predictions["inference_seconds"] / max(1, predictions["n_games"]),
    )

    df = per_game_table(dataset, predictions)
    save_tables(df, args.out_dir, prefix=args.prefix)
    make_plots(df, args.out_dir, prefix=args.prefix)

    summary = {
        "n_games": int(len(df)),
        "regret_mean": float(df["regret"].mean()),
        "regret_max": float(df["regret"].max()),
        "success@0.01": float(df["success@0.01"].mean()),
        "gain_abs_err_mean": float(df["gain_abs_err"].mean()),
        "inference_seconds": float(predictions["inference_seconds"]),
        "per_split": df.groupby("split")["regret"].mean().to_dict(),
    }
    save_json(summary, Path(args.out_dir) / f"{args.prefix}_summary.json")
    logger.info(
        "Bilan : regret moyen %.4e | max %.4e | succès@0.01 %.1f%%",
        summary["regret_mean"],
        summary["regret_max"],
        100.0 * summary["success@0.01"],
    )

    if args.nashpy:
        cmp_df = nashpy_comparison(
            dataset,
            predictions,
            max_games=args.nashpy_max_games,
            max_lemke_howson_size=args.nashpy_max_size,
        )
        if len(cmp_df) == 0:
            logger.warning("nashpy indisponible ou aucune comparaison possible.")
        else:
            cmp_path = Path(args.out_dir) / f"{args.prefix}_nashpy.csv"
            cmp_df.to_csv(cmp_path, index=False)
            logger.info("Comparaison nashpy -> %s", cmp_path)

    if args.benchmark:
        bench = benchmark_solvers(dataset, predictions, max_games=100)
        bench_path = Path(args.out_dir) / f"{args.prefix}_timing.csv"
        bench.to_csv(bench_path, index=False)
        by_size = bench.groupby(["m", "n"])[["lh_seconds", "nashpy_seconds"]].mean().reset_index()
        logger.info("Temps moyens par taille :\n%s", by_size.to_string(index=False))
        logger.info("Chronométrages -> %s", bench_path)

    if args.baselines:
        from src.eval.strategy_baselines import evaluate_strategy_baselines

        base = evaluate_strategy_baselines(dataset)
        import pandas as pd

        base_df = pd.DataFrame([{"method": k, **v} for k, v in base.items()])
        base_path = Path(args.out_dir) / f"{args.prefix}_strategy_baselines.csv"
        base_df.to_csv(base_path, index=False)
        logger.info("Baselines naïves :\n%s", base_df.to_string(index=False))
        logger.info("Baselines -> %s", base_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
