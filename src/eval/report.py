"""Sauvegarde des tableaux (CSV / Markdown) et figures pour le rapport."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("projet_thj")

__all__ = ["save_tables", "make_plots"]


def _df_to_markdown(df) -> str:
    try:
        return df.to_markdown(index=False, floatfmt=".4g")
    except Exception:
        # pandas sans tabulate : conversion manuelle
        cols = list(df.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |",
                 "|" + "|".join(["---"] * len(cols)) + "|"]
        for _, row in df.iterrows():
            vals = []
            for c in cols:
                v = row[c]
                if isinstance(v, float):
                    vals.append(f"{v:.4g}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)


def save_tables(df, out_dir: str | Path, prefix: str = "eval") -> dict:
    """Écrit le tableau par jeu, les agrégats CSV et un résumé Markdown."""
    import pandas as pd

    from .evaluate import aggregate_results

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    if df is None or len(df) == 0:
        logger.warning("Aucune donnée à sauvegarder pour %s.", prefix)
        return paths

    raw_path = out_dir / f"{prefix}_per_game.csv"
    df.to_csv(raw_path, index=False)
    paths["per_game"] = raw_path

    by_split = aggregate_results(df, by=("split",))
    by_split_path = out_dir / f"{prefix}_by_split.csv"
    by_split.to_csv(by_split_path, index=False)
    paths["by_split"] = by_split_path

    by_family = aggregate_results(df, by=("split", "family"))
    by_family_path = out_dir / f"{prefix}_by_family.csv"
    by_family.to_csv(by_family_path, index=False)
    paths["by_family"] = by_family_path

    by_size = aggregate_results(df, by=("split", "size"))
    by_size_path = out_dir / f"{prefix}_by_size.csv"
    by_size.to_csv(by_size_path, index=False)
    paths["by_size"] = by_size_path

    md = [
        f"# Résultats — {prefix}\n",
        "## Par split\n",
        _df_to_markdown(by_split),
        "\n## Par split et famille\n",
        _df_to_markdown(by_family),
        "\n## Par split et taille\n",
        _df_to_markdown(by_size),
    ]
    md_path = out_dir / f"{prefix}_summary.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    paths["summary_md"] = md_path
    logger.info("Tableaux sauvegardés dans %s", out_dir)
    return paths


def make_plots(df, out_dir: str | Path, prefix: str = "eval") -> list:
    """Figures pour le rapport : histogramme de regret, regret par taille, succès."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("matplotlib indisponible (%s) : figures ignorées.", exc)
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    if df is None or len(df) == 0:
        return paths

    # 1) Distribution des regrets (échelle log).
    fig, ax = plt.subplots(figsize=(6, 4))
    regrets = np.maximum(df["regret"].to_numpy(dtype=float), 1e-12)
    ax.hist(np.log10(regrets), bins=40)
    ax.set_xlabel("log10(regret total)")
    ax.set_ylabel("nombre de jeux")
    ax.set_title("Distribution du regret des prédictions")
    fig.tight_layout()
    p = out_dir / f"{prefix}_regret_hist.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 2) Regret moyen par taille, par split.
    if "size" in df.columns:
        agg = (
            df.groupby(["split", "m", "n"])["regret"].mean().reset_index()
        )
        agg["size_label"] = agg["m"].astype(str) + "x" + agg["n"].astype(str)
        fig, ax = plt.subplots(figsize=(8, 4))
        for split, sub in agg.groupby("split"):
            sub = sub.sort_values(["m", "n"])
            ax.plot(
                np.arange(len(sub)),
                np.maximum(sub["regret"].to_numpy(), 1e-12),
                marker="o",
                label=split,
            )
            ax.set_xticks(np.arange(len(sub)))
            ax.set_xticklabels(sub["size_label"], rotation=60, fontsize=7)
        ax.set_yscale("log")
        ax.set_ylabel("regret moyen (log)")
        ax.set_title("Regret moyen par taille")
        ax.legend()
        fig.tight_layout()
        p = out_dir / f"{prefix}_regret_by_size.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    # 3) Taux de succès par famille.
    if "family" in df.columns:
        agg = df.groupby(["split", "family"])["success@0.01"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(8, 4))
        labels = agg["split"] + " / " + agg["family"]
        ax.bar(np.arange(len(agg)), agg["success@0.01"])
        ax.set_xticks(np.arange(len(agg)))
        ax.set_xticklabels(labels, rotation=60, fontsize=7)
        ax.set_ylabel("taux de succès (regret <= 0.01)")
        ax.set_ylim(0, 1.05)
        ax.set_title("Taux de succès par famille")
        fig.tight_layout()
        p = out_dir / f"{prefix}_success_by_family.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)

    logger.info("Figures sauvegardées : %s", [p.name for p in paths])
    return paths
