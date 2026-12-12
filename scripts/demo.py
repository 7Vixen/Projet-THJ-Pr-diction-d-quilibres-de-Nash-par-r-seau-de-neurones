"""Démo rapide : Lemke-Howson sur les jeux classiques, puis (option) un checkpoint.

Sans checkpoint, ne nécessite que NumPy :
    python scripts/demo.py

Avec un modèle entraîné :
    python scripts/demo.py --checkpoint checkpoints/debug/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.generators import CLASSIC_GAMES  # noqa: E402
from src.lemke_howson import lemke_howson_multi, regret  # noqa: E402
from src.utils import configure_console  # noqa: E402


def numpy_demo() -> None:
    print("=" * 70)
    print("Lemke-Howson maison sur les jeux classiques")
    print("=" * 70)
    for name, (A, B) in CLASSIC_GAMES.items():
        results = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
        print(f"\n{name} ({A.shape[0]}x{A.shape[1]}) : {len(results)} équilibre(s)")
        for res in results:
            x = ", ".join(f"{v:.3f}" for v in res.x)
            y = ", ".join(f"{v:.3f}" for v in res.y)
            print(f"  x=({x})  y=({y})  regret={regret(A, B, res.x, res.y):.2e}")


def torch_demo(checkpoint: str) -> None:
    import torch

    from src.models.factory import build_model
    from src.utils import get_device

    device = get_device("auto")
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = payload.get("config", {})
    model = build_model(cfg.get("model", {"name": "axial"}))
    model.load_state_dict(payload["model"])
    model.to(device).eval()

    print("\n" + "=" * 70)
    print(f"Prédictions du modèle ({checkpoint})")
    print("=" * 70)
    rng = np.random.default_rng(7)
    cases = {"matching_pennies": CLASSIC_GAMES["matching_pennies"],
             "random_5x5": (rng.normal(size=(5, 5)), rng.normal(size=(5, 5)))}
    with torch.no_grad():
        for name, (A, B) in cases.items():
            At = torch.tensor(A, dtype=torch.float32, device=device).unsqueeze(0)
            Bt = torch.tensor(B, dtype=torch.float32, device=device).unsqueeze(0)
            lx, ly = model(At, Bt)
            x = torch.softmax(lx, -1)[0].cpu().numpy()
            y = torch.softmax(ly, -1)[0].cpu().numpy()
            u1 = float(x @ A @ y)
            u2 = float(x @ B @ y)
            print(f"\n{name} ({A.shape[0]}x{A.shape[1]})")
            print(f"  x̂ ={np.round(x, 3)}")
            print(f"  ŷ ={np.round(y, 3)}")
            print(f"  gains prédits = ({u1:.3f}, {u2:.3f})")
            # Vérification indépendante du regret (notre LH sert d'oracle ici).
            oracle = lemke_howson_multi(A, B, rng=np.random.default_rng(0))
            if oracle:
                print(f"  regret prédiction = {regret(A, B, x, y):.3e}")
                print(f"  regret oracle LH  = {regret(A, B, oracle[0].x, oracle[0].y):.3e}")


def main() -> int:
    configure_console()
    parser = argparse.ArgumentParser(description="Démo du projet.")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    numpy_demo()
    if args.checkpoint:
        torch_demo(args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
