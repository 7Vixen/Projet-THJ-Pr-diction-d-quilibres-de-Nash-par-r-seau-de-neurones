"""Banc d'essai « n'importe quelle taille » : forward sur des tailles croissantes.

Le modèle n'a aucun paramètre dépendant de (m, n) ; ce script mesure le temps et
la mémoire GPU pour des tailles de plus en plus grandes, et vérifie que le
forward reste correct (formes, distributions) jusqu'à la limite mémoire.

Exemples :
    python scripts/benchmark_sizes.py --config configs/default.yaml
    python scripts/benchmark_sizes.py --config configs/default.yaml \
        --checkpoint checkpoints/axial_v2_.../best.pt \
        --sizes 2x2 8x8 16x16 32x32 64x64 100x100 3x50 50x3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.factory import build_model  # noqa: E402
from src.utils import configure_console, get_device, load_config  # noqa: E402


def parse_size(token: str):
    m, n = token.lower().replace(" ", "").split("x")
    return int(m), int(n)


def main() -> int:
    configure_console()
    parser = argparse.ArgumentParser(description="Benchmark forward par taille.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--sizes",
        nargs="*",
        default=["2x2", "4x4", "8x8", "16x16", "32x32", "64x64", "100x100", "3x50", "50x3"],
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fp32", action="store_true", help="désactiver bf16")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(args.device or str(cfg.get("device", "auto")))
    model = build_model(cfg.get("model", {})).to(device).eval()

    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state = payload.get("ema") or payload["model"]
        model.load_state_dict(state)
        print(f"Checkpoint : {args.checkpoint} ({'EMA' if payload.get('ema') else 'modèle'})")

    use_bf16 = (not args.fp32) and device.type == "cuda"
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"Device : {device} | dtype : {dtype} | paramètres : "
          f"{sum(p.numel() for p in model.parameters()):,}")
    header = f"{'taille':>10} | {'tokens':>7} | {'ms/forward':>10} | {'VRAM max (Mo)':>13} | statut"
    print(header)
    print("-" * len(header))

    for token in args.sizes:
        m, n = parse_size(token)
        status = "ok"
        try:
            A = torch.randn(1, m, n, device=device)
            B = torch.randn(1, m, n, device=device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=dtype, enabled=use_bf16
            ):
                for _ in range(args.warmup):
                    logits_x, logits_y = model(A, B)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(
                device_type=device.type, dtype=dtype, enabled=use_bf16
            ):
                for _ in range(args.iterations):
                    logits_x, logits_y = model(A, B)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms = 1000.0 * (time.perf_counter() - t0) / max(1, args.iterations)
            vram = (
                torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else float("nan")
            )
            px = torch.softmax(logits_x.float(), -1)
            py = torch.softmax(logits_y.float(), -1)
            assert logits_x.shape == (1, m) and logits_y.shape == (1, n)
            assert torch.allclose(px.sum(-1), torch.ones(1, device=device), atol=1e-4)
            assert torch.allclose(py.sum(-1), torch.ones(1, device=device), atol=1e-4)
            print(f"{f'{m}x{n}':>10} | {m*n:>7} | {ms:>10.2f} | {vram:>13.1f} | {status}")
        except RuntimeError as exc:  # OOM ou erreur de forme
            status = f"ECHEC: {str(exc).splitlines()[0][:60]}"
            print(f"{f'{m}x{n}':>10} | {m*n:>7} | {'-':>10} | {'-':>13} | {status}")
        finally:
            A = B = None
            logits_x = logits_y = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
