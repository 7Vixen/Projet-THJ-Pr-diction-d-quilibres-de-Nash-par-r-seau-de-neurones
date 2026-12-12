"""Test d'intégration minimal : génération -> entraînement 1 epoch -> checkpoint."""

import pytest

torch = pytest.importorskip("torch")

from src.datasets.build import build_cache  # noqa: E402
from src.training.trainer import Trainer  # noqa: E402

CFG = {
    "seed": 0,
    "device": "cpu",
    "data": {
        "cache_dir": "",
        "generation": {
            "base_seed": 0,
            "max_labels": 3,
            "train": [
                {"family": "random_uniform", "sizes": [[2, 2], [3, 3]], "n_games": 3},
                {"family": "matching_pennies", "sizes": [[3, 3]], "n_games": 2,
                 "kwargs": {"ratio": 8.0}},
            ],
            "val": [
                {"family": "random_uniform", "sizes": [[2, 2], [3, 3]], "n_games": 2},
            ],
        },
    },
    "model": {
        "name": "axial",
        "d_model": 16,
        "n_heads": 2,
        "n_blocks": 1,
        "dropout": 0.0,
        "output_mode": "separate",
        "normalize_inputs": True,
    },
    "loss": {"w_regret": 1.0, "w_gain": 0.1, "w_entropy": 0.0},
    "train": {
        "run_name": "smoke",
        "epochs": 1,
        "batch": {"attention_budget": 2000, "max_batch_size": 8},
        "optimizer": {"lr": 1e-3, "weight_decay": 0.0},
        "scheduler": {"warmup_frac": 0.1, "min_lr_frac": 0.1},
        "grad_clip": 1.0,
        "grad_accum_steps": 2,
        "amp": False,
        "precision": "bf16",
        "num_workers": 0,
        "log_every": 100,
        "save_every_epochs": 1,
        "checkpoints_dir": "",
    },
}


def test_trainer_smoke(tmp_path):
    import copy

    cfg = copy.deepcopy(CFG)
    cache_dir = tmp_path / "cache"
    cfg["data"]["cache_dir"] = str(cache_dir)
    cfg["train"]["checkpoints_dir"] = str(tmp_path / "ckpt")
    build_cache(cfg, workers=1)

    run_dir = tmp_path / "run"
    trainer = Trainer(cfg, device=torch.device("cpu"), run_dir=run_dir)
    result = trainer.train()

    assert result["best_val_regret"] == result["best_val_regret"]  # pas NaN
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "val_log.csv").exists()


def test_checkpoint_resume(tmp_path):
    import copy

    cfg = copy.deepcopy(CFG)
    cfg["data"]["cache_dir"] = str(tmp_path / "cache")
    cfg["train"]["checkpoints_dir"] = str(tmp_path / "ckpt")
    cfg["train"]["epochs"] = 2
    build_cache(cfg, workers=1)

    run_dir = tmp_path / "run"
    trainer = Trainer(cfg, device=torch.device("cpu"), run_dir=run_dir)
    trainer.epochs = 1
    trainer.total_steps = max(1, trainer.steps_per_epoch * 1)
    trainer.train()

    trainer2 = Trainer(cfg, device=torch.device("cpu"), run_dir=run_dir)
    trainer2.load_checkpoint(run_dir / "last.pt")
    assert trainer2.start_epoch >= 1
    trainer2.train()  # reprend sans erreur
