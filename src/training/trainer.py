"""Boucle d'entraînement du projet.

Points imposés par le sujet et la contrainte 8 Go :
  - device choisi automatiquement (cuda si disponible) et journalisé ;
  - batching par taille avec budget d'attention (SizeBatchSampler) ;
  - précision mixte bfloat16 sous autocast, regret/gains calculés en float32 ;
  - accumulation de gradient, clipping, AdamW + warmup + cosinus ;
  - checkpoints réguliers (modèle, optimiseur, epoch, graine, config) et reprise ;
  - journalisation CSV (et TensorBoard optionnel) ;
  - contrainte « un batch = une seule taille (m, n) » via le sampler.
"""

from __future__ import annotations

import csv
import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..datasets.dataset import (
    EquilibriumDataset,
    SizeBatchSampler,
    collate_games,
    load_cache,
)
from ..eval.metrics import regrets_torch, success_rate
from ..losses.combined import NashLoss
from ..models.factory import build_model
from ..utils import ensure_dir, get_device, get_logger, save_config, set_seed
from .augment import swap_players_batch

logger = get_logger()

__all__ = ["Trainer", "cosine_with_warmup"]


def cosine_with_warmup(
    step: int, total_steps: int, base_lr: float, min_lr_frac: float, warmup_frac: float
) -> float:
    """Facteur de learning rate : warmup linéaire puis décroissance cosinus."""
    if total_steps <= 0:
        return base_lr
    warmup_steps = max(1, int(round(warmup_frac * total_steps)))
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    min_lr = base_lr * min_lr_frac
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _worker_init(worker_id: int) -> None:
    seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(seed)
    random.seed(seed)


class Trainer:
    def __init__(self, cfg: dict, device=None, run_dir: Optional[str | Path] = None):
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.seed = int(cfg.get("seed", 0))
        set_seed(self.seed)
        self.device = device or get_device(str(cfg.get("device", "auto")))

        # -- données ---------------------------------------------------- #
        data_cfg = cfg.get("data", {})
        cache_dir = data_cfg.get("cache_dir", "data/cache")
        train_groups = load_cache(cache_dir, splits=["train"])
        val_groups = load_cache(cache_dir, splits=["val"])
        if not train_groups:
            raise RuntimeError("Aucun groupe d'entraînement dans le cache.")
        if not val_groups:
            raise RuntimeError("Aucun groupe de validation dans le cache.")
        loss_weights = cfg.get("train", {}).get("loss_weights", {}) or {}
        self.train_ds = EquilibriumDataset(train_groups, loss_weights=loss_weights)
        self.val_ds = EquilibriumDataset(val_groups, loss_weights=loss_weights)

        batch_cfg = self.train_cfg.get("batch", {})
        budget = int(batch_cfg.get("attention_budget", 200_000))
        max_bs = int(batch_cfg.get("max_batch_size", 128))
        self.train_sampler = SizeBatchSampler(
            self.train_ds,
            attention_budget=budget,
            max_batch_size=max_bs,
            shuffle=True,
            seed=self.seed,
            drop_last=False,
        )
        self.val_sampler = SizeBatchSampler(
            self.val_ds,
            attention_budget=budget,
            max_batch_size=max_bs,
            shuffle=False,
            seed=self.seed,
            drop_last=False,
        )
        num_workers = int(self.train_cfg.get("num_workers", 0))
        pin_memory = self.device.type == "cuda"
        self.train_loader = DataLoader(
            self.train_ds,
            batch_sampler=self.train_sampler,
            collate_fn=collate_games,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
            worker_init_fn=_worker_init,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_sampler=self.val_sampler,
            collate_fn=collate_games,
            num_workers=0 if num_workers == 0 else min(2, num_workers),
            pin_memory=pin_memory,
        )

        # -- modèle ----------------------------------------------------- #
        self.model = build_model(cfg.get("model", {})).to(self.device)
        logger.info(
            "Modèle: %s, %d paramètres, tailles d'entraînement %s",
            cfg.get("model", {}).get("name", "axial"),
            getattr(self.model, "n_parameters", 0),
            self.train_ds.sizes(),
        )

        # -- perte / optimiseur ---------------------------------------- #
        loss_cfg = cfg.get("loss", {})
        self.loss_fn = NashLoss(
            w_regret=float(loss_cfg.get("w_regret", 1.0)),
            w_gain=float(loss_cfg.get("w_gain", 0.1)),
            w_entropy=float(loss_cfg.get("w_entropy", 0.0)),
            normalize_games=bool(loss_cfg.get("normalize_games", True)),
        )
        opt_cfg = self.train_cfg.get("optimizer", {})
        self.base_lr = float(opt_cfg.get("lr", 3e-4))
        betas = opt_cfg.get("betas", [0.9, 0.999])
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.base_lr,
            weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
            betas=(float(betas[0]), float(betas[1])),
        )

        # -- AMP -------------------------------------------------------- #
        precision = str(self.train_cfg.get("precision", "bf16"))
        amp_requested = bool(self.train_cfg.get("amp", True))
        self.amp_enabled = amp_requested and self.device.type == "cuda"
        self.amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        self.use_scaler = self.amp_enabled and self.amp_dtype == torch.float16
        if self.use_scaler:
            try:
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
            except TypeError:  # ancienne API
                self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        else:
            self.scaler = None
        logger.info(
            "AMP: %s (precision=%s, scaler=%s)",
            self.amp_enabled,
            precision,
            self.use_scaler,
        )

        self.grad_accum = max(1, int(self.train_cfg.get("grad_accum_steps", 1)))
        self.grad_clip = float(self.train_cfg.get("grad_clip", 1.0))

        # Augmentation par échange des joueurs (symétrie exacte du problème).
        augment_cfg = self.train_cfg.get("augment", {})
        self.p_swap = float(augment_cfg.get("player_swap", 0.0))
        self.aug_rng = np.random.default_rng(self.seed + 17)

        # EMA des poids : évaluation et sélection du meilleur checkpoint sur l'EMA.
        ema_cfg = self.train_cfg.get("ema", {})
        self.use_ema = bool(ema_cfg.get("enabled", True))
        self.ema_decay = float(ema_cfg.get("decay", 0.995))
        if self.use_ema:
            import copy

            self.ema_model = copy.deepcopy(self.model).eval()
            for p in self.ema_model.parameters():
                p.requires_grad_(False)
        logger.info(
            "Augmentation: échange joueurs p=%.2f | EMA: %s (decay=%.4f)",
            self.p_swap,
            self.use_ema,
            self.ema_decay,
        )
        self.epochs = int(self.train_cfg.get("epochs", 30))
        sched = self.train_cfg.get("scheduler", {})
        self.warmup_frac = float(sched.get("warmup_frac", 0.05))
        self.min_lr_frac = float(sched.get("min_lr_frac", 0.05))
        self.steps_per_epoch = math.ceil(len(self.train_loader) / self.grad_accum)
        self.total_steps = max(1, self.steps_per_epoch * self.epochs)

        # -- sorties ---------------------------------------------------- #
        self.run_name = str(self.train_cfg.get("run_name", "run"))
        if run_dir is not None:
            self.run_dir = ensure_dir(run_dir)
        else:
            base = Path(self.train_cfg.get("checkpoints_dir", "checkpoints"))
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.run_dir = ensure_dir(base / f"{self.run_name}_{stamp}")
        save_config(cfg, self.run_dir / "config.yaml")
        self.train_log_path = self.run_dir / "train_log.csv"
        self.val_log_path = self.run_dir / "val_log.csv"
        self._init_csv(self.train_log_path, [
            "epoch", "step", "lr", "loss", "regret", "regret1", "regret2",
            "regret_max", "gain_mse", "entropy", "elapsed_s",
        ])
        self._init_csv(self.val_log_path, [
            "epoch", "val_loss", "val_regret_mean", "val_regret_max",
            "val_success@0.01", "val_gain_mae", "elapsed_s",
        ])

        self.best_val_regret = float("inf")
        self.global_step = 0
        self.start_epoch = 0
        self.patience = int(self.train_cfg.get("early_stopping_patience", 0))
        self._epochs_without_improvement = 0

        # -- TensorBoard optionnel ------------------------------------- #
        self.tb = None
        if bool(self.train_cfg.get("tensorboard", False)):
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb = SummaryWriter(str(self.run_dir / "tensorboard"))
                logger.info("TensorBoard activé.")
            except Exception as exc:
                logger.warning("TensorBoard indisponible (%s), CSV seul.", exc)

        logger.info(
            "Entraînement : %d epochs, %d batches/epoch, %d pas d'optimiseur/epoch",
            self.epochs,
            len(self.train_loader),
            self.steps_per_epoch,
        )
        logger.info("Sorties : %s", self.run_dir)

    # ------------------------------------------------------------------ #
    # Utilitaires
    # ------------------------------------------------------------------ #
    @staticmethod
    def _init_csv(path: Path, fields):
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(fields)

    def _write_csv(self, path: Path, row: dict) -> None:
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(list(row.values()))

    def _move(self, batch: dict) -> dict:
        out = dict(batch)
        for key in ("A", "B", "x_ref", "y_ref", "u1_ref", "u2_ref", "loss_weight"):
            if key in batch:
                out[key] = batch[key].to(self.device, non_blocking=True)
        return out

    def _batch_lr(self, step: int) -> float:
        return cosine_with_warmup(
            step, self.total_steps, self.base_lr, self.min_lr_frac, self.warmup_frac
        )

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        )

    # ------------------------------------------------------------------ #
    # Entraînement
    # ------------------------------------------------------------------ #
    def train(self) -> dict:
        for epoch in range(self.start_epoch, self.epochs):
            self.train_sampler.set_epoch(epoch)
            t0 = time.perf_counter()
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate()
            epoch_time = time.perf_counter() - t0
            if self.tb is not None:
                for key, value in val_metrics.items():
                    if isinstance(value, (int, float)):
                        self.tb.add_scalar(f"val/{key}", value, epoch)
                self.tb.add_scalar("train/loss", train_metrics["loss"], epoch)
                self.tb.add_scalar("train/regret", train_metrics["regret"], epoch)
            self._write_csv(
                self.val_log_path,
                {
                    "epoch": epoch,
                    "val_loss": val_metrics["val_loss"],
                    "val_regret_mean": val_metrics["val_regret_mean"],
                    "val_regret_max": val_metrics["val_regret_max"],
                    "val_success@0.01": val_metrics["val_success@0.01"],
                    "val_gain_mae": val_metrics["val_gain_mae"],
                    "elapsed_s": time.perf_counter() - t0,
                },
            )
            logger.info(
                "Epoch %d/%d | train loss %.4e regret %.4e | val regret %.4e "
                "max %.4e success@0.01 %.1f%% | %.1fs",
                epoch + 1,
                self.epochs,
                train_metrics["loss"],
                train_metrics["regret"],
                val_metrics["val_regret_mean"],
                val_metrics["val_regret_max"],
                100.0 * val_metrics["val_success@0.01"],
                epoch_time,
            )

            improved = val_metrics["val_regret_mean"] < self.best_val_regret
            if improved:
                self.best_val_regret = float(val_metrics["val_regret_mean"])
                self._epochs_without_improvement = 0
                self.save_checkpoint("best.pt", epoch)
            else:
                self._epochs_without_improvement += 1

            save_every = int(self.train_cfg.get("save_every_epochs", 1))
            if (epoch + 1) % max(1, save_every) == 0 or epoch == self.epochs - 1:
                self.save_checkpoint("last.pt", epoch)

            if self.patience > 0 and self._epochs_without_improvement >= self.patience:
                logger.info(
                    "Early stopping : pas d'amélioration depuis %d epochs.",
                    self.patience,
                )
                break

        if self.tb is not None:
            self.tb.close()
        logger.info("Entraînement terminé. Meilleur regret val = %.4e", self.best_val_regret)
        return {"best_val_regret": self.best_val_regret, "run_dir": str(self.run_dir)}

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        keys = ("loss", "regret", "regret1", "regret2", "regret_max", "gain_mse", "entropy")
        sums = {k: 0.0 for k in keys}       # fenêtre courante (logging)
        epoch_sums = {k: 0.0 for k in keys}  # cumul sur toute l'epoch
        n_games = 0
        epoch_games = 0
        log_every = int(self.train_cfg.get("log_every", 20))
        t0 = time.perf_counter()

        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(self.train_loader):
            batch = self._move(batch)
            if self.p_swap > 0.0 and float(self.aug_rng.random()) < self.p_swap:
                batch = swap_players_batch(batch)
            with self._autocast():
                logits_x, logits_y = self.model(batch["A"], batch["B"])
            out = self.loss_fn(
                logits_x,
                logits_y,
                batch["A"],
                batch["B"],
                u1_ref=batch["u1_ref"],
                u2_ref=batch["u2_ref"],
                weights=batch.get("loss_weight"),
            )
            loss = out["loss"] / self.grad_accum

            if self.use_scaler:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            bs = batch["A"].shape[0]
            for key in sums:
                value = float(out[key].item()) * bs
                sums[key] += value
                epoch_sums[key] += value
            n_games += bs
            epoch_games += bs

            if (i + 1) % self.grad_accum == 0 or (i + 1) == len(self.train_loader):
                lr = self._batch_lr(self.global_step)
                self._set_lr(lr)
                if self.use_scaler:
                    self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                if self.use_scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                if self.use_ema:
                    self._update_ema()

            if log_every > 0 and (i + 1) % log_every == 0:
                avg = {k: v / max(1, n_games) for k, v in sums.items()}
                logger.info(
                    "  epoch %d | batch %d/%d | loss %.4e regret %.4e | lr %.2e | %.0fs",
                    epoch + 1,
                    i + 1,
                    len(self.train_loader),
                    avg["loss"],
                    avg["regret"],
                    self._batch_lr(self.global_step),
                    time.perf_counter() - t0,
                )
                self._write_csv(
                    self.train_log_path,
                    {
                        "epoch": epoch,
                        "step": self.global_step,
                        "lr": self._batch_lr(self.global_step),
                        **avg,
                        "elapsed_s": time.perf_counter() - t0,
                    },
                )
                sums = {k: 0.0 for k in sums}
                n_games = 0

        # Ligne de fin d'epoch (même si le nombre de batches n'est pas un multiple de log_every)
        if n_games > 0:
            avg = {k: v / n_games for k, v in sums.items()}
            self._write_csv(
                self.train_log_path,
                {
                    "epoch": epoch,
                    "step": self.global_step,
                    "lr": self._batch_lr(self.global_step),
                    **avg,
                    "elapsed_s": time.perf_counter() - t0,
                },
            )
        if epoch_games == 0:
            return {k: float("nan") for k in keys}
        return {k: v / epoch_games for k, v in epoch_sums.items()}

    @torch.no_grad()
    def _update_ema(self) -> None:
        for ema_p, p in zip(self.ema_model.parameters(), self.model.parameters()):
            ema_p.mul_(self.ema_decay).add_(p.detach(), alpha=1.0 - self.ema_decay)
        for ema_b, b in zip(self.ema_model.buffers(), self.model.buffers()):
            ema_b.copy_(b)

    @torch.no_grad()
    def _validate(self) -> dict:
        eval_model = self.ema_model if self.use_ema else self.model
        eval_model.eval()
        total_regret: list[torch.Tensor] = []
        total_regret_max = 0.0
        total_loss = 0.0
        total_gain_abs = 0.0
        n_games = 0

        for batch in self.val_loader:
            batch = self._move(batch)
            with self._autocast():
                logits_x, logits_y = eval_model(batch["A"], batch["B"])
            out = self.loss_fn(
                logits_x,
                logits_y,
                batch["A"],
                batch["B"],
                u1_ref=batch["u1_ref"],
                u2_ref=batch["u2_ref"],
            )
            r1, r2 = regrets_torch(
                batch["A"],
                batch["B"],
                out["x"],
                out["y"],
            )
            regret = r1 + r2
            total_regret.append(regret.detach().cpu())
            total_regret_max = max(total_regret_max, float(regret.max().item()))
            bs = batch["A"].shape[0]
            total_loss += float(out["loss"].item()) * bs
            u1 = out["u1"]
            u2 = out["u2"]
            gain_abs = (u1 - batch["u1_ref"]).abs() + (u2 - batch["u2_ref"]).abs()
            total_gain_abs += float(gain_abs.mean().item()) * bs
            n_games += bs

        regrets = torch.cat(total_regret).numpy() if total_regret else np.zeros(0)
        return {
            "val_loss": total_loss / max(1, n_games),
            "val_regret_mean": float(regrets.mean()) if regrets.size else float("nan"),
            "val_regret_max": total_regret_max,
            "val_success@0.01": success_rate(regrets, 0.01),
            "val_gain_mae": total_gain_abs / max(1, n_games),
        }

    # ------------------------------------------------------------------ #
    # Checkpoints
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, name: str, epoch: int) -> None:
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "global_step": self.global_step,
            "best_val_regret": self.best_val_regret,
            "config": self.cfg,
            "seed": self.seed,
            "model_cfg": self.cfg.get("model", {}),
        }
        if self.scaler is not None:
            payload["scaler"] = self.scaler.state_dict()
        if self.use_ema:
            payload["ema"] = self.ema_model.state_dict()
        path = self.run_dir / name
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        if self.use_ema:
            if payload.get("ema") is not None:
                self.ema_model.load_state_dict(payload["ema"])
            else:
                # Ancien checkpoint sans EMA : on repart des poids du modèle.
                self.ema_model.load_state_dict(payload["model"])
        try:
            self.optimizer.load_state_dict(payload["optimizer"])
        except Exception as exc:
            logger.warning("Optimiseur non rechargé (%s).", exc)
        if self.scaler is not None and "scaler" in payload:
            self.scaler.load_state_dict(payload["scaler"])
        self.start_epoch = int(payload.get("epoch", -1)) + 1
        self.global_step = int(payload.get("global_step", 0))
        self.best_val_regret = float(payload.get("best_val_regret", float("inf")))
        logger.info(
            "Reprise depuis %s : epoch %d, step %d, best val regret %.4e",
            path,
            self.start_epoch,
            self.global_step,
            self.best_val_regret,
        )
