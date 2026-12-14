import logging
import os
import uuid
from functools import partial
from pathlib import Path
from typing import Optional

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from hsic import HSICSynergyLoss, compute_lambda_hsic
from module import ActionProbe, SIGReg
from resumable_sampler import ResumableDistributedSampler
from utils import (
    SyntheticWorldModelDataset,
    get_column_normalizer,
    get_img_preprocessor,
)

log = logging.getLogger(__name__)


class ResumableDatasetCallback(Callback):
    """Persists exact mid-epoch batch progress in checkpoints and restores the sampler.

    MUST be placed BEFORE ModelCheckpoint in `trainer.callbacks` so `batches_seen_in_epoch`
    is updated for the just-completed batch before `last.ckpt` is written.
    """

    def __init__(self, train_sampler: ResumableDistributedSampler):
        super().__init__()
        self.train_sampler = train_sampler
        self.batches_seen_in_epoch: int = 0
        self.last_epoch: int = 0
        self.resumed_epoch: Optional[int] = None

    def on_train_epoch_start(self, trainer, pl_module):
        cur_epoch = int(trainer.current_epoch)
        self.train_sampler.set_epoch(cur_epoch)
        full_batches = self.train_sampler.num_batches_per_rank()

        if (
            self.resumed_epoch is not None
            and cur_epoch == self.resumed_epoch
            and 0 < self.batches_seen_in_epoch <= full_batches
        ):
            self.train_sampler.set_resume(cur_epoch, self.batches_seen_in_epoch)
            if trainer.is_global_zero:
                print(
                    f"[LeWM] Resuming dataset mid-epoch: epoch={cur_epoch}, "
                    f"skipping {self.batches_seen_in_epoch}/{full_batches} completed batches/rank."
                )
            self.resumed_epoch = None
        else:
            self.batches_seen_in_epoch = 0
            self.train_sampler.set_resume(None, 0)
            self.resumed_epoch = None
        self.last_epoch = cur_epoch

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.batches_seen_in_epoch += 1
        self.last_epoch = int(trainer.current_epoch)

    def state_dict(self):
        return {
            "epoch": int(self.last_epoch),
            "batches_seen_in_epoch": int(self.batches_seen_in_epoch),
        }

    def load_state_dict(self, state_dict):
        self.last_epoch = int(state_dict.get("epoch", 0))
        self.batches_seen_in_epoch = int(state_dict.get("batches_seen_in_epoch", 0))
        self.resumed_epoch = self.last_epoch


class LatestStepCheckpointCallback(Callback):
    """Saves the latest inference weights (`weights_latest.pt`) every N train steps
    (never per epoch), and ensures final `last.ckpt` + `weights_latest.pt` are saved
    when training finishes.
    """

    def __init__(
        self,
        run_name: str,
        run_dir: Path,
        cfg,
        save_every_n_steps: int = 500,
    ):
        super().__init__()
        self.run_name = run_name
        self.run_dir = Path(run_dir)
        self.cfg = cfg
        self.save_every_n_steps = max(1, int(save_every_n_steps))
        self._last_saved_step: int = -1

    def _save_latest_weights(self, trainer, pl_module):
        step = int(trainer.global_step)
        if step <= 0 or step == self._last_saved_step:
            return
        if trainer.is_global_zero:
            from stable_worldmodel.wm.utils import save_pretrained

            save_pretrained(
                pl_module.model,
                run_name=self.run_name,
                config=self.cfg,
                filename="weights_latest.pt",
            )
        self._last_saved_step = step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = int(trainer.global_step)
        if step > 0 and step % self.save_every_n_steps == 0:
            self._save_latest_weights(trainer, pl_module)

    def on_fit_end(self, trainer, pl_module):
        step = int(trainer.global_step)
        if step > 0 and step != self._last_saved_step:
            trainer.save_checkpoint(str(self.run_dir / "last.ckpt"))
            self._save_latest_weights(trainer, pl_module)


def _get_or_create_wandb_id(run_dir: Path, auto_resume: bool) -> str:
    """Persist WandB run ID in run_dir so resumed sessions append to the same run."""
    id_file = run_dir / "wandb_run_id.txt"
    if auto_resume and id_file.exists():
        saved = id_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    new_id = uuid.uuid4().hex[:12]
    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        id_file.write_text(new_id, encoding="utf-8")
    return new_id


def _module_grad_norm(module: torch.nn.Module | None) -> torch.Tensor:
    """Compute global L2 gradient norm over all parameters of a module."""
    if module is None:
        return torch.tensor(0.0)
    grads = [
        p.grad.detach().float() for p in module.parameters() if p.grad is not None
    ]
    if not grads:
        try:
            device = next(module.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        return torch.tensor(0.0, device=device)
    return torch.norm(torch.stack([g.norm(2) for g in grads]), 2)


class LatentActionLeWMModule(spt.Module):
    """spt.Module subclass adding post-backward encoder and IDM gradient-norm logging."""

    def after_manual_backward(self):
        grad_dict = {
            "diag/grad_norm_encoder": _module_grad_norm(self.model.encoder),
            "diag/grad_norm_idm": _module_grad_norm(
                self.model.latent_action_encoder
            ),
        }
        batch_size = getattr(self, "_last_batch_size", None)
        self.log_dict(
            grad_dict,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            batch_size=batch_size,
        )


def lejepa_forward(self, batch, stage, cfg):
    """Encode observations, infer latent actions, predict next states, and compute losses."""

    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambda_sigreg = cfg.loss.sigreg.weight

    if "action" in batch and batch["action"].is_floating_point():
        # Replace NaN values with 0 (occurs at sequence boundaries)
        batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    output = self.model.encode(batch)

    emb = output["emb"]  # (B, T, d_z)
    a_t = output["latent_action"]  # (B, T - 1, d_a), un-detached from encoder

    z_t = emb[:, :-1]  # (B, T - 1, d_z)
    z_t1 = emb[:, 1:]  # (B, T - 1, d_z)

    ctx_emb = emb[:, :ctx_len]
    ctx_act = a_t[:, :ctx_len]

    tgt_emb = emb[:, n_preds:]  # (B, ctx_len, d_z), NO stop-grad (core LeWM)
    pred_emb = self.model.predict(ctx_emb, ctx_act)

    # Core LeWM losses
    pred_loss = (pred_emb - tgt_emb).pow(2).mean()
    sigreg_loss = self.sigreg(emb.transpose(0, 1))

    # Semi-gradient Distance Correlation / nHSIC synergy loss
    hsic_out = self.hsic_loss(a_t, z_t, z_t1)
    lambda_hsic = compute_lambda_hsic(
        current_epoch=self.current_epoch,
        target_lambda=cfg.hsic.weight,
        warmup_epochs=cfg.hsic.warmup_epochs,
    )

    wm_total_loss = (
        pred_loss
        + lambda_sigreg * sigreg_loss
        + lambda_hsic * hsic_out["hsic_total"]
    )

    output["pred_loss"] = pred_loss
    output["sigreg_loss"] = sigreg_loss
    output["hsic_zt"] = hsic_out["hsic_zt"]
    output["hsic_zt1"] = hsic_out["hsic_zt1"]
    output["hsic_total"] = hsic_out["hsic_total"]
    output["wm_total_loss"] = wm_total_loss
    output["lambda_hsic"] = lambda_hsic

    # Online Non-Linear Action Probe (strictly detached from world model)
    probe_out = None
    if hasattr(self, "action_probe") and self.action_probe is not None and "action" in batch:
        u_t = batch["action"][:, : a_t.size(1)]
        probe_out = self.action_probe.compute_loss_and_metrics(a_t.detach(), u_t)
        output["probe_loss"] = probe_out["loss"]
        output["probe_r2"] = probe_out["r2"]

    # Joint loss for manual_backward across disjoint optimizers (model_opt & probe_opt).
    # Because a_t is detached before ActionProbe, probe_loss produces ZERO gradients on self.model.
    if stage == "fit" and probe_out is not None:
        output["loss"] = wm_total_loss + probe_out["loss"]
    else:
        output["loss"] = wm_total_loss

    batch_size = emb.size(0)
    self._last_batch_size = batch_size

    if stage == "fit":
        a_det = a_t.detach().float()
        action_l2_norm = a_det.norm(p=2, dim=-1).mean()
        action_batch_std = (
            a_det.reshape(-1, a_det.size(-1)).std(dim=0, unbiased=False).mean()
        )

        log_dict = {
            "loss/total": wm_total_loss.detach(),
            "loss/jepa_pred": pred_loss.detach(),
            "loss/sigreg": sigreg_loss.detach(),
            "loss/hsic_zt": hsic_out["hsic_zt"].detach(),
            "loss/hsic_zt1": hsic_out["hsic_zt1"].detach(),
            "loss/hsic_total": hsic_out["hsic_total"].detach(),
            "diag/action_l2_norm": action_l2_norm,
            "diag/action_batch_std": action_batch_std,
            "diag/lambda_hsic": float(lambda_hsic),
        }
        if probe_out is not None:
            log_dict["probe/train_loss"] = probe_out["loss"].detach()
            log_dict["probe/train_r2"] = probe_out["r2"].detach()
        self.log_dict(
            log_dict,
            on_step=True,
            on_epoch=False,
            sync_dist=True,
            batch_size=batch_size,
        )
    else:
        val_log_dict = {
            "val/loss/total": wm_total_loss.detach(),
            "val/loss/jepa_pred": pred_loss.detach(),
            "val/loss/sigreg": sigreg_loss.detach(),
            "val/loss/hsic_zt": hsic_out["hsic_zt"].detach(),
            "val/loss/hsic_zt1": hsic_out["hsic_zt1"].detach(),
            "val/loss/hsic_total": hsic_out["hsic_total"].detach(),
        }
        if probe_out is not None:
            val_log_dict["probe/val_loss"] = probe_out["loss"].detach()
            val_log_dict["probe/val_r2"] = probe_out["r2"].detach()
        self.log_dict(
            val_log_dict,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

    return output


def _build_datasets(cfg):
    """Load configured dataset or fall back to deterministic synthetic trajectories."""
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    if cache_dir is not None and not Path(dataset_name).is_absolute():
        direct_path = Path(cache_dir) / dataset_name
        if direct_path.exists():
            dataset_name = str(direct_path)

    try:
        dataset = swm.data.load_dataset(
            dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
        )
        transforms = [
            get_img_preprocessor(
                source="pixels", target="pixels", img_size=cfg.img_size
            )
        ]

        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        env_action_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")
        transform = spt.data.transforms.Compose(*transforms)
        dataset.transform = transform

        rnd_gen = torch.Generator().manual_seed(cfg.seed)
        train_set, val_set = spt.data.random_split(
            dataset,
            lengths=[cfg.train_split, 1 - cfg.train_split],
            generator=rnd_gen,
        )
        return train_set, val_set, env_action_dim
    except Exception as exc:
        if not cfg.get("synthetic_fallback", False):
            raise
        log.warning(
            "Dataset '%s' could not be loaded (%s). Falling back to synthetic dataset.",
            dataset_name,
            exc,
        )
        env_action_dim = cfg.get("synthetic_action_dim")
        if env_action_dim is None:
            env_action_dim = int(cfg.data.dataset.frameskip) * 2
        num_steps = int(cfg.num_preds) + int(cfg.history_size)
        num_samples = int(cfg.get("synthetic_num_samples", 256))
        dataset = SyntheticWorldModelDataset(
            num_samples=num_samples,
            num_steps=num_steps,
            img_size=int(cfg.img_size),
            action_dim=int(env_action_dim),
            discrete=bool(cfg.probe.discrete),
            seed=int(cfg.seed),
        )
        rnd_gen = torch.Generator().manual_seed(cfg.seed)
        n_train = max(1, int(round(num_samples * cfg.train_split)))
        n_val = max(1, num_samples - n_train)
        if n_train + n_val > num_samples:
            n_train = num_samples - n_val
        train_set, val_set = torch.utils.data.random_split(
            dataset, lengths=[n_train, n_val], generator=rnd_gen
        )
        return train_set, val_set, int(env_action_dim)


def _build_wandb_logger(cfg, run_dir: Path, auto_resume: bool):
    """Instantiate WandbLogger supporting auto-resume IDs and offline/online mode."""
    if not cfg.wandb.enabled:
        return None

    wandb_cfg = dict(OmegaConf.to_container(cfg.wandb.config, resolve=True) or {})
    wandb_cfg.pop("id", None)
    wandb_cfg.pop("resume", None)
    mode = wandb_cfg.pop("mode", None)
    if mode is None:
        mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"

    if wandb_cfg.get("entity") in (None, "", "null", "lewm"):
        wandb_cfg["entity"] = None

    if mode == "offline":
        wandb_cfg["offline"] = True
        wandb_cfg.pop("entity", None)
    elif mode == "disabled":
        os.environ["WANDB_MODE"] = "disabled"
        wandb_cfg["offline"] = True
        wandb_cfg.pop("entity", None)
    else:
        wandb_cfg["offline"] = False

    wandb_id = _get_or_create_wandb_id(run_dir, auto_resume=auto_resume)
    logger = WandbLogger(id=wandb_id, resume="allow", **wandb_cfg)
    logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    return logger


@hydra.main(version_base=None, config_path="./config/train", config_name="lewm")
def run(cfg):
    #########################
    ##       dataset       ##
    #########################

    train_set, val_set, env_action_dim = _build_datasets(cfg)

    with open_dict(cfg):
        cfg.probe.env_action_dim = env_action_dim

    loader_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    if loader_cfg.get("num_workers", 0) == 0:
        loader_cfg["persistent_workers"] = False
        loader_cfg.pop("prefetch_factor", None)

    train_sampler = ResumableDistributedSampler(
        dataset_len=len(train_set),
        batch_size=cfg.loader.batch_size,
        seed=cfg.seed,
        shuffle=True,
        drop_last=True,
    )
    val_sampler = ResumableDistributedSampler(
        dataset_len=len(val_set),
        batch_size=cfg.loader.batch_size,
        seed=cfg.seed,
        shuffle=False,
        drop_last=False,
    )

    train = torch.utils.data.DataLoader(
        train_set,
        sampler=train_sampler,
        shuffle=False,
        drop_last=True,
        **loader_cfg,
    )
    val = torch.utils.data.DataLoader(
        val_set,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **loader_cfg,
    )

    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)
    action_probe = ActionProbe(
        latent_action_dim=int(cfg.latent_action_dim),
        env_action_dim=int(env_action_dim),
        hidden_dim=int(cfg.probe.hidden_dim),
        discrete=bool(cfg.probe.discrete),
    )
    hsic_loss = HSICSynergyLoss(
        mode=str(cfg.hsic.mode),
        sigmas=tuple(cfg.hsic.sigmas),
        dist_eps=float(cfg.hsic.dist_eps),
        eps=float(cfg.hsic.eps),
    )

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    grad_clip_val = trainer_kwargs.pop("gradient_clip_val", None)
    trainer_kwargs["use_distributed_sampler"] = False

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
            "interval": "epoch",
            "gradient_clip_val": grad_clip_val,
        },
        "probe_opt": {
            "modules": "action_probe",
            "optimizer": dict(cfg.probe.optimizer),
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
            "interval": "epoch",
            "gradient_clip_val": grad_clip_val,
        },
    }

    data_module = spt.data.DataModule(train=train, val=val)
    pl_module = LatentActionLeWMModule(
        model=world_model,
        action_probe=action_probe,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        hsic_loss=hsic_loss,
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    ##########################
    ##  checkpoint & resume ##
    ##########################

    run_id = cfg.get("subdir") or cfg.output_model_name
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"), run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    training_cfg = cfg.get("training", None) or {}
    auto_resume = bool(training_cfg.get("auto_resume", True))
    save_every_n_steps = int(training_cfg.get("save_every_n_steps", 500))

    last_ckpt = run_dir / "last.ckpt"
    resume_ckpt = str(last_ckpt) if (auto_resume and last_ckpt.exists()) else None
    if resume_ckpt:
        print(f"[LeWM] Auto-resuming training from {resume_ckpt}")
    else:
        print(f"[LeWM] Starting fresh training run in {run_dir}")

    logger = _build_wandb_logger(cfg, run_dir=run_dir, auto_resume=auto_resume)

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        OmegaConf.save(cfg, f)

    # IMPORTANT: ResumableDatasetCallback MUST come BEFORE ModelCheckpoint so
    # batches_seen_in_epoch includes the just-completed batch when last.ckpt is saved.
    resumable_cb = ResumableDatasetCallback(train_sampler=train_sampler)
    step_ckpt_cb = ModelCheckpoint(
        dirpath=str(run_dir),
        every_n_train_steps=save_every_n_steps,
        save_top_k=0,
        save_last=True,
        save_on_train_epoch_end=False,
        enable_version_counter=False,
    )
    latest_weights_cb = LatestStepCheckpointCallback(
        run_name=cfg.output_model_name,
        run_dir=run_dir,
        cfg=cfg.model,
        save_every_n_steps=save_every_n_steps,
    )

    pl.seed_everything(cfg.seed, workers=True)

    trainer = pl.Trainer(
        **trainer_kwargs,
        default_root_dir=str(run_dir),
        callbacks=[resumable_cb, step_ckpt_cb, latest_weights_cb],
        num_sanity_val_steps=0 if resume_ckpt else 1,
        logger=logger,
        enable_checkpointing=True,
    )
    trainer.gradient_clip_val_ = grad_clip_val
    trainer.gradient_clip_algorithm_ = "norm"

    try:
        trainer.fit(pl_module, datamodule=data_module, ckpt_path=resume_ckpt)
    finally:
        if trainer.is_global_zero:
            import json

            summary_out = {
                "epoch": int(trainer.current_epoch),
                "trainer/global_step": int(trainer.global_step),
            }
            for k, v in trainer.callback_metrics.items():
                if torch.is_tensor(v):
                    summary_out[k] = float(v.detach().cpu().item())
                elif isinstance(v, (int, float)):
                    summary_out[k] = float(v)
            if logger is not None:
                try:
                    for k, v in dict(logger.experiment.summary).items():
                        if isinstance(v, (int, float)):
                            summary_out[k] = float(v)
                except Exception:
                    pass
            (run_dir / "metrics_summary.json").write_text(
                json.dumps(summary_out, indent=2), encoding="utf-8"
            )
        if logger is not None:
            logger.experiment.finish()
    return


if __name__ == "__main__":
    run()
