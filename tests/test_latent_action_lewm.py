"""Verification and sanity tests for Latent-Action LeWM."""

from functools import partial
from types import SimpleNamespace
import sys
from pathlib import Path

import lightning as pl
from lightning.pytorch.loggers import Logger
from omegaconf import OmegaConf
import pytest
import stable_pretraining as spt
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hsic import HSICSynergyLoss, compute_lambda_hsic, dcor_squared, multiscale_rbf_nhsic
from jepa import JEPA
from module import ActionProbe, ARPredictor, LatentActionEncoder, MLP, SIGReg
from train import LatentActionLeWMModule, lejepa_forward
from utils import SyntheticWorldModelDataset


class TinyEncoder(nn.Module):
    """Lightweight ViT-compatible encoder stub for fast unit tests."""

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=4),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, embed_dim),
        )

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = True):
        cls_token = self.net(x).unsqueeze(1)  # (N, 1, embed_dim)
        return SimpleNamespace(last_hidden_state=cls_token)


class RecordingLogger(Logger):
    """Minimal Lightning logger that records every logged metric key and value."""

    def __init__(self):
        super().__init__()
        self.records: list[dict[str, float]] = []

    @property
    def name(self) -> str:
        return "recording"

    @property
    def version(self) -> str:
        return "0"

    def log_hyperparams(self, params):
        pass

    def log_metrics(self, metrics, step=None):
        self.records.append(dict(metrics))

    def all_keys(self) -> set[str]:
        keys = set()
        for rec in self.records:
            keys.update(rec.keys())
        return keys


def _build_tiny_jepa(embed_dim: int = 64, latent_action_dim: int = 16, history_size: int = 3):
    encoder = TinyEncoder(embed_dim=embed_dim)
    predictor = ARPredictor(
        num_frames=history_size,
        depth=2,
        heads=4,
        mlp_dim=128,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        action_dim=latent_action_dim,
        dim_head=16,
    )
    idm = LatentActionEncoder(
        embed_dim=embed_dim,
        latent_action_dim=latent_action_dim,
        hidden_dim=64,
        num_layers=2,
    )
    projector = MLP(embed_dim, 128, embed_dim, norm_fn=nn.LayerNorm)
    pred_proj = MLP(embed_dim, 128, embed_dim, norm_fn=nn.LayerNorm)
    return JEPA(
        encoder=encoder,
        predictor=predictor,
        latent_action_encoder=idm,
        projector=projector,
        pred_proj=pred_proj,
    )


# ---------------------------------------------------------------------------
# 1. Antisymmetry Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_layers", [2, 3])
def test_latent_action_encoder_antisymmetry(num_layers: int):
    torch.manual_seed(42)
    d_z, d_a = 64, 16
    phi = LatentActionEncoder(
        embed_dim=d_z, latent_action_dim=d_a, hidden_dim=128, num_layers=num_layers
    )
    phi.train()

    z_t = torch.randn(8, 3, d_z)
    z_t1 = torch.randn(8, 3, d_z)

    # phi(z_t, z_t) == 0
    zero_act = phi(z_t, z_t)
    assert zero_act.shape == (8, 3, d_a)
    assert torch.allclose(zero_act, torch.zeros_like(zero_act), atol=1e-6)

    # phi(z_t, z_{t+1}) == -phi(z_{t+1}, z_t)
    fwd = phi(z_t, z_t1)
    rev = phi(z_t1, z_t)
    assert torch.allclose(fwd, -rev, atol=1e-6)
    # Non-trivial output for distinct inputs
    assert fwd.abs().max() > 1e-3

    # Sequence API: (B, T, d_z) -> (B, T - 1, d_a)
    z_seq = torch.randn(4, 5, d_z)
    a_seq = phi(z_seq)
    assert a_seq.shape == (4, 4, d_a)
    assert torch.allclose(a_seq, phi(z_seq[:, :-1], z_seq[:, 1:]), atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Gradient Isolation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dcor", "multiscale_rbf"])
def test_synergy_loss_semi_gradient_isolation(mode: str):
    torch.manual_seed(0)
    model = _build_tiny_jepa(embed_dim=32, latent_action_dim=8, history_size=3)
    hsic_loss = HSICSynergyLoss(mode=mode)

    # (a) Direct leaf test: zero direct gradient through detached references z_t, z_{t+1}
    a_leaf = torch.randn(6, 3, 8, requires_grad=True)
    z_t_leaf = torch.randn(6, 3, 32, requires_grad=True)
    z_t1_leaf = torch.randn(6, 3, 32, requires_grad=True)

    out_leaf = hsic_loss(a_leaf, z_t_leaf, z_t1_leaf)
    out_leaf["hsic_total"].backward()

    assert a_leaf.grad is not None and a_leaf.grad.abs().sum() > 0
    assert z_t_leaf.grad is None, "z_t reference must be detached inside HSICSynergyLoss"
    assert z_t1_leaf.grad is None, "z_{t+1} reference must be detached inside HSICSynergyLoss"

    # (b) End-to-end test: backward on L_synergy gives non-zero grads on phi and encoder via a_t
    pixels = torch.randn(6, 4, 3, 32, 32)
    model.zero_grad()
    info = model.encode({"pixels": pixels})
    emb = info["emb"]
    a_t = info["latent_action"]
    synergy = hsic_loss(a_t, emb[:, :-1], emb[:, 1:])["hsic_total"]
    synergy.backward()

    idm_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.latent_action_encoder.parameters()
        if p.grad is not None
    )
    enc_grad_norm = sum(
        p.grad.abs().sum().item()
        for p in model.encoder.parameters()
        if p.grad is not None
    )
    assert idm_grad_norm > 0.0, "IDM (phi) must receive non-zero gradients from L_synergy"
    assert enc_grad_norm > 0.0, "Encoder must receive non-zero gradients from L_synergy via a_t"

    # (c) Exact equivalence check: encoder gradients match when references are pre-detached clones
    enc_grads_auto = [p.grad.detach().clone() for p in model.encoder.parameters()]
    model.zero_grad()
    info2 = model.encode({"pixels": pixels})
    emb2 = info2["emb"]
    a_t2 = info2["latent_action"]
    synergy_ref_detached = hsic_loss(
        a_t2, emb2[:, :-1].detach().clone(), emb2[:, 1:].detach().clone()
    )["hsic_total"]
    synergy_ref_detached.backward()
    enc_grads_explicit = [p.grad.detach().clone() for p in model.encoder.parameters()]

    for g1, g2 in zip(enc_grads_auto, enc_grads_explicit):
        assert torch.allclose(g1, g2, atol=1e-6)


@pytest.mark.parametrize("discrete", [False, True])
def test_action_probe_gradient_isolation(discrete: bool):
    torch.manual_seed(1)
    model = _build_tiny_jepa(embed_dim=32, latent_action_dim=8, history_size=3)
    env_action_dim = 5
    probe = ActionProbe(
        latent_action_dim=8, env_action_dim=env_action_dim, hidden_dim=64, discrete=discrete
    )

    pixels = torch.randn(4, 4, 3, 32, 32)
    u_t = (
        torch.randint(0, env_action_dim, (4, 3))
        if discrete
        else torch.randn(4, 3, env_action_dim)
    )

    model.zero_grad()
    probe.zero_grad()

    info = model.encode({"pixels": pixels})
    a_t = info["latent_action"]
    # Also run predictor to verify ARPredictor receives zero gradients from probe
    _ = model.predict(info["emb"][:, :3], a_t[:, :3])

    probe_out = probe.compute_loss_and_metrics(a_t, u_t)
    probe_out["loss"].backward()

    # Probe parameters MUST receive non-zero gradients
    probe_grad_sum = sum(
        p.grad.abs().sum().item() for p in probe.parameters() if p.grad is not None
    )
    assert probe_grad_sum > 0.0

    # Encoder, IDM (phi), ARPredictor, projector, pred_proj MUST receive ZERO gradients
    for name, p in model.named_parameters():
        assert p.grad is None or torch.all(p.grad == 0), (
            f"World model parameter '{name}' received non-zero gradient from ActionProbe!"
        )


# ---------------------------------------------------------------------------
# 3. Numerical Stability Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dcor", "multiscale_rbf"])
def test_hsic_numerical_stability_and_range(mode: str):
    torch.manual_seed(7)
    loss_fn = HSICSynergyLoss(mode=mode)

    # Case 1: Normal distinct tensors
    x = torch.randn(8, 3, 16, requires_grad=True)
    y = torch.randn(8, 3, 32)
    val_indep = loss_fn.compute_dependence(x, y)
    val_same = loss_fn.compute_dependence(x, x.detach())
    assert torch.isfinite(val_indep) and 0.0 <= val_indep.item() <= 1.0
    assert torch.isfinite(val_same) and 0.0 <= val_same.item() <= 1.0
    assert val_same.item() > val_indep.item()

    # Case 2: All-identical vectors in batch
    x_ident = torch.ones(6, 3, 16, requires_grad=True)
    y_ident = torch.ones(6, 3, 32)
    val_ident = loss_fn.compute_dependence(x_ident, y_ident)
    assert torch.isfinite(val_ident) and 0.0 <= val_ident.item() <= 1.0
    val_ident.backward()
    assert x_ident.grad is not None and torch.isfinite(x_ident.grad).all()

    # Case 3: All-zero vectors
    x_zero = torch.zeros(6, 3, 16, requires_grad=True)
    y_zero = torch.zeros(6, 3, 32)
    val_zero = loss_fn.compute_dependence(x_zero, y_zero)
    assert torch.isfinite(val_zero) and 0.0 <= val_zero.item() <= 1.0
    val_zero.backward()
    assert x_zero.grad is not None and torch.isfinite(x_zero.grad).all()

    # Case 4: Near-zero inputs
    x_tiny = (1e-7 * torch.randn(6, 3, 16)).requires_grad_(True)
    y_tiny = 1e-7 * torch.randn(6, 3, 32)
    val_tiny = loss_fn.compute_dependence(x_tiny, y_tiny)
    assert torch.isfinite(val_tiny) and 0.0 <= val_tiny.item() <= 1.0
    val_tiny.backward()
    assert x_tiny.grad is not None and torch.isfinite(x_tiny.grad).all()

    # Case 5: Duplicate rows mixed with distinct rows (critical for dcor sqrt gradient)
    base = torch.randn(8, 16)
    base[1] = base[0]
    base[3] = base[2]
    x_dup = base.clone().detach().requires_grad_(True)
    y_dup = torch.randn(8, 32)
    val_dup = loss_fn.compute_dependence(x_dup, y_dup)
    assert torch.isfinite(val_dup) and 0.0 <= val_dup.item() <= 1.0
    val_dup.backward()
    assert x_dup.grad is not None and torch.isfinite(x_dup.grad).all()
    assert x_dup.grad.abs().sum() > 0


def test_lambda_hsic_warmup_schedule():
    assert compute_lambda_hsic(0, 0.2, 5) == pytest.approx(0.0)
    assert compute_lambda_hsic(1, 0.2, 5) == pytest.approx(0.04)
    assert compute_lambda_hsic(5, 0.2, 5) == pytest.approx(0.2)
    assert compute_lambda_hsic(10, 0.2, 5) == pytest.approx(0.2)
    assert compute_lambda_hsic(0, 0.2, 0) == pytest.approx(0.2)


# ---------------------------------------------------------------------------
# 4. 10-Step Training + Validation Dry Run & Metric Key Verification
# ---------------------------------------------------------------------------


def test_ten_step_training_and_validation_dry_run():
    torch.manual_seed(123)

    cfg = OmegaConf.create(
        {
            "history_size": 3,
            "num_preds": 1,
            "embed_dim": 32,
            "latent_action_dim": 8,
            "loss": {
                "sigreg": {
                    "weight": 0.09,
                    "kwargs": {"knots": 17, "num_proj": 64},
                }
            },
            "hsic": {
                "mode": "dcor",
                "weight": 0.1,
                "warmup_epochs": 0,
                "sigmas": [0.25, 0.5, 1.0, 2.0],
                "dist_eps": 1e-8,
                "eps": 1e-6,
            },
            "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-3},
            "probe": {
                "hidden_dim": 64,
                "discrete": False,
                "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
            },
        }
    )

    world_model = _build_tiny_jepa(embed_dim=32, latent_action_dim=8, history_size=3)
    action_probe = ActionProbe(
        latent_action_dim=8, env_action_dim=4, hidden_dim=64, discrete=False
    )
    hsic_loss = HSICSynergyLoss(mode=cfg.hsic.mode)

    optimizers = {
        "model_opt": {
            "modules": "model",
            "optimizer": dict(cfg.optimizer),
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
            "interval": "epoch",
        },
        "probe_opt": {
            "modules": "action_probe",
            "optimizer": dict(cfg.probe.optimizer),
            "scheduler": {"type": "ConstantLR", "factor": 1.0},
            "interval": "epoch",
        },
    }

    pl_module = LatentActionLeWMModule(
        model=world_model,
        action_probe=action_probe,
        sigreg=SIGReg(**cfg.loss.sigreg.kwargs),
        hsic_loss=hsic_loss,
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
    )

    train_ds = SyntheticWorldModelDataset(
        num_samples=40, num_steps=4, img_size=32, action_dim=4, seed=10
    )
    val_ds = SyntheticWorldModelDataset(
        num_samples=12, num_steps=4, img_size=32, action_dim=4, seed=20
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=4, shuffle=False)

    rec_logger = RecordingLogger()
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        max_steps=10,
        limit_val_batches=2,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        logger=rec_logger,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    trainer.fit(pl_module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    expected_keys = {
        "loss/total",
        "loss/jepa_pred",
        "loss/sigreg",
        "loss/hsic_zt",
        "loss/hsic_zt1",
        "loss/hsic_total",
        "probe/train_loss",
        "probe/train_r2",
        "probe/val_loss",
        "probe/val_r2",
        "diag/action_l2_norm",
        "diag/action_batch_std",
        "diag/lambda_hsic",
        "diag/grad_norm_encoder",
        "diag/grad_norm_idm",
    }
    logged_keys = rec_logger.all_keys()
    missing = expected_keys - logged_keys
    assert not missing, f"Missing expected logged keys: {sorted(missing)}"

    # Verify all logged numeric values for expected keys are finite
    for rec in rec_logger.records:
        for k in expected_keys:
            if k in rec:
                val = float(rec[k])
                assert torch.isfinite(torch.tensor(val)), f"Non-finite logged value for {k}: {val}"
