"""Unit tests for Belief-State LeWM with embedding predictor (emb_predictor)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jepa import JEPA
from module import BeliefEncoder, BeliefPredictor, Embedder, MLP, SIGReg


class DummyViT(nn.Module):
    """Minimal ViT-like encoder returning .last_hidden_state[:, 0] as CLS token."""

    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(3 * 4 * 4, embed_dim),
        )

    def forward(self, pixels, interpolate_pos_encoding: bool = True):
        cls = self.net(pixels).unsqueeze(1)  # (N, 1, D)
        return SimpleNamespace(last_hidden_state=cls)


def build_model(embed_dim: int = 32, num_frames: int = 4, action_dim: int = 10, with_emb_pred: bool = True):
    encoder = DummyViT(embed_dim=embed_dim)
    projector = MLP(embed_dim, hidden_dim=64, output_dim=embed_dim, norm_fn=nn.BatchNorm1d)
    belief_encoder = BeliefEncoder(
        num_frames=num_frames,
        depth=2,
        heads=4,
        mlp_dim=64,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        dim_head=8,
        dropout=0.0,
    )
    predictor = BeliefPredictor(
        depth=2,
        mlp_dim=64,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        cond_dim=embed_dim,
        dropout=0.0,
    )
    pred_proj = MLP(embed_dim, hidden_dim=64, output_dim=embed_dim, norm_fn=nn.BatchNorm1d)
    action_encoder = Embedder(input_dim=action_dim, smoothed_dim=action_dim, emb_dim=embed_dim, mlp_scale=2)
    emb_predictor = (
        MLP(embed_dim, hidden_dim=64, output_dim=embed_dim) if with_emb_pred else None
    )
    return JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
        belief_encoder=belief_encoder,
        emb_predictor=emb_predictor,
    )


def run_training_step(model, sigreg, batch, emb_pred_weight: float = 1.0):
    """Mirrors lejepa_forward in train.py without requiring Lightning/Hydra."""
    output = model.encode(batch)
    belief = output["belief"]
    frame_emb = output["frame_emb"]
    act_emb = output["act_emb"]
    T = belief.size(1)

    sq_errors = []
    emb_sq_errors = []
    pred = belief[:, :-1]
    for k in range(1, T):
        state_in = pred if k == 1 else pred[:, :-1]
        act_in = act_emb[:, k - 1 : T - 1]
        pred = model.predict(state_in, act_in)
        tgt = belief[:, k:].detach()
        sq_errors.append((pred - tgt).pow(2))

        if model.emb_predictor is not None:
            pred_frame = model.predict_emb(pred)
            tgt_frame = frame_emb[:, k:]
            emb_sq_errors.append((pred_frame - tgt_frame).pow(2))

    output["pred_loss"] = torch.cat(sq_errors, dim=1).mean()
    if emb_sq_errors:
        output["emb_pred_loss"] = torch.cat(emb_sq_errors, dim=1).mean()
    output["sigreg_loss"] = sigreg(frame_emb.transpose(0, 1))
    output["loss"] = output["pred_loss"] + 0.09 * output["sigreg_loss"]
    if "emb_pred_loss" in output:
        output["loss"] = output["loss"] + emb_pred_weight * output["emb_pred_loss"]
    return output


def test_configs():
    lewm_cfg = yaml.safe_load((ROOT / "config/train/lewm.yaml").read_text())
    model_cfg = yaml.safe_load((ROOT / "config/train/model/lewm.yaml").read_text())

    assert "emb_predictor" in model_cfg, "emb_predictor missing from model/lewm.yaml"
    assert model_cfg["emb_predictor"]["_target_"] == "module.MLP"
    assert lewm_cfg["loss"]["sigreg"]["weight"] == 0.09
    assert lewm_cfg["loss"]["emb_pred"]["weight"] == 1.0
    assert lewm_cfg["loss"]["belief_sigreg"]["enabled"] is False


def test_training_forward_and_gradients():
    torch.manual_seed(0)
    model = build_model(embed_dim=32, num_frames=4, action_dim=10, with_emb_pred=True)
    sigreg = SIGReg(knots=17, num_proj=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    batch = {
        "pixels": torch.randn(4, 4, 3, 16, 16),
        "action": torch.randn(4, 4, 10),
    }
    # Step 0 updates AdaLN-zero weights from 0; step 1 checks gradients through action_encoder too
    for step in range(2):
        opt.zero_grad()
        out = run_training_step(model, sigreg, batch)
        assert "pred_loss" in out and "emb_pred_loss" in out and "sigreg_loss" in out
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        if step == 0:
            opt.step()

    for name in (
        "encoder",
        "projector",
        "belief_encoder",
        "predictor",
        "pred_proj",
        "action_encoder",
        "emb_predictor",
    ):
        submod = getattr(model, name)
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in submod.parameters())
        assert has_grad, f"Expected non-zero gradient in submodule {name}"


def test_detach_and_sigreg_semantics():
    torch.manual_seed(1)
    model = build_model(embed_dim=32, num_frames=4, action_dim=10, with_emb_pred=True)
    sigreg = SIGReg(knots=17, num_proj=64)

    batch = {
        "pixels": torch.randn(4, 4, 3, 16, 16),
        "action": torch.randn(4, 4, 10),
    }

    # 1) Belief MSE detaches target belief[:, k:]
    out = model.encode(batch)
    belief = out["belief"]
    belief.retain_grad()
    pred = model.predict(belief[:, :-1].detach(), out["act_emb"][:, :-1].detach())
    pred_loss = (pred - belief[:, 1:].detach()).pow(2).mean()
    pred_loss.backward()
    assert belief.grad is None, "Target belief[:, k:] must be detached in pred_loss"

    # 2) Frame embedding MSE does NOT detach frame_emb[:, k:]
    model.zero_grad()
    out = model.encode(batch)
    frame_emb = out["frame_emb"]
    frame_emb.retain_grad()
    pred = model.predict(out["belief"][:, :-1].detach(), out["act_emb"][:, :-1].detach())
    pred_frame = model.predict_emb(pred).detach()
    emb_pred_loss = (pred_frame - frame_emb[:, 1:]).pow(2).mean()
    emb_pred_loss.backward()
    assert frame_emb.grad is not None
    assert frame_emb.grad[:, 1:].abs().sum() > 0, "Target frame_emb[:, k:] must NOT be detached"
    assert frame_emb.grad[:, 0].abs().sum() == 0

    # 3) SIGReg is applied to frame_emb (not belief)
    model.zero_grad()
    out = model.encode(batch)
    frame_emb = out["frame_emb"]
    belief = out["belief"]
    frame_emb.retain_grad()
    belief.retain_grad()
    sigreg_loss = sigreg(frame_emb.transpose(0, 1))
    sigreg_loss.backward()
    assert frame_emb.grad is not None and frame_emb.grad.abs().sum() > 0
    assert belief.grad is None, "SIGReg must apply to frame_emb, not belief"


def test_planning_uses_only_frame_encoder_for_goal_and_emb_predictor_for_cost():
    torch.manual_seed(2)
    model = build_model(embed_dim=32, num_frames=4, action_dim=10, with_emb_pred=True)
    # Run 1 training step so AdaLN-zero gates are non-zero (like a trained checkpoint)
    sigreg = SIGReg(knots=17, num_proj=64)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    out = run_training_step(
        model,
        sigreg,
        {"pixels": torch.randn(4, 4, 3, 16, 16), "action": torch.randn(4, 4, 10)},
    )
    out["loss"].backward()
    opt.step()

    model.eval()
    model.requires_grad_(False)

    # Track calls to belief_encoder to verify goal NEVER passes through it
    belief_calls = []
    orig_belief_forward = model.belief_encoder.forward

    def tracked_belief_forward(x):
        belief_calls.append(tuple(x.shape))
        return orig_belief_forward(x)

    model.belief_encoder.forward = tracked_belief_forward

    for H in (1, 3, 6):
        belief_calls.clear()
        B, S, horizon = 2, 5, 4
        T = H - 1 + horizon
        pixels = torch.randn(B, S, H, 3, 16, 16)
        goal = torch.randn(B, S, 1, 3, 16, 16)
        actions = torch.randn(B, S, T, 10, requires_grad=True)

        info_dict = {"pixels": pixels, "goal": goal}
        cost = model.get_cost(info_dict, actions)

        # belief_encoder must be called ONLY ONCE (for observed history), NOT for goal
        assert len(belief_calls) == 1, f"Expected 1 belief_encoder call, got {len(belief_calls)} for H={H}"
        assert belief_calls[0][1] == min(H, 4)

        # goal_emb must match pure frame encoder output
        expected_goal = model.encode_frames(goal[:, 0, -1:]).unsqueeze(1)
        assert torch.allclose(info_dict["goal_emb"], expected_goal, atol=1e-6)
        assert "goal_belief" not in info_dict

        # Terminal predicted_emb must match emb_predictor(terminal predicted_belief)
        term_belief = info_dict["predicted_belief"][:, :, -1:, :].reshape(B * S, 1, 32)
        expected_term_emb = model.predict_emb(term_belief).reshape(B, S, 1, 32)
        assert torch.allclose(info_dict["predicted_emb"][:, :, -1:, :], expected_term_emb, atol=1e-6)

        # Cost must match MSE between terminal predicted_emb and goal_emb
        expected_cost = (expected_term_emb - expected_goal).pow(2).mean(dim=(2, 3))
        assert cost.shape == (B, S)
        assert torch.allclose(cost, expected_cost, atol=1e-5)

        # Gradient planning check (GradientSolver-style)
        cost.sum().backward()
        assert actions.grad is not None
        assert torch.isfinite(actions.grad).all()
        # Only planned actions H-1..T-1 should have non-zero gradients
        assert actions.grad[:, :, H - 1 :].abs().sum() > 0


def test_backward_compat_without_emb_predictor():
    torch.manual_seed(3)
    model = build_model(embed_dim=32, num_frames=4, action_dim=10, with_emb_pred=False)
    model.eval()
    B, S, H, horizon = 1, 4, 2, 3
    T = H - 1 + horizon
    info_dict = {
        "pixels": torch.randn(B, S, H, 3, 16, 16),
        "goal": torch.randn(B, S, 1, 3, 16, 16),
    }
    cost = model.get_cost(info_dict, torch.randn(B, S, T, 10))
    assert cost.shape == (B, S)
    assert "goal_belief" in info_dict


if __name__ == "__main__":
    test_configs()
    test_training_forward_and_gradients()
    test_detach_and_sigreg_semantics()
    test_planning_uses_only_frame_encoder_for_goal_and_emb_predictor_for_cost()
    test_backward_compat_without_emb_predictor()
    print("ALL BELIEF-LEWM TESTS PASSED!")
