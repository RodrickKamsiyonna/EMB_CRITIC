"""Semi-gradient Distance Correlation (dCor^2) and Multi-Scale RBF nHSIC synergy losses."""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flatten_2d(x: torch.Tensor) -> torch.Tensor:
    """Flatten leading batch/time dimensions into (N, D) in float32."""
    if x.ndim < 2:
        raise ValueError(f"Expected tensor with ndim >= 2, got shape {tuple(x.shape)}")
    return x.reshape(-1, x.size(-1)).float()


def _pairwise_sq_dist(x: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distance matrix for x of shape (N, D)."""
    x_c = x - x.mean(dim=0, keepdim=True)
    sq_norms = (x_c * x_c).sum(dim=-1, keepdim=True)
    sq_dist = sq_norms + sq_norms.transpose(0, 1) - 2.0 * (x_c @ x_c.transpose(0, 1))
    return sq_dist.clamp(min=0.0)


def _double_center(mat: torch.Tensor) -> torch.Tensor:
    """Double-center an (N, N) matrix: H @ mat @ H in O(N^2)."""
    row_mean = mat.mean(dim=1, keepdim=True)
    col_mean = mat.mean(dim=0, keepdim=True)
    grand_mean = mat.mean()
    return mat - row_mean - col_mean + grand_mean


def dcor_squared(
    x: torch.Tensor,
    y: torch.Tensor,
    dist_eps: float = 1e-8,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute squared Distance Correlation dCor^2(X, Y) in [0, 1].

    Flattens leading dimensions (e.g., (B, T-1, D) -> (B*(T-1), D)) and uses
    `sqrt(sq_dist + dist_eps)` for finite gradients even at zero distance.
    """
    x_flat = _flatten_2d(x)
    y_flat = _flatten_2d(y)
    if x_flat.size(0) != y_flat.size(0):
        raise ValueError(
            f"Sample count mismatch: x has {x_flat.size(0)}, y has {y_flat.size(0)}"
        )

    d_x = torch.sqrt(_pairwise_sq_dist(x_flat) + dist_eps)
    d_y = torch.sqrt(_pairwise_sq_dist(y_flat) + dist_eps)

    a = _double_center(d_x)
    b = _double_center(d_y)

    cov_xy = (a * b).sum()
    var_x = (a * a).sum()
    var_y = (b * b).sum()
    denom = torch.sqrt(var_x * var_y + eps)
    return (cov_xy / denom).clamp(min=0.0, max=1.0)


def multiscale_rbf_nhsic(
    x: torch.Tensor,
    y: torch.Tensor,
    sigmas: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute centered normalized HSIC with unit-sphere multi-scale RBF kernels in [0, 1]."""
    x_flat = _flatten_2d(x)
    y_flat = _flatten_2d(y)
    if x_flat.size(0) != y_flat.size(0):
        raise ValueError(
            f"Sample count mismatch: x has {x_flat.size(0)}, y has {y_flat.size(0)}"
        )

    x_unit = F.normalize(x_flat, p=2, dim=-1, eps=1e-8)
    y_unit = F.normalize(y_flat, p=2, dim=-1, eps=1e-8)

    sq_dx = _pairwise_sq_dist(x_unit)
    sq_dy = _pairwise_sq_dist(y_unit)

    k_x = torch.zeros_like(sq_dx)
    k_y = torch.zeros_like(sq_dy)
    for sigma in sigmas:
        denom_s = 2.0 * (float(sigma) ** 2)
        k_x = k_x + torch.exp(-sq_dx / denom_s)
        k_y = k_y + torch.exp(-sq_dy / denom_s)
    k_x = k_x / float(len(sigmas))
    k_y = k_y / float(len(sigmas))

    a = _double_center(k_x)
    b = _double_center(k_y)

    cov_xy = (a * b).sum()
    var_x = (a * a).sum()
    var_y = (b * b).sum()
    denom = torch.sqrt(var_x * var_y + eps)
    return (cov_xy / denom).clamp(min=0.0, max=1.0)


def compute_lambda_hsic(
    current_epoch: float,
    target_lambda: float,
    warmup_epochs: int,
) -> float:
    """Linear warmup schedule from 0.0 to target_lambda over warmup_epochs."""
    if warmup_epochs <= 0:
        return float(target_lambda)
    progress = min(1.0, max(0.0, float(current_epoch) / float(warmup_epochs)))
    return float(target_lambda) * progress


class HSICSynergyLoss(nn.Module):
    """Semi-gradient independence synergy loss between latent actions a_t and states (z_t, z_{t+1}).

    Computes:
        L_hsic_zt  = Dep(a_t, z_t.detach())
        L_hsic_zt1 = Dep(a_t, z_{t+1}.detach())
        L_synergy  = L_hsic_zt + L_hsic_zt1

    where Dep is either squared Distance Correlation ('dcor', default) or
    multi-scale RBF normalized HSIC ('multiscale_rbf').
    """

    def __init__(
        self,
        mode: str = "dcor",
        sigmas: Sequence[float] = (0.25, 0.5, 1.0, 2.0),
        dist_eps: float = 1e-8,
        eps: float = 1e-6,
    ):
        super().__init__()
        if mode not in ("dcor", "multiscale_rbf"):
            raise ValueError(
                f"Unsupported hsic mode '{mode}'. Expected 'dcor' or 'multiscale_rbf'."
            )
        self.mode = mode
        self.sigmas = tuple(float(s) for s in sigmas)
        self.dist_eps = float(dist_eps)
        self.eps = float(eps)

    def compute_dependence(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.mode == "dcor":
            return dcor_squared(x, y, dist_eps=self.dist_eps, eps=self.eps)
        return multiscale_rbf_nhsic(x, y, sigmas=self.sigmas, eps=self.eps)

    def forward(
        self,
        a_t: torch.Tensor,
        z_t: torch.Tensor,
        z_t1: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Critical: z_t and z_{t+1} MUST be detached as reference arguments while a_t stays attached.
        hsic_zt = self.compute_dependence(a_t, z_t.detach())
        hsic_zt1 = self.compute_dependence(a_t, z_t1.detach())
        hsic_total = hsic_zt + hsic_zt1
        return {
            "hsic_zt": hsic_zt,
            "hsic_zt1": hsic_zt1,
            "hsic_total": hsic_total,
        }
