"""
Parameter-Conditioned Pure Neural SDE for Cross-Condition Wave Turbulence.

Architecture:
  - Drift: FiLMTCNDrift conditioned on normalized forcing amplitude a_norm in [0, 1].
  - Diffusion: ConditionedDiffusion (lightweight MLP: 1 -> 16 -> 10) mapping a_norm to
    10 positive modal diffusion scales via softplus.
  - Zero linear K or D operators: drift is 100% causal neural network.
"""
from __future__ import annotations

import math
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

from modelling.neural_sde.film_tcn import FiLMTCNDrift


class ConditionedDiffusion(nn.Module):
    """Maps normalized forcing amplitude a_norm in [0, 1] to 10 positive diffusion standard deviations."""

    def __init__(self, dimension: int = 10, hidden_dim: int = 16):
        super().__init__()
        self.dimension = dimension
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dimension),
        )
        # Initialize near ~0.4 across all coordinates
        nn.init.zeros_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.constant_(self.mlp[2].bias, -0.5)

    def forward(self, cond_norm: torch.Tensor) -> torch.Tensor:
        """
        cond_norm: shape (B, 1) or (B,) or scalar in [0, 1].
        Returns: shape (..., dimension) positive standard deviations.
        """
        if cond_norm.ndim == 0:
            cond_norm = cond_norm.reshape(1, 1)
        elif cond_norm.ndim == 1:
            cond_norm = cond_norm.unsqueeze(-1)
        raw = self.mlp(cond_norm)
        return F.softplus(raw) + 1e-4


class ConditionedPureNeuralSDE(nn.Module):
    """
    Pure Neural SDE conditioned on continuous forcing amplitude a.
    
    Coordinates are normalized dimensionless coordinates x_tilde, v_tilde.
    Physical time step is native_dt; dimensionless step is eta(a) = sigma_v(a) / sigma_x(a).
    """

    def __init__(
        self,
        dimension: int = 10,
        channels: int = 32,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4),
        activation: str = "silu",
        history_steps: int = 15,
        cond_dim: int = 1,
        film_hidden_dim: int = 32,
        diff_hidden_dim: int = 16,
        a_min: float = 0.07,
        a_max: float = 0.25,
    ):
        super().__init__()
        self.dimension = dimension
        self.history_steps = history_steps
        self.include_linear = False
        self.a_min = a_min
        self.a_max = a_max

        self.tcn = FiLMTCNDrift(
            dimension=dimension,
            channels=channels,
            kernel_size=kernel_size,
            dilations=dilations,
            activation=activation,
            input_dimension=2 * dimension,
            cond_dim=cond_dim,
            film_hidden_dim=film_hidden_dim,
        )
        self.tcn.zero_output()
        self.diffusion_net = ConditionedDiffusion(dimension=dimension, hidden_dim=diff_hidden_dim)

    def normalize_cond(self, cond: torch.Tensor) -> torch.Tensor:
        """Map forcing a in [a_min, a_max] to [0, 1]."""
        return ((cond - self.a_min) / (self.a_max - self.a_min)).clamp(0.0, 1.0)

    def diffusion(self, cond: torch.Tensor) -> torch.Tensor:
        """Returns modal diffusion standard deviations for forcing condition."""
        cond_norm = self.normalize_cond(cond)
        return self.diffusion_net(cond_norm)

    def drift(
        self,
        current: torch.Tensor,
        history: torch.Tensor,
        velocity: torch.Tensor,
        cond: torch.Tensor,
        eta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        positions = torch.cat(
            (history[..., :self.history_steps, :].flip(-2), current.unsqueeze(-2)),
            dim=-2,
        )
        pos_diff = positions[..., 1:, :] - positions[..., :-1, :]
        if eta is not None:
            if eta.ndim < pos_diff.ndim:
                eta_expanded = eta.unsqueeze(-2)
            else:
                eta_expanded = eta
            velocities = pos_diff / eta_expanded.clamp_min(1e-12)
        else:
            velocities = pos_diff
        velocities = torch.cat((velocities[..., :-1, :], velocity.unsqueeze(-2)), dim=-2)
        sequence = torch.cat((positions[..., 1:, :], velocities), dim=-1)

        cond_norm = self.normalize_cond(cond)
        residual = self.tcn(sequence, cond=cond_norm)
        return residual

    def forward_nll(
        self,
        current: torch.Tensor,
        next_state: torch.Tensor,
        history: torch.Tensor,
        cond: torch.Tensor,
        eta: torch.Tensor,
    ) -> torch.Tensor:
        vel = (current - history[:, 0, :]) / eta
        target_vel = (next_state - current) / eta

        drift_val = self.drift(current, history, vel, cond=cond, eta=eta)
        pred_next_vel = vel + drift_val

        diag = self.diffusion(cond)
        var = diag.square().clamp_min(1e-4)
        res = target_vel - pred_next_vel
        nll = 0.5 * ((res.square() / var) + torch.log(var) + math.log(2 * math.pi)).sum(dim=-1).mean()
        return nll

    def resting_loss(self, cond_samples: torch.Tensor) -> torch.Tensor:
        """Evaluates drift norm at zero rest state across conditions."""
        B = cond_samples.shape[0]
        device = cond_samples.device
        dtype = cond_samples.dtype
        zeros_curr = torch.zeros((B, self.dimension), device=device, dtype=dtype)
        zeros_hist = torch.zeros((B, self.history_steps, self.dimension), device=device, dtype=dtype)
        zeros_vel = torch.zeros((B, self.dimension), device=device, dtype=dtype)
        eta_ones = torch.ones((B, self.dimension), device=device, dtype=dtype)

        d = self.drift(zeros_curr, zeros_hist, zeros_vel, cond=cond_samples, eta=eta_ones)
        return d.square().sum(dim=-1).mean()

    def rollout(
        self,
        init_state: torch.Tensor,
        init_history: torch.Tensor,
        cond: float | torch.Tensor,
        eta: torch.Tensor,
        steps: int,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Autonomous streaming rollout at forcing condition(s).
        init_state: (B, 10)
        init_history: (B, 15, 10)
        cond: float or (B, 1) or (B,)
        eta: (B, 10)
        """
        device = init_state.device
        dtype = init_state.dtype
        B = init_state.shape[0]

        if isinstance(cond, (int, float)):
            cond_t = torch.full((B, 1), float(cond), device=device, dtype=dtype)
        else:
            cond_t = torch.as_tensor(cond, device=device, dtype=dtype)
            if cond_t.ndim == 0:
                cond_t = cond_t.reshape(1, 1).expand(B, -1)
            elif cond_t.ndim == 1:
                cond_t = cond_t.unsqueeze(-1)
            if cond_t.shape[0] != B:
                cond_t = cond_t.expand(B, -1)

        cond_norm = self.normalize_cond(cond_t)
        sigma = self.diffusion_net(cond_norm)  # (B, 10)

        if noise is None:
            noise = torch.randn((B, steps, self.dimension), device=device, dtype=dtype, generator=generator)

        pos = init_state.clone()
        hist = init_history.clone()
        vel = (pos - hist[:, 0, :]) / eta

        # Warm up streaming cached buffers
        positions = torch.cat((hist.flip(1), pos.unsqueeze(1)), dim=1)
        pos_diff = positions[:, 1:, :] - positions[:, :-1, :]
        v_seq = pos_diff / eta.unsqueeze(1).clamp_min(1e-12)
        v_seq = torch.cat((v_seq[:, :-1, :], vel.unsqueeze(1)), dim=1)
        seq = torch.cat((positions[:, 1:, :], v_seq), dim=-1)

        _, buffers = self.tcn.cached_forward(seq, buffers=None, cond=cond_norm)

        pos_traj = [pos]
        vel_traj = [vel]

        for t in range(steps):
            inp = torch.cat((pos.unsqueeze(1), vel.unsqueeze(1)), dim=-1)
            residual, buffers = self.tcn.cached_forward(inp, buffers=buffers, cond=cond_norm)
            eps = noise[:, t, :] * sigma
            next_vel = vel + residual + eps
            pos = pos + eta * next_vel
            vel = next_vel

            pos_traj.append(pos)
            vel_traj.append(vel)

        return torch.stack(pos_traj, dim=1), torch.stack(vel_traj, dim=1)
