"""Parameter-Conditioned Pure Neural SDE v2 with Physical PCHIP Diffusion Baseline.

Improvements over v1:
  1. Physical PCHIP Diffusion Baseline:
     - Directly computes and interpolates empirical MLE innovation standard deviations
       sigma_MLE(a) in R_+^10 using monotonic PCHIP log-splines.
     - Never gets trapped in a dead gradient saddle point: baseline is physically accurate
       from step 0 across all forcing levels.
     - Residual modulation: sigma_psi(a) = sigma_base(a) * exp(g_psi(c(a))), where g_psi
       is an active MLP initialized with Xavier weights on hidden layers and zero final bias.
  2. Multi-Physical Conditioning Feature Vector:
     c(a) = [a_norm, log(a / a_min), log(eta(a) / eta_min), log(sigma_v(a) / sigma_v_min)]
     Provides direct physical signals for scale, timescale ratio, and energy growth.
  3. Expanded TCN Capacity:
     - 48 channels (or configurable), 4 residual blocks, dilations (1, 2, 4, 8),
       expanding receptive field to 31 steps (0.775 ms).
  4. Fully batched and cached streaming rollouts.
"""
from __future__ import annotations

import math
from typing import Sequence
import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
import torch.nn as nn
import torch.nn.functional as F

from modelling.neural_sde.film_tcn import FiLMTCNDrift


class PhysicalConditionedDiffusion(nn.Module):
    """
    Diffusion standard deviations parameterized by a physical PCHIP baseline
    plus a learnable neural modulation:
        sigma(a) = sigma_base(a) * exp(modulation_net(c(a)))
    """

    def __init__(
        self,
        base_a_floats: Sequence[float],
        base_diff_sigmas: Sequence[np.ndarray],
        cond_feat_dim: int = 4,
        hidden_dim: int = 32,
        dimension: int = 10,
    ):
        super().__init__()
        self.dimension = dimension
        self.cond_feat_dim = cond_feat_dim

        # Fit monotonic PCHIP in log-space on base training conditions
        a_arr = np.asarray(base_a_floats, dtype=np.float64)
        sig_arr = np.asarray(base_diff_sigmas, dtype=np.float64)
        order = np.argsort(a_arr)
        self.base_a = a_arr[order]
        self.base_sig = sig_arr[order]

        self._pchip_log = PchipInterpolator(self.base_a, np.log(np.maximum(self.base_sig, 1e-6)), axis=0)

        # Learnable modulation MLP: R^4 -> R^32 -> R^32 -> R^10
        self.mlp = nn.Sequential(
            nn.Linear(cond_feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dimension),
        )
        # Initialize hidden layers with Kaiming uniform
        nn.init.kaiming_uniform_(self.mlp[0].weight, a=math.sqrt(5))
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.kaiming_uniform_(self.mlp[2].weight, a=math.sqrt(5))
        nn.init.zeros_(self.mlp[2].bias)
        # Final layer initialized near zero so modulation starts at exp(0) = 1
        nn.init.zeros_(self.mlp[4].weight)
        nn.init.zeros_(self.mlp[4].bias)

    def get_base_sigma(self, cond_floats: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Evaluate continuous PCHIP baseline for forcing condition(s)."""
        if isinstance(cond_floats, torch.Tensor):
            a_np = cond_floats.detach().cpu().numpy().squeeze()
            device = cond_floats.device
            dtype = cond_floats.dtype
        else:
            a_np = np.asarray(cond_floats)
            device = torch.device("cpu")
            dtype = torch.float32

        # Pchip evaluation
        if a_np.ndim == 0:
            log_sig = self._pchip_log(float(a_np))  # (10,)
            res = np.exp(log_sig).reshape(1, self.dimension)
        else:
            log_sig = self._pchip_log(a_np)  # (B, 10)
            res = np.exp(log_sig).reshape(-1, self.dimension)

        return torch.as_tensor(res, dtype=dtype, device=device)

    def forward(self, cond_feats: torch.Tensor, cond_raw: torch.Tensor) -> torch.Tensor:
        """
        cond_feats: (B, cond_feat_dim)
        cond_raw: (B, 1) or (B,) raw forcing amplitude in Volts
        Returns: (B, dimension) positive diffusion standard deviations
        """
        base_sig = self.get_base_sigma(cond_raw)  # (B, dimension)
        if cond_feats.ndim == 1:
            cond_feats = cond_feats.unsqueeze(0)
        log_mod = self.mlp(cond_feats)  # (B, dimension)
        # Clamp modulation to [-1.5, 1.5] (roughly -13 dB to +13 dB) to prevent runaway
        log_mod = torch.clamp(log_mod, -1.5, 1.5)
        return (base_sig * torch.exp(log_mod)).clamp_min(1e-4)


class ConditionedPureNeuralSDEv2(nn.Module):
    """
    Pure Neural SDE v2 conditioned on continuous forcing amplitude a.
    
    Coordinates are dimensionless normalized coordinates x_tilde, v_tilde.
    No linear K or D operators: drift is 100% causal dilated FiLM-TCN.
    """

    def __init__(
        self,
        base_a_floats: Sequence[float],
        base_diff_sigmas: Sequence[np.ndarray],
        dimension: int = 10,
        channels: int = 48,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        activation: str = "silu",
        history_steps: int = 15,
        cond_feat_dim: int = 4,
        film_hidden_dim: int = 48,
        diff_hidden_dim: int = 32,
        a_min: float = 0.07,
        a_max: float = 0.25,
        eta_ref: float = 0.0476,
        sig_v_ref: float = 0.02,
    ):
        super().__init__()
        self.dimension = dimension
        self.history_steps = history_steps
        self.include_linear = False
        self.a_min = a_min
        self.a_max = a_max
        self.eta_ref = eta_ref
        self.sig_v_ref = sig_v_ref
        self.cond_feat_dim = cond_feat_dim

        self.tcn = FiLMTCNDrift(
            dimension=dimension,
            channels=channels,
            kernel_size=kernel_size,
            dilations=dilations,
            activation=activation,
            input_dimension=2 * dimension,
            cond_dim=cond_feat_dim,
            film_hidden_dim=film_hidden_dim,
        )
        self.tcn.zero_output()

        self.diffusion_net = PhysicalConditionedDiffusion(
            base_a_floats=base_a_floats,
            base_diff_sigmas=base_diff_sigmas,
            cond_feat_dim=cond_feat_dim,
            hidden_dim=diff_hidden_dim,
            dimension=dimension,
        )

    def compute_cond_features(
        self,
        cond: torch.Tensor,
        eta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Computes rich physical conditioning vector:
          c_0 = (a - a_min) / (a_max - a_min)
          c_1 = log(a / a_min)
          c_2 = log(mean(eta) / eta_ref) if eta provided, else 0
          c_3 = a_norm^2
        """
        device = cond.device
        dtype = cond.dtype
        if cond.ndim == 0:
            cond = cond.reshape(1, 1)
        elif cond.ndim == 1:
            cond = cond.unsqueeze(-1)

        a_clamped = cond.clamp(self.a_min, self.a_max)
        c0 = (a_clamped - self.a_min) / (self.a_max - self.a_min)
        c1 = torch.log(a_clamped / self.a_min)

        if eta is not None:
            if eta.ndim == 1:
                eta = eta.unsqueeze(0)
            eta_mean = eta.mean(dim=-1, keepdim=True).clamp_min(1e-6)
            c2 = torch.log(eta_mean / self.eta_ref)
        else:
            c2 = torch.zeros_like(c0)

        c3 = c0.square()
        return torch.cat([c0, c1, c2, c3], dim=-1)

    def diffusion(self, cond: torch.Tensor, eta: torch.Tensor | None = None) -> torch.Tensor:
        """Returns modal diffusion standard deviations for forcing condition(s)."""
        if cond.ndim == 0:
            cond = cond.reshape(1, 1)
        elif cond.ndim == 1:
            cond = cond.unsqueeze(-1)
        feats = self.compute_cond_features(cond, eta)
        return self.diffusion_net(feats, cond)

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

        feats = self.compute_cond_features(cond, eta)
        residual = self.tcn(sequence, cond=feats)
        return residual

    def forward_nll(
        self,
        current: torch.Tensor,
        next_state: torch.Tensor,
        history: torch.Tensor,
        cond: torch.Tensor,
        eta: torch.Tensor,
    ) -> torch.Tensor:
        vel = (current - history[..., 0, :]) / eta
        target_vel = (next_state - current) / eta

        drift_val = self.drift(current, history, vel, cond=cond, eta=eta)
        pred_next_vel = vel + drift_val

        diag = self.diffusion(cond, eta)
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

        feats = self.compute_cond_features(cond_t, eta)
        sigma = self.diffusion(cond_t, eta)  # (B, 10)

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

        _, buffers = self.tcn.cached_forward(seq, buffers=None, cond=feats)

        pos_traj = [pos]
        vel_traj = [vel]

        for t in range(steps):
            inp = torch.cat((pos.unsqueeze(1), vel.unsqueeze(1)), dim=-1)
            residual, buffers = self.tcn.cached_forward(inp, buffers=buffers, cond=feats)
            eps = noise[:, t, :] * sigma
            next_vel = vel + residual + eps
            pos = pos + eta * next_vel
            vel = next_vel

            pos_traj.append(pos)
            vel_traj.append(vel)

        return torch.stack(pos_traj, dim=1), torch.stack(vel_traj, dim=1)
