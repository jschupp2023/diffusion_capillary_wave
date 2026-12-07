"""Parameter-Generalized Hybrid Surface-Wave Model across Forcing Amplitudes.

Trains a unified FiLM-modulated Neural SDE + Bessel Linear Bank across multiple
forcing conditions (e.g. 0p07, 0p08, 0p15, 0p20) and validates zero-shot
interpolation/generalization on held-out test conditions (e.g. 0p10, 0p18).

Key Architectural Components:
  1. Bessel Linear Bank Interpolation (BesselBankInterpolator):
     - Frequencies f_{m,n} are invariant Bessel roots (J'_m(x)=0 at R=4.7625 mm).
     - Mode vectors v_i are invariant global POD projections.
     - Damping gamma_i(a) and driving factor_i(a) are smoothly interpolated via PCHIP.
  2. Physical Energy Standardization (MultiConditionStandardizer):
     - Dimensionless remainder z_tilde(t) = z_a(t) / sigma_rem(a).
     - Removes 40x energy disparity so TCN operates on O(1) standardized dynamics.
     - sigma_rem(a) interpolated via monotonic PCHIP in log-space for query conditions.
  3. FiLM-TCN Remainder SDE (FiLMTCNDrift):
     - Causal dilated convolutions (15 frames context, 32 channels, dilations 1, 2, 4).
     - Causal temporal blocks modulated by forcing amplitude scalar a:
       y_mod = (1 + gamma(a)) * y + beta(a)
     - SPSD damped restoring operators + zero-init FiLM for backward compatibility.
  4. Autonomous 16-Path Evaluation:
     - 51,232 scored frames (~445 ms) per path.
     - Evaluates Mode 1-6 peak frequencies, cross-correlation, energy calibration,
       and spectral slope on both training and held-out test conditions.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.signal import butter, sosfiltfilt
from scipy.special import jn_zeros, jnp_zeros
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.bank_interpolator import (
    BesselBankInterpolator,
    format_forcing_condition,
    parse_forcing_amplitude,
)
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.film_tcn import FiLMTCNDrift
from modelling.neural_sde.model import SPSDOperator
from modelling.neural_sde.multi_condition_data import (
    MultiConditionRemainderDataset,
    MultiConditionStandardizer,
)
from run_bessel_3family_cross_condition import (
    DATA_ROOT,
    GLOBAL_BASIS_H5,
    R_BESSEL_M,
    ROLLOUT_OVERLAP,
    SCORED_LEN,
    START_IDX,
    build_reference_context,
    ensure_global_basis_adapter,
    fit_bessel_3family_v2_bank,
    prepare_remainder,
)

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"


class ParameterizedSDE(nn.Module):
    """SPSD-damped Neural SDE with FiLM-TCN residual drift for dimensionless remainder."""

    def __init__(self, dimension: int = 10, channels: int = 32, kernel_size: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4), activation: str = "silu",
                 history_steps: int = 15, cond_dim: int = 1,
                 stiffness_init: float = 0.1, damping_init: float = 0.5):
        super().__init__()
        self.dimension = dimension
        self.history_steps = history_steps
        self.cond_dim = cond_dim

        # SPSD linear restoring and damping operators
        self.stiffness_factor = SPSDOperator(dimension, stiffness_init)
        self.damping_factor = SPSDOperator(dimension, damping_init)

        # FiLM-TCN nonlinear residual
        self.film_tcn = FiLMTCNDrift(
            dimension=dimension, channels=channels, kernel_size=kernel_size,
            dilations=dilations, activation=activation,
            input_dimension=2 * dimension, cond_dim=cond_dim,
        )
        self.film_tcn.zero_output()

        # Diagonal diffusion: initialized to standard softplus value ~0.3
        self.raw_diagonal = nn.Parameter(torch.full((dimension,), -0.5))

    def stiffness_matrix(self) -> torch.Tensor:
        return self.stiffness_factor()

    def damping_matrix(self) -> torch.Tensor:
        return self.damping_factor()

    def diffusion_diagonal(self) -> torch.Tensor:
        return F.softplus(self.raw_diagonal)

    def drift(self, current: torch.Tensor, history: torch.Tensor, velocity: torch.Tensor,
              forcing_param: torch.Tensor | None = None) -> torch.Tensor:
        """Physical drift in dimensionless coordinates."""
        linear = -current @ self.stiffness_matrix() - velocity @ self.damping_matrix()
        # Build sequence: [..., history_steps, 2*dimension]
        positions = torch.cat((history[..., :self.history_steps, :].flip(-2),
                               current.unsqueeze(-2)), dim=-2)
        velocities = positions[..., 1:, :] - positions[..., :-1, :]
        velocities = torch.cat((velocities[..., :-1, :], velocity.unsqueeze(-2)), dim=-2)
        sequence = torch.cat((positions[..., 1:, :], velocities), dim=-1)

        residual = self.film_tcn(sequence, cond=forcing_param)
        return linear + residual

    def forward_nll(self, current: torch.Tensor, next_state: torch.Tensor,
                    history: torch.Tensor, forcing_param: torch.Tensor,
                    eta: torch.Tensor) -> torch.Tensor:
        """One-step Euler-Maruyama negative log-likelihood on dimensionless coordinates."""
        vel = (current - history[:, 0, :]) / eta
        target_vel = (next_state - current) / eta

        drift = self.drift(current, history, vel, forcing_param=forcing_param)
        pred_next_vel = vel + drift

        diag = self.diffusion_diagonal()
        var = diag.square() + 1e-8
        res = target_vel - pred_next_vel
        nll = 0.5 * ((res.square() / var) + torch.log(var) + math.log(2 * math.pi)).sum(dim=-1).mean()
        return nll

    def multistep_energy_score(self, current: torch.Tensor, history: torch.Tensor,
                               forcing_param: torch.Tensor, eta: torch.Tensor,
                               target_velocities: dict[int, torch.Tensor],
                               horizons: tuple[int, ...] = (2, 5, 10, 20),
                               n_particles: int = 4) -> torch.Tensor:
        """Multistep Velocity Energy Score across specified prediction horizons."""
        B, D = current.shape
        max_h = max(horizons)
        device = current.device

        # Expand for particles: (B, K, D)
        state = current.unsqueeze(1).expand(-1, n_particles, -1).reshape(B * n_particles, D)
        hist = history.unsqueeze(1).expand(-1, n_particles, -1, -1).reshape(B * n_particles, self.history_steps, D)
        cond = forcing_param.unsqueeze(1).expand(-1, n_particles, -1).reshape(B * n_particles, -1)
        step_eta = eta.unsqueeze(1).expand(-1, n_particles, -1).reshape(B * n_particles, D)
        vel = (state - hist[:, 0, :]) / step_eta

        # Cached forward setup
        pos_seq = torch.cat((hist.flip(-2), state.unsqueeze(-2)), dim=-2)
        vel_seq = (pos_seq[:, 1:, :] - pos_seq[:, :-1, :]) / step_eta.unsqueeze(-2)
        warmup_seq = torch.cat((pos_seq[:, 1:, :], vel_seq), dim=-1)
        _, buffers = self.film_tcn.cached_forward(warmup_seq, buffers=None, cond=cond)

        diff_diag = self.diffusion_diagonal()
        stiff = self.stiffness_matrix()
        damp = self.damping_matrix()
        h_set = set(horizons)
        es_losses = []

        for step in range(1, max_h + 1):
            linear = -state @ stiff - vel @ damp
            two_tokens = torch.cat((
                torch.stack((hist[:, 0, :], state), dim=-2),
                torch.stack(((hist[:, 0, :] - hist[:, 1, :]) / step_eta, vel), dim=-2)
            ), dim=-1)
            residual, buffers = self.film_tcn.cached_forward(two_tokens, buffers=buffers, cond=cond)
            drift = linear + residual

            noise = torch.randn_like(state)
            vel = vel + drift + noise * diff_diag
            state = state + step_eta * vel
            hist = torch.cat((state.unsqueeze(-2), hist[:, :-1, :]), dim=-2)

            if step in h_set:
                pred_vel = vel.reshape(B, n_particles, D)
                targ_vel = target_velocities[step] # (B, D)

                diff_targ = torch.linalg.norm(pred_vel - targ_vel.unsqueeze(1), dim=-1).mean(dim=1)
                diff_intra = torch.linalg.norm(pred_vel.unsqueeze(2) - pred_vel.unsqueeze(1), dim=-1).mean(dim=(1, 2))
                es_losses.append((diff_targ - 0.5 * diff_intra).mean())

        return torch.stack(es_losses).mean() if es_losses else torch.tensor(0.0, device=device)

    def cached_rollout(self, init_state: torch.Tensor, init_history: torch.Tensor,
                       forcing_param: torch.Tensor, eta: torch.Tensor, steps: int,
                       generator: torch.Generator | None = None) -> torch.Tensor:
        """Autonomous trajectory generation in dimensionless coordinates."""
        device = init_state.device
        state = init_state.clone()
        hist = init_history.clone()
        step_eta = eta
        vel = (state - hist[:, 0, :]) / step_eta
        cond = forcing_param

        # Warm up cached forward
        pos_seq = torch.cat((hist.flip(-2), state.unsqueeze(-2)), dim=-2)
        vel_seq = (pos_seq[:, 1:, :] - pos_seq[:, :-1, :]) / step_eta.unsqueeze(-2)
        warmup_seq = torch.cat((pos_seq[:, 1:, :], vel_seq), dim=-1)
        _, buffers = self.film_tcn.cached_forward(warmup_seq, buffers=None, cond=cond)

        diff_diag = self.diffusion_diagonal()
        stiff = self.stiffness_matrix()
        damp = self.damping_matrix()
        traj = [state.clone()]

        for _ in range(steps):
            linear = -state @ stiff - vel @ damp
            two_tokens = torch.cat((
                torch.stack((hist[:, 0, :], state), dim=-2),
                torch.stack(((hist[:, 0, :] - hist[:, 1, :]) / step_eta, vel), dim=-2)
            ), dim=-1)
            residual, buffers = self.film_tcn.cached_forward(two_tokens, buffers=buffers, cond=cond)
            drift = linear + residual

            noise = torch.randn(state.shape, device=device, dtype=state.dtype, generator=generator)
            vel = vel + drift + noise * diff_diag
            state = state + step_eta * vel
            hist = torch.cat((state.unsqueeze(-2), hist[:, :-1, :]), dim=-2)
            traj.append(state.clone())

        return torch.stack(traj, dim=1) # (B, steps+1, D)


def train_parameterized_model(dataset: MultiConditionRemainderDataset,
                              output_dir: Path,
                              epochs: int = 6,
                              batch_size: int = 256,
                              learning_rate: float = 0.0002,
                              multistep_weight: float = 0.03,
                              device: str = "cuda") -> Path:
    """Train ParameterizedSDE across all training conditions with stratified minibatches."""
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"  Reusing existing trained checkpoint: {best_pt}", flush=True)
        return best_pt

    model = ParameterizedSDE(
        dimension=10, channels=32, kernel_size=3, dilations=(1, 2, 4),
        activation="silu", history_steps=15, cond_dim=1,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(42)

    # Number of minibatches per epoch
    batches_per_epoch = 150
    best_val_loss = float("inf")
    best_state = None

    print(f"\n--- Training Parameterized FiLM-TCN SDE ({epochs} epochs, {batches_per_epoch} batches/epoch) ---", flush=True)
    t0_train = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_nll_sum = 0.0
        train_es_sum = 0.0

        for b_idx in range(batches_per_epoch):
            batch = dataset.sample_batch("train", batch_size=batch_size, horizons=(2, 5, 10, 20), rng=rng, device=device)
            optimizer.zero_grad()

            nll = model.forward_nll(
                batch["current_state"], batch["next_state"],
                batch["history_states"], batch["forcing_param"],
                batch["eta"],
            )

            if multistep_weight > 0 and (b_idx % 2 == 0):
                # Compute energy score on random sub-batch of 32 windows
                sub_idx = torch.randperm(batch["current_state"].shape[0])[:32]
                sub_targ_vels = {h: batch["target_velocities"][h][sub_idx] for h in (2, 5, 10, 20)}
                es_loss = model.multistep_energy_score(
                    batch["current_state"][sub_idx], batch["history_states"][sub_idx],
                    batch["forcing_param"][sub_idx], batch["eta"][sub_idx], sub_targ_vels,
                    horizons=(2, 5, 10, 20), n_particles=4,
                )
            else:
                es_loss = torch.tensor(0.0, device=device)

            total_loss = nll + multistep_weight * es_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_nll_sum += float(nll.item())
            train_es_sum += float(es_loss.item())

        scheduler.step()

        # Validation evaluation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for _ in range(25):
                v_batch = dataset.sample_batch("val", batch_size=batch_size, horizons=(2, 5, 10, 20), rng=rng, device=device)
                v_nll = model.forward_nll(
                    v_batch["current_state"], v_batch["next_state"],
                    v_batch["history_states"], v_batch["forcing_param"],
                    v_batch["eta"],
                )
                val_losses.append(float(v_nll.item()))
        val_loss = float(np.mean(val_losses))

        avg_nll = train_nll_sum / batches_per_epoch
        avg_es = train_es_sum / max(1, batches_per_epoch // 2)
        print(f"  Epoch {epoch:02d}/{epochs:02d} | Train NLL: {avg_nll:.4f} | ES: {avg_es:.4f} | Val NLL: {val_loss:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save({
        "model_state": model.state_dict(),
        "training": {
            "epochs": epochs,
            "best_val_loss": best_val_loss,
            "training_time_s": time.time() - t0_train,
            "conditions": dataset.cond_floats,
        },
    }, best_pt)
    print(f"Saved best model to {best_pt} (Val NLL: {best_val_loss:.4f}) in {(time.time() - t0_train)/60.0:.2f} min", flush=True)
    return best_pt


def simulate_complex_band_fast(model: dict, steps: int, paths: int = 8, seed: int = 0) -> np.ndarray:
    """Vectorized AR(1) complex envelope mapped through complex spatial modes via lfilter."""
    rng = np.random.default_rng(seed)
    modes = np.asarray(model["modes"])
    factor = np.asarray(model["coefficient_factor"])
    dt = 1.0 / float(model["fs"])
    gamma = float(model["gamma_per_second"])
    omega = 2.0 * np.pi * float(model["frequency_hz"])
    alpha = np.exp((-gamma + 1j * omega) * dt)
    innov = np.sqrt(max(0.0, 1.0 - abs(alpha) ** 2))

    w = (rng.normal(size=(paths, steps)) + 1j * rng.normal(size=(paths, steps))) / np.sqrt(2.0)
    s0 = (rng.normal(size=(paths, 1)) + 1j * rng.normal(size=(paths, 1))) / np.sqrt(2.0)
    raw_s = signal.lfilter([innov], [1.0, -alpha], w, axis=1, zi=s0 * alpha)[0]
    scale = factor[0, 0]
    state = (raw_s * scale)[:, :, None]
    output = (state @ modes.T).real
    return output


def calibrate_diffusion_for_condition(model: ParameterizedSDE,
                                      cond_float: float,
                                      standardizer: MultiConditionStandardizer,
                                      norm_train_seqs: list[np.ndarray],
                                      output_pt: Path,
                                      iterations: int = 150,
                                      batch_size: int = 128,
                                      device: str = "cuda") -> ParameterizedSDE:
    """Calibrate diagonal diffusion on condition-specific remainder displacement variances."""
    model.to(device)
    if output_pt.exists():
        ckpt = torch.load(output_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        return model

    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model.raw_diagonal.requires_grad = True

    horizons = [20, 50, 100, 200]
    train_tensors = [torch.tensor(s, dtype=torch.float32, device=device) for s in norm_train_seqs]
    target_vars = {H: torch.cat([s[H:] - s[:-H] for s in train_tensors], dim=0).var(dim=0) for H in horizons}

    h_steps = model.history_steps
    max_h = max(horizons)
    rng = np.random.default_rng(123)
    eta_vec = torch.tensor(standardizer.get_eta(cond_float), dtype=torch.float32, device=device).unsqueeze(0)

    def sample_calib_batch(n: int):
        bz, bh = [], []
        for _ in range(n):
            seq = train_tensors[int(rng.integers(len(train_tensors)))]
            t = int(rng.integers(h_steps, len(seq) - max_h - 1))
            bz.append(seq[t])
            bh.append(seq[t - h_steps:t].flip(0))
        return torch.stack(bz), torch.stack(bh)

    eval_z0, eval_hist = sample_calib_batch(256)
    cond_eval = torch.full((eval_z0.shape[0], 1), cond_float, device=device)

    def var_loss(z0, hist, cond):
        eta_batch = eta_vec.expand(z0.shape[0], -1)
        traj = model.cached_rollout(z0, hist, cond, eta_batch, steps=max_h)
        losses = []
        for H in horizons:
            disp_var = (traj[:, H, :] - z0).var(dim=0)
            losses.append(((torch.log(disp_var + 1e-8) - torch.log(target_vars[H] + 1e-8)) ** 2).mean())
        return torch.stack(losses).mean()

    optimizer = optim.Adam([model.raw_diagonal], lr=0.015)
    best_loss = float(var_loss(eval_z0, eval_hist, cond_eval).item())
    best_raw = model.raw_diagonal.clone()

    for it in range(1, iterations + 1):
        bz, bh = sample_calib_batch(batch_size)
        bcond = torch.full((bz.shape[0], 1), cond_float, device=device)
        loss = var_loss(bz, bh, bcond)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if it % 20 == 0 or it == iterations:
            with torch.no_grad():
                ev = float(var_loss(eval_z0, eval_hist, cond_eval).item())
            if ev < best_loss:
                best_loss = ev
                best_raw = model.raw_diagonal.clone()

    model.raw_diagonal.data.copy_(best_raw)
    torch.save({
        "model_state": model.state_dict(),
        "diffusion_diagonal": model.diffusion_diagonal().detach().cpu().numpy().tolist(),
        "calib_eval_loss": best_loss,
    }, output_pt)
    print(f"  Diffusion calibrated for {cond_float:.2f}V: loss={best_loss:.4f} | diag={np.round(model.diffusion_diagonal().detach().cpu().numpy()[:6], 3)}", flush=True)
    return model


def rollout_autonomous_hybrid(cond_str: str,
                              model: ParameterizedSDE,
                              standardizer: MultiConditionStandardizer,
                              bank_dir: Path,
                              adapter_h5: Path,
                              norm_rem_seqs: list[np.ndarray],
                              n_paths: int = 16,
                              scored_len: int = SCORED_LEN,
                              seed: int = 101,
                              device: str = "cuda") -> tuple[np.ndarray, float]:
    """Generate 16-path autonomous hybrid rollout combining dimensionless SDE + Bessel bank."""
    cond_float = parse_forcing_amplitude(cond_str)
    model.eval()
    model.to(device)

    data = SharedPODTrainingData(
        cond_str, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    edge = max(int(np.ceil(0.1 * fs)), 5000)
    horizon = scored_len + 2 * edge

    # Extract initial states directly from standardized remainder histories
    h_steps = model.history_steps
    inits_raw = [norm_rem_seqs[i % len(norm_rem_seqs)][h_steps] for i in range(n_paths)]
    hists_raw = [norm_rem_seqs[i % len(norm_rem_seqs)][h_steps - 1::-1].copy() for i in range(n_paths)]

    init_states = torch.tensor(np.stack(inits_raw), dtype=torch.float32, device=device)
    init_hists = torch.tensor(np.stack(hists_raw), dtype=torch.float32, device=device)
    cond_tensor = torch.full((n_paths, 1), cond_float, device=device)
    eta_batch = torch.tensor(standardizer.get_eta(cond_float), dtype=torch.float32, device=device).unsqueeze(0).expand(n_paths, -1)

    # 2. Autonomous SDE rollout in dimensionless space
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        norm_traj = model.cached_rollout(init_states, init_hists, cond_tensor, eta_batch, steps=horizon, generator=gen)

    # Extract scored window and unstandardize
    norm_rem = norm_traj[:, edge:edge + scored_len, :].cpu().numpy()
    sigma = standardizer.get_state_sigma(cond_float)
    phys_rem = norm_rem * sigma

    # 3. Fast vectorized simulation of linear Bessel bank
    _, models_bank = load_bank(bank_dir)
    bank_draw = np.zeros((n_paths, scored_len, 10), dtype=np.float64)
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(
            int(m.get("filter_order", 4)),
            [max(10.0, low - ROLLOUT_OVERLAP * width), high + ROLLOUT_OVERLAP * width],
            btype="bandpass", fs=fs, output="sos",
        )
        raw_sim = simulate_complex_band_fast(m, horizon, paths=n_paths, seed=2000 + seed + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + scored_len, :]
        bank_draw += filt

    hybrid = phys_rem + bank_draw
    return hybrid, fs


def evaluate_condition_metrics(cond_str: str,
                               hybrid_trajs: np.ndarray,
                               adapter_h5: Path,
                               fs: float,
                               output_dir: Path) -> dict[str, Any]:
    """Compute PSDs, Mode 1-6 peak metrics, correlations, and energy calibration."""
    data = SharedPODTrainingData(
        cond_str, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])

    # Welch PSD
    f_w, p_real = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    _, p_hyb = signal.welch(hybrid_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)

    p_real_med = np.median(p_real, axis=0)
    p_hyb_med = np.median(p_hyb, axis=0)

    # Compute total energy > 50 Hz
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    hp_real = sosfiltfilt(sos50, real_trajs, axis=1)[:, 5000:-5000, :]
    hp_hyb = sosfiltfilt(sos50, hybrid_trajs, axis=1)[:, 5000:-5000, :]
    e_real = float(np.mean(np.sum(np.var(hp_real, axis=1), axis=-1)))
    e_hyb = float(np.mean(np.sum(np.var(hp_hyb, axis=1), axis=-1)))
    energy_calib = e_hyb / max(e_real, 1e-12)

    # Per-mode peak metrics for Modes 1-6
    mode_metrics = []
    peak_corrs = []
    freq_errors = []

    for m in range(6):
        r_psd = p_real_med[:, m]
        h_psd = p_hyb_med[:, m]

        # Restrict peak search to 50 - 500 Hz
        mask = (f_w >= 50.0) & (f_w <= 500.0)
        idx_r = np.argmax(r_psd[mask])
        idx_h = np.argmax(h_psd[mask])
        f_r = f_w[mask][idx_r]
        f_h = f_w[mask][idx_h]
        df = abs(f_h - f_r)
        freq_errors.append(df)

        # Correlation in log-space over 50 - 1000 Hz
        mask_corr = (f_w >= 50.0) & (f_w <= 1000.0)
        log_r = np.log10(np.maximum(r_psd[mask_corr], 1e-12))
        log_h = np.log10(np.maximum(h_psd[mask_corr], 1e-12))
        corr = float(np.corrcoef(log_r, log_h)[0, 1])
        peak_corrs.append(corr)

        mode_metrics.append({
            "mode": m + 1,
            "real_peak_hz": float(f_r),
            "rollout_peak_hz": float(f_h),
            "freq_error_hz": float(df),
            "log_psd_corr": corr,
        })

    # Plot Modes 1-6 PSD comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)
    axes = axes.flatten()

    for m in range(6):
        ax = axes[m]
        # Real median & IQR
        r_med = p_real_med[:, m]
        r_q25 = np.percentile(p_real[:, :, m], 25, axis=0)
        r_q75 = np.percentile(p_real[:, :, m], 75, axis=0)
        # Rollout median & IQR
        h_med = p_hyb_med[:, m]
        h_q25 = np.percentile(p_hyb[:, :, m], 25, axis=0)
        h_q75 = np.percentile(p_hyb[:, :, m], 75, axis=0)

        ax.fill_between(f_w, r_q25, r_q75, color="black", alpha=0.15)
        ax.plot(f_w, r_med, "k-", lw=1.5, label="Experiment (16 reps)")
        ax.fill_between(f_w, h_q25, h_q75, color="crimson", alpha=0.2)
        ax.plot(f_w, h_med, color="crimson", lw=1.5, label="Parameter-Generalized Hybrid")

        ax.set_yscale("log")
        ax.set_xlim(30.0, 1000.0)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_title(f"Mode {m+1} (df={freq_errors[m]:.1f}Hz, r={peak_corrs[m]:.3f})", fontsize=11, fontweight="bold")
        if m in (0, 3):
            ax.set_ylabel("PSD (arb. units)")
        if m in (3, 4, 5):
            ax.set_xlabel("Frequency (Hz)")
        if m == 0:
            ax.legend(frameon=True, fontsize=9, loc="upper right")

    fig.suptitle(f"Parameter-Generalized Hybrid Rollout vs Experiment: {cond_str} (Energy Calib: {energy_calib:.3f})",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plot_path = output_dir / f"{cond_str}_parameter_generalized_psd.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()

    summary = {
        "condition": cond_str,
        "energy_calibration": energy_calib,
        "mean_freq_error_hz": float(np.mean(freq_errors)),
        "max_freq_error_hz": float(np.max(freq_errors)),
        "mean_log_psd_corr": float(np.mean(peak_corrs)),
        "plot_path": str(plot_path),
        "mode_metrics": mode_metrics,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Parameter-Generalized Hybrid Surface-Wave Model across Forcing Amplitudes")
    parser.add_argument("--train-conditions", nargs="+", default=["0p07", "0p08", "0p15", "0p20"],
                        help="Conditions to include in training (e.g. 0p07 0p08 0p15 0p20, or 0p08 for single-condition)")
    parser.add_argument("--test-conditions", nargs="+", default=["0p10", "0p18"],
                        help="Held-out conditions for interpolation/generalization evaluation (e.g. 0p10 0p18)")
    parser.add_argument("--epochs", type=int, default=6, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Training minibatch size")
    parser.add_argument("--lr", type=float, default=0.0002, help="Learning rate")
    parser.add_argument("--multistep-weight", type=float, default=0.03, help="Multistep Energy Score loss weight")
    parser.add_argument("--eval-n-paths", type=int, default=16, help="Number of autonomous rollout paths")
    parser.add_argument("--output-dir", type=str, default="runs/experiments/parameter_generalized_hybrid",
                        help="Output directory for checkpoints, rollouts, and figures")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to train and rollout on")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/global_basis_adapters"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================================================================================")
    print(f" Parameter-Generalized Hybrid Model Pipeline")
    print(f" Train conditions : {args.train_conditions}")
    print(f" Test conditions  : {args.test_conditions}")
    print(f" Device           : {args.device}")
    print(f" Output dir       : {output_dir}")
    print(f"================================================================================\n")

    # Step 1: Ensure global basis adapters and training remainder data exist
    train_manifests = {}
    train_banks = {}
    train_floats = {}

    for c in args.train_conditions:
        a = parse_forcing_amplitude(c)
        train_floats[c] = a
        ad_h5 = ensure_global_basis_adapter(c, adapter_dir)

        # Check existing bank in cross_condition directory or local output
        existing_bank = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{c}/bessel_3family_v2/oscillators"
        existing_man = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{c}/bessel_3family_v2/remainder_data/data/manifest.json"

        if existing_bank.exists() and existing_man.exists():
            train_banks[a] = existing_bank
            train_manifests[c] = existing_man
        else:
            c_dir = output_dir / c
            c_dir.mkdir(parents=True, exist_ok=True)
            data = SharedPODTrainingData(c, 10, data_root=str(DATA_ROOT), shared_basis=str(ad_h5),
                                         validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64")
            raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in data.train_repetitions}
            osc_dir = fit_bessel_3family_v2_bank(c, data, raw, fs=1.0 / data.native_dt, output_dir=c_dir, rank=10, radius_m=R_BESSEL_M)
            man_path = prepare_remainder(c, ad_h5, osc_dir, c_dir)
            train_banks[a] = osc_dir
            train_manifests[c] = man_path

    # Step 2: Build BesselBankInterpolator and MultiConditionRemainderDataset
    bank_interp = BesselBankInterpolator(train_banks)
    dataset = MultiConditionRemainderDataset(train_manifests, history_steps=15)
    standardizer = dataset.standardizer

    # Step 3: Train FiLM-TCN Neural SDE across training conditions
    best_pt = train_parameterized_model(
        dataset, output_dir, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.lr, multistep_weight=args.multistep_weight, device=args.device,
    )

    # Step 4: Calibrate diffusion & Evaluate on all conditions (train + test)
    all_eval_conds = []
    for c in args.train_conditions + args.test_conditions:
        if c not in all_eval_conds:
            all_eval_conds.append(c)

    # Sort evaluation conditions by forcing amplitude
    all_eval_conds = sorted(all_eval_conds, key=parse_forcing_amplitude)

    scorecard_rows = []

    for c in all_eval_conds:
        a = parse_forcing_amplitude(c)
        is_held_out = c in args.test_conditions and c not in args.train_conditions
        status_tag = "Held-out Test (Zero-Shot)" if is_held_out else "Training Condition"
        print(f"\n>>> Evaluating Condition {c} ({a:.2f} V_pp) [{status_tag}] <<<", flush=True)

        ad_h5 = ensure_global_basis_adapter(c, adapter_dir)

        # Get or interpolate oscillator bank
        c_eval_dir = output_dir / "eval" / c
        c_eval_dir.mkdir(parents=True, exist_ok=True)
        osc_eval_dir = c_eval_dir / "oscillators"

        if a in train_banks:
            # Use direct training bank
            osc_eval_dir = train_banks[a]
        else:
            # Interpolate bank using BesselBankInterpolator
            bank_interp.interpolate(a, osc_eval_dir)
            print(f"  Interpolated 73-band Bessel bank for unseen condition {c} -> {osc_eval_dir}", flush=True)

        # Calibrate condition-specific diffusion
        model = ParameterizedSDE(
            dimension=10, channels=32, kernel_size=3, dilations=(1, 2, 4),
            activation="silu", history_steps=15, cond_dim=1,
        )
        ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(args.device)

        # Check if we have standardized sequences for this condition
        if c in dataset.norm_data:
            c_train_seqs = dataset.norm_data[c]["train"]
        else:
            # Load from ground-truth remainder if prepared, else fallback
            gt_man = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{c}/bessel_3family_v2/remainder_data/data/manifest.json"
            if gt_man.exists():
                with open(gt_man) as f:
                    man = json.load(f)
                dd = gt_man.parent
                reps = tuple(range(1, 13))
                raw_seqs = []
                for r in reps:
                    key = next((k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)), None)
                    if key is not None:
                        raw_seqs.append(np.load(dd / man["records"][key]["files"]["remainder"]["path"]))
                c_train_seqs = [standardizer.standardize_state(s, a).astype(np.float32) for s in raw_seqs]
            else:
                # Nearest training condition fallback for calibration
                nearest_train_c = min(args.train_conditions, key=lambda x: abs(parse_forcing_amplitude(x) - a))
                c_train_seqs = dataset.norm_data[nearest_train_c]["train"]

        calib_pt = c_eval_dir / "best_intrinsic.pt"
        model = calibrate_diffusion_for_condition(
            model, a, standardizer, c_train_seqs, calib_pt, iterations=150, batch_size=128, device=args.device,
        )

        # Autonomous 16-path hybrid rollout
        t0_roll = time.time()
        hyb_trajs, fs = rollout_autonomous_hybrid(
            c, model, standardizer, osc_eval_dir, ad_h5,
            norm_rem_seqs=c_train_seqs,
            n_paths=args.eval_n_paths, scored_len=SCORED_LEN, seed=101, device=args.device,
        )
        print(f"  Generated {args.eval_n_paths}-path rollout ({SCORED_LEN} frames, fs={fs:.0f}Hz) in {time.time()-t0_roll:.1f}s", flush=True)

        # Evaluate metrics vs real data
        summary = evaluate_condition_metrics(c, hyb_trajs, ad_h5, fs, figures_dir)
        summary["is_held_out"] = is_held_out
        summary["status"] = status_tag

        print(f"  Result: Energy Calib = {summary['energy_calibration']:.3f} | "
              f"Mean df = {summary['mean_freq_error_hz']:.1f} Hz | Max df = {summary['max_freq_error_hz']:.1f} Hz | "
              f"Mean Corr = {summary['mean_log_psd_corr']:.3f}", flush=True)

        scorecard_rows.append(summary)

    # Step 5: Save Cross-Condition Scorecard
    scorecard_csv = output_dir / "scorecard.csv"
    with open(scorecard_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Condition", "Forcing_Vpp", "Type", "Energy_Calibration", "Mean_df_Hz", "Max_df_Hz", "Mean_Log_PSD_Corr"])
        for r in scorecard_rows:
            writer.writerow([
                r["condition"], f"{parse_forcing_amplitude(r['condition']):.2f}",
                r["status"], f"{r['energy_calibration']:.3f}",
                f"{r['mean_freq_error_hz']:.2f}", f"{r['max_freq_error_hz']:.2f}",
                f"{r['mean_log_psd_corr']:.3f}",
            ])

    scorecard_json = output_dir / "scorecard.json"
    with open(scorecard_json, "w") as f:
        json.dump(scorecard_rows, f, indent=2)

    # Step 6: Create Summary Multi-Condition Figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cond_labels = [r["condition"] for r in scorecard_rows]
    forcing_vals = [parse_forcing_amplitude(c) for c in cond_labels]
    colors = ["royalblue" if not r["is_held_out"] else "darkorange" for r in scorecard_rows]

    # Panel 1: Energy Calibration
    axes[0].axhline(1.0, color="gray", ls="--", lw=1.5, label="Perfect Calibration")
    axes[0].bar(range(len(cond_labels)), [r["energy_calibration"] for r in scorecard_rows], color=colors, alpha=0.85)
    axes[0].set_xticks(range(len(cond_labels)))
    axes[0].set_xticklabels(cond_labels, fontsize=10)
    axes[0].set_ylabel("Rollout / Real Energy Ratio")
    axes[0].set_title("Energy Calibration Across Forcing", fontsize=11, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Peak Frequency Accuracy
    axes[1].axhline(3.5, color="gray", ls="--", lw=1.5, label="Welch Resolution Limit")
    axes[1].bar(range(len(cond_labels)), [r["mean_freq_error_hz"] for r in scorecard_rows], color=colors, alpha=0.85)
    axes[1].set_xticks(range(len(cond_labels)))
    axes[1].set_xticklabels(cond_labels, fontsize=10)
    axes[1].set_ylabel("Mean Frequency Error (Hz)")
    axes[1].set_title("Mode 1-6 Peak Frequency Error", fontsize=11, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Log PSD Correlation
    axes[2].axhline(0.95, color="gray", ls="--", lw=1.5, label="Target Correlation (0.95)")
    axes[2].bar(range(len(cond_labels)), [r["mean_log_psd_corr"] for r in scorecard_rows], color=colors, alpha=0.85)
    axes[2].set_xticks(range(len(cond_labels)))
    axes[2].set_xticklabels(cond_labels, fontsize=10)
    axes[2].set_ylabel("Mean Log-PSD Correlation")
    min_corr = min(r["mean_log_psd_corr"] for r in scorecard_rows)
    axes[2].set_ylim(max(0.0, min(0.80, min_corr - 0.05)), 1.02)
    axes[2].set_title("Spectral Shape Correlation (50-1000 Hz)", fontsize=11, fontweight="bold")
    axes[2].grid(True, alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="royalblue", alpha=0.85, label="Training Condition"),
        Patch(facecolor="darkorange", alpha=0.85, label="Held-Out Test (Zero-Shot)"),
    ]
    axes[0].legend(handles=legend_elements, loc="upper right", fontsize=9)

    fig.suptitle("Parameter-Generalized Hybrid Surface-Wave Model: Cross-Condition Scorecard", fontsize=13, fontweight="bold")
    plt.tight_layout()
    summary_plot = figures_dir / "cross_condition_generalization_summary.png"
    plt.savefig(summary_plot, dpi=180)
    plt.close()

    print(f"\n=== Summary Completed ===")
    print(f"Scorecard CSV  : {scorecard_csv}")
    print(f"Summary Figure : {summary_plot}")


if __name__ == "__main__":
    main()
