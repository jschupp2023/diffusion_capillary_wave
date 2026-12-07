#!/usr/bin/env python3
"""Compact sequential study for universal velocity-ACF and amplitude constraints.

Evaluates whether universal short-lag velocity-ACF loss combined with established
amplitude/energy constraints resolves the 1-2 kHz transition failure without
destabilizing capillary energy, modal variances, or conditional NLL.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import shutil
import sys

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.capillary_energy import capillary_stiffness, energy_series, length_scale
from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.study import center_weights
from modelling.neural_sde.experiments.hybrid_handoff_study import (
    Handoff, _names, metrics_for, simulate_bank, training_median_metrics
)
from modelling.neural_sde.losses import EulerMaruyamaNLL, MultistepVelocityEnergyScore
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import load_model, set_trainable_components

DEFAULT_PARENT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt"
DEFAULT_MANIFEST = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_BANK = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1"

STUDY_SPEC = {
    "version": 1,
    "kind": "hybrid_handoff",
    "repository": "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence",
    "python": "/home/jonas/miniforge3/envs/diff-model-mit/bin/python",
    "source_model": "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/experiments/forcing_specific_0p08_benchmark_target",
    "edge_samples": 14401,
    "operator_fft": 32768,
    "evaluation_start": 32,
    "evaluation_length": 49152,
    "paths_per_repetition": 4,
    "evaluate_output_filter": False,
    "rollout_seed": 20261118,
    "oscillator_seed": 20262118,
}

ARM_SPEC = {
    "id": "half_long_dense",
    "schedule": "gradual",
    "transition_hz": [500.0, 1500.0],
    "end_scale": 0.5,
    "bank_fade_hz": None,
}

BANDS = ((50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def load_sequences(manifest_path: Path, repetitions: range) -> list[np.ndarray]:
    manifest = json.loads(manifest_path.read_text())
    return [
        np.load(
            manifest_path.parent
            / manifest["records"][repetition_name(manifest, repetition)]["files"]["remainder"]["path"]
        ).astype(np.float32, copy=False)
        for repetition in repetitions
    ]


def load_full_sequences(manifest_path: Path, repetitions: range) -> list[np.ndarray]:
    data_dir = manifest_path.parent
    files = sorted(data_dir.glob("Ca_ac_0p000664_rep*_full.npy"),
                   key=lambda p: int(p.stem.split("_rep", 1)[1].split("_", 1)[0]))
    return [np.load(p, mmap_mode="r").astype(np.float32, copy=False) for p in files if int(p.stem.split("_rep", 1)[1].split("_", 1)[0]) in repetitions]


def compute_target_moments(
    remainder_sequences: list[np.ndarray], full_sequences: list[np.ndarray], max_lag: int
) -> dict[str, np.ndarray]:
    vel_variances, vel_acfs, pos_variances, pos_covs = [], [], [], []
    for seq in remainder_sequences:
        pos_centered = seq.astype(np.float64) - seq.mean(axis=0, keepdims=True)
        pos_variances.append(np.mean(pos_centered ** 2, axis=0))
        pos_covs.append(np.cov(seq.astype(np.float64), rowvar=False))

        vel = np.diff(seq.astype(np.float64), axis=0)
        vel -= vel.mean(axis=0, keepdims=True)
        v_var = np.mean(vel * vel, axis=0)
        vel_variances.append(v_var)
        corr = [
            np.mean(vel[:-lag] * vel[lag:], axis=0) / np.maximum(v_var, 1e-12)
            for lag in range(1, max_lag + 1)
        ]
        vel_acfs.append(np.stack(corr))

    full_acfs = []
    for f_seq in full_sequences:
        f_val = f_seq.astype(np.float64)
        f_vel = np.diff(f_val, axis=0)
        f_vel -= f_vel.mean(axis=0, keepdims=True)
        f_var = np.mean(f_vel * f_vel, axis=0)
        f_corr = [
            np.mean(f_vel[:-lag] * f_vel[lag:], axis=0) / np.maximum(f_var, 1e-12)
            for lag in range(1, max_lag + 1)
        ]
        full_acfs.append(np.stack(f_corr))

    return {
        "position_variance": np.median(pos_variances, axis=0),
        "position_covariance": np.median(np.stack(pos_covs), axis=0),
        "velocity_variance": np.median(vel_variances, axis=0),
        "velocity_acf": np.median(vel_acfs, axis=0),
        "full_velocity_acf": np.median(full_acfs, axis=0),
    }


def sample_starts(
    sequences: list[np.ndarray], count: int, history_steps: int,
    horizon: int, rng: np.random.Generator, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int]]]:
    states, histories, locs = [], [], []
    for _ in range(count):
        s_idx = int(rng.integers(len(sequences)))
        seq = sequences[s_idx]
        index = int(rng.integers(history_steps, len(seq) - horizon - 1))
        states.append(seq[index])
        histories.append(seq[index - history_steps:index][::-1].copy())
        locs.append((s_idx, index))
    return (
        torch.as_tensor(np.stack(states), device=device),
        torch.as_tensor(np.stack(histories), device=device),
        locs,
    )


def differentiable_rollout(
    model: NeuralSDE, initial: torch.Tensor, history: torch.Tensor,
    horizon: int, noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    state = initial
    history_state = history
    velocity = model._frame_velocity(state, history_state)
    cache = model.new_tcn_cache()
    gen_states, gen_velocities = [], []
    for step in range(horizon):
        mean, factor = model.velocity_base_step_distribution(
            state, history_state, velocity,
            **({"tcn_cache": cache} if cache is not None else {}),
        )
        draw = noise[step] if noise is not None else torch.randn_like(state)
        stochastic = (
            torch.matmul(draw, factor.T)
            if factor.ndim == 2
            else torch.matmul(factor, draw.unsqueeze(-1)).squeeze(-1)
        )
        velocity = mean + stochastic
        following = state + model.config.lag_steps * velocity
        history_state = torch.cat(
            (state.unsqueeze(-2), history_state[..., :-1, :]), dim=-2
        )
        state = following
        gen_states.append(state)
        gen_velocities.append(velocity)
    return torch.stack(gen_states, dim=1), torch.stack(gen_velocities, dim=1)


def fixed_validation_nll(
    model: NeuralSDE, val_initial: torch.Tensor, val_next: torch.Tensor,
    val_history: torch.Tensor, nll_fn: EulerMaruyamaNLL,
) -> float:
    model.eval()
    with torch.no_grad():
        val_loss = float(nll_fn(model, val_initial, val_next, history_states=val_history))
    model.train()
    return val_loss


def train_candidate_arm(
    arm_spec: dict,
    model: NeuralSDE,
    training_sequences: list[np.ndarray],
    validation_sequences: list[np.ndarray],
    targets: dict[str, np.ndarray],
    stiffness_tensor: torch.Tensor,
    micron_scale: float,
    output_dir: Path,
    device: torch.device,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    updates = arm_spec.get("updates", 80)
    batch_size = arm_spec.get("batch_size", 96)
    horizon = arm_spec.get("horizon", 128)
    max_lag = arm_spec.get("max_lag", 60)
    learning_rate = arm_spec.get("learning_rate", 2e-5)
    train_mode = arm_spec.get("train_mode", "joint")
    nll_tolerance = arm_spec.get("nll_tolerance_percent", 5.0)
    es_horizons = arm_spec.get("es_horizons", (20, 48, 72, 96))

    trainable = set_trainable_components(model, train_mode)
    config = model.config
    rng = np.random.default_rng(arm_spec.get("seed", 4208))
    torch.manual_seed(arm_spec.get("seed", 4208))

    target_pos_var = torch.as_tensor(targets["position_variance"], dtype=torch.float32, device=device)
    target_pos_cov = torch.as_tensor(targets["position_covariance"], dtype=torch.float32, device=device)
    target_vel_var = torch.as_tensor(targets["velocity_variance"], dtype=torch.float32, device=device)
    target_acf = torch.as_tensor(targets["velocity_acf"], dtype=torch.float32, device=device)
    target_cap_energy = 0.5 * torch.sum(stiffness_tensor * target_pos_cov) * (micron_scale ** 2)

    nll_fn = EulerMaruyamaNLL()
    es_vel_fn = MultistepVelocityEnergyScore(horizons=es_horizons, particles=4, target="velocity")

    # Fixed validation population for monitoring
    val_rng = np.random.default_rng(777)
    val_initial, val_history, val_locs = sample_starts(
        validation_sequences, 256, config.history_steps, horizon, val_rng, device
    )
    val_next = torch.stack([
        torch.as_tensor(validation_sequences[s_idx][pos + 1], device=device)
        for s_idx, pos in val_locs
    ])
    val_noise_gen = torch.Generator(device=device).manual_seed(777)
    val_noise = torch.randn(
        horizon, len(val_initial), config.reduced_dim,
        dtype=val_initial.dtype, device=device, generator=val_noise_gen,
    )

    # Scoring weights from audit
    w_acf = arm_spec.get("w_acf", 1.0)
    w_cap = arm_spec.get("w_cap", 0.0)
    w_es = arm_spec.get("w_es", 0.0)
    w_pos = arm_spec.get("w_pos", 0.0)
    w_nll = arm_spec.get("w_nll", 0.0)

    val_es_targets = None
    if w_es > 0:
        val_es_list = []
        for s_idx, pos in val_locs:
            seq = validation_sequences[s_idx]
            v_t = [seq[pos + h] - seq[pos + h - 1] for h in es_horizons]
            val_es_list.append(np.stack(v_t))
        val_es_targets = torch.as_tensor(np.stack(val_es_list), dtype=torch.float32, device=device)

    # Initial baseline evaluations
    model.eval()
    with torch.no_grad():
        v_states, v_vels = differentiable_rollout(model, val_initial, val_history, horizon, val_noise)
        v_c = v_vels - v_vels.mean(dim=(0, 1), keepdim=True)
        v_v = torch.mean(v_c.square(), dim=(0, 1))
        v_a = torch.stack([
            torch.mean(v_c[:, :-lag] * v_c[:, lag:], dim=(0, 1)) / v_v.clamp_min(1e-12)
            for lag in range(1, max_lag + 1)
        ])
        z_c = v_states - v_states.mean(dim=(0, 1), keepdim=True)
        z_cov = torch.einsum("btd,bte->de", z_c, z_c) / (len(val_initial) * horizon - 1)
        v_energy = 0.5 * torch.sum(stiffness_tensor * z_cov) * (micron_scale ** 2)

        init_acf_loss = float((v_a - target_acf).square().mean())
        init_cap_loss = float(torch.log(v_energy.clamp_min(1e-18) / target_cap_energy.clamp_min(1e-18)).square())
        init_pos_loss = float(torch.log(torch.mean(z_c.square(), dim=(0, 1)).clamp_min(1e-12) / target_pos_var.clamp_min(1e-12)).square().mean())
        init_nll = fixed_validation_nll(model, val_initial, val_next, val_history, nll_fn)

    # Scales for loss normalization
    acf_scale = max(init_acf_loss, 1e-6)
    cap_scale = max(init_cap_loss, 1e-6)
    pos_scale = max(init_pos_loss, 1e-6)
    nll_scale = max(abs(init_nll), 1.0)
    es_scale = 1.677


    def compute_loss(gen_states, gen_velocities, initial_batch, next_batch, history_batch, es_targets=None):
        loss_components = {}
        # 1. ACF
        v_cnt = gen_velocities - gen_velocities.mean(dim=(0, 1), keepdim=True)
        v_vr = torch.mean(v_cnt.square(), dim=(0, 1))
        v_cr = torch.stack([
            torch.mean(v_cnt[:, :-lag] * v_cnt[:, lag:], dim=(0, 1)) / v_vr.clamp_min(1e-12)
            for lag in range(1, max_lag + 1)
        ])
        l_acf = (v_cr - target_acf).square().mean()
        loss_components["acf"] = float(l_acf.detach())

        total_loss = w_acf * (l_acf / acf_scale)

        # 2. Capillary Energy
        if w_cap > 0:
            z_cnt = gen_states - gen_states.mean(dim=(0, 1), keepdim=True)
            cov_mat = torch.einsum("btd,bte->de", z_cnt, z_cnt) / (gen_states.shape[0] * gen_states.shape[1] - 1)
            e_cap = 0.5 * torch.sum(stiffness_tensor * cov_mat) * (micron_scale ** 2)
            l_cap = torch.log(e_cap.clamp_min(1e-18) / target_cap_energy.clamp_min(1e-18)).square()
            loss_components["cap_energy"] = float(l_cap.detach())
            total_loss = total_loss + w_cap * (l_cap / cap_scale)

        # 3. Position Variance
        if w_pos > 0:
            z_cnt = gen_states - gen_states.mean(dim=(0, 1), keepdim=True)
            z_vr = torch.mean(z_cnt.square(), dim=(0, 1))
            l_pos = torch.log(z_vr.clamp_min(1e-12) / target_pos_var.clamp_min(1e-12)).square().mean()
            loss_components["pos_var"] = float(l_pos.detach())
            total_loss = total_loss + w_pos * (l_pos / pos_scale)

        # 4. Energy score
        if w_es > 0 and es_targets is not None:
            es_dict = es_vel_fn.per_horizon(model, initial_batch, es_targets, history_states=history_batch)
            l_es = torch.stack(list(es_dict.values())).mean()
            loss_components["energy_score"] = float(l_es.detach())
            total_loss = total_loss + w_es * (l_es / es_scale)

        # 5. One-step NLL
        if w_nll > 0:
            l_nll = nll_fn(model, initial_batch, next_batch, history_states=history_batch)
            loss_components["nll"] = float(l_nll.detach())
            total_loss = total_loss + w_nll * (l_nll / nll_scale)

        return total_loss, loss_components

    initial_score = w_acf + w_cap + w_pos + w_es + w_nll
    best_score = initial_score
    best_step = 0
    best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    records = [{
        "step": 0, "acf_loss": init_acf_loss, "cap_loss": init_cap_loss,
        "pos_loss": init_pos_loss, "val_nll": init_nll,
        "nll_degradation_pct": 0.0, "score": initial_score, "accepted": True,
    }]

    print(f"[{arm_spec['name']}] Step 00: acf={init_acf_loss:.6g} cap={init_cap_loss:.6g} "
          f"pos={init_pos_loss:.6g} val_nll={init_nll:.5f} score={initial_score:.4f}", flush=True)

    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=learning_rate * 0.1)

    for step in range(1, updates + 1):
        model.train()
        initial, history, locs = sample_starts(
            training_sequences, batch_size, config.history_steps, horizon, rng, device
        )
        next_states = torch.stack([
            torch.as_tensor(training_sequences[s_idx][pos + 1], device=device)
            for s_idx, pos in locs
        ])

        es_targets = None
        if w_es > 0:
            es_list = []
            for s_idx, pos in locs:
                seq = training_sequences[s_idx]
                v_t = [seq[pos + h] - seq[pos + h - 1] for h in es_horizons]
                es_list.append(np.stack(v_t))
            es_targets = torch.as_tensor(np.stack(es_list), dtype=torch.float32, device=device)

        gen_states, gen_velocities = differentiable_rollout(model, initial, history, horizon)
        loss, comp = compute_loss(gen_states, gen_velocities, initial, next_states, history, es_targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step % arm_spec.get("eval_every", 10) == 0 or step == updates:
            model.eval()
            with torch.no_grad():
                v_states, v_vels = differentiable_rollout(model, val_initial, val_history, horizon, val_noise)
                val_loss, val_comp = compute_loss(v_states, v_vels, val_initial, val_next, val_history, val_es_targets)
                val_nll = fixed_validation_nll(model, val_initial, val_next, val_history, nll_fn)

            deg = 100.0 * (val_nll - init_nll) / abs(init_nll)
            val_score = float(val_loss.detach())
            accepted = (deg <= nll_tolerance) and (val_score < best_score)

            if accepted:
                best_score = val_score
                best_step = step
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            record = {
                "step": step,
                "val_acf": val_comp.get("acf", 0.0),
                "val_cap": val_comp.get("cap_energy", 0.0),
                "val_pos": val_comp.get("pos_var", 0.0),
                "val_nll": val_nll,
                "nll_degradation_pct": deg,
                "score": val_score,
                "accepted": accepted,
            }
            records.append(record)
            print(f"[{arm_spec['name']}] Step {step:02d}: score={val_score:.4f} acf={val_comp.get('acf', 0):.6g} "
                  f"cap={val_comp.get('cap_energy', 0):.6g} val_nll={val_nll:.5f} ({deg:+.2f}%)"
                  f"{' [BEST]' if accepted else ''}", flush=True)

    # Save best checkpoint
    payload = dict(
        model_config=config.to_dict(),
        model_state=best_weights,
        arm_spec=arm_spec,
        best_step=best_step,
        best_score=best_score,
        initial_val_nll=init_nll,
        history=records,
    )
    save_checkpoint(ckpt_dir / "best.pt", payload)
    (output_dir / "history.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(f"[{arm_spec['name']}] Completed training. Best step {best_step} saved to {ckpt_dir / 'best.pt'}", flush=True)

    # Load best weights back into model for evaluation
    model.load_state_dict(best_weights)
    return payload


def evaluate_screening(
    model: NeuralSDE,
    manifest_path: Path,
    bank_dir: Path,
    output_dir: Path,
    arm_spec: dict,
    target_moments_dict: dict,
    eval_length: int = 16384,
    paths_per_rep: int = 2,
    rollout_seed: int = 20261118,
    osc_seed: int = 20262118,
    eval_start: int = 32,
) -> dict:
    eval_dir = output_dir / "evaluation_screening"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "summary.json"

    manifest = json.loads(manifest_path.read_text())
    names = list(manifest["records"])[-2:]  # rep13, rep14
    arrays = [np.load(manifest_path.parent / manifest["records"][n]["files"]["remainder"]["path"]) for n in names]
    prep_data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")

    op = Handoff(STUDY_SPEC, ARM_SPEC)
    total_len = eval_length + 2 * op.edge

    h = model.config.history_steps
    initial = torch.tensor(np.stack([a[eval_start] for a in arrays]), dtype=torch.float32, device="cuda")
    history = torch.tensor(np.stack([a[eval_start - h:eval_start][::-1].copy() for a in arrays]), dtype=torch.float32, device="cuda")

    model.eval()
    with torch.inference_mode():
        neural = model.rollout(
            initial, horizon=total_len - 1, num_trajectories=paths_per_rep,
            history_states=history, seed=rollout_seed,
        ).cpu().numpy()

    raw_neural = neural[:, :, op.edge:-op.edge]  # [reps, paths, length, 10]
    bank = simulate_bank(op, bank_dir, len(names) * paths_per_rep, eval_length, osc_seed).reshape(
        len(names), paths_per_rep, eval_length, 10
    )
    hybrid_full = raw_neural + bank  # [reps, paths, length, 10]

    # Reference training data for spectra and energy
    train_names = _names(prep_data, "train")
    train_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in train_names])
    val_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in names])

    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    weights = center_weights(prep_data)
    mean_weights = pod_modes.reshape(10, -1).mean(axis=1)

    train_energy = np.mean(
        energy_series(train_reference.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(train_reference), -1),
        axis=1
    )

    flat_hybrid = hybrid_full.reshape(-1, eval_length, 10)
    repeated_val_ref = np.repeat(val_reference[:, None], paths_per_rep, axis=1).reshape(-1, eval_length, 10)

    f, pref, pgen, score = metrics_for(repeated_val_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)
    score["training_median"] = training_median_metrics(
        train_reference, flat_hybrid, op.fs, weights, mean_weights,
        score["capillary_energy_generated_J"], train_energy
    )

    # Complete-hybrid velocity ACF RMSE across modes
    hybrid_vel = np.diff(flat_hybrid, axis=1)  # [paths, length-1, 10]
    hybrid_vel -= hybrid_vel.mean(axis=1, keepdims=True)
    h_var = np.mean(hybrid_vel ** 2, axis=1)  # [paths, 10]
    hybrid_acfs = []
    for lag in range(1, 61):
        corr_l = np.mean(hybrid_vel[:, :-lag] * hybrid_vel[:, lag:], axis=1) / np.maximum(h_var, 1e-12)
        hybrid_acfs.append(np.mean(corr_l, axis=0))  # [10]
    model_full_acf = np.stack(hybrid_acfs)  # [60, 10]

    target_full_acf = target_moments_dict["full_velocity_acf"][:60]
    acf_rmse_per_mode = np.sqrt(np.mean((model_full_acf - target_full_acf) ** 2, axis=0))  # [10]

    tm = score["training_median"]
    modal_rows = tm["modal"]
    h_rows = [r for r in modal_rows if r["low_hz"] in (1000, 1500)]
    h_rmse = float(np.mean([r["rmse_db"] for r in h_rows]))
    h_pow = float(np.median([r["power_ratio"] for r in h_rows]))

    stat_ratio = float(
        np.mean(np.var(flat_hybrid[:, eval_length // 2:], axis=1))
        / np.maximum(np.mean(np.var(flat_hybrid[:, :eval_length // 2], axis=1)), 1e-12)
    )

    summary = {
        "arm_name": arm_spec.get("name", "unknown"),
        "evaluation_length": eval_length,
        "paths_per_repetition": paths_per_rep,
        "mean_modal_rmse_db": tm["mean_modal_rmse_db"],
        "handoff_1000_2000_mean_rmse_db": h_rmse,
        "handoff_1000_2000_median_power_ratio": h_pow,
        "center_psd_rmse_db": tm["global_psd"]["center"]["rmse_db"],
        "center_psd_power_ratio": tm["global_psd"]["center"]["power_ratio"],
        "spatial_mean_rmse_db": tm["global_psd"]["spatial_mean"]["rmse_db"],
        "spatial_mean_power_ratio": tm["global_psd"]["spatial_mean"]["power_ratio"],
        "capillary_energy_ratio_to_training_median": tm["capillary_energy_ratio_to_training_median"],
        "stationarity_second_over_first": stat_ratio,
        "variance_ratio_to_training_median": tm["variance_ratio_to_training_median"],
        "velocity_acf_rmse_per_mode": acf_rmse_per_mode.tolist(),
        "mean_velocity_acf_rmse": float(np.mean(acf_rmse_per_mode)),
        "g1_1000_1500_power_ratio": next(r["power_ratio"] for r in modal_rows if r["coordinate"] == "G1" and r["low_hz"] == 1000),
        "g1_1500_2000_power_ratio": next(r["power_ratio"] for r in modal_rows if r["coordinate"] == "G1" and r["low_hz"] == 1500),
        "g5_1500_2000_power_ratio": next(r["power_ratio"] for r in modal_rows if r["coordinate"] == "G5" and r["low_hz"] == 1500),
        "g7_1500_2000_power_ratio": next(r["power_ratio"] for r in modal_rows if r["coordinate"] == "G7" and r["low_hz"] == 1500),
    }

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        eval_dir / "spectra.npz",
        frequency_hz=f,
        reference_psd=pref,
        unfiltered_psd=pgen,
        model_velocity_acf=model_full_acf,
        target_velocity_acf=target_full_acf,
    )
    return summary


def run_full_evaluation(
    model: NeuralSDE,
    manifest_path: Path,
    bank_dir: Path,
    output_dir: Path,
    arm_name: str,
    target_moments_dict: dict,
    eval_length: int = 49152,
    paths_per_rep: int = 4,
    rollout_seed: int = 20261117,
    osc_seed: int = 20262117,
    eval_start: int = 32,
) -> dict:
    eval_dir = output_dir / f"evaluation_full_seed{rollout_seed}"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summary_path = eval_dir / "summary.json"

    manifest = json.loads(manifest_path.read_text())
    names = list(manifest["records"])[-2:]  # rep13, rep14
    arrays = [np.load(manifest_path.parent / manifest["records"][n]["files"]["remainder"]["path"]) for n in names]
    prep_data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")

    op = Handoff(STUDY_SPEC, ARM_SPEC)
    total_len = eval_length + 2 * op.edge

    h = model.config.history_steps
    initial = torch.tensor(np.stack([a[eval_start] for a in arrays]), dtype=torch.float32, device="cuda")
    history = torch.tensor(np.stack([a[eval_start - h:eval_start][::-1].copy() for a in arrays]), dtype=torch.float32, device="cuda")

    model.eval()
    with torch.inference_mode():
        neural = model.rollout(
            initial, horizon=total_len - 1, num_trajectories=paths_per_rep,
            history_states=history, seed=rollout_seed,
        ).cpu().numpy()

    raw_neural = neural[:, :, op.edge:-op.edge]
    bank = simulate_bank(op, bank_dir, len(names) * paths_per_rep, eval_length, osc_seed).reshape(
        len(names), paths_per_rep, eval_length, 10
    )
    hybrid_full = raw_neural + bank

    train_names = _names(prep_data, "train")
    train_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in train_names])
    val_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in names])

    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    weights = center_weights(prep_data)
    mean_weights = pod_modes.reshape(10, -1).mean(axis=1)

    train_energy = np.mean(
        energy_series(train_reference.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(train_reference), -1),
        axis=1
    )

    flat_hybrid = hybrid_full.reshape(-1, eval_length, 10)
    repeated_val_ref = np.repeat(val_reference[:, None], paths_per_rep, axis=1).reshape(-1, eval_length, 10)

    f, pref, pgen, score = metrics_for(repeated_val_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)
    score["training_median"] = training_median_metrics(
        train_reference, flat_hybrid, op.fs, weights, mean_weights,
        score["capillary_energy_generated_J"], train_energy
    )

    # Complete-hybrid velocity ACF
    hybrid_vel = np.diff(flat_hybrid, axis=1)
    hybrid_vel -= hybrid_vel.mean(axis=1, keepdims=True)
    h_var = np.mean(hybrid_vel ** 2, axis=1)
    hybrid_acfs = []
    for lag in range(1, 61):
        corr_l = np.mean(hybrid_vel[:, :-lag] * hybrid_vel[:, lag:], axis=1) / np.maximum(h_var, 1e-12)
        hybrid_acfs.append(np.mean(corr_l, axis=0))
    model_full_acf = np.stack(hybrid_acfs)

    target_full_acf = target_moments_dict["full_velocity_acf"][:60]
    acf_rmse_per_mode = np.sqrt(np.mean((model_full_acf - target_full_acf) ** 2, axis=0))

    tm = score["training_median"]
    modal_rows = tm["modal"]
    h_rows = [r for r in modal_rows if r["low_hz"] in (1000, 1500)]
    h_rmse = float(np.mean([r["rmse_db"] for r in h_rows]))
    h_pow = float(np.median([r["power_ratio"] for r in h_rows]))

    bands_dict = {}
    for lo, hi in BANDS:
        b_rows = [r for r in modal_rows if r["low_hz"] == lo and r["high_hz"] == hi]
        bands_dict[f"{lo}_{hi}"] = {
            "low_hz": lo,
            "high_hz": hi,
            "rmse_db": float(np.mean([r["rmse_db"] for r in b_rows])),
            "median_power_ratio": float(np.median([r["power_ratio"] for r in b_rows])),
        }

    stat_ratio = float(
        np.mean(np.var(flat_hybrid[:, eval_length // 2:], axis=1))
        / np.maximum(np.mean(np.var(flat_hybrid[:, :eval_length // 2], axis=1)), 1e-12)
    )

    summary = {
        "arm_name": arm_name,
        "rollout_seed": rollout_seed,
        "evaluation_length": eval_length,
        "paths_per_repetition": paths_per_rep,
        "mean_modal_rmse_db": tm["mean_modal_rmse_db"],
        "handoff_1000_2000_mean_rmse_db": h_rmse,
        "handoff_1000_2000_median_power_ratio": h_pow,
        "bands": bands_dict,
        "center_psd": tm["global_psd"]["center"],
        "spatial_mean_psd": tm["global_psd"]["spatial_mean"],
        "capillary_energy_ratio_to_training_median": tm["capillary_energy_ratio_to_training_median"],
        "stationarity_second_over_first": stat_ratio,
        "variance_ratio_to_training_median": tm["variance_ratio_to_training_median"],
        "velocity_acf_rmse_per_mode": acf_rmse_per_mode.tolist(),
        "mean_velocity_acf_rmse": float(np.mean(acf_rmse_per_mode)),
        "per_mode_1000_1500": {f"G{i+1}": float(next(r["power_ratio"] for r in modal_rows if r["coordinate"] == f"G{i+1}" and r["low_hz"] == 1000)) for i in range(10)},
        "per_mode_1500_2000": {f"G{i+1}": float(next(r["power_ratio"] for r in modal_rows if r["coordinate"] == f"G{i+1}" and r["low_hz"] == 1500)) for i in range(10)},
    }

    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        eval_dir / "spectra.npz",
        frequency_hz=f,
        reference_psd=pref,
        unfiltered_psd=pgen,
        model_velocity_acf=model_full_acf,
        target_velocity_acf=target_full_acf,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="0p08 Universal Velocity-ACF Study")
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Universal Velocity-ACF Study: 0p08 Handoff Optimization ===", flush=True)
    print(f"Output directory: {output_root}", flush=True)

    # 1. Load targets
    training_sequences = load_sequences(args.manifest.resolve(), range(1, 13))
    validation_sequences = load_sequences(args.manifest.resolve(), range(13, 15))
    full_train_sequences = load_full_sequences(args.manifest.resolve(), range(1, 13))

    targets = compute_target_moments(training_sequences, full_train_sequences, max_lag=60)

    # Stiffness matrix
    manifest_data = json.loads(args.manifest.resolve().read_text())
    prep_data = SharedPODTrainingData(**manifest_data["parent_config"], output_dtype="float64")
    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness_matrix_np, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    stiffness_tensor = torch.as_tensor(stiffness_matrix_np, dtype=torch.float32, device=device)
    micron_scale = length_scale("microns")

    # 2. Candidate Arm Specifications
    candidate_arms = [
        {
            "name": "arm1_acf_capillary_joint",
            "desc": "Universal Velocity-ACF + Capillary Energy constraint (joint drift+diffusion)",
            "w_acf": 1.0,
            "w_cap": 0.25,
            "w_pos": 0.0,
            "w_es": 0.0,
            "w_nll": 0.0,
            "train_mode": "joint",
            "learning_rate": 2e-5,
            "updates": 80,
            "batch_size": 96,
            "horizon": 128,
            "max_lag": 60,
        },
        {
            "name": "arm2_acf_multistep_joint",
            "desc": "Universal Velocity-ACF + Multistep Velocity Energy Score (joint drift+diffusion)",
            "w_acf": 1.0,
            "w_cap": 0.0,
            "w_pos": 0.0,
            "w_es": 10.0,
            "w_nll": 0.0,
            "train_mode": "joint",
            "learning_rate": 2e-5,
            "updates": 80,
            "batch_size": 96,
            "horizon": 128,
            "max_lag": 60,
        },
        {
            "name": "arm3_acf_pos_var_joint",
            "desc": "Universal Velocity-ACF + Position Variance constraint (joint drift+diffusion)",
            "w_acf": 1.0,
            "w_cap": 0.0,
            "w_pos": 0.40,
            "w_es": 0.0,
            "w_nll": 0.0,
            "train_mode": "joint",
            "learning_rate": 2e-5,
            "updates": 80,
            "batch_size": 96,
            "horizon": 128,
            "max_lag": 60,
        },
        {
            "name": "arm4_acf_capillary_nll",
            "desc": "Universal Velocity-ACF + Capillary Energy + NLL Anchor (joint drift+diffusion)",
            "w_acf": 1.0,
            "w_cap": 0.25,
            "w_pos": 0.0,
            "w_es": 0.0,
            "w_nll": 0.10,
            "train_mode": "joint",
            "learning_rate": 2e-5,
            "updates": 80,
            "batch_size": 96,
            "horizon": 128,
            "max_lag": 60,
        },
        {
            "name": "arm5_acf_capillary_drift_only",
            "desc": "Universal Velocity-ACF + Capillary Energy constraint (drift-only, diffusion frozen)",
            "w_acf": 1.0,
            "w_cap": 0.25,
            "w_pos": 0.0,
            "w_es": 0.0,
            "w_nll": 0.0,
            "train_mode": "drift",
            "learning_rate": 2e-5,
            "updates": 80,
            "batch_size": 96,
            "horizon": 128,
            "max_lag": 60,
        },
    ]

    screening_len = 8192 if args.smoke_test else 16384
    screening_paths = 1 if args.smoke_test else 2
    full_len = 8192 if args.smoke_test else 49152
    full_paths = 1 if args.smoke_test else 4
    seeds = [20261117] if args.smoke_test else [20261117, 20261118, 20261119]

    if args.smoke_test:
        print("[SMOKE TEST MODE ENABLED: updates=2, length=8192]", flush=True)
        for arm in candidate_arms:
            arm["updates"] = 2
            arm["batch_size"] = 16
            arm["eval_every"] = 2

    # Save candidate definitions
    (output_root / "arms.json").write_text(json.dumps(candidate_arms, indent=2) + "\n")

    # Evaluate Stage A control on screening protocol
    print("\n--- Evaluating Stage A Parent Control on Screening Protocol ---", flush=True)
    stage_a_ckpt = args.parent.resolve()
    model_stage_a, _ = load_model(stage_a_ckpt, device)
    model_stage_a.tcn_rollout_cache = True
    stage_a_screening = evaluate_screening(
        model_stage_a, args.manifest.resolve(), args.bank.resolve(),
        output_root / "stage_a_control",
        {"name": "Stage A Control"},
        targets,
        eval_length=screening_len,
        paths_per_rep=screening_paths,
    )
    print(f"Stage A Screening: 1-2 kHz RMSE = {stage_a_screening['handoff_1000_2000_mean_rmse_db']:.3f} dB | "
          f"1-2 kHz Power = {stage_a_screening['handoff_1000_2000_median_power_ratio']:.3f} | "
          f"Energy = {stage_a_screening['capillary_energy_ratio_to_training_median']:.3f} | "
          f"Mean ACF RMSE = {stage_a_screening['mean_velocity_acf_rmse']:.4f}", flush=True)

    # 3. Train and Screen Candidates
    screening_summaries = {"stage_a_control": stage_a_screening}

    for arm in candidate_arms:
        arm_dir = output_root / arm["name"]
        print(f"\n=======================================================", flush=True)
        print(f"Processing Arm: {arm['name']} ({arm['desc']})", flush=True)
        print(f"=======================================================", flush=True)

        if not args.skip_train or not (arm_dir / "checkpoint/best.pt").exists():
            # Load fresh Stage A weights
            model_arm, _ = load_model(stage_a_ckpt, device)
            model_arm.tcn_rollout_cache = True
            train_candidate_arm(
                arm, model_arm, training_sequences, validation_sequences,
                targets, stiffness_tensor, micron_scale, arm_dir, device
            )

        # Run screening evaluation
        best_pt = arm_dir / "checkpoint/best.pt"
        model_eval, _ = load_model(best_pt, device)
        model_eval.tcn_rollout_cache = True
        arm_screening = evaluate_screening(
            model_eval, args.manifest.resolve(), args.bank.resolve(),
            arm_dir, arm, targets,
            eval_length=screening_len,
            paths_per_rep=screening_paths,
        )
        screening_summaries[arm["name"]] = arm_screening
        print(f"[{arm['name']}] Screening: 1-2 kHz RMSE = {arm_screening['handoff_1000_2000_mean_rmse_db']:.3f} dB | "
              f"1-2 kHz Power = {arm_screening['handoff_1000_2000_median_power_ratio']:.3f} | "
              f"Energy = {arm_screening['capillary_energy_ratio_to_training_median']:.3f} | "
              f"Mean ACF RMSE = {arm_screening['mean_velocity_acf_rmse']:.4f}", flush=True)

    # Save screening comparison table
    (output_root / "screening_summary.json").write_text(json.dumps(screening_summaries, indent=2) + "\n")

    print("\n" + "=" * 110)
    print("SCREENING RESULTS TABLE (16,384 samples, 2 paths, locked test reps excluded)")
    print("-" * 110)
    print(f"{'Arm':<30} | {'1-2k RMSE':<10} | {'1-2k Pow':<8} | {'Modal RMSE':<10} | {'Energy/Med':<10} | {'Center RMSE':<11} | {'ACF RMSE':<8}")
    print("-" * 110)
    for k, v in screening_summaries.items():
        print(
            f"{k:<30} | {v['handoff_1000_2000_mean_rmse_db']:<10.3f} | {v['handoff_1000_2000_median_power_ratio']:<8.3f} | "
            f"{v['mean_modal_rmse_db']:<10.3f} | {v['capillary_energy_ratio_to_training_median']:<10.3f} | "
            f"{v['center_psd_rmse_db']:<11.3f} | {v['mean_velocity_acf_rmse']:<8.4f}"
        )
    print("=" * 110)

    # 4. Identify best candidates meeting Priority 1:
    # Priority 1: finite stationary rollout, capillary energy within training distribution (e.g. 0.90 - 1.15)
    qualifying = []
    for arm in candidate_arms:
        res = screening_summaries[arm["name"]]
        e_ratio = res["capillary_energy_ratio_to_training_median"]
        h_rmse = res["handoff_1000_2000_mean_rmse_db"]
        stat = res["stationarity_second_over_first"]
        # Must have energy bounded and reasonable stationarity
        if 0.85 <= e_ratio <= 1.25 and 0.75 <= stat <= 1.25:
            qualifying.append((arm["name"], h_rmse, res))

    qualifying.sort(key=lambda x: x[1])

    finalist_names = []
    if qualifying:
        print(f"\nTop qualifying arm(s) meeting Priority 1:")
        for name, h_rmse, res in qualifying:
            print(f"  {name}: 1-2 kHz RMSE = {h_rmse:.3f} dB, Energy = {res['capillary_energy_ratio_to_training_median']:.3f}")
        finalist_names = [qualifying[0][0]]
        if len(qualifying) > 1 and qualifying[1][1] < stage_a_screening["handoff_1000_2000_mean_rmse_db"]:
            finalist_names.append(qualifying[1][0])
    else:
        print("\nNo candidate met Priority 1 strictly! Selecting the closest candidate for full evaluation.", flush=True)
        all_sorted = sorted([(k, v["handoff_1000_2000_mean_rmse_db"], v) for k, v in screening_summaries.items() if k != "stage_a_control"], key=lambda x: x[1])
        finalist_names = [all_sorted[0][0]]

    # 5. Full Evaluation for Finalist(s) and Stage A
    print(f"\n--- Running Full Evaluation (49,152 samples, 4 paths) for Finalists: {finalist_names} + Stage A ---", flush=True)

    full_eval_arms = ["stage_a_control"] + finalist_names
    full_summaries = {}
    seeds = [20261117, 20261118, 20261119]

    for arm_name in full_eval_arms:
        full_summaries[arm_name] = {}
        if arm_name == "stage_a_control":
            ckpt = stage_a_ckpt
            dir_path = output_root / "stage_a_control"
        else:
            ckpt = output_root / arm_name / "checkpoint/best.pt"
            dir_path = output_root / arm_name

        m, _ = load_model(ckpt, device)
        m.tcn_rollout_cache = True

        for s in seeds:
            print(f"Evaluating {arm_name} with seed {s}...", flush=True)
            res = run_full_evaluation(
                m, args.manifest.resolve(), args.bank.resolve(),
                dir_path, arm_name, targets,
                eval_length=full_len, paths_per_rep=full_paths, rollout_seed=s, osc_seed=s + 1000
            )
            full_summaries[arm_name][f"seed_{s}"] = res

    (output_root / "full_evaluation_summaries.json").write_text(json.dumps(full_summaries, indent=2) + "\n")
    print(f"\nSaved full evaluation summaries to {output_root / 'full_evaluation_summaries.json'}")


if __name__ == "__main__":
    main()
