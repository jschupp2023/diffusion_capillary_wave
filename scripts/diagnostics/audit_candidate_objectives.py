#!/usr/bin/env python3
"""Audit candidate objectives on the Stage-A Neural SDE checkpoint.

Evaluates gradient norms by parameter group, cosine similarities, noise ratios,
and per-mode diffusion gradients on multiple stochastic training batches.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

import h5py
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.capillary_energy import capillary_stiffness, length_scale
from modelling.acdm.conditional_edm.checkpoint import load_checkpoint
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.neural_sde.losses import EulerMaruyamaNLL, MultistepVelocityEnergyScore
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import set_trainable_components

DEFAULT_PARENT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt"
DEFAULT_MANIFEST = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/diagnostics/stage_a_objective_audit"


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


def target_moments(
    sequences: list[np.ndarray], max_lag: int, variogram_lags: tuple[int, ...]
) -> dict[str, np.ndarray]:
    vel_variances, vel_acfs, pos_variances, vario_moments = [], [], [], []
    for seq in sequences:
        # position variance
        pos_centered = seq.astype(np.float64) - seq.mean(axis=0, keepdims=True)
        pos_variances.append(np.mean(pos_centered ** 2, axis=0))

        # velocity variance and acf
        vel = np.diff(seq.astype(np.float64), axis=0)
        vel -= vel.mean(axis=0, keepdims=True)
        v_var = np.mean(vel * vel, axis=0)
        vel_variances.append(v_var)
        corr = [
            np.mean(vel[:-lag] * vel[lag:], axis=0) / np.maximum(v_var, 1e-12)
            for lag in range(1, max_lag + 1)
        ]
        vel_acfs.append(np.stack(corr))

        # variogram increments Var[z(t+h) - z(t)]
        v_lags = []
        for h in variogram_lags:
            diff_h = seq[h:] - seq[:-h]
            diff_h -= diff_h.mean(axis=0, keepdims=True)
            v_lags.append(np.mean(diff_h ** 2, axis=0))
        vario_moments.append(np.stack(v_lags))

    return {
        "position_variance": np.median(pos_variances, axis=0),
        "velocity_variance": np.median(vel_variances, axis=0),
        "velocity_acf": np.median(vel_acfs, axis=0),
        "variogram": np.median(vario_moments, axis=0),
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
    """Roll out both position states and velocities differentiably."""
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


def compute_gradient_vector(loss: torch.Tensor, parameters: list[torch.Tensor]) -> np.ndarray:
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    pieces = []
    for p, g in zip(parameters, grads):
        if g is None:
            pieces.append(np.zeros(p.numel(), dtype=np.float64))
        else:
            pieces.append(g.detach().reshape(-1).double().cpu().numpy())
    return np.concatenate(pieces)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--max-lag", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=4208)
    parser.add_argument(
        "--repetitions", type=int, nargs="+", default=list(range(1, 13)),
        help="Repetitions used for fixed-batch objective targets and starts.",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    print(f"Loading checkpoint {args.parent}...", flush=True)
    checkpoint = load_checkpoint(args.parent.resolve(), "cpu")
    config = SDEConfig.from_dict(checkpoint["model_config"])
    model = NeuralSDE(config)
    model.load_state_dict(checkpoint["model_state"])
    model.tcn_rollout_cache = True
    model.to(device)
    set_trainable_components(model, "joint")

    # Load capillary stiffness matrix
    manifest_data = json.loads(args.manifest.resolve().read_text())
    prep_data = SharedPODTrainingData(**manifest_data["parent_config"], output_dtype="float64")
    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness_matrix_np, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    stiffness_tensor = torch.as_tensor(stiffness_matrix_np, dtype=torch.float32, device=device)
    micron_scale = length_scale("microns")

    # Parameter groups
    parameters = [p for p in model.parameters() if p.requires_grad]
    param_names = [n for n, p in model.named_parameters() if p.requires_grad]

    group_indices = {"structured_drift": [], "residual_drift": [], "diffusion": []}
    offsets = np.cumsum([0] + [p.numel() for p in parameters])
    for idx, (name, p) in enumerate(zip(param_names, parameters)):
        rng_slice = np.arange(offsets[idx], offsets[idx + 1])
        if "diffusion" in name:
            group_indices["diffusion"].append(rng_slice)
        elif "stiffness" in name or "damping" in name:
            group_indices["structured_drift"].append(rng_slice)
        else:
            group_indices["residual_drift"].append(rng_slice)

    groups = {
        k: np.concatenate(v) if v else np.array([], dtype=np.int64)
        for k, v in group_indices.items()
    }
    groups["all_drift"] = np.concatenate([groups["structured_drift"], groups["residual_drift"]])
    groups["all_params"] = np.arange(offsets[-1])

    print("Parameter groups:")
    for g, idxs in groups.items():
        print(f"  {g:18s}: {len(idxs)} parameters")

    # Load training sequences and compute target moments
    print("Loading training sequences and targets...", flush=True)
    training_sequences = load_sequences(args.manifest.resolve(), args.repetitions)
    vario_lags = (20, 50, 100)
    targets = target_moments(training_sequences, args.max_lag, vario_lags)

    target_pos_var = torch.as_tensor(targets["position_variance"], dtype=torch.float32, device=device)
    target_vel_var = torch.as_tensor(targets["velocity_variance"], dtype=torch.float32, device=device)
    target_acf = torch.as_tensor(targets["velocity_acf"], dtype=torch.float32, device=device)
    target_vario = torch.as_tensor(targets["variogram"], dtype=torch.float32, device=device)

    # Target capillary energy in Joules from training position variance
    # E_cap = 0.5 * Tr(K * Cov[z]) * micron_scale^2
    target_cap_energy = 0.5 * torch.sum(stiffness_tensor.diag() * target_pos_var) * (micron_scale ** 2)

    # 1-step NLL loss function and energy score modules
    nll_fn = EulerMaruyamaNLL()
    es_horizons = (20, 48, 72, 96)
    es_vel_fn = MultistepVelocityEnergyScore(horizons=es_horizons, particles=4, target="velocity")
    es_joint_fn = MultistepVelocityEnergyScore(horizons=es_horizons, particles=4, target="joint")

    objective_names = [
        "one_step_nll",
        "universal_velocity_acf",
        "velocity_variance",
        "position_variance",
        "capillary_energy",
        "multistep_energy_score",
        "multistep_joint_energy_score",
        "stationary_variogram",
    ]

    batch_gradients = {name: [] for name in objective_names}
    batch_losses = {name: [] for name in objective_names}
    g1_diffusion_gradients = {name: [] for name in objective_names}

    print(f"\nAuditing across {args.batches} stochastic batches...", flush=True)

    for b in range(args.batches):
        initial, history, locs = sample_starts(
            training_sequences, args.batch_size, config.history_steps,
            args.horizon, rng, device,
        )

        # 1-step target from true data for NLL
        next_states = torch.stack([
            torch.as_tensor(training_sequences[s_idx][pos + 1], device=device)
            for s_idx, pos in locs
        ])

        # True multi-step targets for energy score
        es_vel_targets = []
        es_joint_targets = []
        for s_idx, pos in locs:
            seq = training_sequences[s_idx]
            v_targets = []
            j_targets = []
            for h in es_horizons:
                v_h = seq[pos + h] - seq[pos + h - 1]
                disp_h = seq[pos + h] - seq[pos]
                v_targets.append(v_h)
                j_targets.append(np.concatenate([disp_h, v_h]))
            es_vel_targets.append(np.stack(v_targets))
            es_joint_targets.append(np.stack(j_targets))

        es_vel_targets_tensor = torch.as_tensor(np.stack(es_vel_targets), dtype=torch.float32, device=device)
        es_joint_targets_tensor = torch.as_tensor(np.stack(es_joint_targets), dtype=torch.float32, device=device)

        # Forward rollout
        model.train()
        gen_states, gen_velocities = differentiable_rollout(
            model, initial, history, args.horizon
        )

        # Moments from generated trajectory
        v_centered = gen_velocities - gen_velocities.mean(dim=(0, 1), keepdim=True)
        v_var = torch.mean(v_centered.square(), dim=(0, 1))
        v_acf = torch.stack([
            torch.mean(v_centered[:, :-lag] * v_centered[:, lag:], dim=(0, 1))
            / v_var.clamp_min(1e-12)
            for lag in range(1, args.max_lag + 1)
        ])

        z_centered = gen_states - gen_states.mean(dim=(0, 1), keepdim=True)
        z_var = torch.mean(z_centered.square(), dim=(0, 1))

        # Capillary energy from generated states
        # z in microns
        gen_cov = torch.einsum("btd,bte->de", z_centered, z_centered) / (args.batch_size * args.horizon - 1)
        gen_cap_energy = 0.5 * torch.sum(stiffness_tensor * gen_cov) * (micron_scale ** 2)

        # Variogram increments
        gen_vario_list = []
        for h in vario_lags:
            d_h = gen_states[:, h:] - gen_states[:, :-h]
            d_h_centered = d_h - d_h.mean(dim=(0, 1), keepdim=True)
            gen_vario_list.append(torch.mean(d_h_centered.square(), dim=(0, 1)))
        gen_vario = torch.stack(gen_vario_list)

        # Losses
        losses = {}
        # 1. One-step NLL
        losses["one_step_nll"] = nll_fn(model, initial, next_states, history_states=history)

        # 2. Universal velocity ACF across all 10 modes
        losses["universal_velocity_acf"] = (v_acf - target_acf).square().mean()

        # 3. Velocity variance log error
        losses["velocity_variance"] = torch.log(v_var.clamp_min(1e-12) / target_vel_var.clamp_min(1e-12)).square().mean()

        # 4. Position variance log error
        losses["position_variance"] = torch.log(z_var.clamp_min(1e-12) / target_pos_var.clamp_min(1e-12)).square().mean()

        # 5. Capillary energy log error
        losses["capillary_energy"] = torch.log(gen_cap_energy.clamp_min(1e-18) / target_cap_energy.clamp_min(1e-18)).square()

        # 6. Multistep velocity energy score
        es_vel_dict = es_vel_fn.per_horizon(model, initial, es_vel_targets_tensor, history_states=history)
        losses["multistep_energy_score"] = torch.stack(list(es_vel_dict.values())).mean()

        # 7. Multistep joint energy score
        es_joint_dict = es_joint_fn.per_horizon(model, initial, es_joint_targets_tensor, history_states=history)
        losses["multistep_joint_energy_score"] = torch.stack(list(es_joint_dict.values())).mean()

        # 8. Stationary variogram log error
        losses["stationary_variogram"] = torch.log(gen_vario.clamp_min(1e-12) / target_vario.clamp_min(1e-12)).square().mean()

        for name in objective_names:
            loss = losses[name]
            grad_vec = compute_gradient_vector(loss, parameters)
            batch_gradients[name].append(grad_vec)
            batch_losses[name].append(float(loss.detach().cpu()))

            # Diffusion parameter gradients (10 coordinates)
            diff_grads = grad_vec[groups["diffusion"]]
            g1_diffusion_gradients[name].append(diff_grads[0])

        print(f"  Batch {b + 1}/{args.batches} evaluated.", flush=True)

    # Compute statistics across batches
    summary = {"objectives": {}, "cosine_matrices": {}, "g1_diffusion_gradients": {}}

    print("\n" + "=" * 95)
    print(f"{'Objective':<30} | {'Loss':<10} | {'All Drift':<12} | {'Residual Drift':<14} | {'Struct Drift':<12} | {'Diffusion':<10}")
    print("-" * 95)

    for name in objective_names:
        mat = np.stack(batch_gradients[name])  # [batches, params]
        mean_vec = mat.mean(axis=0)

        loss_vals = batch_losses[name]
        loss_mean = np.mean(loss_vals)

        group_stats = {}
        for g_name, g_idx in groups.items():
            g_mat = mat[:, g_idx]
            g_norms = np.linalg.norm(g_mat, axis=1)
            g_mean_vec = mean_vec[g_idx]
            norm_of_mean = float(np.linalg.norm(g_mean_vec))
            mean_of_norms = float(np.mean(g_norms))
            std_of_norms = float(np.std(g_norms))
            noise_ratio = float(np.sqrt(np.mean(np.sum((g_mat - g_mean_vec) ** 2, axis=1))) / max(norm_of_mean, 1e-12))

            group_stats[g_name] = {
                "norm_of_mean": norm_of_mean,
                "mean_norm": mean_of_norms,
                "std_norm": std_of_norms,
                "noise_ratio": noise_ratio,
            }

        g1_diff = g1_diffusion_gradients[name]
        g1_mean = float(np.mean(g1_diff))
        g1_std = float(np.std(g1_diff))

        summary["objectives"][name] = {
            "loss_mean": float(loss_mean),
            "loss_std": float(np.std(loss_vals)),
            "groups": group_stats,
            "g1_diffusion_grad_mean": g1_mean,
            "g1_diffusion_grad_std": g1_std,
        }

        print(
            f"{name:<30} | {loss_mean:<10.4g} | "
            f"{group_stats['all_drift']['norm_of_mean']:<12.4g} | "
            f"{group_stats['residual_drift']['norm_of_mean']:<14.4g} | "
            f"{group_stats['structured_drift']['norm_of_mean']:<12.4g} | "
            f"{group_stats['diffusion']['norm_of_mean']:<10.4g}"
        )
    print("=" * 95)

    # Cosine similarities
    print("\n--- Cosine Similarities (Mean Gradients) ---")
    for group in ["all_params", "all_drift", "diffusion"]:
        idx = groups[group]
        cos_matrix = {}
        for name_a in objective_names:
            cos_matrix[name_a] = {}
            vec_a = np.stack(batch_gradients[name_a]).mean(axis=0)[idx]
            norm_a = np.linalg.norm(vec_a)
            for name_b in objective_names:
                vec_b = np.stack(batch_gradients[name_b]).mean(axis=0)[idx]
                norm_b = np.linalg.norm(vec_b)
                if norm_a < 1e-12 or norm_b < 1e-12:
                    cos = 0.0
                else:
                    cos = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
                cos_matrix[name_a][name_b] = cos
        summary["cosine_matrices"][group] = cos_matrix

    # Print All Drift Cosine Table
    print("\nAll-Drift Cosine Matrix:")
    header = f"{'Objective':<28} | " + " | ".join(f"{n[:6]:>6}" for n in objective_names)
    print(header)
    print("-" * len(header))
    for name_a in objective_names:
        row = f"{name_a:<28} | " + " | ".join(
            f"{summary['cosine_matrices']['all_drift'][name_a][name_b]:6.2f}"
            for name_b in objective_names
        )
        print(row)

    # Diffusion G1 analysis
    print("\n--- G1 Diffusion Gradient (dL/d(raw_diagonal[0])) ---")
    print("(Negative gradient means objective wants G1 diffusion to INCREASE)")
    for name in objective_names:
        g1_m = summary["objectives"][name]["g1_diffusion_grad_mean"]
        g1_s = summary["objectives"][name]["g1_diffusion_grad_std"]
        direction = "INCREASE (+)" if g1_m < 0 else ("DECREASE (-)" if g1_m > 0 else "ZERO")
        print(f"  {name:<30}: grad = {g1_m:+10.4g} +/- {g1_s:<10.4g} -> Wants to {direction}")

    # Save summary
    out_json = args.output / "audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved complete audit summary to {out_json}")


if __name__ == "__main__":
    main()
