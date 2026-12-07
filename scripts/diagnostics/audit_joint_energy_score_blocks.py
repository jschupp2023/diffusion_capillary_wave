#!/usr/bin/env python3
"""Audit joint energy-score displacement and velocity block calibration.

Sweeps position weights w_pos in {0.0, 0.1, 0.25, 0.5, 1.0, 2.0} with fixed
velocity weight 1.0 at horizons {20, 48, 72, 96} across stochastic batches on:
1. Original Arm 2 (reps 13-14 val, low G1 diffusion)
2. Representative Stage A (reps 6-9 val, pure NLL)
3. Representative Arm 2 (reps 6-9 val, velocity-only ES failure)
4. Median-diffusion oracle (reps 13-14 val + population median diffusion)

Measures loss, gradient norms (residual drift, structured drift, diffusion),
G1 diffusion gradient, gradient noise ratio, and cosines with NLL, ACF,
and position variance / capillary energy.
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

CHECKPOINT_DEFAULTS = {
    "original_arm2": PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/checkpoint/best.pt",
    "representative_stage_a": PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/stage_a_representative_val/checkpoint/best.pt",
    "representative_arm2": PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/arm2_representative_val/checkpoint/best.pt",
    "median_oracle": PROJECT_ROOT / "runs/diagnostics/arm2_repetition_median_diffusion/checkpoint/best.pt",
}
DEFAULT_MANIFEST = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/data/manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/diagnostics/joint_energy_score_block_calibration"


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def load_sequences(manifest_path: Path, repetitions: list[int]) -> list[np.ndarray]:
    manifest = json.loads(manifest_path.read_text())
    return [
        np.load(
            manifest_path.parent
            / manifest["records"][repetition_name(manifest, repetition)]["files"]["remainder"]["path"]
        ).astype(np.float32, copy=False)
        for repetition in repetitions
    ]


def compute_target_moments(
    sequences: list[np.ndarray], max_lag: int
) -> dict[str, np.ndarray]:
    vel_variances, vel_acfs, pos_variances = [], [], []
    for seq in sequences:
        pos_centered = seq.astype(np.float64) - seq.mean(axis=0, keepdims=True)
        pos_variances.append(np.mean(pos_centered ** 2, axis=0))

        vel = np.diff(seq.astype(np.float64), axis=0)
        vel -= vel.mean(axis=0, keepdims=True)
        v_var = np.mean(vel * vel, axis=0)
        vel_variances.append(v_var)
        corr = [
            np.mean(vel[:-lag] * vel[lag:], axis=0) / np.maximum(v_var, 1e-12)
            for lag in range(1, max_lag + 1)
        ]
        vel_acfs.append(np.stack(corr))

    return {
        "position_variance": np.median(pos_variances, axis=0),
        "velocity_variance": np.median(vel_variances, axis=0),
        "velocity_acf": np.median(vel_acfs, axis=0),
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
    horizon: int,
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
        draw = torch.randn_like(state)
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


def audit_checkpoint(
    ckpt_name: str,
    ckpt_path: Path,
    training_sequences: list[np.ndarray],
    target_moments: dict[str, np.ndarray],
    stiffness_tensor: torch.Tensor,
    micron_scale: float,
    position_weights: list[float],
    horizons: tuple[int, ...],
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    print(f"\n=======================================================")
    print(f"Auditing Checkpoint: {ckpt_name} ({ckpt_path.name})")
    print(f"=======================================================")

    rng = np.random.default_rng(args.seed)
    checkpoint = load_checkpoint(ckpt_path.resolve(), "cpu")
    config = SDEConfig.from_dict(checkpoint["model_config"])
    model = NeuralSDE(config)
    model.load_state_dict(checkpoint["model_state"])
    model.tcn_rollout_cache = True
    model.to(device)
    set_trainable_components(model, "joint")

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

    target_pos_var = torch.as_tensor(target_moments["position_variance"], dtype=torch.float32, device=device)
    target_vel_var = torch.as_tensor(target_moments["velocity_variance"], dtype=torch.float32, device=device)
    target_acf = torch.as_tensor(target_moments["velocity_acf"], dtype=torch.float32, device=device)
    target_cap_energy = 0.5 * torch.sum(stiffness_tensor.diag() * target_pos_var) * (micron_scale ** 2)

    nll_fn = EulerMaruyamaNLL()
    es_fns = {
        w_pos: MultistepVelocityEnergyScore(
            horizons=horizons, particles=args.particles, target="joint",
            position_weight=w_pos, velocity_weight=1.0,
        )
        for w_pos in position_weights
    }

    eval_names = ["nll", "acf", "pos_var", "cap_energy"] + [f"es_wpos_{w_pos}" for w_pos in position_weights]
    batch_gradients = {name: [] for name in eval_names}
    batch_losses = {name: [] for name in eval_names}
    g1_diffusion_gradients = {name: [] for name in eval_names}

    for b in range(args.batches):
        initial, history, locs = sample_starts(
            training_sequences, args.batch_size, config.history_steps,
            args.horizon, rng, device,
        )

        next_states = torch.stack([
            torch.as_tensor(training_sequences[s_idx][pos + 1], device=device)
            for s_idx, pos in locs
        ])

        es_joint_targets = []
        for s_idx, pos in locs:
            seq = training_sequences[s_idx]
            j_targets = []
            for h in horizons:
                v_h = seq[pos + h] - seq[pos + h - 1]
                disp_h = seq[pos + h] - seq[pos]
                j_targets.append(np.concatenate([disp_h, v_h]))
            es_joint_targets.append(np.stack(j_targets))

        es_joint_targets_tensor = torch.as_tensor(np.stack(es_joint_targets), dtype=torch.float32, device=device)

        model.train()
        gen_states, gen_velocities = differentiable_rollout(
            model, initial, history, args.horizon
        )

        # Velocity moments
        v_centered = gen_velocities - gen_velocities.mean(dim=(0, 1), keepdim=True)
        v_var = torch.mean(v_centered.square(), dim=(0, 1))
        v_acf = torch.stack([
            torch.mean(v_centered[:, :-lag] * v_centered[:, lag:], dim=(0, 1))
            / v_var.clamp_min(1e-12)
            for lag in range(1, args.max_lag + 1)
        ])

        # Position moments
        z_centered = gen_states - gen_states.mean(dim=(0, 1), keepdim=True)
        z_var = torch.mean(z_centered.square(), dim=(0, 1))
        gen_cov = torch.einsum("btd,bte->de", z_centered, z_centered) / (args.batch_size * args.horizon - 1)
        gen_cap_energy = 0.5 * torch.sum(stiffness_tensor * gen_cov) * (micron_scale ** 2)

        # Baseline losses
        losses = {}
        losses["nll"] = nll_fn(model, initial, next_states, history_states=history)
        losses["acf"] = (v_acf - target_acf).square().mean()
        losses["pos_var"] = torch.log(z_var.clamp_min(1e-12) / target_pos_var.clamp_min(1e-12)).square().mean()
        losses["cap_energy"] = torch.log(gen_cap_energy.clamp_min(1e-18) / target_cap_energy.clamp_min(1e-18)).square()

        for w_pos in position_weights:
            es_dict = es_fns[w_pos].per_horizon(model, initial, es_joint_targets_tensor, history_states=history)
            losses[f"es_wpos_{w_pos}"] = torch.stack(list(es_dict.values())).mean()

        for name in eval_names:
            loss = losses[name]
            grad_vec = compute_gradient_vector(loss, parameters)
            batch_gradients[name].append(grad_vec)
            batch_losses[name].append(float(loss.detach().cpu()))
            diff_grads = grad_vec[groups["diffusion"]]
            g1_diffusion_gradients[name].append(diff_grads[0])

    # Summary statistics
    results = {"evaluations": {}, "cosines": {}}
    for name in eval_names:
        mat = np.stack(batch_gradients[name])
        mean_vec = mat.mean(axis=0)
        loss_vals = batch_losses[name]

        group_stats = {}
        for g_name, g_idx in groups.items():
            g_mat = mat[:, g_idx]
            g_norms = np.linalg.norm(g_mat, axis=1)
            g_mean_vec = mean_vec[g_idx]
            norm_of_mean = float(np.linalg.norm(g_mean_vec))
            mean_of_norms = float(np.mean(g_norms))
            std_of_norms = float(np.std(g_norms))
            noise_ratio = float(
                np.sqrt(np.mean(np.sum((g_mat - g_mean_vec) ** 2, axis=1))) / max(norm_of_mean, 1e-12)
            )
            group_stats[g_name] = {
                "norm_of_mean": norm_of_mean,
                "mean_norm": mean_of_norms,
                "std_norm": std_of_norms,
                "noise_ratio": noise_ratio,
            }

        g1_diff = g1_diffusion_gradients[name]
        results["evaluations"][name] = {
            "loss_mean": float(np.mean(loss_vals)),
            "loss_std": float(np.std(loss_vals)),
            "groups": group_stats,
            "g1_diffusion_grad_mean": float(np.mean(g1_diff)),
            "g1_diffusion_grad_std": float(np.std(g1_diff)),
        }

    # Cosines between each ES weight and (nll, acf, pos_var, cap_energy)
    for target_group in ["all_params", "all_drift", "residual_drift", "diffusion"]:
        idx = groups[target_group]
        results["cosines"][target_group] = {}
        for w_pos in position_weights:
            es_key = f"es_wpos_{w_pos}"
            es_vec = np.stack(batch_gradients[es_key]).mean(axis=0)[idx]
            es_norm = np.linalg.norm(es_vec)
            cos_dict = {}
            for base_key in ["nll", "acf", "pos_var", "cap_energy"]:
                base_vec = np.stack(batch_gradients[base_key]).mean(axis=0)[idx]
                base_norm = np.linalg.norm(base_vec)
                if es_norm < 1e-12 or base_norm < 1e-12:
                    cos = 0.0
                else:
                    cos = float(np.dot(es_vec, base_vec) / (es_norm * base_norm))
                cos_dict[base_key] = cos
            results["cosines"][target_group][es_key] = cos_dict

    # Print summary table for this checkpoint
    print(f"\nResults for {ckpt_name}:")
    print(f"{'Objective':<18} | {'Loss':<8} | {'Res Drift':<10} | {'Str Drift':<10} | {'Diffusion':<10} | {'G1 Diff Grad':<12} | {'cos(NLL)':<8} | {'cos(ACF)':<8} | {'cos(PosVar)':<11}")
    print("-" * 110)
    for name in eval_names:
        stats = results["evaluations"][name]
        res_d = stats["groups"]["residual_drift"]["norm_of_mean"]
        str_d = stats["groups"]["structured_drift"]["norm_of_mean"]
        diff_n = stats["groups"]["diffusion"]["norm_of_mean"]
        g1_d = stats["g1_diffusion_grad_mean"]
        cos_nll = results["cosines"]["all_drift"].get(name, {}).get("nll", 1.0 if name == "nll" else 0.0)
        cos_acf = results["cosines"]["all_drift"].get(name, {}).get("acf", 1.0 if name == "acf" else 0.0)
        cos_pos = results["cosines"]["all_drift"].get(name, {}).get("pos_var", 1.0 if name == "pos_var" else 0.0)
        print(f"{name:<18} | {stats['loss_mean']:<8.4g} | {res_d:<10.3f} | {str_d:<10.3f} | {diff_n:<10.4f} | {g1_d:<12.4f} | {cos_nll:<8.3f} | {cos_acf:<8.3f} | {cos_pos:<11.3f}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--max-lag", type=int, default=60)
    parser.add_argument("--particles", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=4208)
    parser.add_argument(
        "--repetitions", type=int, nargs="+",
        default=[1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14],
        help="Training repetitions used for target moments and audit starts.",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load stiffness matrix
    manifest_data = json.loads(args.manifest.resolve().read_text())
    prep_data = SharedPODTrainingData(**manifest_data["parent_config"], output_dtype="float64")
    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness_matrix_np, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    stiffness_tensor = torch.as_tensor(stiffness_matrix_np, dtype=torch.float32, device=device)
    micron_scale = length_scale("microns")

    # Load sequences and target moments
    print(f"Loading {len(args.repetitions)} training sequences from {args.manifest.name}...")
    training_sequences = load_sequences(args.manifest.resolve(), args.repetitions)
    target_moments = compute_target_moments(training_sequences, args.max_lag)

    position_weights = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    horizons = (20, 48, 72, 96)

    all_results = {}
    for ckpt_name, ckpt_path in CHECKPOINT_DEFAULTS.items():
        if not ckpt_path.exists():
            print(f"WARNING: Checkpoint {ckpt_path} does not exist, skipping.")
            continue
        all_results[ckpt_name] = audit_checkpoint(
            ckpt_name, ckpt_path, training_sequences, target_moments,
            stiffness_tensor, micron_scale, position_weights, horizons,
            args, device,
        )

    out_file = args.output / "joint_energy_score_block_audit.json"
    out_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAudit complete. Saved results to {out_file}")


if __name__ == "__main__":
    main()
