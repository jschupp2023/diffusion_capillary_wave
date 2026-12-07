#!/usr/bin/env python3
"""Phase 3 & Phase 4: Joint Refinement Study, Matched Controls, and Full Evaluation.

Trains and evaluates 3 matched arms on the 0p08 progressive-handoff model:
1. Control A: Converged NLL Parent (from Phase 2, zero refinement)
2. Control B: NLL + ACF + Velocity-Only Energy Score (w_pos = 0.0)
3. Candidate C: NLL + ACF + Joint Position-Velocity Energy Score (w_pos = 1.0)

Training parameters:
- Parent: converged_representative_nll_parent/checkpoint/best.pt
- Optimizer: Adam (lr 2e-5 with CosineAnnealing to 2e-6)
- Updates: 80
- Batch size: 96, Horizon: 128, Max lag: 60, Seed: 4208
- Horizons: [20, 48, 72, 96], Particles: 4
- Weights: w_nll = 1.0, w_acf = 20.0, w_es = 0.15
- Validation evaluation every 10 updates on representative validation set [6, 9]

Full Multi-Seed Evaluation:
- 3 seeds: 20261117, 20261118, 20261119
- 49,152 samples, 4 paths per repetition
- Scored against:
  * Training population median reference (reps 1-12)
  * Representative validation reference (reps 6, 9)
  * Locked test reference (reps 15, 16)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.capillary_energy import capillary_stiffness, length_scale
from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.acdm.conditional_edm.data import SharedPODTrainingData
from modelling.neural_sde.experiments.hybrid_handoff_study import (
    Handoff, center_weights, energy_series, length_scale as handoff_ls,
    metrics_for, simulate_bank, training_median_metrics,
)
from modelling.neural_sde.experiments.universal_acf_study import (
    ARM_SPEC, STUDY_SPEC, sample_starts,
)
from modelling.neural_sde.losses import EulerMaruyamaNLL, MultistepVelocityEnergyScore
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import load_model, set_trainable_components
from scripts.diagnostics.audit_joint_energy_score_blocks import (
    compute_target_moments, differentiable_rollout, load_sequences, repetition_name,
)

DEFAULT_PARENT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/converged_representative_nll_parent/checkpoint/best.pt"
DEFAULT_MANIFEST = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/data/manifest.json"
DEFAULT_BANK = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/phase3_joint_refinement"

TRAIN_REPS = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
VAL_REPS = [6, 9]
TEST_REPS = [15, 16]
EVAL_SEEDS = (20261117, 20261118, 20261119)


def train_refinement_arm(
    arm_name: str,
    arm_desc: str,
    w_pos: float,
    parent_path: Path,
    manifest_path: Path,
    output_dir: Path,
    device: torch.device,
    w_nll: float = 1.0,
    w_acf: float = 20.0,
    w_es: float = 0.15,
    updates: int = 80,
    batch_size: int = 96,
    horizon: int = 128,
    max_lag: int = 60,
    learning_rate: float = 2e-5,
    seed: int = 4208,
    es_horizons: tuple[int, ...] = (20, 48, 72, 96),
    particles: int = 4,
) -> Path:
    print(f"\n=======================================================")
    print(f"Training Refinement Arm: {arm_name}")
    print(f"Description: {arm_desc}")
    print(f"Weights: w_nll={w_nll}, w_acf={w_acf}, w_es={w_es}, w_pos={w_pos}")
    print(f"=======================================================")

    arm_dir = output_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = arm_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"

    if best_pt.exists():
        print(f"Checkpoint {best_pt} already exists. Skipping training.")
        return best_pt

    # Load parent model
    model, _ = load_model(str(parent_path.resolve()), device=device)
    model.tcn_rollout_cache = True
    trainable = set_trainable_components(model, "joint")
    config = model.config

    # Load sequences
    train_seqs = load_sequences(manifest_path, TRAIN_REPS)
    val_seqs = load_sequences(manifest_path, VAL_REPS)
    target_moments = compute_target_moments(train_seqs, max_lag)
    target_acf = torch.as_tensor(target_moments["velocity_acf"], dtype=torch.float32, device=device)

    # Objectives
    nll_fn = EulerMaruyamaNLL()
    es_fn = MultistepVelocityEnergyScore(
        horizons=es_horizons, particles=particles, target="joint",
        position_weight=w_pos, velocity_weight=1.0,
    )

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Fixed validation population for monitoring
    val_rng = np.random.default_rng(777)
    val_initial, val_history, val_locs = sample_starts(
        val_seqs, 256, config.history_steps, horizon, val_rng, device
    )
    val_next = torch.stack([
        torch.as_tensor(val_seqs[s_idx][pos + 1], device=device)
        for s_idx, pos in val_locs
    ])
    val_es_targets = []
    for s_idx, pos in val_locs:
        seq = val_seqs[s_idx]
        j_targets = []
        for h in es_horizons:
            v_h = seq[pos + h] - seq[pos + h - 1]
            disp_h = seq[pos + h] - seq[pos]
            j_targets.append(np.concatenate([disp_h, v_h]))
        val_es_targets.append(np.stack(j_targets))
    val_es_targets_tensor = torch.as_tensor(np.stack(val_es_targets), dtype=torch.float32, device=device)

    # Validation evaluation helper
    def evaluate_validation() -> dict:
        model.eval()
        with torch.no_grad():
            l_nll = float(nll_fn(model, val_initial, val_next, history_states=val_history))
            v_states, v_vels = differentiable_rollout(model, val_initial, val_history, horizon)
            v_cnt = v_vels - v_vels.mean(dim=(0, 1), keepdim=True)
            v_vr = torch.mean(v_cnt.square(), dim=(0, 1))
            v_cr = torch.stack([
                torch.mean(v_cnt[:, :-lag] * v_cnt[:, lag:], dim=(0, 1)) / v_vr.clamp_min(1e-12)
                for lag in range(1, max_lag + 1)
            ])
            l_acf = float((v_cr - target_acf).square().mean())
            es_dict = es_fn.per_horizon(model, val_initial, val_es_targets_tensor, history_states=val_history)
            l_es = float(torch.stack(list(es_dict.values())).mean())
            composite = w_nll * l_nll + w_acf * l_acf + w_es * l_es

            # Position variance diagnostic
            z_cnt = v_states - v_states.mean(dim=(0, 1), keepdim=True)
            z_vr = float(torch.mean(z_cnt.square()))
            return {
                "composite": composite,
                "nll": l_nll,
                "acf": l_acf,
                "es": l_es,
                "pos_var": z_vr,
            }

    init_val = evaluate_validation()
    print(f"[{arm_name}] Step 00: Val Composite = {init_val['composite']:.4f} | NLL = {init_val['nll']:.4f} | ACF = {init_val['acf']:.6f} | ES = {init_val['es']:.4f} | PosVar = {init_val['pos_var']:.4f}")

    best_score = init_val["composite"]
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.Adam(trainable, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=learning_rate * 0.1)

    history_records = [{"step": 0, **init_val, "accepted": True}]

    for step in range(1, updates + 1):
        model.train()
        initial, hist_batch, locs = sample_starts(
            train_seqs, batch_size, config.history_steps, horizon, rng, device
        )
        next_states = torch.stack([
            torch.as_tensor(train_seqs[s_idx][pos + 1], device=device)
            for s_idx, pos in locs
        ])
        es_targets = []
        for s_idx, pos in locs:
            seq = train_seqs[s_idx]
            j_targets = []
            for h in es_horizons:
                v_h = seq[pos + h] - seq[pos + h - 1]
                disp_h = seq[pos + h] - seq[pos]
                j_targets.append(np.concatenate([disp_h, v_h]))
            es_targets.append(np.stack(j_targets))
        es_targets_tensor = torch.as_tensor(np.stack(es_targets), dtype=torch.float32, device=device)

        gen_states, gen_velocities = differentiable_rollout(model, initial, hist_batch, horizon)
        v_cnt = gen_velocities - gen_velocities.mean(dim=(0, 1), keepdim=True)
        v_vr = torch.mean(v_cnt.square(), dim=(0, 1))
        v_cr = torch.stack([
            torch.mean(v_cnt[:, :-lag] * v_cnt[:, lag:], dim=(0, 1)) / v_vr.clamp_min(1e-12)
            for lag in range(1, max_lag + 1)
        ])

        # Composite training loss
        loss_nll = nll_fn(model, initial, next_states, history_states=hist_batch)
        loss_acf = (v_cr - target_acf).square().mean()
        es_dict = es_fn.per_horizon(model, initial, es_targets_tensor, history_states=hist_batch)
        loss_es = torch.stack(list(es_dict.values())).mean()

        total_loss = w_nll * loss_nll + w_acf * loss_acf + w_es * loss_es

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=10.0)
        optimizer.step()
        scheduler.step()

        if step % 10 == 0:
            val_res = evaluate_validation()
            accepted = val_res["composite"] < best_score
            if accepted:
                best_score = val_res["composite"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            history_records.append({"step": step, **val_res, "accepted": accepted})
            print(
                f"[{arm_name}] Step {step:02d}: Val Composite = {val_res['composite']:.4f} "
                f"| NLL = {val_res['nll']:.4f} | ACF = {val_res['acf']:.6f} | ES = {val_res['es']:.4f} "
                f"| PosVar = {val_res['pos_var']:.4f} | Best = {best_score:.4f} {'[BEST]' if accepted else ''}"
            )

    # Save best checkpoint
    parent_ckpt = load_checkpoint(parent_path.resolve(), "cpu")
    payload = {
        "model_config": parent_ckpt["model_config"],
        "data_config": parent_ckpt["data_config"],
        "data_signature": parent_ckpt["data_signature"],
        "model_state": best_state,
        "arm_spec": {
            "arm_name": arm_name,
            "description": arm_desc,
            "w_nll": w_nll,
            "w_acf": w_acf,
            "w_es": w_es,
            "w_pos": w_pos,
            "updates": updates,
            "learning_rate": learning_rate,
            "best_step": best_step,
            "best_score": best_score,
        },
        "history": history_records,
    }
    save_checkpoint(best_pt, payload)
    (arm_dir / "training_history.json").write_text(json.dumps(history_records, indent=2))
    print(f"[{arm_name}] Completed. Saved best checkpoint to {best_pt} (best step {best_step}).")
    return best_pt


def evaluate_arm_full(
    model_path: Path,
    manifest_path: Path,
    bank_dir: Path,
    output_dir: Path,
    arm_name: str,
    device: torch.device,
    seeds: tuple[int, ...] = EVAL_SEEDS,
) -> dict:
    """Run full 49,152-sample multi-seed evaluation separately against train median, val, and test."""
    print(f"\n=======================================================")
    print(f"Full Multi-Seed Evaluation: {arm_name}")
    print(f"Model Checkpoint: {model_path}")
    print(f"=======================================================")

    eval_out_dir = output_dir / arm_name / "evaluation"
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    summary_file = eval_out_dir / "full_evaluation_summaries.json"

    if summary_file.exists():
        print(f"Evaluation summaries already exist at {summary_file}. Loading.")
        return json.loads(summary_file.read_text())

    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent
    prep_data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")

    op = Handoff(STUDY_SPEC, ARM_SPEC)
    eval_length = 49152
    paths_per_rep = 4
    eval_start = 32
    total_len = eval_length + 2 * op.edge

    with h5py.File(prep_data.basis_path) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    weights = center_weights(prep_data)
    mean_weights = pod_modes.reshape(10, -1).mean(axis=1)

    # 1. Training reference (repetitions 1-12)
    train_dev_reps = list(range(1, 13))
    train_names = [repetition_name(manifest, r) for r in train_dev_reps]
    train_reference = np.stack([
        prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1]
        for n in train_names
    ])
    train_energy = np.mean(
        energy_series(train_reference.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(train_reference), -1),
        axis=1,
    )

    # 2. Validation reference (reps 6 and 9)
    val_names = [repetition_name(manifest, r) for r in VAL_REPS]
    val_reference = np.stack([
        prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1]
        for n in val_names
    ])
    val_arrays = [np.load(dd / manifest["records"][n]["files"]["remainder"]["path"]) for n in val_names]

    # 3. Test reference (locked test repetitions 15 and 16)
    test_names = list(prep_data.splits["test"])
    test_reference = np.stack([
        prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1]
        for n in test_names
    ])

    model, _ = load_model(str(model_path.resolve()), device=device)
    model.eval()

    h = model.config.history_steps
    initial = torch.tensor(np.stack([a[eval_start] for a in val_arrays]), dtype=torch.float32, device=device)
    history = torch.tensor(np.stack([a[eval_start - h:eval_start][::-1].copy() for a in val_arrays]), dtype=torch.float32, device=device)

    seed_summaries = {}

    for rollout_seed in seeds:
        print(f"[{arm_name}] Evaluating seed {rollout_seed}...")
        osc_seed = rollout_seed + 1000
        seed_dir = eval_out_dir / f"seed_{rollout_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            neural = model.rollout(
                initial, horizon=total_len - 1, num_trajectories=paths_per_rep,
                history_states=history, seed=rollout_seed,
            ).cpu().numpy()

        raw_neural = neural[:, :, op.edge:-op.edge]
        bank = simulate_bank(op, bank_dir, len(val_names) * paths_per_rep, eval_length, osc_seed).reshape(
            len(val_names), paths_per_rep, eval_length, 10
        )
        hybrid_full = raw_neural + bank
        flat_hybrid = hybrid_full.reshape(-1, eval_length, 10)

        # Stationarity
        l_half = eval_length // 2
        v1 = np.mean(np.var(flat_hybrid[:, :l_half], axis=1))
        v2 = np.mean(np.var(flat_hybrid[:, l_half:], axis=1))
        stat_ratio = float(v2 / max(v1, 1e-30))

        # Velocity ACF
        h_vel = np.diff(flat_hybrid, axis=1)
        h_vel -= h_vel.mean(axis=1, keepdims=True)
        h_var = np.mean(h_vel ** 2, axis=1)
        model_acfs = []
        for lag in range(1, 61):
            corr = np.mean(h_vel[:, :-lag] * h_vel[:, lag:], axis=1) / np.maximum(h_var, 1e-12)
            model_acfs.append(np.mean(corr, axis=0))
        model_full_acf = np.array(model_acfs)

        t_vel = np.diff(train_reference, axis=1)
        t_vel -= t_vel.mean(axis=1, keepdims=True)
        t_var = np.mean(t_vel ** 2, axis=1)
        target_acfs = []
        for lag in range(1, 61):
            corr = np.mean(t_vel[:, :-lag] * t_vel[:, lag:], axis=1) / np.maximum(t_var, 1e-12)
            target_acfs.append(np.mean(corr, axis=0))
        target_full_acf = np.array(target_acfs)
        acf_rmse = float(np.sqrt(np.mean((model_full_acf - target_full_acf) ** 2)))

        # A) Training Median Reference (1-12)
        gen_energy = float(np.mean(energy_series(flat_hybrid.reshape(-1, 10) * length_scale("microns"), stiffness)))
        train_med_eval = training_median_metrics(
            train_reference, flat_hybrid, op.fs, weights, mean_weights,
            gen_energy, train_energy,
        )

        # B) Representative Validation Reference (reps 6, 9)
        repeated_val_ref = np.repeat(val_reference[:, None], paths_per_rep, axis=1).reshape(-1, eval_length, 10)
        _, _, _, val_score = metrics_for(repeated_val_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)

        # C) Locked Test Reference (reps 15, 16)
        repeated_test_ref = np.repeat(test_reference[:, None], paths_per_rep, axis=1).reshape(-1, eval_length, 10)
        _, _, _, test_score = metrics_for(repeated_test_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)

        modal_rows = train_med_eval["modal"]
        g1_rows = [r for r in modal_rows if r["coordinate"] == "G1"]
        g1_10_15_pow = next(r["power_ratio"] for r in g1_rows if r["low_hz"] == 1000)
        g1_15_20_pow = next(r["power_ratio"] for r in g1_rows if r["low_hz"] == 1500)
        g1_20_50_pow = next(r["power_ratio"] for r in g1_rows if r["low_hz"] == 2000)

        seed_summary = {
            "rollout_seed": rollout_seed,
            "mean_modal_rmse_db": train_med_eval["mean_modal_rmse_db"],
            "handoff_1000_2000_mean_rmse_db": train_med_eval["handoff_1000_2000_mean_rmse_db"],
            "handoff_1000_2000_median_power_ratio": train_med_eval["handoff_1000_2000_median_power_ratio"],
            "capillary_energy_ratio_to_training_median": train_med_eval["capillary_energy_ratio_to_training_median"],
            "stationarity_ratio": stat_ratio,
            "center_psd_rmse_db": train_med_eval["global_psd"]["center"]["rmse_db"],
            "center_psd_power_ratio": train_med_eval["global_psd"]["center"]["power_ratio"],
            "spatial_mean_psd_rmse_db": train_med_eval["global_psd"]["spatial_mean"]["rmse_db"],
            "mean_velocity_acf_rmse": acf_rmse,
            "g1_power_ratios": {
                "1000_1500_hz": g1_10_15_pow,
                "1500_2000_hz": g1_15_20_pow,
                "2000_5000_hz": g1_20_50_pow,
            },
            "validation_metrics": {
                "mean_modal_rmse_db": float(np.mean([r["rmse_db"] for r in val_score["modal"]])),
                "center_psd_rmse_db": float(val_score["global_psd"]["center"]["rmse_db"]),
                "capillary_energy_ratio": float(val_score["capillary_energy_ratio"]),
            },
            "locked_test_metrics": {
                "mean_modal_rmse_db": float(np.mean([r["rmse_db"] for r in test_score["modal"]])),
                "center_psd_rmse_db": float(test_score["global_psd"]["center"]["rmse_db"]),
                "capillary_energy_ratio": float(test_score["capillary_energy_ratio"]),
            },
        }
        seed_summaries[f"seed_{rollout_seed}"] = seed_summary

        # Save spectra
        kw = dict(fs=op.fs, nperseg=8192, noverlap=4096, axis=1)
        f_kw, pref_train = welch(train_reference, **kw)
        pref_train_med = np.median(pref_train, axis=0)
        _, pgen_eval = welch(flat_hybrid, **kw)
        pgen_mean = pgen_eval.mean(0)
        np.savez_compressed(
            seed_dir / "spectra.npz",
            frequency_hz=f_kw,
            reference_training_median=pref_train_med,
            unfiltered_psd=pgen_mean,
            model_velocity_acf=model_full_acf,
            target_velocity_acf=target_full_acf,
        )

    # Multi-seed aggregate
    keys_to_aggregate = [
        "mean_modal_rmse_db", "handoff_1000_2000_mean_rmse_db",
        "handoff_1000_2000_median_power_ratio", "capillary_energy_ratio_to_training_median",
        "center_psd_rmse_db", "mean_velocity_acf_rmse",
    ]
    aggregate = {
        "multi_seed_mean": {k: float(np.mean([seed_summaries[f"seed_{s}"][k] for s in seeds])) for k in keys_to_aggregate},
        "multi_seed_std": {k: float(np.std([seed_summaries[f"seed_{s}"][k] for s in seeds])) for k in keys_to_aggregate},
        "g1_1500_2000_mean": float(np.mean([seed_summaries[f"seed_{s}"]["g1_power_ratios"]["1500_2000_hz"] for s in seeds])),
        "val_mean_modal_rmse_mean": float(np.mean([seed_summaries[f"seed_{s}"]["validation_metrics"]["mean_modal_rmse_db"] for s in seeds])),
        "test_mean_modal_rmse_mean": float(np.mean([seed_summaries[f"seed_{s}"]["locked_test_metrics"]["mean_modal_rmse_db"] for s in seeds])),
        "test_energy_ratio_mean": float(np.mean([seed_summaries[f"seed_{s}"]["locked_test_metrics"]["capillary_energy_ratio"] for s in seeds])),
    }
    result = {"seed_summaries": seed_summaries, "aggregate": aggregate}
    summary_file.write_text(json.dumps(result, indent=2))

    print(f"\nResults for {arm_name} across {len(seeds)} seeds:")
    m = aggregate["multi_seed_mean"]
    s = aggregate["multi_seed_std"]
    print(f"  Modal RMSE:        {m['mean_modal_rmse_db']:.3f} +/- {s['mean_modal_rmse_db']:.3f} dB")
    print(f"  1-2 kHz RMSE:      {m['handoff_1000_2000_mean_rmse_db']:.3f} +/- {s['handoff_1000_2000_mean_rmse_db']:.3f} dB")
    print(f"  1-2 kHz Power:     {m['handoff_1000_2000_median_power_ratio']:.3f} +/- {s['handoff_1000_2000_median_power_ratio']:.3f}")
    print(f"  Capillary Energy:  {m['capillary_energy_ratio_to_training_median']:.3f} +/- {s['capillary_energy_ratio_to_training_median']:.3f}")
    print(f"  Center PSD RMSE:   {m['center_psd_rmse_db']:.3f} +/- {s['center_psd_rmse_db']:.3f} dB")
    print(f"  G1 (1.5-2k) Power: {aggregate['g1_1500_2000_mean']:.3f}")
    print(f"  Locked Test RMSE:  {aggregate['test_mean_modal_rmse_mean']:.3f} dB")
    print(f"  Locked Test Energy:{aggregate['test_energy_ratio_mean']:.3f}")

    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Phase 3 & 4: Joint Refinement and Multi-Seed Evaluation ===")
    print(f"Parent Checkpoint: {args.parent}")
    print(f"Device: {device}")

    # 1. Train Control B (velocity-only ES)
    ckpt_b = train_refinement_arm(
        arm_name="control_b_vel_es",
        arm_desc="NLL + ACF + Velocity-Only Energy Score (w_pos=0.0)",
        w_pos=0.0,
        parent_path=args.parent,
        manifest_path=args.manifest,
        output_dir=args.output,
        device=device,
    )

    # 2. Train Candidate C (joint ES)
    ckpt_c = train_refinement_arm(
        arm_name="candidate_c_joint_es",
        arm_desc="NLL + ACF + Joint Position-Velocity Energy Score (w_pos=1.0)",
        w_pos=1.0,
        parent_path=args.parent,
        manifest_path=args.manifest,
        output_dir=args.output,
        device=device,
    )

    # 3. Full evaluations for Control A, Control B, Candidate C
    models = {
        "control_a_nll_parent": args.parent,
        "control_b_vel_es": ckpt_b,
        "candidate_c_joint_es": ckpt_c,
    }

    all_evals = {}
    for arm_name, ckpt_path in models.items():
        all_evals[arm_name] = evaluate_arm_full(
            model_path=ckpt_path,
            manifest_path=args.manifest,
            bank_dir=args.bank,
            output_dir=args.output,
            arm_name=arm_name,
            device=device,
            seeds=EVAL_SEEDS,
        )

    out_file = args.output / "phase3_evaluation_summary.json"
    out_file.write_text(json.dumps(all_evals, indent=2))
    print(f"\nPhase 3 & 4 pipeline complete. Summary saved to {out_file}")


if __name__ == "__main__":
    main()
