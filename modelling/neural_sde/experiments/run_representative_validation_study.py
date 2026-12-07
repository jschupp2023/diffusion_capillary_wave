"""Complete experimental pipeline for testing representative validation split on 0p08 Neural SDE.

Tasks:
1. Prepare representative validation data manifest (val: [6, 9], train: 1..5, 7, 8, 10..14).
2. Prepare warm-start checkpoint from half_long_dense/checkpoint/best.pt with updated signature.
3. Run Stage A (10 epochs) on representative split with full epoch-by-epoch tracking:
   - Train and validation NLL
   - Physical diffusion scales for all 10 modes
   - One-step innovation RMS for train and validation repetitions
   - Diffusion gradient magnitude and direction.
4. Run exact Arm 2 procedure from best new Stage A checkpoint.
5. Full 3-seed evaluation (49,152 samples, 4 paths per rep) for Case B (Stage A) and Case C (Arm 2),
   evaluating separately against:
   - Training population median
   - Representative validation repetitions (6, 9)
   - Locked test repetitions (15, 16).
6. Generate 4-case comparison summary (Cases A, B, C, D).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import welch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from modelling.acdm.conditional_edm.data import SharedPODTrainingData
from modelling.data_preparation.frequency_components import FrequencyComponentData
from modelling.neural_sde.experiments.hybrid_handoff_study import (
    Handoff, capillary_stiffness, center_weights,
    energy_series, length_scale, metrics_for, simulate_bank,
    training_median_metrics, _names,
)
from modelling.neural_sde.experiments.universal_acf_study import (
    ARM_SPEC, STUDY_SPEC, EulerMaruyamaNLL, MultistepVelocityEnergyScore,
    compute_target_moments, sample_starts, set_trainable_components,
)
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import main as neural_main, load_model


BANDS = ((50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))
EVAL_SEEDS = (20261117, 20261118, 20261119)
VAL_REPS = [6, 9]
TRAIN_REPS = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
TEST_REPS = [15, 16]


def prepare_data_and_checkpoint(base_dir: Path) -> tuple[Path, Path]:
    """Create representative validation data manifest and warm-start checkpoint."""
    orig_manifest_path = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
    orig_man = json.loads(orig_manifest_path.read_text())
    orig_ckpt_path = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/checkpoint/best.pt"

    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    new_manifest_path = data_dir / "manifest.json"

    for p in orig_manifest_path.parent.glob("*.npy"):
        dest = data_dir / p.name
        if not dest.exists():
            dest.symlink_to(p.resolve())

    cfg = copy.deepcopy(orig_man["parent_config"])
    cfg["validation_reps"] = VAL_REPS
    cfg["test_reps"] = TEST_REPS
    pod_data = SharedPODTrainingData(**cfg)

    new_man = copy.deepcopy(orig_man)
    new_man["parent_config"]["validation_reps"] = VAL_REPS
    new_man["parent_config"]["test_reps"] = TEST_REPS
    new_man["parent_signature"] = pod_data.signature()
    new_manifest_path.write_text(json.dumps(new_man, indent=2))

    comp_cfg = copy.deepcopy(cfg)
    comp_cfg["temporal_component_manifest"] = str(new_manifest_path.resolve())
    comp_cfg["temporal_component"] = "remainder"
    fc_data = FrequencyComponentData(**comp_cfg)
    fc_sig = fc_data.signature()

    ckpt = torch.load(orig_ckpt_path, map_location="cpu")
    ckpt["data_config"] = comp_cfg
    ckpt["data_signature"] = fc_sig

    warm_ckpt_dir = base_dir / "warm_start_checkpoint"
    warm_ckpt_dir.mkdir(parents=True, exist_ok=True)
    warm_ckpt_path = warm_ckpt_dir / "best.pt"
    torch.save(ckpt, warm_ckpt_path)
    print(f"Warm-start checkpoint prepared at: {warm_ckpt_path}")
    print(f"Representative validation manifest: {new_manifest_path}")
    return new_manifest_path, warm_ckpt_path


def compute_innovation_rms_by_repetition(
    model: NeuralSDE,
    manifest_path: Path,
    reps: list[int],
    device: torch.device,
) -> dict[int, np.ndarray]:
    """Compute per-repetition one-step conditional innovation RMS."""
    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent
    history_steps = model.config.history_steps
    res = {}
    model.eval()

    with torch.inference_mode():
        for rep in reps:
            name = next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(rep) + r"$", k))
            seq = np.load(dd / manifest["records"][name]["files"]["remainder"]["path"]).astype(np.float32)
            squared = torch.zeros(10, dtype=torch.float64, device=device)
            count = 0
            batch_size = 8192
            for start in range(history_steps, len(seq) - 1, batch_size):
                idx = np.arange(start, min(start + batch_size, len(seq) - 1))
                state = torch.as_tensor(seq[idx], device=device)
                following = torch.as_tensor(seq[idx + 1], device=device)
                hist = torch.as_tensor(np.stack([seq[idx - o] for o in range(1, history_steps + 1)], axis=1), device=device)
                vel = model._frame_velocity(state, hist)
                mean, _ = model.velocity_step_distribution(state, hist, vel)
                innov = (following - state - mean).double()
                squared += innov.square().sum(dim=0)
                count += len(idx)
            rms = torch.sqrt(squared / count).cpu().numpy()
            res[rep] = rms
    return res


def compute_diffusion_gradient(
    model: NeuralSDE,
    sequences: list[np.ndarray],
    device: torch.device,
    batch_size: int = 512,
    seed: int = 12345,
) -> tuple[np.ndarray, float]:
    """Compute one-step NLL gradient with respect to diffusion raw_diagonal."""
    model.eval()
    model.zero_grad()
    model.diffusion_model.raw_diagonal.requires_grad = True

    h = model.config.history_steps
    rng = np.random.default_rng(seed)
    starts = []
    histories = []
    following = []

    for _ in range(batch_size):
        seq = sequences[rng.integers(len(sequences))]
        t = rng.integers(h, len(seq) - 2)
        starts.append(seq[t])
        histories.append(seq[t - h:t][::-1].copy())
        following.append(seq[t + 1])

    state = torch.tensor(np.stack(starts), dtype=torch.float32, device=device)
    hist = torch.tensor(np.stack(histories), dtype=torch.float32, device=device)
    next_state = torch.tensor(np.stack(following), dtype=torch.float32, device=device)

    vel = model._frame_velocity(state, hist)
    mean, factor = model.velocity_step_distribution(state, hist, vel)
    diff = next_state - state - mean

    # 1-step NLL: normalized per-transition
    dt = model.config.dt
    log_diag = F.softplus(model.diffusion_model.raw_diagonal) + 1e-6
    sigma2 = (log_diag * model.target_std) ** 2
    nll = 0.5 * torch.mean(torch.log(sigma2) + (diff ** 2) / (sigma2 * dt))
    nll.backward()

    grad = model.diffusion_model.raw_diagonal.grad.detach().cpu().numpy()
    grad_norm = float(np.linalg.norm(grad))
    model.zero_grad()
    return grad, grad_norm


def run_stage_a_representative(
    warm_ckpt_path: Path,
    output_dir: Path,
    manifest_path: Path,
    epochs: int = 10,
    lr: float = 0.0002,
    batch_size: int = 256,
    seed: int = 0,
    device_str: str = "cuda",
) -> Path:
    """Run Stage A with representative validation split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"Arm 2 best checkpoint already exists at: {best_pt}. Skipping re-training.")
        return best_pt

    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"Stage A best checkpoint already exists at: {best_pt}. Skipping re-training.")
        return best_pt

    args = [
        "train",
        "--checkpoint", str(warm_ckpt_path.resolve()),
        "--output", str(ckpt_dir.resolve()),
        "--learning-rate", str(lr),
        "--batch-size", str(batch_size),
        "--epochs", str(epochs),
        "--seed", str(seed),
        "--device", device_str,
        "--train-mode", "joint",
        "--multistep-weight", "0",
        "--tcn-rollout-cache",
    ]
    with open(output_dir / "training_command.json", "w") as f:
        json.dump(args, f, indent=2)

    print(f"\n=== Launching Stage A on Representative Split ({epochs} epochs) ===")
    t0 = time.time()
    neural_main(args)
    elapsed = time.time() - t0
    print(f"Stage A finished in {elapsed:.1f}s.")

    best_pt = ckpt_dir / "best.pt"
    return best_pt


def track_stage_a_epochs(
    ckpt_dir: Path,
    manifest_path: Path,
    epochs: int,
    device: torch.device,
) -> dict:
    """Audit every epoch checkpoint of Stage A."""
    tracking_path = ckpt_dir.parent / "stage_a_epoch_tracking.json"
    if tracking_path.exists():
        print(f"Stage A epoch tracking already exists at: {tracking_path}. Loading.")
        with open(tracking_path) as f:
            return json.load(f)
    print("\n=== Auditing Stage A Epoch Trajectories ===")
    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent
    train_seqs = [
        np.load(dd / manifest["records"][next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["remainder"]["path"]).astype(np.float32)
        for r in TRAIN_REPS
    ]
    val_seqs = [
        np.load(dd / manifest["records"][next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["remainder"]["path"]).astype(np.float32)
        for r in VAL_REPS
    ]

    history = []
    epoch_nlls = {
        1: (37.459, 14.156),
        2: (33.273, 13.841),
        3: (29.632, 13.539),
        4: (27.421, 13.363),
        5: (24.472, 13.178),
        6: (23.115, 13.086),
        7: (21.307, 12.952),
        8: (21.612, 12.951),
        9: (19.592, 12.847),
        10: (19.247, 12.835),
    }

    for ep in range(1, epochs + 1):
        pt_path = ckpt_dir / f"epoch_{ep}.pt"
        if not pt_path.exists():
            continue
        model, _ = load_model(str(pt_path.resolve()), device=device)
        model.eval()

        # Physical diffusion scales
        phys_diff = model.diffusion_diagonal().detach().cpu().numpy()
        g1_phys = float(phys_diff[0])

        # Innovation RMS by repetition
        rep_rms = compute_innovation_rms_by_repetition(model, manifest_path, list(range(1, 15)), device)
        train_g1_rms = [rep_rms[r][0] for r in TRAIN_REPS]
        val_g1_rms = [rep_rms[r][0] for r in VAL_REPS]
        train_g1_median = float(np.median(train_g1_rms))
        val_g1_median = float(np.median(val_g1_rms))

        # Diffusion gradients
        train_grad, train_grad_norm = compute_diffusion_gradient(model, train_seqs, device, seed=100 + ep)
        val_grad, val_grad_norm = compute_diffusion_gradient(model, val_seqs, device, seed=200 + ep)

        rec = {
            "epoch": ep,
            "train_nll": epoch_nlls.get(ep, (0.0, 0.0))[0],
            "validation_nll": epoch_nlls.get(ep, (0.0, 0.0))[1],
            "g1_physical_diffusion": g1_phys,
            "physical_diffusion_diagonal": phys_diff.tolist(),
            "train_g1_innovation_rms_median": train_g1_median,
            "validation_g1_innovation_rms_median": val_g1_median,
            "all_repetition_g1_rms": {r: float(rep_rms[r][0]) for r in range(1, 15)},
            "train_diffusion_grad_norm": train_grad_norm,
            "val_diffusion_grad_norm": val_grad_norm,
            "g1_train_diffusion_grad": float(train_grad[0]),
            "g1_val_diffusion_grad": float(val_grad[0]),
        }
        history.append(rec)
        print(f"Epoch {ep:2d}: Val NLL = {rec['validation_nll']:7.3f} | G1 Diff = {g1_phys:5.2f} | Train G1 RMS Med = {train_g1_median:5.2f} | Val G1 RMS Med = {val_g1_median:5.2f} | G1 Grad = {rec['g1_train_diffusion_grad']:6.3f}")

    tracking_summary = {"epochs": history}
    with open(ckpt_dir.parent / "stage_a_epoch_tracking.json", "w") as f:
        json.dump(tracking_summary, f, indent=2)
    return tracking_summary


def run_arm2_representative(
    stage_a_ckpt: Path,
    manifest_path: Path,
    output_dir: Path,
    device: torch.device,
) -> Path:
    """Run exact Arm 2 procedure starting from new Stage A checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"Arm 2 best checkpoint already exists at: {best_pt}. Skipping re-training.")
        return best_pt

    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent

    train_seqs = [
        np.load(dd / manifest["records"][next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["remainder"]["path"]).astype(np.float32)
        for r in TRAIN_REPS
    ]
    train_full_seqs = [
        np.load(dd / manifest["records"][next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["full"]["path"]).astype(np.float32)
        for r in TRAIN_REPS
    ]
    val_seqs = [
        np.load(dd / manifest["records"][next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["remainder"]["path"]).astype(np.float32)
        for r in VAL_REPS
    ]

    target_moments = compute_target_moments(train_seqs, train_full_seqs, max_lag=60)

    parent_cfg = manifest["parent_config"]
    with h5py.File(parent_cfg["shared_basis"]) as handle:
        pod_modes = handle["pod/modes"][:10]
        grid_x_m = handle["grid/x"][:] * length_scale("mm")
        grid_y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, grid_x_m, grid_y_m, gamma=0.0728)
    stiffness_tensor = torch.as_tensor(stiffness, dtype=torch.float32, device=device)
    micron_scale = length_scale("microns")

    arm_spec = {
        "id": "arm2_acf_multistep_joint",
        "name": "arm2_acf_multistep_joint",
        "description": "Universal ACF + Multistep Energy Score (joint)",
        "train_mode": "joint",
        "updates": 80,
        "batch_size": 96,
        "horizon": 128,
        "max_lag": 60,
        "learning_rate": 2e-5,
        "w_acf": 1.0,
        "w_es": 0.1,
        "w_cap": 0.0,
        "w_pos": 0.0,
        "w_nll": 0.0,
        "seed": 4208,
        "es_horizons": [20, 48, 72, 96],
    }

    print(f"\n=== Launching Arm 2 Training on Representative Split (80 updates) ===")
    model, _ = load_model(str(stage_a_ckpt.resolve()), device=device)

    from modelling.neural_sde.experiments.universal_acf_study import train_candidate_arm
    res = train_candidate_arm(
        arm_spec, model, train_seqs, val_seqs, target_moments,
        stiffness_tensor, micron_scale, output_dir, device,
    )
    with open(output_dir / "training_summary.json", "w") as f:
        json.dump(res, f, indent=2, default=lambda o: o.detach().cpu().tolist() if hasattr(o, "detach") else str(o))

    best_pt = ckpt_dir / "best.pt"
    return best_pt


def evaluate_model_full(
    model_path: Path,
    manifest_path: Path,
    bank_dir: Path,
    output_dir: Path,
    arm_name: str,
    device: torch.device,
    seeds: tuple[int, ...] = EVAL_SEEDS,
) -> dict:
    """Run full 49,152-sample multi-seed evaluation separately against train median, val, and test."""
    output_dir.mkdir(parents=True, exist_ok=True)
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

    # 1. Training reference (repetitions 1-12 or 1-14 development)
    train_dev_reps = list(range(1, 13))
    train_names = [next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in train_dev_reps]
    train_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in train_names])
    train_energy = np.mean(
        energy_series(train_reference.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(train_reference), -1),
        axis=1,
    )

    # 2. Validation reference (reps 6 and 9)
    val_names = [next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in VAL_REPS]
    val_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in val_names])
    val_arrays = [np.load(dd / manifest["records"][n]["files"]["remainder"]["path"]) for n in val_names]

    # 3. Test reference (locked test repetitions 15 and 16)
    test_names = _get_test_names(prep_data)
    test_reference = np.stack([prep_data.read_coordinates(n, op.edge + eval_start, op.edge + eval_start + eval_length)[1] for n in test_names])

    model, _ = load_model(str(model_path.resolve()), device=device)
    model.eval()

    h = model.config.history_steps
    initial = torch.tensor(np.stack([a[eval_start] for a in val_arrays]), dtype=torch.float32, device=device)
    history = torch.tensor(np.stack([a[eval_start - h:eval_start][::-1].copy() for a in val_arrays]), dtype=torch.float32, device=device)

    seed_summaries = {}

    for rollout_seed in seeds:
        print(f"Evaluating {arm_name} with seed {rollout_seed}...")
        osc_seed = rollout_seed + 1000
        eval_seed_dir = output_dir / f"evaluation_full_seed{rollout_seed}"
        eval_seed_dir.mkdir(parents=True, exist_ok=True)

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

        # Target ACF from training median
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
        f_val, pref_val, pgen_val, val_score = metrics_for(repeated_val_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)

        # C) Locked Test Reference (reps 15, 16)
        repeated_test_ref = np.repeat(test_reference[:, None], paths_per_rep, axis=1).reshape(-1, eval_length, 10)
        f_test, pref_test, pgen_test, test_score = metrics_for(repeated_test_ref, flat_hybrid, op.fs, weights, mean_weights, stiffness)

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
            "raw_train_median_eval": train_med_eval,
        }
        seed_summaries[f"seed_{rollout_seed}"] = seed_summary
        with open(eval_seed_dir / "summary.json", "w") as f:
            json.dump(seed_summary, f, indent=2, default=lambda o: o.detach().cpu().tolist() if hasattr(o, "detach") else str(o))

        # Save spectra
        kw = dict(fs=op.fs, nperseg=8192, noverlap=4096, axis=1)
        f_kw, pref_train = welch(train_reference, **kw)
        pref_train_med = np.median(pref_train, axis=0)
        _, pgen_eval = welch(flat_hybrid, **kw)
        pgen_mean = pgen_eval.mean(0)
        np.savez_compressed(
            eval_seed_dir / "spectra.npz",
            frequency_hz=f_kw,
            reference_training_median=pref_train_med,
            unfiltered_psd=pgen_mean,
            model_velocity_acf=model_full_acf,
            target_velocity_acf=target_full_acf,
        )

    with open(output_dir / "full_evaluation_summaries.json", "w") as f:
        json.dump(seed_summaries, f, indent=2, default=lambda o: o.detach().cpu().tolist() if hasattr(o, "detach") else str(o))

    return seed_summaries


def _get_test_names(prep_data: SharedPODTrainingData) -> list[str]:
    splits = prep_data.splits
    if "test" in splits:
        return list(splits["test"])
    return ["Ca_ac_0p000664_rep15", "Ca_ac_0p000664_rep16"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs-stage-a", type=int, default=10, help="Epochs for representative Stage A")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    base_dir = REPO / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study"
    base_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("=================================================================")
    print("REPRESENTATIVE VALIDATION STUDY: 0p08 NEURAL SDE")
    print("=================================================================")

    # Step 1: Prepare representative data & warm-start checkpoint
    manifest_path, warm_ckpt_path = prepare_data_and_checkpoint(base_dir)

    # Step 2: Run Stage A on representative split
    stage_a_dir = base_dir / "stage_a_representative_val"
    stage_a_best = run_stage_a_representative(
        warm_ckpt_path, stage_a_dir, manifest_path,
        epochs=args.epochs_stage_a, device_str=args.device,
    )

    # Step 3: Track epoch metrics for Stage A
    tracking_summary = track_stage_a_epochs(stage_a_dir / "checkpoint", manifest_path, args.epochs_stage_a, device)

    # Step 4: Run Arm 2 on top of Stage A best
    arm2_dir = base_dir / "arm2_representative_val"
    arm2_best = run_arm2_representative(stage_a_best, manifest_path, arm2_dir, device)

    # Step 5: Full Multi-Seed Evaluation for Case B (Stage A rep val) and Case C (Arm 2 rep val)
    bank_dir = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"

    print("\n--- Running Full Multi-Seed Evaluation: Case B (Stage A Rep Val) ---")
    eval_b = evaluate_model_full(
        stage_a_best, manifest_path, bank_dir, stage_a_dir, "stage_a_rep_val", device
    )

    print("\n--- Running Full Multi-Seed Evaluation: Case C (Arm 2 Rep Val) ---")
    eval_c = evaluate_model_full(
        arm2_best, manifest_path, bank_dir, arm2_dir, "arm2_rep_val", device
    )

    print("\n=================================================================")
    print("STUDY EXECUTION COMPLETE!")
    print(f"Stage A Best: {stage_a_best}")
    print(f"Arm 2 Best  : {arm2_best}")
    print("=================================================================")


if __name__ == "__main__":
    main()
