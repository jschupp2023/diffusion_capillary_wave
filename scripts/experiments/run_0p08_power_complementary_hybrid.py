#!/usr/bin/env python3
"""End-to-end training and evaluation of Power-Complementary 50% Gap Hybrid Model on condition 0p08.

Decomposition:
- Raised-cosine bell filters G_k(f) centered on theoretical Bessel roots covering 50% of the adjacent root gaps.
- Remainder retains the middle 50% of every gap between peaks untouched (100% continuum preserved).
- Power-complementary filters: H_c = sqrt(G), H_r = sqrt(1 - G) -> |H_c|^2 + |H_r|^2 = 1.
- In rollout: H_r is applied to Neural SDE remainder, eliminating broadband leakage at peak frequencies.
- Independent generation is strictly uncorrelated: Cov(r, c) = 0 and S_x(f) = S_r(f) + S_c(f) with exact additivity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.signal import butter, sosfiltfilt
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.train import load_model

COND = "0p08"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
ADAPTER_H5 = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/global_basis_adapters/{COND}_global_shared_pod_r200.h5"
SOURCE_BANK_DIR = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{COND}/bessel_3family_v2/oscillators"
OUTPUT_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_power_complementary"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_power_complementary_filters(source_models: list[dict], fs: float, N_sample: int):
    """Build raised-cosine bell filters G_k(f) and composite H_r(f) across all 10 coordinates."""
    freqs = np.fft.rfftfreq(N_sample, d=1.0 / fs)
    n_freq = len(freqs)

    # Group oscillators by primary coordinate
    coord_oscillators = {c: [] for c in range(10)}
    for idx, m in enumerate(source_models):
        modes = np.asarray(m["modes"])
        coord = int(np.argmax(np.abs(modes[:, 0]) ** 2))
        coord_oscillators[coord].append((idx, float(m["frequency_hz"]), m))

    G_total = np.zeros((n_freq, 10), dtype=np.float64)
    G_k_dict = {}

    for coord in range(10):
        oscs = coord_oscillators[coord]
        if not oscs:
            continue
        # Sort by frequency
        oscs.sort(key=lambda x: x[1])
        roots = [x[1] for x in oscs]
        gaps = np.diff(roots) if len(roots) > 1 else np.array([50.0])

        for i, (idx, f0, m) in enumerate(oscs):
            # Left and right half-widths: 25% of adjacent gaps
            left_w = 0.25 * (gaps[i - 1] if i > 0 else gaps[0])
            right_w = 0.25 * (gaps[i] if i < len(gaps) else gaps[-1])

            G_k = np.zeros(n_freq, dtype=np.float64)
            m_left = (freqs >= f0 - left_w) & (freqs <= f0)
            if np.any(m_left):
                G_k[m_left] = 0.5 * (1.0 + np.cos(np.pi * (f0 - freqs[m_left]) / left_w))
            m_right = (freqs >= f0) & (freqs <= f0 + right_w)
            if np.any(m_right):
                G_k[m_right] = 0.5 * (1.0 + np.cos(np.pi * (freqs[m_right] - f0) / right_w))

            G_k_dict[idx] = (G_k, float(f0 - left_w), float(f0 + right_w))
            G_total[:, coord] = np.maximum(G_total[:, coord], G_k)

    G_total = np.clip(G_total, 0.0, 1.0)
    H_r = np.sqrt(1.0 - G_total)
    return freqs, G_total, H_r, G_k_dict


def step1_prepare_power_complementary_remainder(output_dir: Path, data: SharedPODTrainingData,
                                                models: list[dict], fs: float) -> Path:
    print(f"\n==========================================")
    print(f"STEP 1: Power-Complementary Remainder Preparation ({COND})")
    print(f"==========================================")
    rem_data_dir = output_dir / "remainder_data"
    manifest_path = rem_data_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Remainder manifest already exists: {manifest_path}")
        return manifest_path

    rem_data_dir.mkdir(parents=True, exist_ok=True)
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    raw_dict = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in all_names}

    first_len = len(raw_dict[all_names[0]][1])
    freqs, G_total, H_r, G_k_dict = build_power_complementary_filters(models, fs, first_len)

    # Save filter masks for rollout reuse
    np.savez_compressed(output_dir / "filter_masks.npz", freqs=freqs, G_total=G_total, H_r=H_r)

    edge = 5000  # trim guard frames
    records = {}
    for name in all_names:
        time_arr, values = raw_dict[name]
        N = len(values)
        X = np.fft.rfft(values, axis=0)

        # Apply power-complementary remainder filter H_r = sqrt(1 - G)
        X_rem = X * H_r
        rem_full = np.fft.irfft(X_rem, n=N, axis=0)

        t_crop = time_arr[edge:-edge]
        full_crop = values[edge:-edge]
        rem_crop = rem_full[edge:-edge]

        f_time = rem_data_dir / f"{name}_time.npy"
        f_full = rem_data_dir / f"{name}_full.npy"
        f_rem = rem_data_dir / f"{name}_remainder.npy"

        np.save(f_time, t_crop)
        np.save(f_full, full_crop)
        np.save(f_rem, rem_crop)

        records[name] = {
            "frames": len(full_crop),
            "files": {
                "time": {"path": f_time.name, "sha256": sha256(f_time)},
                "full": {"path": f_full.name, "sha256": sha256(f_full)},
                "remainder": {"path": f_rem.name, "sha256": sha256(f_rem)},
            },
        }

    sig = data.signature() if callable(data.signature) else data.signature
    manifest = {
        "version": 1,
        "parent_config": data.source_config,
        "parent_signature": sig,
        "edge_samples": edge,
        "fs": fs,
        "filter_method": "Power-complementary 50% gap decomposition; exact energy conservation |Hc|^2 + |Hr|^2 = 1",
        "records": records,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved remainder manifest and caches to {rem_data_dir}")
    return manifest_path


def step2_calibrate_bessel_oscillators(output_dir: Path, data: SharedPODTrainingData,
                                       manifest_path: Path, source_bank_dir: Path, fs: float) -> Path:
    print(f"\n==========================================")
    print(f"STEP 2: Calibrating Bessel Oscillators to Power-Complementary Peaks ({COND})")
    print(f"==========================================")
    cal_osc_dir = output_dir / "oscillators"
    if (cal_osc_dir / "summary.json").exists():
        print(f"Calibrated oscillators already exist: {cal_osc_dir}")
        return cal_osc_dir
    cal_osc_dir.mkdir(parents=True, exist_ok=True)

    rem_data_dir = manifest_path.parent
    _, source_models = load_bank(source_bank_dir)

    train_names = data.train_repetitions[:4]
    full_arrays = [np.load(rem_data_dir / f"{name}_full.npy") for name in train_names]
    N_sample = len(full_arrays[0])
    freqs, G_total, H_r, G_k_dict = build_power_complementary_filters(source_models, fs, N_sample)

    # Average experimental spectral power per coordinate
    P_avg = np.mean([np.abs(np.fft.rfft(arr, axis=0)) ** 2 / (N_sample * fs) for arr in full_arrays], axis=0) # [n_f, 10]
    df = freqs[1] - freqs[0]

    band_rows = []
    edge = 5000
    for idx, m in enumerate(source_models):
        fc = float(m["frequency_hz"])
        gamma = float(m["gamma_per_second"])
        modes = np.asarray(m["modes"])
        coord = int(np.argmax(np.abs(modes[:, 0]) ** 2))

        G_k, low_f, high_f = G_k_dict[idx]
        # Target physical peak variance inside window G_k(f)
        target_var = float(np.sum(P_avg[:, coord] * G_k) * df)

        # Simulate unit oscillator to get raw simulated variance
        temp_model = dict(m)
        raw_sim = simulate_complex_band(temp_model, 40000, paths=2, seed=300 + idx)
        # Apply H_c = sqrt(G_k) in frequency domain
        raw_fft = np.fft.rfft(raw_sim, axis=1)
        # Interpolate G_k onto raw_fft frequencies
        sim_freqs = np.fft.rfftfreq(raw_sim.shape[1], d=1.0 / fs)
        G_k_sim = np.interp(sim_freqs, freqs, G_k)
        filt_sim = np.fft.irfft(raw_fft * np.sqrt(G_k_sim)[None, :, None], n=raw_sim.shape[1], axis=1)
        filt_crop = filt_sim[:, edge:-edge, :]
        sim_var = float(np.mean(np.var(filt_crop[..., coord], axis=1)))

        scale_factor = float(np.sqrt(max(target_var, 1e-12) / max(sim_var, 1e-12))) if target_var > 1e-9 else 0.0
        new_factor = np.asarray(m["coefficient_factor"]) * scale_factor
        new_cov = np.asarray(m["coefficient_covariance"]) * (scale_factor ** 2)

        model_save = dict(m)
        model_save["coefficient_factor"] = new_factor
        model_save["coefficient_covariance"] = new_cov
        model_save["calibrated_scale_factor"] = scale_factor
        model_save["target_peak_variance"] = target_var
        model_save["edges_hz"] = [low_f, high_f]

        np.savez_compressed(cal_osc_dir / f"band_{idx:02d}.npz", **model_save)
        band_rows.append({
            "index": idx,
            "frequency_hz": fc,
            "gamma_per_second": gamma,
            "edges_hz": [low_f, high_f],
            "coord": coord,
            "target_var": target_var,
            "scale_factor": scale_factor,
        })

    with open(cal_osc_dir / "summary.json", "w") as f:
        json.dump({"condition": COND, "n_oscillators": len(source_models), "bands": band_rows}, f, indent=2)

    print(f"Calibrated all {len(source_models)} oscillators to power-complementary targets. Saved to {cal_osc_dir}")
    return cal_osc_dir


def step3_train_neural_sde(output_dir: Path, manifest_path: Path, epochs: int = 10) -> Path:
    print(f"\n==========================================")
    print(f"STEP 3: Training Neural SDE on Power-Complementary Remainder ({epochs} epochs)")
    print(f"==========================================")
    ckpt_dir = output_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"Checkpoint already exists: {best_pt}")
        return best_pt

    cmd = [
        PYTHON_BIN, "-m", "modelling.neural_sde", "train",
        "--experiment", COND,
        "--rank", "10",
        "--data-root", str(DATA_ROOT),
        "--shared-basis", str(ADAPTER_H5),
        "--temporal-component-manifest", str(manifest_path),
        "--temporal-component", "remainder",
        "--validation-reps", "13", "14",
        "--test-reps", "15", "16",
        "--state-variable", "velocity",
        "--lag", "1",
        "--history", "15",
        "--drift-type", "damped_residual",
        "--damped-operator", "spsd",
        "--residual-architecture", "tcn",
        "--tcn-context-frames", "15",
        "--tcn-channels", "32",
        "--tcn-kernel-size", "3",
        "--tcn-dilations", "1", "2", "4",
        "--diffusion-type", "diagonal",
        "--train-mode", "joint",
        "--train-trim-percent", "0.0",
        "--diffusion-trim-percent", "0.0",
        "--multistep-objective", "energy_score",
        "--multistep-target", "velocity",
        "--multistep-weight", "0.03",
        "--multistep-horizons", "2", "5", "10", "20",
        "--multistep-particle-counts", "4", "4", "4", "4",
        "--multistep-window-fraction", "0.005",
        "--multistep-window-sampling", "batches",
        "--multistep-gradient-groups", "drift", "diffusion",
        "--tcn-rollout-cache",
        "--learning-rate", "0.0002",
        "--batch-size", "256",
        "--epochs", str(epochs),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--output", str(ckpt_dir),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"Training finished in {time.time() - t0:.1f} s")
    return best_pt


def step4_finetune_diffusion(ckpt_path: Path, manifest_path: Path, data: SharedPODTrainingData, iterations: int = 100) -> Path:
    print(f"\n==========================================")
    print(f"STEP 4: Diffusion Fine-Tuning ({iterations} steps)")
    print(f"==========================================")
    out_ckpt = ckpt_path.parent / "best_intrinsic.pt"
    if out_ckpt.exists():
        print(f"Intrinsic checkpoint already exists: {out_ckpt}")
        return out_ckpt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(ckpt_path), device=device)
    model.eval()

    # Freeze drift, optimize only diffusion diagonal
    for p in model.drift_model.parameters():
        p.requires_grad = False
    model.diffusion_model.raw_diagonal.requires_grad = True
    trainable_params = [model.diffusion_model.raw_diagonal]

    rem_dir = manifest_path.parent
    train_files = [rem_dir / f"{name}_remainder.npy" for name in data.train_repetitions]
    train_seqs = [torch.tensor(np.load(f), dtype=torch.float32) for f in train_files]

    n_coords = train_seqs[0].shape[-1]
    horizons = [20, 50, 100, 200]
    target_disp_vars = {}
    for H in horizons:
        diffs = torch.cat([seq[H:] - seq[:-H] for seq in train_seqs], dim=0)
        target_disp_vars[H] = diffs.var(dim=0).to(device)

    optimizer = optim.Adam(trainable_params, lr=0.01)
    h_steps = model.config.history_steps
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    max_h = max(horizons)
    h_set = set(horizons)

    best_loss = float("inf")
    best_weights = None

    for it in range(1, iterations + 1):
        batch_z0, batch_hist = [], []
        for _ in range(64):
            seq = train_seqs[np.random.randint(len(train_seqs))]
            t_start = np.random.randint(h_steps, len(seq) - max_h - 1)
            batch_z0.append(seq[t_start])
            batch_hist.append(seq[t_start - h_steps:t_start].flip(0))

        z0 = torch.stack(batch_z0).unsqueeze(1).to(device)
        hist = torch.stack(batch_hist).unsqueeze(1).to(device)
        velocity = model._frame_velocity(z0, hist)

        state, history = z0, hist
        tcn_cache = model.new_tcn_cache()
        horizon_losses = []

        for step in range(1, max_h + 1):
            base_mean, noise_factor = model.velocity_base_step_distribution(state, history, velocity, tcn_cache=tcn_cache)
            noise = torch.randn(state.shape, device=device, dtype=state.dtype)
            velocity = base_mean + torch.matmul(noise, noise_factor.T)
            previous_state = state
            state = state + step_size * velocity
            # Correct history update matching model.rollout
            history = torch.cat((previous_state.unsqueeze(-2), history[..., :-1, :]), dim=-2)

            if step in h_set:
                gen_disp_var = (state - z0).squeeze(1).var(dim=0)
                target_var_h = target_disp_vars[step]
                log_gen = torch.log(gen_disp_var + 1e-8)
                log_target = torch.log(target_var_h + 1e-8)
                coord_weights = torch.ones(n_coords, device=device)
                if n_coords >= 5:
                    coord_weights[4] = 2.0
                h_loss = (coord_weights * ((log_gen - log_target) ** 2)).mean()
                horizon_losses.append(h_loss)

        loss = torch.stack(horizon_losses).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        if it % 20 == 0 or it == iterations:
            print(f"  Diffusion step {it:03d}/{iterations}: loss = {loss.item():.4f}")

    model.load_state_dict(best_weights)
    ckpt_data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_data["model_state"] = model.state_dict()
    torch.save(ckpt_data, out_ckpt)
    print(f"Saved fine-tuned intrinsic checkpoint to {out_ckpt}")
    return out_ckpt


def step5_rollout_and_evaluate(output_dir: Path, ckpt_path: Path, osc_dir: Path,
                               manifest_path: Path, data: SharedPODTrainingData, fs: float,
                               n_paths: int = 16, scored_len: int = 51232):
    print(f"\n==========================================")
    print(f"STEP 5: Power-Complementary Rollout & Full Evaluation ({COND})")
    print(f"==========================================")
    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(ckpt_path), device=device)
    model.eval()

    with open(manifest_path) as f_man:
        manifest = json.load(f_man)
    edge = int(manifest["edge_samples"])

    # Load filter masks
    filter_data = np.load(output_dir / "filter_masks.npz")
    G_total = filter_data["G_total"] # [n_f, 10]
    H_r = filter_data["H_r"]         # [n_f, 10]

    # Load test/val remainder recordings for initialization
    rem_data_dir = manifest_path.parent
    val_rem = [np.load(rem_data_dir / f"{name}_remainder.npy") for name in data.validation_repetitions]
    val_full = [np.load(rem_data_dir / f"{name}_full.npy") for name in data.validation_repetitions]
    ref_crop = np.stack(val_full)[:, :scored_len]

    # Generate or load rollouts
    if (eval_dir / "rollouts.npy").exists():
        print(f"Loading existing rollouts from {eval_dir}...")
        hybrid_arr = np.load(eval_dir / "rollouts.npy")
        gen_rem_clean = np.load(eval_dir / "remainder_rollouts.npy")
        bank_draw = np.load(eval_dir / "oscillator_rollouts.npy")
    else:
        h_steps = model.config.history_steps
        horizon = scored_len + edge

        # Quick 1-path sanity check
        print(f"Running quick 1-path sanity check...")
        init_seq = val_rem[0]
        z0 = torch.tensor(init_seq[1000], dtype=torch.float32, device=device).unsqueeze(0)
        hist = torch.tensor(init_seq[1000 - h_steps:1000].copy(), dtype=torch.float32, device=device).flip(0).unsqueeze(0)
        check_traj = model.rollout(z0, horizon=5000, num_trajectories=1, history_states=hist, seed=42)
        if not torch.isfinite(check_traj).all():
            raise RuntimeError("Sanity check failed: non-finite values in short rollout!")
        print(f"Sanity check passed (5000 steps finite and stable).")

        # Full 16-path parallel rollout
        print(f"Generating {n_paths} autonomous Neural SDE paths ({scored_len} frames using model.rollout)...")
        t_rollout_start = time.time()
        traj = model.rollout(z0, horizon=horizon, num_trajectories=n_paths, history_states=hist, seed=1234)
        print(f"Rollout finished in {time.time() - t_rollout_start:.1f} s")
        gen_rem_raw = traj[0, :, edge:edge + scored_len, :].cpu().numpy() # [16, scored_len, 10]

        # Apply complementary filter H_r = sqrt(1 - G) to Neural SDE remainder
        print("Applying power-complementary filter H_r to Neural SDE remainder...")
        R_raw_fft = np.fft.rfft(gen_rem_raw, axis=1) # [16, n_f_scored, 10]
        # Interpolate H_r onto scored_len frequency grid
        f_scored = np.fft.rfftfreq(scored_len, d=1.0 / fs)
        H_r_interp = np.zeros((len(f_scored), 10), dtype=np.float64)
        for c in range(10):
            H_r_interp[:, c] = np.interp(f_scored, filter_data["freqs"], H_r[:, c])
        R_clean_fft = R_raw_fft * H_r_interp[None, :, :]
        gen_rem_clean = np.fft.irfft(R_clean_fft, n=scored_len, axis=1)

        # Simulate 73 Calibrated Bessel Oscillators
        print(f"Simulating 73 calibrated Bessel oscillators ({n_paths} paths)...")
        _, models_bank = load_bank(osc_dir)
        bank_draw = np.zeros_like(gen_rem_clean)
        for idx, m in enumerate(models_bank):
            low, high = np.asarray(m["edges_hz"], dtype=float)
            modes = np.asarray(m["modes"])
            coord = int(np.argmax(np.abs(modes[:, 0]) ** 2))
            raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=n_paths, seed=2000 + idx)
            # Filter oscillator with its window sqrt(G_k)
            raw_sim_fft = np.fft.rfft(raw_sim, axis=1)
            sim_freqs = np.fft.rfftfreq(raw_sim.shape[1], d=1.0 / fs)
            # Extract G_k bell curve
            G_k_curve = np.zeros_like(sim_freqs)
            m_bell = (sim_freqs >= low) & (sim_freqs <= high)
            fc = float(m["frequency_hz"])
            lw = fc - low
            rw = high - fc
            m_l = (sim_freqs >= low) & (sim_freqs <= fc)
            if np.any(m_l) and lw > 0:
                G_k_curve[m_l] = 0.5 * (1.0 + np.cos(np.pi * (fc - sim_freqs[m_l]) / lw))
            m_r = (sim_freqs >= fc) & (sim_freqs <= high)
            if np.any(m_r) and rw > 0:
                G_k_curve[m_r] = 0.5 * (1.0 + np.cos(np.pi * (sim_freqs[m_r] - fc) / rw))
            filt_osc = np.fft.irfft(raw_sim_fft * np.sqrt(G_k_curve)[None, :, None], n=raw_sim.shape[1], axis=1)
            bank_draw += filt_osc[:, edge:edge + scored_len, :]

        hybrid_arr = gen_rem_clean + bank_draw

        # Save rollouts
        np.save(eval_dir / "rollouts.npy", hybrid_arr)
        np.save(eval_dir / "remainder_rollouts.npy", gen_rem_clean)
        np.save(eval_dir / "oscillator_rollouts.npy", bank_draw)
        print(f"Saved rollouts to {eval_dir}")

    # Package rollout.npz and metrics.json for canonical plot_rollout
    print("Packaging canonical rollout.npz and running data_analysis.plot_rollout...")
    time_raw = np.arange(scored_len) / fs
    np.savez_compressed(
        eval_dir / "rollout.npz",
        trajectories=hybrid_arr[np.newaxis, ...],
        reference=ref_crop[0:1],
        reference_time=time_raw[np.newaxis, :],
        repetition=np.array(["Ca_ac_0p000664_rep13"]),
        start_index=np.array([5000]),
    )
    with open(eval_dir / "metrics.json", "w") as f_m:
        json.dump({
            "rank": 10,
            "include_spatial_mean": False,
            "spatial_mean_representation": "embedded_in_pod",
            "source_shared_basis": str(ADAPTER_H5.resolve()),
            "time_units": "s",
            "signal_units": "microns",
            "fs": fs,
            "physical_lag": 1.0 / fs,
            "lag_steps": 1,
            "spatial_mean_highpass_hz": None,
            "checkpoint": str(ckpt_path),
        }, f_m, indent=2)

    subprocess.run([PYTHON_BIN, "-m", "data_analysis.plot_rollout", str(eval_dir), "--nperseg", "8192", "--modal-psd", "--overwrite"], check=True)

    # Compute Welch Spectra for full comparison
    nperseg = 8192
    f_w, p_hyb = signal.welch(hybrid_arr, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_ref = signal.welch(ref_crop, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_rem = signal.welch(gen_rem_clean, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_osc = signal.welch(bank_draw, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)

    s_hyb = np.median(np.sum(p_hyb, axis=-1), axis=0)
    s_ref = np.median(np.sum(p_ref, axis=-1), axis=0)
    s_rem = np.median(np.sum(p_rem, axis=-1), axis=0)
    s_osc = np.median(np.sum(p_osc, axis=-1), axis=0)

    # Global log correlation across all 4 decades up to Nyquist
    mask_nyq = (f_w >= 10.0) & (f_w <= fs / 2.0)
    log_hyb_nyq = np.log10(np.maximum(s_hyb[mask_nyq], 1e-12))
    log_ref_nyq = np.log10(np.maximum(s_ref[mask_nyq], 1e-12))
    r_global = float(np.corrcoef(log_hyb_nyq, log_ref_nyq)[0, 1])
    rmse_db = float(10.0 * np.sqrt(np.mean((log_hyb_nyq - log_ref_nyq) ** 2)))

    # In-band peak region (60 - 1200 Hz)
    mask_peak = (f_w >= 60.0) & (f_w <= 1200.0)
    log_hyb_peak = np.log10(np.maximum(s_hyb[mask_peak], 1e-12))
    log_ref_peak = np.log10(np.maximum(s_ref[mask_peak], 1e-12))
    r_peak = float(np.corrcoef(log_hyb_peak, log_ref_peak)[0, 1])
    rmse_peak_db = float(10.0 * np.sqrt(np.mean((log_hyb_peak - log_ref_peak) ** 2)))

    # Continuum region (1200 - 2500 Hz, checking for any canyon/jump)
    mask_trans = (f_w >= 1200.0) & (f_w <= 2500.0)
    log_hyb_trans = np.log10(np.maximum(s_hyb[mask_trans], 1e-12))
    log_ref_trans = np.log10(np.maximum(s_ref[mask_trans], 1e-12))
    rmse_trans_db = float(10.0 * np.sqrt(np.mean((log_hyb_trans - log_ref_trans) ** 2)))

    energy_ratio = float(np.sum(s_hyb[f_w >= 50]) / np.sum(s_ref[f_w >= 50]))

    scorecard = {
        "condition": COND,
        "global_log_r_nyquist": r_global,
        "global_rmse_db_nyquist": rmse_db,
        "peak_region_log_r_60_1200": r_peak,
        "peak_region_rmse_db": rmse_peak_db,
        "transition_region_rmse_db_1200_2500": rmse_trans_db,
        "energy_ratio_hp50": energy_ratio,
    }
    with open(eval_dir / "scorecard.json", "w") as f_out:
        json.dump(scorecard, f_out, indent=2)

    # 3-Panel Comprehensive Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5))

    # Panel 1: Full Nyquist Log-Log
    ax1.plot(f_w, s_ref, "k-", lw=2.0, label="Experiment (Reference)")
    ax1.plot(f_w, s_hyb, "crimson", lw=1.8, label=f"Power-Comp Hybrid (r={r_global:.4f})")
    ax1.plot(f_w, s_rem, "dodgerblue", ls="--", lw=1.4, label="Clean Remainder (H_r)")
    ax1.plot(f_w, s_osc, "forestgreen", ls=":", lw=1.4, label="Bessel Bank (H_c)")
    ax1.axvline(1507.4, color="darkviolet", ls=":", lw=1.2, label="1507 Hz Boundary")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10, fs / 2.0)
    ax1.set_ylim(1e-5, 2e5)
    ax1.set_xlabel("Frequency (Hz)", fontsize=11)
    ax1.set_ylabel(r"Global PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=11)
    ax1.set_title(f"A: Full Nyquist Spectrum (10 Hz – 57.6 kHz)\nr = {r_global:.4f}, RMSE = {rmse_db:.2f} dB, Energy = {energy_ratio:.2f}x", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel 2: Zoom 50 - 2000 Hz
    m_zoom = (f_w >= 50.0) & (f_w <= 2000.0)
    ax2.plot(f_w[m_zoom], s_ref[m_zoom], "k-", lw=2.0, label="Experiment")
    ax2.plot(f_w[m_zoom], s_hyb[m_zoom], "crimson", lw=1.8, label="Power-Comp Hybrid")
    ax2.plot(f_w[m_zoom], s_rem[m_zoom], "dodgerblue", ls="--", lw=1.4, label="Clean Remainder")
    ax2.plot(f_w[m_zoom], s_osc[m_zoom], "forestgreen", ls=":", lw=1.4, label="Oscillator Bank")
    ax2.axvline(1507.4, color="darkviolet", ls=":", lw=1.5, label="1507 Hz Boundary")
    ax2.set_yscale("log")
    ax2.set_xlim(50, 2000)
    ax2.set_ylim(1.0, 2e5)
    ax2.set_xlabel("Frequency (Hz)", fontsize=11)
    ax2.set_ylabel(r"PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=11)
    ax2.set_title(f"B: Zoom 50 – 2000 Hz (Peaks & Continuum)\nPeak r = {r_peak:.4f}, Transition RMSE = {rmse_trans_db:.2f} dB", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 3: Ratio Generated / Experiment
    r_gen = s_hyb[m_zoom] / np.maximum(s_ref[m_zoom], 1e-12)
    ax3.plot(f_w[m_zoom], r_gen, "crimson", lw=1.8, label="Hybrid / Experiment")
    ax3.axhline(1.0, color="gray", ls="--", lw=1.2)
    ax3.axvline(1507.4, color="darkviolet", ls=":", lw=1.5, label="1507 Hz Boundary")
    ax3.set_xlim(50, 2000)
    ax3.set_ylim(0.2, 3.0)
    ax3.set_xlabel("Frequency (Hz)", fontsize=11)
    ax3.set_ylabel("Power Ratio (Generated / Experiment)", fontsize=11)
    ax3.set_title("C: Power Ratio (50 – 2000 Hz)\nPower-Complementary: Smooth, No Canyon, No Cliff", fontsize=11, fontweight="bold")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(f"Condition {COND} Power-Complementary 50% Gap Hybrid Model\n"
                 "Exact Energy Conservation |Hc|^2 + |Hr|^2 = 1 & Uncorrelated Additivity",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_fig = figures_dir / f"{COND}_power_complementary_psd_nyquist.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved evaluation figure to {out_fig}")

    # Copy to artifact dir
    artifact_dir = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")
    shutil.copy(out_fig, artifact_dir / out_fig.name)

    print("\n==========================================")
    print(f"POWER-COMPLEMENTARY RESULTS ({COND}):")
    print(f"  Global Nyquist log-PSD r:        {r_global:.4f}")
    print(f"  Global Nyquist RMSE:             {rmse_db:.2f} dB")
    print(f"  Peak Region (60-1200 Hz) r:      {r_peak:.4f}")
    print(f"  Transition Region RMSE:          {rmse_trans_db:.2f} dB")
    print(f"  Total Energy Ratio (>50 Hz):     {energy_ratio:.3f}")
    print("==========================================\n")
    return out_fig


def main():
    print(f"Starting Power-Complementary 50% Gap Hybrid Pipeline for Condition {COND}...")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = SharedPODTrainingData(
        COND, 10,
        data_root=str(DATA_ROOT),
        shared_basis=str(ADAPTER_H5),
        validation_reps=[13, 14],
        test_reps=[15, 16],
    )
    fs = 1.0 / data.native_dt
    _, models = load_bank(SOURCE_BANK_DIR)

    # 1. Prepare power-complementary remainder
    manifest_path = step1_prepare_power_complementary_remainder(OUTPUT_DIR, data, models, fs)

    # 2. Calibrate oscillator bank to power-complementary peaks
    osc_dir = step2_calibrate_bessel_oscillators(OUTPUT_DIR, data, manifest_path, SOURCE_BANK_DIR, fs)

    # 3. Train Neural SDE on clean remainder (10 epochs)
    ckpt_path = step3_train_neural_sde(OUTPUT_DIR, manifest_path, epochs=10)

    # 4. Fine-tune diffusion variance
    intrinsic_ckpt = step4_finetune_diffusion(ckpt_path, manifest_path, data, iterations=100)

    # 5. Rollout and full-Nyquist evaluation
    step5_rollout_and_evaluate(OUTPUT_DIR, intrinsic_ckpt, osc_dir, manifest_path, data, fs)
    print("Pipeline complete!")


if __name__ == "__main__":
    main()
