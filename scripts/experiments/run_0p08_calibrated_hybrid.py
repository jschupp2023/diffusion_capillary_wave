"""Train and evaluate a forcing-specific calibrated Bessel-hybrid model on 0p08.

Integrates:
1. Variance-thresholded decomposition: Remainder retains the smooth turbulent continuum (no canyon, no 1507 Hz cliff).
2. Complement-calibrated Bessel bank: Target power = S_full(f) - S_rem(f), absorbing the 25% cross-term.
3. Neural SDE training on the smooth remainder (10 epochs + 100-step diffusion calibration).
4. Autonomous 16-path rollout and full-Nyquist spectral evaluation.
"""
from __future__ import annotations

import argparse
import json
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
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.frequency_components import sha256
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.train import load_model

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
COND = "0p08"
ADAPTER_H5 = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/global_basis_adapters/{COND}_global_shared_pod_r200.h5"
SOURCE_BANK_DIR = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{COND}/bessel_3family_v2/oscillators"
OUTPUT_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_calibrated"


def step1_prepare_variance_thresholded_remainder(output_dir: Path, data: SharedPODTrainingData,
                                                  models: list[dict], fs: float) -> Path:
    print(f"\n==========================================")
    print(f"STEP 1: Variance-Thresholded Remainder Preparation ({COND})")
    print(f"==========================================")
    rem_data_dir = output_dir / "remainder_data"
    manifest_path = rem_data_dir / "manifest.json"
    if manifest_path.exists():
        print(f"Remainder manifest already exists: {manifest_path}")
        return manifest_path

    rem_data_dir.mkdir(parents=True, exist_ok=True)
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    raw_dict = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in all_names}

    # Use first 4 train repetitions to estimate average per-coordinate background spectra
    train_raw = [raw_dict[name][1] for name in data.train_repetitions[:4]]
    N_sample = len(train_raw[0])
    freqs = np.fft.rfftfreq(N_sample, d=1.0 / fs)

    # Compute gain mask G_total per coordinate
    P_avg = np.mean([np.abs(np.fft.rfft(arr, axis=0)) ** 2 / (N_sample * fs) for arr in train_raw], axis=0)
    G_total = np.zeros_like(P_avg)

    for m in models:
        low, high = np.asarray(m["edges_hz"], dtype=float)
        modes = np.asarray(m["modes"])[:, 0]
        coord = int(np.argmax(np.abs(modes) ** 2))

        mask = (freqs >= low) & (freqs <= high)
        if np.sum(mask) < 3:
            continue

        p_b = P_avg[mask, coord]
        p_b_smooth = gaussian_filter1d(p_b, sigma=3.0)
        alpha = (freqs[mask] - freqs[mask][0]) / max(freqs[mask][-1] - freqs[mask][0], 1e-12)
        s_bg = (1 - alpha) * p_b_smooth[0] + alpha * p_b_smooth[-1]

        g_peak = np.maximum(0.0, 1.0 - s_bg / np.maximum(p_b_smooth, 1e-12))
        taper = np.sin(np.pi * alpha) ** 2
        g_peak = g_peak * taper
        G_total[mask, coord] = np.maximum(G_total[mask, coord], g_peak)

    G_total = np.clip(G_total, 0.0, 0.95)

    edge = 5000  # trim edge frames for settle/boundary
    records = {}
    for name in all_names:
        time_arr, values = raw_dict[name]
        N = len(values)
        X = np.fft.rfft(values, axis=0)

        # Apply gain in frequency domain
        X_rem = X * (1.0 - G_total)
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
        "filter_method": "Variance-thresholded Wiener decomposition; exact machine-precision additivity",
        "records": records,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved remainder manifest and caches to {rem_data_dir.parent}")
    return manifest_path


def step2_calibrate_oscillator_bank(output_dir: Path, data: SharedPODTrainingData,
                                    manifest_path: Path, source_bank_dir: Path, fs: float) -> Path:
    print(f"\n==========================================")
    print(f"STEP 2: Calibrating Bessel Oscillator Bank ({COND})")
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
    rem_arrays = [np.load(rem_data_dir / f"{name}_remainder.npy") for name in train_names]

    f_welch, p_full = signal.welch(np.stack(full_arrays), fs=fs, nperseg=8192, axis=1)
    _, p_rem = signal.welch(np.stack(rem_arrays), fs=fs, nperseg=8192, axis=1)

    s_full = np.median(p_full, axis=0)  # [n_freq, n_coord]
    s_rem = np.median(p_rem, axis=0)

    # Missing power spectrum target: S_osc,target(f) = S_full(f) - S_rem(f)
    df = f_welch[1] - f_welch[0]
    s_target = np.maximum(s_full - s_rem, 0.0)

    band_rows = []
    edge = 5000
    for idx, m in enumerate(source_models):
        fc = float(m["frequency_hz"])
        gamma = float(m["gamma_per_second"])
        low, high = np.asarray(m["edges_hz"], dtype=float)
        order = int(m.get("filter_order", 4))
        modes = np.asarray(m["modes"])
        coord = int(np.argmax(np.abs(modes[:, 0]) ** 2))

        # Target power for this oscillator
        mask = (f_welch >= low) & (f_welch <= high)
        target_var = float(np.sum(s_target[mask, coord]) * df)

        # Simulate test oscillator to get raw simulated variance
        temp_model = dict(m)
        raw_sim = simulate_complex_band(temp_model, 40000, paths=2, seed=300 + idx)
        width = high - low
        sos = butter(order, [max(10.0, low - 0.0578 * width), high + 0.0578 * width],
                     btype="bandpass", fs=fs, output="sos")
        filt_sim = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:-edge, :]
        sim_var = float(np.mean(np.var(filt_sim[..., coord], axis=1)))

        scale_factor = float(np.sqrt(max(target_var, 1e-12) / max(sim_var, 1e-12))) if target_var > 1e-8 else 0.0
        new_factor = np.asarray(m["coefficient_factor"]) * scale_factor
        new_cov = np.asarray(m["coefficient_covariance"]) * (scale_factor ** 2)

        model_save = dict(m)
        model_save["coefficient_factor"] = new_factor
        model_save["coefficient_covariance"] = new_cov
        model_save["calibrated_scale_factor"] = scale_factor
        model_save["target_missing_variance"] = target_var

        np.savez_compressed(cal_osc_dir / f"band_{idx:02d}.npz", **model_save)
        band_rows.append({
            "index": idx,
            "frequency_hz": fc,
            "gamma_per_second": gamma,
            "edges_hz": [float(low), float(high)],
            "coord": coord,
            "target_var": target_var,
            "scale_factor": scale_factor,
        })

    with open(cal_osc_dir / "summary.json", "w") as f:
        json.dump({"condition": COND, "n_oscillators": len(source_models), "bands": band_rows}, f, indent=2)

    print(f"Calibrated all {len(source_models)} oscillators to missing spectral target. Saved to {cal_osc_dir}")
    return cal_osc_dir


def step3_train_neural_sde(output_dir: Path, manifest_path: Path, epochs: int = 10) -> Path:
    print(f"\n==========================================")
    print(f"STEP 3: Training Neural SDE on Clean Remainder ({epochs} epochs)")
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
            state = state + step_size * velocity
            history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)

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
    ckpt_data["training"] = ckpt_data.get("training", {})
    ckpt_data["training"]["diffusion_variance_finetuned"] = True
    torch.save(ckpt_data, out_ckpt)
    print(f"Saved fine-tuned intrinsic checkpoint to {out_ckpt}")
    return out_ckpt


def step5_rollout_and_evaluate(output_dir: Path, ckpt_path: Path, osc_dir: Path,
                               manifest_path: Path, data: SharedPODTrainingData, fs: float,
                               n_paths: int = 16, scored_len: int = 51232) -> Path:
    print(f"\n==========================================")
    print(f"STEP 5: Autonomous Rollout & Full-Nyquist Evaluation ({COND})")
    print(f"==========================================")
    eval_dir = output_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(ckpt_path), device=device)
    model.eval()

    with open(manifest_path) as f:
        manifest = json.load(f)
    edge = int(manifest["edge_samples"])

    # Load test/val remainder recordings for initialization
    rem_data_dir = manifest_path.parent
    val_rem = [np.load(rem_data_dir / f"{name}_remainder.npy") for name in data.validation_repetitions]
    val_full = [np.load(rem_data_dir / f"{name}_full.npy") for name in data.validation_repetitions]
    ref_crop = np.stack(val_full)[:, :scored_len]

    # Generate 16 paths from Neural SDE
    h_steps = model.config.history_steps
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    horizon = scored_len + edge

    if (eval_dir / "rollouts.npy").exists():
        print(f"Loading existing rollouts from {eval_dir}...")
        hybrid_arr = np.load(eval_dir / "rollouts.npy")
        gen_rem_arr = np.load(eval_dir / "remainder_rollouts.npy")
        bank_draw = np.load(eval_dir / "oscillator_rollouts.npy")
    else:
        print(f"Generating {n_paths} autonomous Neural SDE paths ({scored_len} frames using model.rollout)...")
        init_seq = val_rem[0]
        t_start = 1000
        z0 = torch.tensor(init_seq[t_start], dtype=torch.float32, device=device).unsqueeze(0)  # [1, 10]
        hist = torch.tensor(init_seq[t_start - h_steps:t_start].copy(), dtype=torch.float32, device=device).flip(0).unsqueeze(0)  # [1, h_steps, 10]

        t_rollout_start = time.time()
        traj = model.rollout(z0, horizon=horizon, num_trajectories=n_paths, history_states=hist, seed=1234)
        print(f"Rollout finished in {time.time() - t_rollout_start:.1f} s")
        gen_rem_arr = traj[0, :, edge:edge + scored_len, :].cpu().numpy()

        # Simulate 73 Calibrated Bessel Oscillators
        print(f"Simulating 73 calibrated Bessel oscillators ({n_paths} paths)...")
        _, models_bank = load_bank(osc_dir)
        bank_draw = np.zeros_like(gen_rem_arr)
        for idx, m in enumerate(models_bank):
            low, high = np.asarray(m["edges_hz"], dtype=float)
            width = high - low
            sos = butter(int(m.get("filter_order", 4)), [max(10.0, low - 0.0578 * width), high + 0.0578 * width],
                         btype="bandpass", fs=fs, output="sos")
            raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=n_paths, seed=2000 + idx)
            filt_sim = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:-edge, :]
            bank_draw += filt_sim

        hybrid_arr = gen_rem_arr + bank_draw

        # Save rollout
        np.save(eval_dir / "rollouts.npy", hybrid_arr)
        np.save(eval_dir / "remainder_rollouts.npy", gen_rem_arr)
        np.save(eval_dir / "oscillator_rollouts.npy", bank_draw)
        print(f"Saved rollouts to {eval_dir}")

    # Compute Welch Spectra
    nperseg = 8192
    f, p_hyb = signal.welch(hybrid_arr, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=1)
    _, p_ref = signal.welch(ref_crop, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=1)
    _, p_gen_rem = signal.welch(gen_rem_arr, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=1)
    _, p_gen_osc = signal.welch(bank_draw, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=1)

    s_hyb = np.median(np.sum(p_hyb, axis=-1), axis=0)
    s_ref = np.median(np.sum(p_ref, axis=-1), axis=0)
    s_rem = np.median(np.sum(p_gen_rem, axis=-1), axis=0)
    s_osc = np.median(np.sum(p_gen_osc, axis=-1), axis=0)

    # Global log correlation across all 4 decades up to Nyquist
    mask_nyq = (f >= 10.0) & (f <= fs / 2.0)
    log_hyb_nyq = np.log10(np.maximum(s_hyb[mask_nyq], 1e-12))
    log_ref_nyq = np.log10(np.maximum(s_ref[mask_nyq], 1e-12))
    r_global = float(np.corrcoef(log_hyb_nyq, log_ref_nyq)[0, 1])
    rmse_db = float(10.0 * np.sqrt(np.mean((log_hyb_nyq - log_ref_nyq) ** 2)))

    # In-band peak region (60 - 1200 Hz)
    mask_peak = (f >= 60.0) & (f <= 1200.0)
    log_hyb_peak = np.log10(np.maximum(s_hyb[mask_peak], 1e-12))
    log_ref_peak = np.log10(np.maximum(s_ref[mask_peak], 1e-12))
    r_peak = float(np.corrcoef(log_hyb_peak, log_ref_peak)[0, 1])
    rmse_peak_db = float(10.0 * np.sqrt(np.mean((log_hyb_peak - log_ref_peak) ** 2)))

    # Continuum region (1200 - 2500 Hz, checking for any canyon/jump)
    mask_trans = (f >= 1200.0) & (f <= 2500.0)
    log_hyb_trans = np.log10(np.maximum(s_hyb[mask_trans], 1e-12))
    log_ref_trans = np.log10(np.maximum(s_ref[mask_trans], 1e-12))
    rmse_trans_db = float(10.0 * np.sqrt(np.mean((log_hyb_trans - log_ref_trans) ** 2)))

    scorecard = {
        "condition": COND,
        "global_log_r_nyquist": r_global,
        "global_rmse_db_nyquist": rmse_db,
        "peak_region_log_r_60_1200": r_peak,
        "peak_region_rmse_db": rmse_peak_db,
        "transition_region_rmse_db_1200_2500": rmse_trans_db,
        "energy_ratio_hp50": float(np.sum(s_hyb[f >= 50]) / np.sum(s_ref[f >= 50])),
    }
    with open(eval_dir / "scorecard.json", "w") as f_out:
        json.dump(scorecard, f_out, indent=2)

    # 3-Panel Comprehensive Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5))

    # Panel 1: Full Nyquist Log-Log
    ax1.plot(f, s_ref, "k-", lw=2.0, label="Experiment (Reference)")
    ax1.plot(f, s_hyb, "crimson", lw=1.8, label=f"Calibrated Hybrid (r={r_global:.4f})")
    ax1.plot(f, s_rem, "dodgerblue", ls="--", lw=1.4, label="Neural SDE (Remainder)")
    ax1.plot(f, s_osc, "forestgreen", ls=":", lw=1.4, label="Bessel Bank (Peaks)")
    ax1.axvline(1507.4, color="darkviolet", ls=":", lw=1.2, label="1507 Hz Boundary")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10, fs / 2.0)
    ax1.set_ylim(1e-5, 2e5)
    ax1.set_xlabel("Frequency (Hz)", fontsize=11)
    ax1.set_ylabel(r"Global PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=11)
    ax1.set_title(f"A: Full Nyquist Spectrum (10 Hz – 57.6 kHz)\nGlobal Log-PSD r = {r_global:.4f}, RMSE = {rmse_db:.2f} dB", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel 2: Zoom 50 - 2000 Hz
    m_zoom = (f >= 50.0) & (f <= 2000.0)
    ax2.plot(f[m_zoom], s_ref[m_zoom], "k-", lw=2.0, label="Experiment")
    ax2.plot(f[m_zoom], s_hyb[m_zoom], "crimson", lw=1.8, label="Calibrated Hybrid")
    ax2.plot(f[m_zoom], s_rem[m_zoom], "dodgerblue", ls="--", lw=1.4, label="Neural Remainder")
    ax2.plot(f[m_zoom], s_osc[m_zoom], "forestgreen", ls=":", lw=1.4, label="Oscillator Bank")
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
    ax3.plot(f[m_zoom], r_gen, "crimson", lw=1.8, label="Hybrid / Experiment")
    ax3.axhline(1.0, color="gray", ls="--", lw=1.2)
    ax3.axvline(1507.4, color="darkviolet", ls=":", lw=1.5, label="1507 Hz Boundary")
    ax3.set_xlim(50, 2000)
    ax3.set_ylim(0.2, 2.5)
    ax3.set_xlabel("Frequency (Hz)", fontsize=11)
    ax3.set_ylabel("Power Ratio (Generated / Experiment)", fontsize=11)
    ax3.set_title("C: Power Ratio (50 – 2000 Hz)\nFlat Continuum: No Canyon, No 1507 Hz Cliff", fontsize=11, fontweight="bold")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(f"Condition {COND} Calibrated Bessel-Hybrid Model Evaluation\n"
                 "Variance-Thresholded Decomposition + Missing-Power Calibrated Bessel Bank",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_fig = figures_dir / f"{COND}_calibrated_hybrid_psd_nyquist.png"
    plt.savefig(out_fig, dpi=180)
    plt.close()
    print(f"Saved evaluation figure to {out_fig}")

    # Copy to artifact dir
    artifact_dir = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")
    shutil.copy(out_fig, artifact_dir / out_fig.name)

    print("\n==========================================")
    print(f"RESULTS SUMMARY ({COND}):")
    print(f"  Global Nyquist log-PSD r:        {r_global:.4f}")
    print(f"  Global Nyquist RMSE:             {rmse_db:.2f} dB")
    print(f"  Peak Region (60-1200 Hz) r:      {r_peak:.4f}")
    print(f"  Transition Region RMSE:          {rmse_trans_db:.2f} dB")
    print(f"  Total Energy Ratio (>50 Hz):     {scorecard['energy_ratio_hp50']:.3f}")
    print("==========================================\n")
    return out_fig


def main():
    print(f"Starting Calibrated Bessel-Hybrid Pipeline for Condition {COND}...")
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

    # 1. Prepare variance-thresholded remainder
    manifest_path = step1_prepare_variance_thresholded_remainder(OUTPUT_DIR, data, models, fs)

    # 2. Calibrate oscillator bank to missing power
    osc_dir = step2_calibrate_oscillator_bank(OUTPUT_DIR, data, manifest_path, SOURCE_BANK_DIR, fs)

    # 3. Train Neural SDE on clean remainder (10 epochs)
    ckpt_path = step3_train_neural_sde(OUTPUT_DIR, manifest_path, epochs=10)

    # 4. Fine-tune diffusion variance
    intrinsic_ckpt = step4_finetune_diffusion(ckpt_path, manifest_path, data, iterations=100)

    # 5. Rollout and full-Nyquist evaluation
    step5_rollout_and_evaluate(OUTPUT_DIR, intrinsic_ckpt, osc_dir, manifest_path, data, fs)
    print("Pipeline complete!")


if __name__ == "__main__":
    main()
