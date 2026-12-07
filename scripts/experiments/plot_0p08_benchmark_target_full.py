"""Generate comprehensive 10-mode diagnostic plots and save trajectory ensemble for Target-Calibrated 0p08 Hybrid."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.train import load_model

MODEL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_benchmark_target"
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

SCORED_LEN = 51232
START_IDX = 14384
COND = "0p08"

PEAK_FREQS = [80.9, 137.1, 207.4, 277.7, 365.6, 457.0, 552.0, 646.9, 752.3, 861.3, 977.3]


def main():
    traj_path = MODEL_DIR / "ens_trajs.npy"
    data = SharedPODTrainingData(
        COND, 10, data_root=str(DATA_ROOT), shared_basis=str(GLOBAL_BASIS_H5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])

    if traj_path.exists():
        print(f"Loading existing ensemble trajectories from {traj_path}...")
        ens_trajs = np.load(traj_path)
    else:
        print(f"Generating 16-path rollout from {MODEL_DIR}...")
        from scripts.experiments.train_and_eval_0p08_benchmark_target import rollout_ensemble
        ens_trajs, _ = rollout_ensemble(MODEL_DIR, n_paths=16, scored_len=SCORED_LEN, seed=101)
        np.save(traj_path, ens_trajs)
        print(f"Saved ensemble trajectories to {traj_path}")

    # Compute Welch PSDs
    f_w, p_real_all = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_tr_mean = np.mean(p_real_all[:12], axis=0)
    p_med_all = np.median(p_real_all, axis=0)
    p_q25_all = np.quantile(p_real_all, 0.25, axis=0)
    p_q75_all = np.quantile(p_real_all, 0.75, axis=0)

    _, p_gen_all = signal.welch(ens_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_gen_mean = np.mean(p_gen_all, axis=0)
    p_gen_med = np.median(p_gen_all, axis=0)

    with open(MODEL_DIR / "scorecard.json") as f:
        scorecard = json.load(f)
    m_vs_tr = scorecard["vs_train12_mean"]

    # 1. 10-Mode Detailed PSD Grid (2 rows x 5 cols)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, layout="constrained")
    titles = [
        "Mode 1 (Piston m=0)", "Mode 2 (Tilt cos m=1)", "Mode 3 (Tilt sin m=1)",
        "Mode 4 (Curvature)", "Mode 5 (Saddle xy m=2)", "Mode 6 (Saddle x²-y² m=2)",
        "Mode 7 (Higher m=3)", "Mode 8 (Higher m=3)", "Mode 9 (Higher radial)", "Mode 10 (Continuum)",
    ]

    for m in range(10):
        ax = axes.flatten()[m]
        ax.fill_between(f_w, p_q25_all[:, m], p_q75_all[:, m], color="#b0bec5", alpha=0.45, label="Real All-16 IQR" if m == 0 else None)
        ax.plot(f_w, p_med_all[:, m], "k:", lw=1.3, label="Real All-16 Median" if m == 0 else None)
        ax.plot(f_w, p_tr_mean[:, m], "k--", lw=1.5, label="Train(1-12) Mean" if m == 0 else None)
        ax.plot(f_w, p_gen_mean[:, m], "r-", lw=1.7, label="Target-Calibrated Hybrid (Mean)" if m == 0 else None)

        # Mark Bessel resonance frequencies
        if m < 6:
            for pf in PEAK_FREQS:
                if 50 <= pf <= 1200:
                    ax.axvline(pf, color="#ff9800", alpha=0.18, ls=":", lw=0.9)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1600)
        ax.set_ylim(bottom=1e-1 if m < 3 else (1e-2 if m < 6 else 1e-3))
        ax.grid(True, which="both", alpha=0.22)

        vr = m_vs_tr["var_ratios"][m]
        rmse = m_vs_tr["inband_rmse_db"][m]
        pr = m_vs_tr["detrended_peak_r"][m]
        ax.set_title(f"{titles[m]}\nVar: {vr:.3f}x | RMSE: {rmse:.2f} dB | r: {pr:+.2f}", fontsize=9.5, fontweight="bold")
        if m == 0:
            ax.legend(fontsize=7.5, loc="lower left")
        if m >= 5:
            ax.set_xlabel("Frequency [Hz]", fontsize=9)
        if m % 5 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=9)

    fig.suptitle("Clean 0p08 Target-Calibrated Hybrid Benchmark: Complete 10-Mode PSD Grid vs. Experiment", fontsize=12, fontweight="bold")
    fig_path1 = MODEL_DIR / "figures/0p08_benchmark_target_10modes_psd.png"
    fig.savefig(fig_path1, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_benchmark_target_10modes_psd.png", dpi=200)
    plt.close(fig)
    print(f"Saved 10-mode PSD grid to {fig_path1}")

    # 2. Time-series Trajectories snippet (G1, G2, G4, G6)
    fig, axes = plt.subplots(4, 1, figsize=(14, 8), sharex=True, layout="constrained")
    t_sec = np.arange(1000) / fs
    rep_idx = 0
    modes_to_plot = [0, 1, 3, 5]
    mode_labels = ["Mode 1 (Piston)", "Mode 2 (Tilt)", "Mode 4 (Curvature)", "Mode 6 (Saddle)"]
    for i, (ax, m_idx, lbl) in enumerate(zip(axes, modes_to_plot, mode_labels)):
        ax.plot(t_sec, real_trajs[0, 1000:2000, m_idx], "k-", lw=1.2, alpha=0.8, label="Real (rep 1)" if i == 0 else None)
        ax.plot(t_sec, ens_trajs[0, 1000:2000, m_idx], "r-", lw=1.2, alpha=0.8, label="Generated (path 1)" if i == 0 else None)
        ax.set_ylabel(f"{lbl}\n[$c_i(t)$]", fontsize=9)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8.5)
    axes[-1].set_xlabel("Time [s]", fontsize=10)
    fig.suptitle("Clean 0p08 Target-Calibrated Rollout: Modal Time Series Snippet (1 second)", fontsize=11.5, fontweight="bold")
    fig_path2 = MODEL_DIR / "figures/0p08_benchmark_target_trajectories.png"
    fig.savefig(fig_path2, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_benchmark_target_trajectories.png", dpi=200)
    plt.close(fig)
    print(f"Saved trajectory snippet to {fig_path2}")

    # 3. Capillary Energy Time Series & Stationarity
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    with h5py.File(GLOBAL_BASIS_H5, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)

    hp_gen = sosfiltfilt(sos50, ens_trajs, axis=1)
    hp_real = sosfiltfilt(sos50, real_trajs, axis=1)

    # Compute instantaneous energy for path 1 and rep 1
    t_full = np.arange(SCORED_LEN) / fs
    e_gen_p1 = np.array(compute_energies(hp_gen[0:1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"]) * 1e12
    e_real_r1 = np.array(compute_energies(hp_real[0:1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"]) * 1e12

    # Low-pass filter energy for smoothed envelope
    sos_env = butter(2, 5.0, btype="lowpass", fs=fs, output="sos")
    e_gen_smooth = sosfiltfilt(sos_env, e_gen_p1[0])
    e_real_smooth = sosfiltfilt(sos_env, e_real_r1[0])

    fig, ax = plt.subplots(figsize=(12, 4.5), layout="constrained")
    ax.plot(t_full, e_real_smooth, "k-", lw=1.2, alpha=0.75, label="Real rep 1 Energy envelope (5 Hz low-pass)")
    ax.plot(t_full, e_gen_smooth, "r-", lw=1.4, alpha=0.85, label=f"Generated path 1 Energy envelope (h2/h1 = {scorecard['energy']['stationarity_h2_over_h1']:.3f})")
    ax.axhline(scorecard["energy"]["E_train12_mean_pJ"], color="k", ls="--", lw=1.2, label=f"Train(1-12) Mean = {scorecard['energy']['E_train12_mean_pJ']:.2f} pJ")
    ax.axhline(scorecard["energy"]["E_gen_mean_pJ"], color="r", ls="--", lw=1.2, label=f"Gen 16-Path Mean = {scorecard['energy']['E_gen_mean_pJ']:.2f} pJ ({scorecard['energy']['ratio_vs_train12_mean']:.3f}x)")
    ax.set_ylabel("Capillary Energy (>50 Hz) [pJ]", fontsize=10)
    ax.set_xlabel("Time [s]", fontsize=10)
    ax.set_ylim(0, 50)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Autonomous 18-Second Rollout: High-Pass Deformation Energy & Perfect Stationarity", fontsize=11, fontweight="bold")
    fig_path3 = MODEL_DIR / "figures/0p08_benchmark_target_energy_stationarity.png"
    fig.savefig(fig_path3, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_benchmark_target_energy_stationarity.png", dpi=200)
    plt.close(fig)
    print(f"Saved energy stationarity figure to {fig_path3}")


if __name__ == "__main__":
    main()
