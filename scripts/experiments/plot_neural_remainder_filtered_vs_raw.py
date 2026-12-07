"""Plot Neural SDE remainder PSD with and without filter compared to experimental reference."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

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

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess_remainder import bank_filters, load_bank, remainder_filter
from modelling.neural_sde.train import load_model

MODEL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_benchmark_target"
FIGURES_DIR = MODEL_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"

SCORED_LEN = 51232
START_IDX = 14384
COND = "0p08"
PEAK_FREQS = [80.9, 137.1, 207.4, 277.7, 365.6, 457.0, 552.0, 646.9, 752.3, 861.3, 977.3]


def main():
    osc_dir = MODEL_DIR / "oscillators"
    manifest_path = MODEL_DIR / "remainder_data/data/manifest.json"
    intrinsic_pt = MODEL_DIR / "checkpoint/best_intrinsic.pt"

    with open(manifest_path) as f:
        manifest = json.load(f)
    edge = max(int(manifest["edge_samples"]), START_IDX)
    fs = float(manifest["fs"])
    horizon = SCORED_LEN + 2 * edge
    n_paths = 16

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading intrinsic model from {intrinsic_pt} on {device}...")
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()

    data_dir = manifest_path.parent
    train_keys = [
        next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))
        for r in range(1, 13)
    ]
    all_keys = list(manifest["records"].keys())

    # Load experimental reference remainder and full signals
    ref_rem_list = [np.load(data_dir / manifest["records"][k]["files"]["remainder"]["path"])[edge:edge + SCORED_LEN] for k in all_keys]
    ref_full_list = [np.load(data_dir / manifest["records"][k]["files"]["full"]["path"])[edge:edge + SCORED_LEN] for k in all_keys]
    ref_rem_all = np.stack(ref_rem_list)   # (16, SCORED_LEN, 10)
    ref_full_all = np.stack(ref_full_list) # (16, SCORED_LEN, 10)

    # 1. Roll out Neural SDE Remainder
    h_steps = model.config.history_steps
    z0_list, hist_list = [], []
    for p in range(n_paths):
        key = train_keys[p % len(train_keys)]
        seq = np.load(data_dir / manifest["records"][key]["files"]["remainder"]["path"])
        ts = edge + (p // len(train_keys)) * 1000
        z0_list.append(torch.tensor(seq[ts], dtype=torch.float32, device=device))
        hist_list.append(torch.tensor(seq[ts - h_steps:ts].copy(), dtype=torch.float32, device=device).flip(0))

    z0 = torch.stack(z0_list)
    hist = torch.stack(hist_list)

    print(f"Generating {n_paths}-path Neural SDE rollout ({horizon} frames on {device})...")
    t0 = time.time()
    traj = model.rollout(z0, horizon=horizon, num_trajectories=1, history_states=hist, seed=101)
    gen_traj_np = traj[:, 0, :, :].detach().cpu().numpy()  # (16, horizon, 10)
    print(f"SDE rollout finished in {time.time() - t0:.1f} s")

    # Raw generated remainder (without filter)
    gen_rem_raw = gen_traj_np[:, edge:edge + SCORED_LEN, :]

    # 2. Filtered generated remainder (with remainder_filter)
    print("Applying local-excess complement filter to generated remainder...")
    t_filt = time.time()
    _, models_bank = load_bank(osc_dir)
    filters = bank_filters(models_bank, fs)
    gen_rem_filt = remainder_filter(gen_traj_np, models_bank, filters, edge)
    print(f"Filtering finished in {time.time() - t_filt:.1f} s")

    # 3. Compute Welch Spectra
    nperseg = 8192
    f_w, p_ref_rem = signal.welch(ref_rem_all, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_ref_full = signal.welch(ref_full_all, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_gen_raw = signal.welch(gen_rem_raw, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_gen_filt = signal.welch(gen_rem_filt, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)

    p_ref_rem_med = np.median(p_ref_rem, axis=0)
    p_ref_rem_mean = np.mean(p_ref_rem[:12], axis=0)
    p_ref_full_med = np.median(p_ref_full, axis=0)
    p_ref_full_mean = np.mean(p_ref_full[:12], axis=0)

    p_gen_raw_mean = np.mean(p_gen_raw, axis=0)
    p_gen_filt_mean = np.mean(p_gen_filt, axis=0)

    # -------------------------------------------------------------
    # Plot 1: 10-Mode Detailed Comparison (2x5 Grid)
    # -------------------------------------------------------------
    titles = [
        "Mode 1 (Piston m=0)", "Mode 2 (Tilt cos m=1)", "Mode 3 (Tilt sin m=1)",
        "Mode 4 (Curvature)", "Mode 5 (Saddle xy m=2)", "Mode 6 (Saddle x²-y² m=2)",
        "Mode 7 (Higher m=3)", "Mode 8 (Higher m=3)", "Mode 9 (Higher radial)", "Mode 10 (Continuum)",
    ]

    fig, axes = plt.subplots(2, 5, figsize=(22, 9), sharex=True, layout="constrained")
    for m in range(10):
        ax = axes.flatten()[m]
        # Reference full signal (gray dashed, to see where the original peaks were)
        ax.plot(f_w, p_ref_full_mean[:, m], color="#9e9e9e", ls=":", lw=1.2, label="Ref Full (Train Mean)" if m == 0 else None)
        # Reference remainder (black solid, with physical notches)
        ax.plot(f_w, p_ref_rem_mean[:, m], "k-", lw=1.5, label="Ref Remainder (Train Mean)" if m == 0 else None)
        # Neural SDE Remainder WITHOUT filter (blue dashed)
        ax.plot(f_w, p_gen_raw_mean[:, m], color="#1976d2", ls="--", lw=1.5, label="Neural Remainder (Without Filter)" if m == 0 else None)
        # Neural SDE Remainder WITH filter (crimson solid)
        ax.plot(f_w, p_gen_filt_mean[:, m], color="#d32f2f", ls="-", lw=1.5, label="Neural Remainder (With Filter)" if m == 0 else None)

        if m < 6:
            for pf in PEAK_FREQS:
                if 50 <= pf <= 1200:
                    ax.axvline(pf, color="#ff9800", alpha=0.2, ls=":", lw=0.9)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1600)
        ax.set_ylim(bottom=1e-3, top=2e5 if m == 0 else (5e4 if m < 3 else 1e3))
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(titles[m], fontsize=10, fontweight="bold")
        if m == 0:
            ax.legend(fontsize=7.5, loc="lower left", frameon=True)
        if m >= 5:
            ax.set_xlabel("Frequency [Hz]", fontsize=9)
        if m % 5 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=9)

    fig.suptitle("Neural SDE Remainder Spectrum: With vs. Without Complement Filter Compared to Reference Remainder",
                 fontsize=13, fontweight="bold")
    fig_path1 = FIGURES_DIR / "0p08_neural_remainder_psd_filtered_vs_raw_10modes.png"
    fig.savefig(fig_path1, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_neural_remainder_psd_filtered_vs_raw_10modes.png", dpi=200)
    plt.close(fig)
    print(f"Saved 10-mode remainder PSD figure to {fig_path1}")

    # -------------------------------------------------------------
    # Plot 2: Zoom on Primary Resonant Modes (M1, M2, M3, M5, M6)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    zoom_modes = [0, 1, 2, 3, 4, 5]
    zoom_titles = [
        "Mode 1 (Piston m=0, 73 Bessel Oscillators)",
        "Mode 2 (Tilt cos m=1, Primary Resonances)",
        "Mode 3 (Tilt sin m=1, Primary Resonances)",
        "Mode 4 (Radial Curvature)",
        "Mode 5 (Saddle xy m=2)",
        "Mode 6 (Saddle x²-y² m=2)",
    ]

    for i, (ax, m, title) in enumerate(zip(axes.flatten(), zoom_modes, zoom_titles)):
        m_band = (f_w >= 50.0) & (f_w <= 1500.0)
        ax.plot(f_w[m_band], p_ref_full_mean[m_band, m], color="#9e9e9e", ls=":", lw=1.4, label="Ref Full (Original Peaks)")
        ax.plot(f_w[m_band], p_ref_rem_mean[m_band, m], "k-", lw=1.8, label="Ref Remainder (Notches)")
        ax.plot(f_w[m_band], p_gen_raw_mean[m_band, m], color="#1976d2", ls="--", lw=1.6, label="Neural Remainder (Without Filter)")
        ax.plot(f_w[m_band], p_gen_filt_mean[m_band, m], color="#d32f2f", ls="-", lw=1.6, label="Neural Remainder (With Filter)")

        for pf in PEAK_FREQS:
            if 50 <= pf <= 1200:
                ax.axvline(pf, color="#ff9800", alpha=0.3, ls="--", lw=1.0)

        ax.set_yscale("log")
        ax.set_xlim(60, 1300)
        ax.set_ylim(bottom=max(1e-2, np.min(p_ref_rem_mean[m_band, m]) * 0.3),
                    top=np.max(p_ref_full_mean[m_band, m]) * 2.0)
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Frequency [Hz]", fontsize=9.5)
        ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=9.5)
        if i == 0:
            ax.legend(fontsize=8, loc="lower left", frameon=True)

    fig.suptitle("Zoom on Resonant Notches (60 – 1300 Hz): What Neural SDE Learns vs. Filtered Reconstruction",
                 fontsize=12.5, fontweight="bold")
    fig_path2 = FIGURES_DIR / "0p08_neural_remainder_notches_zoom.png"
    fig.savefig(fig_path2, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_neural_remainder_notches_zoom.png", dpi=200)
    plt.close(fig)
    print(f"Saved notches zoom figure to {fig_path2}")

    # -------------------------------------------------------------
    # Plot 3: Total Power Spectrum (Sum over all 10 modes)
    # -------------------------------------------------------------
    s_ref_full = np.mean(np.sum(p_ref_full[:12], axis=-1), axis=0)
    s_ref_rem = np.mean(np.sum(p_ref_rem[:12], axis=-1), axis=0)
    s_gen_raw = np.mean(np.sum(p_gen_raw, axis=-1), axis=0)
    s_gen_filt = np.mean(np.sum(p_gen_filt, axis=-1), axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), layout="constrained")

    # Panel 1: Full Nyquist
    ax1.plot(f_w, s_ref_full, color="#9e9e9e", ls=":", lw=1.5, label="Ref Full (Original Spectrum)")
    ax1.plot(f_w, s_ref_rem, "k-", lw=1.8, label="Ref Remainder (Notches)")
    ax1.plot(f_w, s_gen_raw, color="#1976d2", ls="--", lw=1.6, label="Neural Remainder (Without Filter)")
    ax1.plot(f_w, s_gen_filt, color="#d32f2f", ls="-", lw=1.6, label="Neural Remainder (With Filter)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10, fs / 2.0)
    ax1.set_ylim(1e-6, 3e5)
    ax1.set_xlabel("Frequency [Hz]", fontsize=10)
    ax1.set_ylabel(r"Total Power Spectrum [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10)
    ax1.set_title("Full Nyquist Spectrum (10 Hz – 57.6 kHz)", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel 2: Zoom 50 - 1500 Hz
    m_z = (f_w >= 50.0) & (f_w <= 1500.0)
    ax2.plot(f_w[m_z], s_ref_full[m_z], color="#9e9e9e", ls=":", lw=1.5, label="Ref Full")
    ax2.plot(f_w[m_z], s_ref_rem[m_z], "k-", lw=1.8, label="Ref Remainder")
    ax2.plot(f_w[m_z], s_gen_raw[m_z], color="#1976d2", ls="--", lw=1.6, label="Neural Remainder (Without Filter)")
    ax2.plot(f_w[m_z], s_gen_filt[m_z], color="#d32f2f", ls="-", lw=1.6, label="Neural Remainder (With Filter)")
    for pf in PEAK_FREQS:
        if 50 <= pf <= 1200:
            ax2.axvline(pf, color="#ff9800", alpha=0.25, ls="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50, 1500)
    ax2.set_ylim(1.0, 3e5)
    ax2.set_xlabel("Frequency [Hz]", fontsize=10)
    ax2.set_ylabel(r"Total Power Spectrum [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10)
    ax2.set_title("Resonant Band Zoom (50 – 1500 Hz)", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Total Coordinate Power Spectrum: Comparison of Remainder Filtering", fontsize=12, fontweight="bold")
    fig_path3 = FIGURES_DIR / "0p08_neural_remainder_total_spectrum.png"
    fig.savefig(fig_path3, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_neural_remainder_total_spectrum.png", dpi=200)
    plt.close(fig)
    print(f"Saved total spectrum figure to {fig_path3}")


if __name__ == "__main__":
    main()
