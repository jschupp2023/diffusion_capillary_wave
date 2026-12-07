"""Plot 50% Gap Neural SDE remainder PSD with and without filter compared to reference."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_bessel_50pct_gap"
FIGURES_DIR = MODEL_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

SCORED_LEN = 51232
START_IDX = 14401
PEAK_FREQS = [57.7, 79.5, 104.9, 131.7, 160.0, 189.6, 220.4, 252.1, 284.8, 318.4, 352.8]


def main():
    manifest_path = MODEL_DIR / "remainder_data/data/manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    edge = int(manifest["edge_samples"])
    fs = float(manifest["fs"])

    data_dir = manifest_path.parent
    all_keys = list(manifest["records"].keys())

    # Load experimental reference remainder and full signals
    ref_rem_list = [np.load(data_dir / manifest["records"][k]["files"]["remainder"]["path"])[:SCORED_LEN] for k in all_keys]
    ref_full_list = [np.load(data_dir / manifest["records"][k]["files"]["full"]["path"])[:SCORED_LEN] for k in all_keys]
    ref_rem_all = np.stack(ref_rem_list)   # (16, SCORED_LEN, 10)
    ref_full_all = np.stack(ref_full_list) # (16, SCORED_LEN, 10)

    # Generated remainder from 50% gap model
    gen_rem_raw = np.load(MODEL_DIR / "gen_rem_raw.npy")
    hyb_filt = np.load(MODEL_DIR / "ens_trajs_filt.npy")
    hyb_raw = np.load(MODEL_DIR / "ens_trajs_raw.npy")
    bank_draw = hyb_raw - gen_rem_raw
    gen_rem_filt = hyb_filt - bank_draw

    # Compute Welch Spectra
    nperseg = 8192
    f_w, p_ref_rem = signal.welch(ref_rem_all, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_ref_full = signal.welch(ref_full_all, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_gen_raw = signal.welch(gen_rem_raw, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_gen_filt = signal.welch(gen_rem_filt, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)

    p_ref_rem_mean = np.mean(p_ref_rem[:12], axis=0)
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
        ax.plot(f_w, p_ref_full_mean[:, m], color="#9e9e9e", ls=":", lw=1.2, label="Ref Full (Train Mean)" if m == 0 else None)
        ax.plot(f_w, p_ref_rem_mean[:, m], "k-", lw=1.5, label="Ref 50% Gap Remainder" if m == 0 else None)
        ax.plot(f_w, p_gen_raw_mean[:, m], color="#1976d2", ls="--", lw=1.5, label="Neural Remainder (Without Filter)" if m == 0 else None)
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

    fig.suptitle("50% Gap Neural SDE Remainder Spectrum: With vs. Without Complement Filter Compared to Reference Remainder",
                 fontsize=13, fontweight="bold")
    fig_path1 = FIGURES_DIR / "0p08_50pct_gap_remainder_psd_filtered_vs_raw_10modes.png"
    fig.savefig(fig_path1, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_remainder_psd_filtered_vs_raw_10modes.png", dpi=200)
    plt.close(fig)
    print(f"Saved 10-mode figure to {fig_path1}")

    # -------------------------------------------------------------
    # Plot 2: Zoom on Primary Resonant Modes (M1, M2, M3, M5, M6)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), layout="constrained")
    zoom_modes = [0, 1, 2, 3, 4, 5]
    zoom_titles = [
        "Mode 1 (Piston m=0, Bessel Oscillators)",
        "Mode 2 (Tilt cos m=1, Primary Resonances)",
        "Mode 3 (Tilt sin m=1, Primary Resonances)",
        "Mode 4 (Radial Curvature)",
        "Mode 5 (Saddle xy m=2)",
        "Mode 6 (Saddle x²-y² m=2)",
    ]

    for i, (ax, m, title) in enumerate(zip(axes.flatten(), zoom_modes, zoom_titles)):
        m_band = (f_w >= 50.0) & (f_w <= 1500.0)
        ax.plot(f_w[m_band], p_ref_full_mean[m_band, m], color="#9e9e9e", ls=":", lw=1.4, label="Ref Full (Original Peaks)")
        ax.plot(f_w[m_band], p_ref_rem_mean[m_band, m], "k-", lw=1.8, label="Ref 50% Gap Remainder (Untouched Valleys)")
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

    fig.suptitle("50% Gap Model: Zoom on Resonant Notches (60 – 1300 Hz)\nNotice How Remainder Retains Raw Continuum in Valleys Between Peaks",
                 fontsize=12.5, fontweight="bold")
    fig_path2 = FIGURES_DIR / "0p08_50pct_gap_remainder_notches_zoom.png"
    fig.savefig(fig_path2, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_remainder_notches_zoom.png", dpi=200)
    plt.close(fig)
    print(f"Saved zoom figure to {fig_path2}")

    # -------------------------------------------------------------
    # Plot 3: Side-by-Side Comparison: 0% Contiguous vs 50% Gap Remainder
    # -------------------------------------------------------------
    # Load 0% contiguous reference remainder for comparison
    contig_dir = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_benchmark_target"
    with open(contig_dir / "remainder_data/data/manifest.json") as f:
        man_c = json.load(f)
    k_c = list(man_c["records"].keys())[0]
    ref_rem_c = np.load(contig_dir / "remainder_data/data" / man_c["records"][k_c]["files"]["remainder"]["path"])[:SCORED_LEN]
    _, p_ref_rem_c = signal.welch(ref_rem_c, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), layout="constrained")

    # Left: Mode 1 Comparison
    m = 0
    m_band = (f_w >= 50.0) & (f_w <= 1200.0)
    ax1.plot(f_w[m_band], p_ref_full_mean[m_band, m], color="#9e9e9e", ls=":", lw=1.5, label="Ref Full (Real Surface)")
    ax1.plot(f_w[m_band], p_ref_rem_c[m_band, m], color="navy", ls="--", lw=1.5, label="0% Contiguous Remainder (Heavy Notches)")
    ax1.plot(f_w[m_band], p_ref_rem_mean[m_band, m], "k-", lw=1.8, label="50% Gap Remainder (Ref Target)")
    ax1.plot(f_w[m_band], p_gen_filt_mean[m_band, m], "crimson", lw=1.6, label="50% Gap Neural Remainder (Generated)")
    for pf in PEAK_FREQS:
        if 50 <= pf <= 1200:
            ax1.axvline(pf, color="#ff9800", alpha=0.25, ls="--", lw=1.0)
    ax1.set_yscale("log")
    ax1.set_xlim(55, 600)
    ax1.set_ylim(bottom=1e-1, top=1e5)
    ax1.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax1.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax1.set_title("Mode 1 (Piston): Inter-Peak Valleys Match Real PSD", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Right: Mode 2 Comparison
    m = 1
    ax2.plot(f_w[m_band], p_ref_full_mean[m_band, m], color="#9e9e9e", ls=":", lw=1.5, label="Ref Full (Real Surface)")
    ax2.plot(f_w[m_band], p_ref_rem_c[m_band, m], color="navy", ls="--", lw=1.5, label="0% Contiguous Remainder (Heavy Notches)")
    ax2.plot(f_w[m_band], p_ref_rem_mean[m_band, m], "k-", lw=1.8, label="50% Gap Remainder (Ref Target)")
    ax2.plot(f_w[m_band], p_gen_filt_mean[m_band, m], "crimson", lw=1.6, label="50% Gap Neural Remainder (Generated)")
    for pf in PEAK_FREQS:
        if 50 <= pf <= 1200:
            ax2.axvline(pf, color="#ff9800", alpha=0.25, ls="--", lw=1.0)
    ax2.set_yscale("log")
    ax2.set_xlim(55, 600)
    ax2.set_ylim(bottom=1e-2, top=3e4)
    ax2.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax2.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax2.set_title("Mode 2 (Tilt): Inter-Peak Valleys Match Real PSD", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.suptitle("Comparison: How the 50% Gap Restores the Physical Continuum in the Valleys", fontsize=12.5, fontweight="bold")
    fig_path3 = FIGURES_DIR / "0p08_remainder_gap_vs_contiguous_side_by_side.png"
    fig.savefig(fig_path3, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_remainder_gap_vs_contiguous_side_by_side.png", dpi=200)
    plt.close(fig)
    print(f"Saved side-by-side figure to {fig_path3}")


if __name__ == "__main__":
    main()
