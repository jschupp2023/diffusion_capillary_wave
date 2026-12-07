#!/usr/bin/env python3
"""Detailed modal median PSDs, peak ladders, and rollout statistics for condition 0p08."""

import matplotlib
matplotlib.use("Agg")
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_calibrated/eval"
OUT_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_calibrated/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

def main():
    # Load canonical modal PSD data
    psd_npz = np.load(EVAL_DIR / "modal_psd/psd.npz")
    freqs = psd_npz["frequency_hz"]
    modes = psd_npz["modes"]
    gen_psd = psd_npz["generated_psd"][:, 0, :, :] # [10, 16, 4097]
    ref_psd = psd_npz["reference_psd"][:, 0, :]   # [10, 4097]

    with open(EVAL_DIR / "modal_psd/summary.json") as f:
        modal_psd_sum = json.load(f)
    with open(EVAL_DIR / "modal/summary.json") as f:
        modal_sum = json.load(f)

    # Load remainder rollout to show remainder contribution per mode
    rem_rollout = np.load(EVAL_DIR / "remainder_rollouts.npy") # [16, scored_len, 10]
    from scipy import signal
    fs = 115200.0
    nperseg = 8192
    f_rem, p_rem = signal.welch(rem_rollout, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1) # [16, 4097, 10]
    rem_psd_med = np.median(p_rem, axis=0).T # [10, 4097]

    # -------------------------------------------------------------
    # Figure 1: Full Nyquist Modal Median PSD Grid (2x5)
    # -------------------------------------------------------------
    fig1, axes1 = plt.subplots(2, 5, figsize=(20, 8), sharex=True, sharey=True)
    pos_mask = (freqs >= 10.0) & (freqs <= fs / 2.0)
    f_pos = freqs[pos_mask]

    for m_idx in range(10):
        ax = axes1.flat[m_idx]
        mode = m_idx + 1
        ref_trace = np.maximum(ref_psd[m_idx, pos_mask], 1e-12)
        gen_ens = np.maximum(gen_psd[m_idx][:, pos_mask], 1e-12) # [16, n_f]
        gen_med = np.median(gen_ens, axis=0)
        gen_lo = np.percentile(gen_ens, 10, axis=0)
        gen_hi = np.percentile(gen_ens, 90, axis=0)
        rem_trace = np.maximum(rem_psd_med[m_idx, pos_mask], 1e-12)

        pow_ratio = modal_psd_sum["modes"][m_idx]["generated_over_reference_power"]
        dec_err = modal_psd_sum["modes"][m_idx]["band_power_comparison"]["mean_absolute_log10_band_power_error_decades"]
        var_ratio = modal_sum["untrimmed"]["modes"][m_idx]["variance_ratio"]

        ax.loglog(f_pos, ref_trace, color="black", lw=1.6, label="Experiment" if m_idx == 0 else None)
        ax.loglog(f_pos, gen_med, color="crimson", lw=1.4, label="Calibrated Hybrid" if m_idx == 0 else None)
        ax.fill_between(f_pos, gen_lo, gen_hi, color="crimson", alpha=0.18)
        ax.loglog(f_pos, rem_trace, color="dodgerblue", ls="--", lw=1.0, label="Neural Remainder" if m_idx == 0 else None)

        # Labels for modal families
        family = "Axisymmetric (m=0)" if mode == 1 else \
                 "Dipole Twin 1 (m=1)" if mode == 2 else \
                 "Dipole Twin 2 (m=1)" if mode == 3 else \
                 "Harmonic (m=0, p=2)" if mode == 4 else \
                 "Quadrupole Twin 1 (m=2)" if mode == 5 else \
                 "Quadrupole Twin 2 (m=2)" if mode == 6 else \
                 "Continuum (Neural SDE)"

        ax.set_title(f"POD {mode}: {family}\nVar Ratio: {var_ratio:.2f}x | Err: {dec_err:.2f} dec", fontsize=10, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xlim(10, fs / 2.0)
        ax.set_ylim(1e-6, 5e5)
        if m_idx >= 5:
            ax.set_xlabel("Frequency (Hz)", fontsize=10)
        if m_idx % 5 == 0:
            ax.set_ylabel(r"PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=10)

    fig1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=11, frameon=True)
    fig1.suptitle("Condition 0p08: Modal Median Welch PSD Across All 10 POD Coordinates (Full Nyquist 10 Hz – 57.6 kHz)",
                  fontsize=13, fontweight="bold", y=1.05)
    plt.tight_layout()
    fig1_path = OUT_DIR / "0p08_modal_median_psd_full.png"
    fig1.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig1)
    print(f"Saved {fig1_path}")

    # -------------------------------------------------------------
    # Figure 2: Zoomed Peak Ladders (50 - 1500 Hz, Linear Frequency)
    # -------------------------------------------------------------
    fig2, axes2 = plt.subplots(3, 2, figsize=(16, 11), sharex=True)
    peak_modes = [1, 2, 3, 5, 6]
    labels = [
        "POD Mode 1: Axisymmetric family (m = 0)",
        "POD Mode 2: Dipole Twin 1 (m = 1, cos θ)",
        "POD Mode 3: Dipole Twin 2 (m = 1, sin θ)",
        "POD Mode 5: Quadrupole Twin 1 (m = 2, cos 2θ)",
        "POD Mode 6: Quadrupole Twin 2 (m = 2, sin 2θ)",
    ]

    zoom_mask = (freqs >= 50.0) & (freqs <= 1500.0)
    f_zoom = freqs[zoom_mask]

    for i, (m_num, lab) in enumerate(zip(peak_modes, labels)):
        ax = axes2.flat[i]
        m_idx = m_num - 1
        ref_trace = ref_psd[m_idx, zoom_mask]
        gen_med = np.median(gen_psd[m_idx][:, zoom_mask], axis=0)
        rem_trace = rem_psd_med[m_idx, zoom_mask]

        ax.semilogy(f_zoom, ref_trace, color="black", lw=1.6, label="Experiment (Reference)" if i == 0 else None)
        ax.semilogy(f_zoom, gen_med, color="crimson", lw=1.3, label="Calibrated Hybrid (Peaks + Rem)" if i == 0 else None)
        ax.semilogy(f_zoom, rem_trace, color="dodgerblue", ls="--", lw=1.1, label="Neural Remainder Floor" if i == 0 else None)

        ax.set_title(lab, fontsize=10.5, fontweight="bold")
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlim(50, 1500)
        ax.set_ylim(0.5, 3e5)
        if i % 2 == 0:
            ax.set_ylabel(r"PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=10)
        if i >= 3:
            ax.set_xlabel("Frequency (Hz)", fontsize=10)

    # 6th panel: Modal power ratio comparison
    ax_last = axes2.flat[5]
    modes_arr = np.arange(1, 11)
    var_ratios = [modal_sum["untrimmed"]["modes"][m]["variance_ratio"] for m in range(10)]
    colors = ["darkorange" if m in [1, 2, 3, 5, 6] else "steelblue" for m in modes_arr]
    bars = ax_last.bar(modes_arr, var_ratios, color=colors, alpha=0.85, edgecolor="black")
    ax_last.axhline(1.0, color="gray", ls="--", lw=1.5, label="Perfect Match (1.0x)")
    ax_last.set_xticks(modes_arr)
    ax_last.set_xlabel("POD Mode Number", fontsize=10)
    ax_last.set_ylabel("Variance Ratio (Generated / Reference)", fontsize=10)
    ax_last.set_title("Modal Variance Ratio (Orange = Bessel Peak Modes)", fontsize=10.5, fontweight="bold")
    ax_last.grid(True, alpha=0.3, axis="y")
    ax_last.set_ylim(0, 5.5)
    for b, vr in zip(bars, var_ratios):
        ax_last.text(b.get_x() + b.get_width()/2, vr + 0.12, f"{vr:.1f}x", ha="center", fontsize=8.5, fontweight="bold")

    fig2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=11, frameon=True)
    fig2.suptitle("Condition 0p08: Zoomed Resonant Peak Ladders (50 – 1500 Hz) per Modal Family",
                  fontsize=13, fontweight="bold", y=1.04)
    plt.tight_layout()
    fig2_path = OUT_DIR / "0p08_modal_peaks_zoom_50_1200hz.png"
    fig2.savefig(fig2_path, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {fig2_path}")

    # Copy both figures to artifact directory
    import shutil
    shutil.copy(fig1_path, ARTIFACT_DIR / fig1_path.name)
    shutil.copy(fig2_path, ARTIFACT_DIR / fig2_path.name)
    print("Copied diagnostic figures to artifact directory successfully!")

if __name__ == "__main__":
    main()
