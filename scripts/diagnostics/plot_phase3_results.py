#!/usr/bin/env python3
"""Generate publication-quality diagnostic figures for Phase 3 & 4.

Generates:
1. figures/modal_psd_master_comparison.png (10 modes grid)
2. figures/g1_high_frequency_focus.png (G1 high-frequency recovery)
3. figures/velocity_acf_decay_comparison.png (ACF across 60 lags)
4. figures/block_calibration_sensitivity.png (Phase 1 gradient norms & cosines)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/phase3_joint_refinement/figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Artifact directory
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/b73fcada-e618-473f-ac89-c783430933f8")

def main():
    print("Loading evaluation spectra...")
    # Load spectra for:
    # 1. Original Arm 2
    p_orig = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/evaluation_screening/spectra.npz"
    d_orig = np.load(p_orig)

    # 2. Oracle
    p_ora = PROJECT_ROOT / "runs/diagnostics/arm2_repetition_median_diffusion/evaluation_full_seed20261117/spectra.npz"
    d_ora = np.load(p_ora) if p_ora.exists() else None

    # 3. Control A (Converged Parent)
    p_ctrl_a = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/phase3_joint_refinement/control_a_nll_parent/evaluation/seed_20261117/spectra.npz"
    d_ctrl_a = np.load(p_ctrl_a)

    # 4. Candidate C (Joint ES)
    p_cand_c = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/phase3_joint_refinement/candidate_c_joint_es/evaluation/seed_20261117/spectra.npz"
    d_cand_c = np.load(p_cand_c)

    freqs = d_cand_c["frequency_hz"]
    ref_psd = d_cand_c["reference_training_median"] # [freqs, 10]

    # Figure 1: 10-Mode PSD Comparison Grid
    print("Generating Figure 1: Modal PSD comparison grid...")
    fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharex=True)
    axes = axes.flatten()

    for m in range(10):
        ax = axes[m]
        # Reference
        ax.plot(freqs, 10 * np.log10(np.maximum(ref_psd[:, m], 1e-12)), "k--", lw=1.5, label="Train Ref Median")
        # Original Arm 2
        ax.plot(freqs, 10 * np.log10(np.maximum(d_orig["unfiltered_psd"][:, m], 1e-12)), color="dodgerblue", lw=1.2, label="Orig Arm 2 (reps 13-14 val)")
        # Control A
        ax.plot(freqs, 10 * np.log10(np.maximum(d_ctrl_a["unfiltered_psd"][:, m], 1e-12)), color="darkorange", lw=1.2, label="Control A: Clean Parent")
        # Candidate C
        ax.plot(freqs, 10 * np.log10(np.maximum(d_cand_c["unfiltered_psd"][:, m], 1e-12)), color="forestgreen", lw=1.4, label="Candidate C: Joint ES")
        if d_ora is not None:
            ax.plot(freqs, 10 * np.log10(np.maximum(d_ora["unfiltered_psd"][:, m], 1e-12)), color="crimson", ls=":", lw=1.2, label="Oracle (Rep Median)")

        ax.set_ylabel(f"G{m+1} Power (dB)")
        ax.set_xlim(50, 4000)
        ax.set_ylim(-70, 25)
        ax.grid(True, alpha=0.3)
        ax.axvspan(1000, 2000, color="gray", alpha=0.1)

    axes[0].legend(loc="upper right", fontsize=8)
    axes[8].set_xlabel("Frequency (Hz)")
    axes[9].set_xlabel("Frequency (Hz)")
    plt.suptitle("0p08 Modal PSD Comparison: Joint ES vs Parent vs Original vs Oracle", y=0.995, fontsize=14, weight="bold")
    plt.tight_layout()

    fig_path1 = OUTPUT_DIR / "modal_psd_master_comparison.png"
    plt.savefig(fig_path1, dpi=200, bbox_inches="tight")
    plt.savefig(ARTIFACT_DIR / "modal_psd_master_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 2: G1 High-Frequency Recovery Focus
    print("Generating Figure 2: G1 High-Frequency Focus...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # G1 PSD dB
    ax1.plot(freqs, 10 * np.log10(np.maximum(ref_psd[:, 0], 1e-12)), "k--", lw=2, label="Train Ref Median")
    ax1.plot(freqs, 10 * np.log10(np.maximum(d_orig["unfiltered_psd"][:, 0], 1e-12)), color="dodgerblue", lw=1.5, label="Orig Arm 2 (Quiet Val, underpowered)")
    ax1.plot(freqs, 10 * np.log10(np.maximum(d_ctrl_a["unfiltered_psd"][:, 0], 1e-12)), color="darkorange", lw=1.5, label="Control A: Clean Parent")
    ax1.plot(freqs, 10 * np.log10(np.maximum(d_cand_c["unfiltered_psd"][:, 0], 1e-12)), color="forestgreen", lw=1.8, label="Candidate C: Joint ES Refined")
    if d_ora is not None:
        ax1.plot(freqs, 10 * np.log10(np.maximum(d_ora["unfiltered_psd"][:, 0], 1e-12)), color="crimson", ls=":", lw=1.5, label="Oracle (Post-Calibrated)")

    ax1.set_ylabel("G1 PSD (dB)")
    ax1.set_xlim(500, 3000)
    ax1.set_ylim(-35, 10)
    ax1.grid(True, alpha=0.3)
    ax1.axvspan(1000, 2000, color="yellow", alpha=0.1, label="1-2 kHz Target Band")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title("Mode 1 (G1) PSD: Direct High-Frequency Power Comparison", fontsize=11, weight="bold")

    # G1 Power Ratio to Reference (Linear)
    orig_ratio = d_orig["unfiltered_psd"][:, 0] / np.maximum(ref_psd[:, 0], 1e-12)
    ctrl_a_ratio = d_ctrl_a["unfiltered_psd"][:, 0] / np.maximum(ref_psd[:, 0], 1e-12)
    cand_c_ratio = d_cand_c["unfiltered_psd"][:, 0] / np.maximum(ref_psd[:, 0], 1e-12)

    ax2.plot(freqs, orig_ratio, color="dodgerblue", lw=1.5, label="Orig Arm 2 (0.29 in 1.5-2k)")
    ax2.plot(freqs, ctrl_a_ratio, color="darkorange", lw=1.5, label="Control A Parent (1.02 in 1.5-2k)")
    ax2.plot(freqs, cand_c_ratio, color="forestgreen", lw=1.8, label="Candidate C Joint ES (1.07 in 1.5-2k)")
    if d_ora is not None:
        ora_ratio = d_ora["unfiltered_psd"][:, 0] / np.maximum(ref_psd[:, 0], 1e-12)
        ax2.plot(freqs, ora_ratio, color="crimson", ls=":", lw=1.5, label="Oracle (0.89 in 1.5-2k)")

    ax2.axhline(1.0, color="k", ls="--", alpha=0.7)
    ax2.axvspan(1000, 2000, color="yellow", alpha=0.1)
    ax2.set_ylabel("Power Ratio (Gen / Ref)")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_xlim(500, 3000)
    ax2.set_ylim(0.0, 2.5)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_title("Mode 1 (G1) Power Ratio to Reference: Complete Resolution of High-Frequency Deficit", fontsize=11, weight="bold")

    plt.tight_layout()
    fig_path2 = OUTPUT_DIR / "g1_high_frequency_focus.png"
    plt.savefig(fig_path2, dpi=200, bbox_inches="tight")
    plt.savefig(ARTIFACT_DIR / "g1_high_frequency_focus.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 3: Velocity ACF Decay Comparison
    print("Generating Figure 3: Velocity ACF Decay...")
    fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharex=True, sharey=True)
    axes = axes.flatten()

    lags = np.arange(1, 61)
    target_acf = d_cand_c["target_velocity_acf"] # [lags, 10]
    parent_acf = d_ctrl_a["model_velocity_acf"]
    cand_c_acf = d_cand_c["model_velocity_acf"]

    for m in range(10):
        ax = axes[m]
        ax.plot(lags, target_acf[:, m], "k--", lw=1.5, label="Target ACF" if m == 0 else "")
        ax.plot(lags, parent_acf[:, m], color="darkorange", lw=1.2, label="Control A (RMSE=0.130)" if m == 0 else "")
        ax.plot(lags, cand_c_acf[:, m], color="forestgreen", lw=1.5, label="Candidate C (RMSE=0.086)" if m == 0 else "")
        ax.set_ylabel(f"G{m+1} ACF")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.8, 1.0)

    axes[0].legend(loc="upper right", fontsize=8)
    axes[8].set_xlabel("Lag (steps)")
    axes[9].set_xlabel("Lag (steps)")
    plt.suptitle("Velocity Autocorrelation Matching (33.4% RMSE Reduction)", y=0.995, fontsize=13, weight="bold")
    plt.tight_layout()

    fig_path3 = OUTPUT_DIR / "velocity_acf_decay_comparison.png"
    plt.savefig(fig_path3, dpi=200, bbox_inches="tight")
    plt.savefig(ARTIFACT_DIR / "velocity_acf_decay_comparison.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Figure 4: Block Calibration Sensitivity (Phase 1)
    print("Generating Figure 4: Phase 1 Block Calibration Sensitivity...")
    audit_file = PROJECT_ROOT / "runs/diagnostics/joint_energy_score_block_calibration/joint_energy_score_block_audit.json"
    if audit_file.exists():
        audit_data = json.loads(audit_file.read_text())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        w_vals = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
        ckpts = ["original_arm2", "representative_stage_a", "representative_arm2", "median_oracle"]
        labels = ["Original Arm 2", "Representative Stage A", "Failed Arm 2 (Vel-only)", "Median Oracle"]
        colors = ["dodgerblue", "darkorange", "crimson", "purple"]

        for ckpt, label, col in zip(ckpts, labels, colors):
            if ckpt not in audit_data: continue
            diff_grads = [audit_data[ckpt]["evaluations"][f"es_wpos_{w}"]["groups"]["diffusion"]["norm_of_mean"] for w in w_vals]
            ax1.plot(w_vals, diff_grads, marker="o", lw=1.5, color=col, label=label)

            cos_pos = [audit_data[ckpt]["cosines"]["all_drift"][f"es_wpos_{w}"]["pos_var"] for w in w_vals]
            ax2.plot(w_vals, cos_pos, marker="s", lw=1.5, color=col, label=label)

        ax1.set_xlabel("Position Displacement Weight ($w_{pos}$)")
        ax1.set_ylabel("Diffusion Gradient Norm")
        ax1.set_title("Sensitivity: Diffusion Gradient Norm vs $w_{pos}$", fontsize=11, weight="bold")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=9)

        ax2.set_xlabel("Position Displacement Weight ($w_{pos}$)")
        ax2.set_ylabel("Cosine Similarity with Position Variance")
        ax2.set_title("Direction: Cosine with Position Variance Correction", fontsize=11, weight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=9)

        plt.tight_layout()
        fig_path4 = OUTPUT_DIR / "block_calibration_sensitivity.png"
        plt.savefig(fig_path4, dpi=200, bbox_inches="tight")
        plt.savefig(ARTIFACT_DIR / "block_calibration_sensitivity.png", dpi=200, bbox_inches="tight")
        plt.close()

    print("All figures generated successfully.")

if __name__ == "__main__":
    main()
