"""Plotting diagnostics for the representative validation split study."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
STUDY_DIR = REPO / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study"
FIG_DIR = STUDY_DIR / "figures"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/b73fcada-e618-473f-ac89-c783430933f8")


def plot_learned_diffusion_evolution():
    """Plot evolution of learned physical diffusion scales across Stage A epochs."""
    tracking_path = STUDY_DIR / "stage_a_representative_val/stage_a_epoch_tracking.json"
    if not tracking_path.exists():
        print(f"Tracking file not found: {tracking_path}")
        return
    with open(tracking_path) as f:
        data = json.load(f)
    epochs_data = data["epochs"]
    epochs = [e["epoch"] for e in epochs_data]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    # 1. NLL trajectory
    train_nll = [e["train_nll"] for e in epochs_data]
    val_nll = [e["validation_nll"] for e in epochs_data]
    ax1.plot(epochs, train_nll, "o-", color="#1f77b4", label="Train NLL")
    ax1.plot(epochs, val_nll, "s-", color="#d62728", label="Val NLL (Reps 6, 9)")
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("One-Step NLL", fontsize=11)
    ax1.set_title("NLL Evolution on Representative Split", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True)

    # 2. G1 Physical Diffusion Scale vs Target & Innovation RMS
    g1_diff = [e["g1_physical_diffusion"] for e in epochs_data]
    train_g1_rms = [e["train_g1_innovation_rms_median"] for e in epochs_data]
    val_g1_rms = [e["validation_g1_innovation_rms_median"] for e in epochs_data]

    ax2.plot(epochs, g1_diff, "o-", color="#2ca02c", linewidth=2.5, label="Learned G1 Physical Diff")
    ax2.plot(epochs, train_g1_rms, "--", color="#1f77b4", alpha=0.8, label="Train G1 Innovation RMS Median")
    ax2.plot(epochs, val_g1_rms, "--", color="#d62728", alpha=0.8, label="Val G1 Innovation RMS Median")
    ax2.axhline(4.09, color="gray", linestyle=":", label="Old Arm 2 (Val Reps 13-14)")
    ax2.axhline(9.09, color="black", linestyle="-.", label="Repetition Median Target (9.09)")
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Physical Scale", fontsize=11)
    ax2.set_title("G1 Learned Diffusion Scale Trajectory", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=9)

    # 3. All 10 Modal Physical Diffusions
    all_diff = np.array([e["physical_diffusion_diagonal"] for e in epochs_data])  # [epochs, 10]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for m in range(10):
        ax3.plot(epochs, all_diff[:, m], "o-", color=colors[m], label=f"G{m+1}")
    ax3.set_xlabel("Epoch", fontsize=11)
    ax3.set_ylabel("Physical Diffusion $\\sigma_i$", fontsize=11)
    ax3.set_title("Modal Physical Diffusion Scales (G1–G10)", fontsize=12, fontweight="bold")
    ax3.set_yscale("log")
    ax3.grid(True, alpha=0.3, which="both")
    ax3.legend(frameon=True, ncol=2, fontsize=8)

    plt.tight_layout()
    out_path = FIG_DIR / "learned_diffusion_evolution.png"
    plt.savefig(out_path, dpi=200)
    if ARTIFACT_DIR.exists():
        plt.savefig(ARTIFACT_DIR / "learned_diffusion_evolution.png", dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def plot_modal_psd_4case_comparison():
    """Plot 10-mode Welch PSD comparison across Cases A, B, C, D."""
    canonical_seed = 20261118
    spectra_paths = {
        "Case A (Orig Arm 2)": REPO / f"runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case B (Stage A Rep Val)": STUDY_DIR / f"stage_a_representative_val/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case C (Arm 2 Rep Val)": STUDY_DIR / f"arm2_representative_val/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case D (Calibrated Oracle)": REPO / f"runs/diagnostics/arm2_repetition_median_diffusion/evaluation_full_seed{canonical_seed}/spectra.npz",
    }

    colors = {
        "Case A (Orig Arm 2)": "#1f77b4",
        "Case B (Stage A Rep Val)": "#ff7f0e",
        "Case C (Arm 2 Rep Val)": "#2ca02c",
        "Case D (Calibrated Oracle)": "#d62728",
    }

    loaded = {}
    f_hz = None
    pref_med = None
    for label, path in spectra_paths.items():
        if path.exists():
            data = np.load(path)
            loaded[label] = data["unfiltered_psd"]
            if f_hz is None:
                f_hz = data["frequency_hz"]
                pref_med = data.get("reference_training_median", data.get("reference_psd"))

    if not loaded:
        print("No spectra found for 4-case modal PSD comparison.")
        return

    fig, axes = plt.subplots(5, 2, figsize=(14, 18), sharex=True)
    axes = axes.flatten()

    for m in range(10):
        ax = axes[m]
        # Target
        ax.plot(f_hz, pref_med[:, m], color="black", linewidth=1.8, label="Train Median Ref")
        # Cases
        for label, pgen in loaded.items():
            ax.plot(f_hz, pgen[:, m], color=colors[label], linewidth=1.4, alpha=0.85, label=label)

        # Highlight 1-2 kHz transition
        ax.axvspan(1000, 2000, color="gray", alpha=0.12)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 5000)
        ax.set_ylabel(f"G{m+1} PSD [$\\mu$m$^2$/Hz]", fontsize=9)
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title(f"Mode G{m+1}", fontsize=11, fontweight="bold", pad=2)
        if m == 0:
            ax.legend(fontsize=7.5, loc="lower left", frameon=True)

    axes[-2].set_xlabel("Frequency [Hz]", fontsize=10)
    axes[-1].set_xlabel("Frequency [Hz]", fontsize=10)
    plt.suptitle("Complete-Hybrid Modal PSD: Representative Validation Study (Canonical Seed 20261118)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    out_path = FIG_DIR / "modal_psd_representative_val_comparison.png"
    plt.savefig(out_path, dpi=200)
    if ARTIFACT_DIR.exists():
        plt.savefig(ARTIFACT_DIR / "modal_psd_representative_val_comparison.png", dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def plot_g1_and_acf_focus():
    """Focus plot: G1 high-frequency PSD and complete-hybrid velocity ACF."""
    canonical_seed = 20261118
    spectra_paths = {
        "Case A (Orig Arm 2)": REPO / f"runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case B (Stage A Rep Val)": STUDY_DIR / f"stage_a_representative_val/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case C (Arm 2 Rep Val)": STUDY_DIR / f"arm2_representative_val/evaluation_full_seed{canonical_seed}/spectra.npz",
        "Case D (Calibrated Oracle)": REPO / f"runs/diagnostics/arm2_repetition_median_diffusion/evaluation_full_seed{canonical_seed}/spectra.npz",
    }

    colors = {
        "Case A (Orig Arm 2)": "#1f77b4",
        "Case B (Stage A Rep Val)": "#ff7f0e",
        "Case C (Arm 2 Rep Val)": "#2ca02c",
        "Case D (Calibrated Oracle)": "#d62728",
    }

    loaded_spectra = {}
    loaded_acf = {}
    f_hz = None
    pref_med = None
    target_acf = None

    for label, path in spectra_paths.items():
        if path.exists():
            data = np.load(path)
            loaded_spectra[label] = data["unfiltered_psd"]
            if "model_velocity_acf" in data:
                loaded_acf[label] = data["model_velocity_acf"]
            if f_hz is None:
                f_hz = data["frequency_hz"]
                pref_med = data.get("reference_training_median", data.get("reference_psd"))
                if "target_velocity_acf" in data:
                    target_acf = data["target_velocity_acf"]

    if not loaded_spectra:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Left: G1 PSD with linear/log detail in 500-3000 Hz
    ax1.plot(f_hz, pref_med[:, 0], color="black", linewidth=2.2, label="Train Median Target")
    for label, pgen in loaded_spectra.items():
        ax1.plot(f_hz, pgen[:, 0], color=colors[label], linewidth=1.8, label=label)
    ax1.axvspan(1000, 1500, color="lightblue", alpha=0.2, label="1–1.5 kHz band")
    ax1.axvspan(1500, 2000, color="salmon", alpha=0.2, label="1.5–2 kHz band")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(200, 4000)
    ax1.set_ylim(1e-1, 1e4)
    ax1.set_xlabel("Frequency [Hz]", fontsize=11)
    ax1.set_ylabel("G1 PSD [$\\mu$m$^2$/Hz]", fontsize=11)
    ax1.set_title("G1 High-Frequency Power Recovery", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right: G1 and G5 velocity ACF
    lags = np.arange(1, 61)
    if target_acf is not None:
        ax2.plot(lags, target_acf[:, 0], "k--", linewidth=1.8, label="G1 Target ACF")
        ax2.plot(lags, target_acf[:, 4], "k:", linewidth=1.8, label="G5 Target ACF")
    for label, acf in loaded_acf.items():
        ax2.plot(lags, acf[:, 0], color=colors[label], linewidth=1.5, label=f"{label} (G1)")
        ax2.plot(lags, acf[:, 4], color=colors[label], linestyle=":", linewidth=1.5, alpha=0.7)

    ax2.axhline(0, color="gray", linewidth=0.8)
    ax2.set_xlabel("Lag $\\tau$ [samples] (1 sample = 8.68 $\\mu$s)", fontsize=11)
    ax2.set_ylabel("Velocity Autocorrelation $\\rho(\\tau)$", fontsize=11)
    ax2.set_title("Complete-Hybrid Velocity ACF (G1: solid, G5: dotted)", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=8, ncol=2)

    plt.tight_layout()
    out_path = FIG_DIR / "g1_and_acf_focus.png"
    plt.savefig(out_path, dpi=200)
    if ARTIFACT_DIR.exists():
        plt.savefig(ARTIFACT_DIR / "g1_and_acf_focus.png", dpi=200)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_learned_diffusion_evolution()
    plot_modal_psd_4case_comparison()
    plot_g1_and_acf_focus()


if __name__ == "__main__":
    main()
