#!/usr/bin/env python3
"""Generate publication-quality diagnostic plots for the 0p08 universal ACF study."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_ROOT = Path("runs/adaptive/neural_sde_0p08_universal_acf_study_v1")
REF_NPZ = Path("runs/adaptive/neural_sde_0p08_hybrid_handoff_v1/median_reference/spectra.npz")
OUT_DIR = STUDY_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/b73fcada-e618-473f-ac89-c783430933f8")

# Load training median spectra and percentiles
ref_data = np.load(REF_NPZ)
freq = ref_data["frequency_hz"]
med_psd = ref_data["median_psd"]
p10_psd = ref_data["p10_psd"]
p90_psd = ref_data["p90_psd"]

# Load model spectra (seed 20261118)
stage_a_data = np.load(STUDY_ROOT / "stage_a_control/evaluation_full_seed20261118/spectra.npz")
arm2_data = np.load(STUDY_ROOT / "arm2_acf_multistep_joint/evaluation_full_seed20261118/spectra.npz")
arm3_data = np.load(STUDY_ROOT / "arm3_acf_pos_var_joint/evaluation_full_seed20261118/spectra.npz")

psd_stage_a = stage_a_data["unfiltered_psd"]
psd_arm2 = arm2_data["unfiltered_psd"]
psd_arm3 = arm3_data["unfiltered_psd"]

target_acf = arm2_data["target_velocity_acf"]
acf_stage_a = stage_a_data["model_velocity_acf"]
acf_arm2 = arm2_data["model_velocity_acf"]
acf_arm3 = arm3_data["model_velocity_acf"]

use = (freq >= 50) & (freq <= 5000)

# =========================================================================
# Figure 1: Modal PSD Comparison (5x2 grid)
# =========================================================================
fig1, axes1 = plt.subplots(5, 2, figsize=(12, 15), sharex=True, layout="constrained")
for j, ax in enumerate(axes1.flat):
    ax.fill_between(
        freq[use], p10_psd[use, j], p90_psd[use, j],
        color="0.80", alpha=0.6,
        label="Training 10–90% envelope" if j == 0 else None,
    )
    ax.loglog(
        freq[use], med_psd[use, j],
        color="black", linewidth=1.6,
        label="Training median (reps 1–12)" if j == 0 else None,
    )
    ax.loglog(
        freq[use], psd_stage_a[use, j],
        color="#0072B2", linewidth=1.3, linestyle="--",
        label="Stage A Control (1-step NLL)" if j == 0 else None,
    )
    ax.loglog(
        freq[use], psd_arm2[use, j],
        color="#D55E00", linewidth=1.5,
        label="Arm 2: ACF + Multistep ES" if j == 0 else None,
    )
    ax.loglog(
        freq[use], psd_arm3[use, j],
        color="#009E73", linewidth=1.3, linestyle=":",
        label="Arm 3: ACF + Position Var" if j == 0 else None,
    )
    ax.set_title(f"G{j + 1}", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", alpha=0.2)
    ax.tick_params(labelsize=9)

axes1[0, 0].legend(fontsize=8, loc="upper right", framealpha=0.9)
for ax in axes1[-1]:
    ax.set_xlabel("Frequency [Hz]", fontsize=10)
for ax in axes1[:, 0]:
    ax.set_ylabel("PSD [a.u.]", fontsize=10)

fig1.suptitle(
    "0p08 Modal PSD: Universal Velocity-ACF & Amplitude-Constrained Optimization\n"
    "Unfiltered full hybrid rollouts (49,152 samples, 4 paths) vs training-median reference",
    fontsize=12, fontweight="bold"
)
fig1_path = OUT_DIR / "modal_psd_universal_acf_comparison.png"
fig1.savefig(fig1_path, dpi=180)
plt.close(fig1)
shutil.copy(fig1_path, ARTIFACT_DIR / "modal_psd_universal_acf_comparison.png")
print(f"Saved {fig1_path}")

# =========================================================================
# Figure 2: Complete-Hybrid Velocity ACF (5x2 grid)
# =========================================================================
lags = np.arange(1, 61)
fig2, axes2 = plt.subplots(5, 2, figsize=(12, 14), sharex=True, layout="constrained")
for j, ax in enumerate(axes2.flat):
    ax.plot(
        lags, target_acf[:, j],
        color="black", linewidth=1.8,
        label="Target Complete Signal (reps 1–12)" if j == 0 else None,
    )
    ax.plot(
        lags, acf_stage_a[:, j],
        color="#0072B2", linewidth=1.3, linestyle="--",
        label="Stage A Control" if j == 0 else None,
    )
    ax.plot(
        lags, acf_arm2[:, j],
        color="#D55E00", linewidth=1.5,
        label="Arm 2: ACF + Multistep ES" if j == 0 else None,
    )
    ax.plot(
        lags, acf_arm3[:, j],
        color="#009E73", linewidth=1.3, linestyle=":",
        label="Arm 3: ACF + Position Var" if j == 0 else None,
    )
    ax.set_title(f"G{j + 1}", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.tick_params(labelsize=9)

axes2[0, 0].legend(fontsize=8, loc="upper right", framealpha=0.9)
for ax in axes2[-1]:
    ax.set_xlabel("Lag [steps] (1 step = 8.68 μs)", fontsize=10)
for ax in axes2[:, 0]:
    ax.set_ylabel("Normalized Velocity ACF", fontsize=10)

fig2.suptitle(
    "0p08 Complete-Hybrid Velocity Autocorrelation Function (Lags 1–60)\n"
    "Shows correction of high-frequency oscillatory distortion across modes G5–G9",
    fontsize=12, fontweight="bold"
)
fig2_path = OUT_DIR / "velocity_acf_comparison.png"
fig2.savefig(fig2_path, dpi=180)
plt.close(fig2)
shutil.copy(fig2_path, ARTIFACT_DIR / "velocity_acf_comparison.png")
print(f"Saved {fig2_path}")

# =========================================================================
# Figure 3: Capillary Energy and Modal Variance Diagnostics
# =========================================================================
with open(STUDY_ROOT / "full_evaluation_summaries.json") as f:
    full_data = json.load(f)

fig3, (ax_en, ax_var) = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")

# Left: Capillary Energy across seeds
seeds = ["seed_20261117", "seed_20261118", "seed_20261119"]
arms = ["stage_a_control", "arm3_acf_pos_var_joint", "arm2_acf_multistep_joint"]
labels = ["Stage A", "Arm 3 (ACF+PosVar)", "Arm 2 (ACF+Multistep)"]
colors = ["#0072B2", "#009E73", "#D55E00"]

x = np.arange(len(arms))
width = 0.22

# Empirical training bounds from Stage A summary
ax_en.axhspan(0.85, 1.25, color="0.88", alpha=0.7, label="Training Repetition Range (approx)")
ax_en.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="Training Median Reference")

for s_idx, s in enumerate(seeds):
    vals = [full_data[a][s]["capillary_energy_ratio_to_training_median"] for a in arms]
    ax_en.bar(x + (s_idx - 1) * width, vals, width=width, alpha=0.85, label=f"Seed {s.split('_')[1]}")

ax_en.set_xticks(x)
ax_en.set_xticklabels(labels, fontsize=10, fontweight="bold")
ax_en.set_ylabel("Capillary Energy / Training Median", fontsize=11)
ax_en.set_title("Capillary Energy Ratio across Seeds (Stability Check)", fontsize=11, fontweight="bold")
ax_en.set_ylim(0.7, 1.35)
ax_en.grid(axis="y", alpha=0.25)
ax_en.legend(fontsize=8, loc="upper right")

# Right: Modal Variance Ratios (Seed 20261118)
modes = np.arange(1, 11)
width_v = 0.26
ax_var.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
ax_var.axhspan(0.7, 1.3, color="0.88", alpha=0.5, label="Target Variance Range")

for a_idx, a in enumerate(arms):
    v_ratios = full_data[a]["seed_20261118"]["variance_ratio_to_training_median"]
    ax_var.bar(modes + (a_idx - 1) * width_v, v_ratios, width=width_v, color=colors[a_idx], alpha=0.85, label=labels[a_idx])

ax_var.set_xticks(modes)
ax_var.set_xticklabels([f"G{i}" for i in modes], fontsize=10)
ax_var.set_xlabel("Bessel Mode", fontsize=10)
ax_var.set_ylabel("Variance / Training Median", fontsize=11)
ax_var.set_title("Modal Variance Ratio to Training Median (Seed 20261118)", fontsize=11, fontweight="bold")
ax_var.set_ylim(0.5, 1.8)
ax_var.grid(axis="y", alpha=0.25)
ax_var.legend(fontsize=8, loc="upper right")

fig3.suptitle("Energy and Variance Diagnostics: Complete Rollout Stability", fontsize=12, fontweight="bold")
fig3_path = OUT_DIR / "energy_variance_diagnostics.png"
fig3.savefig(fig3_path, dpi=180)
plt.close(fig3)
shutil.copy(fig3_path, ARTIFACT_DIR / "energy_variance_diagnostics.png")
print(f"Saved {fig3_path}")
