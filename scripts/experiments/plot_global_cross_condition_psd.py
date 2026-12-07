#!/usr/bin/env python3
"""
Compute and plot the Global (Spatially-Integrated) Power Spectral Density (PSD)
across all 6 forcing amplitudes (4 training levels, 2 held-out zero-shot test levels).

The global PSD represents total surface wave energy:
    S_global(f) = sum_{m=1}^{10} S_m(f)
which by POD orthonormality equals the spatial surface elevation variance spectrum.

Compares:
  - Experiment: 16 physical repetitions (Median + IQR band)
  - Parameter-Generalized Hybrid Model: 16 autonomous rollout paths (Median + IQR band)
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import signal
from scipy.signal import butter, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.multi_condition_data import MultiConditionRemainderDataset, MultiConditionStandardizer
from scripts.experiments.run_parameter_generalized_hybrid import (
    DATA_ROOT,
    ParameterizedSDE,
    SCORED_LEN,
    START_IDX,
    parse_forcing_amplitude,
    simulate_complex_band_fast,
)

ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")
OUTPUT_DIR = PROJECT_ROOT / "runs/experiments/parameter_generalized_hybrid"
FIGURES_DIR = OUTPUT_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CONDITIONS = ["0p07", "0p08", "0p10", "0p15", "0p18", "0p20"]
TRAIN_CONDS = {"0p07", "0p08", "0p15", "0p20"}
TEST_CONDS = {"0p10", "0p18"}


def get_standardizer() -> MultiConditionStandardizer:
    manifests = {
        c: PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{c}/bessel_3family_v2/remainder_data/data/manifest.json"
        for c in TRAIN_CONDS
    }
    dataset = MultiConditionRemainderDataset(manifests, history_steps=15)
    return dataset.standardizer


def generate_or_load_rollout(cond: str,
                             standardizer: MultiConditionStandardizer,
                             n_paths: int = 16,
                             device: str = "cuda") -> tuple[np.ndarray, float]:
    eval_dir = OUTPUT_DIR / "eval" / cond
    rollout_npy = eval_dir / "rollouts.npy"
    adapter_h5 = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/global_basis_adapters/{cond}_global_shared_pod_r200.h5"

    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt

    if rollout_npy.exists():
        print(f"  [{cond}] Loading existing rollouts from {rollout_npy}", flush=True)
        return np.load(rollout_npy), fs

    print(f"  [{cond}] Generating {n_paths}-path autonomous hybrid rollout...", flush=True)
    t0 = time.time()
    cond_float = parse_forcing_amplitude(cond)

    # 1. Load calibrated model
    calib_pt = eval_dir / "best_intrinsic.pt"
    ckpt = torch.load(calib_pt, map_location="cpu", weights_only=False)
    model = ParameterizedSDE(
        dimension=10, channels=32, kernel_size=3, dilations=(1, 2, 4),
        activation="silu", history_steps=15, cond_dim=1,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    model.to(device)

    # 2. Extract initial states
    gt_man = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{cond}/bessel_3family_v2/remainder_data/data/manifest.json"
    with open(gt_man) as f:
        man = json.load(f)
    dd = gt_man.parent
    raw_seqs = []
    for r in range(1, 13):
        key = next((k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)), None)
        if key is not None:
            raw_seqs.append(np.load(dd / man["records"][key]["files"]["remainder"]["path"]))
    norm_rem_seqs = [standardizer.standardize_state(s, cond_float).astype(np.float32) for s in raw_seqs]

    edge = max(int(np.ceil(0.1 * fs)), 5000)
    horizon = SCORED_LEN + 2 * edge
    h_steps = model.history_steps
    inits_raw = [norm_rem_seqs[i % len(norm_rem_seqs)][h_steps] for i in range(n_paths)]
    hists_raw = [norm_rem_seqs[i % len(norm_rem_seqs)][h_steps - 1::-1].copy() for i in range(n_paths)]

    init_states = torch.tensor(np.stack(inits_raw), dtype=torch.float32, device=device)
    init_hists = torch.tensor(np.stack(hists_raw), dtype=torch.float32, device=device)
    cond_tensor = torch.full((n_paths, 1), cond_float, device=device)
    eta_batch = torch.tensor(standardizer.get_eta(cond_float), dtype=torch.float32, device=device).unsqueeze(0).expand(n_paths, -1)

    # Autonomous rollout
    gen = torch.Generator(device=device).manual_seed(101)
    with torch.no_grad():
        norm_traj = model.cached_rollout(init_states, init_hists, cond_tensor, eta_batch, steps=horizon, generator=gen)

    norm_rem = norm_traj[:, edge:edge + SCORED_LEN, :].cpu().numpy()
    sigma = standardizer.get_state_sigma(cond_float)
    phys_rem = norm_rem * sigma

    # Linear bank simulation
    if cond in TEST_CONDS:
        bank_dir = eval_dir / "oscillators"
    else:
        bank_dir = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/{cond}/bessel_3family_v2/oscillators"

    _, models_bank = load_bank(bank_dir)
    bank_draw = np.zeros((n_paths, SCORED_LEN, 10), dtype=np.float64)
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(
            int(m.get("filter_order", 4)),
            [max(10.0, low - 0.25 * width), high + 0.25 * width],
            btype="bandpass", fs=fs, output="sos",
        )
        raw_sim = simulate_complex_band_fast(m, horizon, paths=n_paths, seed=2000 + 101 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + SCORED_LEN, :]
        bank_draw += filt

    hybrid = phys_rem + bank_draw
    np.save(rollout_npy, hybrid.astype(np.float32))
    print(f"  [{cond}] Finished rollout in {time.time()-t0:.1f}s -> saved {rollout_npy}", flush=True)
    return hybrid, fs


def load_real_trajectories(cond: str) -> tuple[np.ndarray, float]:
    adapter_h5 = PROJECT_ROOT / f"runs/experiments/bessel_3family_global_r47625/global_basis_adapters/{cond}_global_shared_pod_r200.h5"
    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])
    fs = 1.0 / data.native_dt
    return real_trajs, fs


def compute_global_psd(trajs: np.ndarray, fs: float, nperseg: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes global surface wave PSD for each trajectory:
        S_global,k(f) = sum_{m=1}^{10} S_{k,m}(f)
    Returns:
        freqs, S_all_k, S_median, S_q25, S_q75
    """
    freqs, per_mode_psd = signal.welch(trajs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    # Sum over all 10 POD modes to get total elevation variance spectrum
    s_global_all = np.sum(per_mode_psd, axis=-1) # (N_paths, N_freqs)
    s_med = np.median(s_global_all, axis=0)
    s_q25 = np.percentile(s_global_all, 25, axis=0)
    s_q75 = np.percentile(s_global_all, 75, axis=0)
    return freqs, s_global_all, s_med, s_q25, s_q75


def main():
    standardizer = get_standardizer()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}
    print("\n--- Computing Global Surface Wave PSDs across All 6 Conditions ---", flush=True)

    for cond in CONDITIONS:
        real_trajs, fs = load_real_trajectories(cond)
        hyb_trajs, _ = generate_or_load_rollout(cond, standardizer, n_paths=16, device=device)

        f_real, s_real_all, s_real_med, s_real_q25, s_real_q75 = compute_global_psd(real_trajs, fs)
        f_hyb, s_hyb_all, s_hyb_med, s_hyb_q25, s_hyb_q75 = compute_global_psd(hyb_trajs, fs)

        # Full domain correlation (10 Hz to Nyquist 57.6 kHz)
        mask_full = (f_real >= 10.0) & (f_real <= fs / 2.0)
        log_r_full = np.log10(np.maximum(s_real_med[mask_full], 1e-12))
        log_h_full = np.log10(np.maximum(s_hyb_med[mask_full], 1e-12))
        corr_full = float(np.corrcoef(log_r_full, log_h_full)[0, 1])

        # Wave band correlation (50 to 1000 Hz)
        mask_wave = (f_real >= 50.0) & (f_real <= 1000.0)
        log_r_wave = np.log10(np.maximum(s_real_med[mask_wave], 1e-12))
        log_h_wave = np.log10(np.maximum(s_hyb_med[mask_wave], 1e-12))
        corr_wave = float(np.corrcoef(log_r_wave, log_h_wave)[0, 1])

        # High frequency dissipation cascade (1 kHz to Nyquist)
        mask_hf = (f_real >= 1000.0) & (f_real <= fs / 2.0)
        log_r_hf = np.log10(np.maximum(s_real_med[mask_hf], 1e-12))
        log_h_hf = np.log10(np.maximum(s_hyb_med[mask_hf], 1e-12))
        corr_hf = float(np.corrcoef(log_r_hf, log_h_hf)[0, 1])

        mask_e = (f_real >= 50.0) & (f_real <= 1500.0)
        df_w = float(f_real[1] - f_real[0])
        e_real_tot = float(np.sum(s_real_med[mask_e]) * df_w)
        e_hyb_tot = float(np.sum(s_hyb_med[mask_e]) * df_w)
        e_calib = e_hyb_tot / max(e_real_tot, 1e-12)

        results[cond] = {
            "freqs": f_real,
            "s_real_med": s_real_med,
            "s_real_q25": s_real_q25,
            "s_real_q75": s_real_q75,
            "s_hyb_med": s_hyb_med,
            "s_hyb_q25": s_hyb_q25,
            "s_hyb_q75": s_hyb_q75,
            "corr_full": corr_full,
            "corr_wave": corr_wave,
            "corr_hf": corr_hf,
            "e_calib": e_calib,
            "is_held_out": cond in TEST_CONDS,
            "forcing_vpp": parse_forcing_amplitude(cond),
            "fs": fs,
        }
        status = "Held-Out Zero-Shot" if cond in TEST_CONDS else "Training"
        print(f"  {cond} ({parse_forcing_amplitude(cond):.2f}V) [{status}]: Full-Nyquist r = {corr_full:.4f} | Wave r = {corr_wave:.4f} | E-Ratio = {e_calib:.3f}", flush=True)

    # -------------------------------------------------------------
    # Figure 1: 6-Panel Grid of Full-Nyquist Global Surface Wave PSD (10 Hz - 57.6 kHz)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5))
    axes = axes.flatten()

    for i, cond in enumerate(CONDITIONS):
        ax = axes[i]
        res = results[cond]
        f = res["freqs"]
        vpp = res["forcing_vpp"]
        fs = res["fs"]

        # Main Log-Log Plot up to Nyquist (57.6 kHz)
        ax.fill_between(f, res["s_real_q25"], res["s_real_q75"], color="black", alpha=0.18, label="Experiment IQR (16 reps)")
        ax.plot(f, res["s_real_med"], "k-", lw=1.8, label="Experiment Median")

        color_hyb = "darkorange" if res["is_held_out"] else "crimson"
        lbl_hyb = f"Zero-Shot Rollout" if res["is_held_out"] else "Hybrid Rollout"
        ax.fill_between(f, res["s_hyb_q25"], res["s_hyb_q75"], color=color_hyb, alpha=0.25)
        ax.plot(f, res["s_hyb_med"], color=color_hyb, lw=1.8, label=lbl_hyb)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10, fs / 2.0)
        ax.set_ylim(1e-5, 2e5)
        ax.grid(True, which="both", alpha=0.25)

        # Annotate Nyquist line
        ax.axvline(fs / 2.0, color="gray", ls=":", alpha=0.6)

        tag = "HELD-OUT ZERO-SHOT" if res["is_held_out"] else "TRAINING"
        ax.set_title(f"{cond} ({vpp:.2f} V_pp) — [{tag}]\nFull-Nyquist r = {res['corr_full']:.3f} | Wave r = {res['corr_wave']:.3f} | E-Calib = {res['e_calib']:.3f}",
                     fontsize=10.5, fontweight="bold")
        if i >= 3:
            ax.set_xlabel("Frequency (Hz)", fontsize=10)
        if i % 3 == 0:
            ax.set_ylabel(r"Global Surface PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=10)

        if i == 0:
            ax.legend(loc="lower left", fontsize=8.5, frameon=True)

        # Inset zooming into resonant wave peak region (50 - 1200 Hz)
        ax_ins = ax.inset_axes([0.50, 0.52, 0.46, 0.44])
        mask_ins = (f >= 50.0) & (f <= 1200.0)
        f_ins = f[mask_ins]
        ax_ins.fill_between(f_ins, res["s_real_q25"][mask_ins], res["s_real_q75"][mask_ins], color="black", alpha=0.18)
        ax_ins.plot(f_ins, res["s_real_med"][mask_ins], "k-", lw=1.3)
        ax_ins.fill_between(f_ins, res["s_hyb_q25"][mask_ins], res["s_hyb_q75"][mask_ins], color=color_hyb, alpha=0.25)
        ax_ins.plot(f_ins, res["s_hyb_med"][mask_ins], color=color_hyb, lw=1.3)
        ax_ins.set_yscale("log")
        ax_ins.set_xlim(50, 1200)
        ax_ins.set_title("50–1200 Hz Peaks", fontsize=8, pad=2)
        ax_ins.tick_params(labelsize=7)
        ax_ins.grid(True, which="both", alpha=0.2)

    fig.suptitle("Global Surface Wave PSD up to Nyquist Frequency (10 Hz – 57.6 kHz)\n"
                 r"$S_{\mathrm{global}}(f) = \sum_{m=1}^{10} S_m(f)$ with Inset Resonant Peak Zoom (50–1200 Hz)",
                 fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig1_path = FIGURES_DIR / "global_psd_full_nyquist_grid.png"
    plt.savefig(fig1_path, dpi=200)
    plt.close()
    print(f"\nSaved Full-Nyquist global PSD grid to {fig1_path}", flush=True)

    # -------------------------------------------------------------
    # Figure 2: Joint Full-Nyquist Evolution Overlay Across Forcing
    # -------------------------------------------------------------
    fig, (ax_exp, ax_hyb) = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    cmap = plt.cm.plasma
    colors = [cmap(val) for val in np.linspace(0.1, 0.9, len(CONDITIONS))]

    for i, cond in enumerate(CONDITIONS):
        res = results[cond]
        f = res["freqs"]
        vpp = res["forcing_vpp"]
        tag = "(Held-out)" if res["is_held_out"] else ""
        label = f"{cond} ({vpp:.2f}V) {tag}".strip()
        ls = "--" if res["is_held_out"] else "-"

        ax_exp.plot(f, res["s_real_med"], color=colors[i], lw=1.8, label=label)
        ax_hyb.plot(f, res["s_hyb_med"], color=colors[i], lw=1.8, ls=ls, label=label)

    for ax, title in [(ax_exp, "Experiment (16 Repetitions Median)"),
                      (ax_hyb, "Parameter-Generalized Hybrid (16 Paths Autonomous Rollout)")]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10, 57600)
        ax.set_ylim(1e-5, 2e5)
        ax.set_xlabel("Frequency (Hz)", fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="lower left", fontsize=8.5, frameon=True)

    ax_exp.set_ylabel(r"Total Surface Elevation PSD ($\mu\mathrm{m}^2/\mathrm{Hz}$)", fontsize=11)
    fig.suptitle(r"Full-Nyquist Dynamic Spectral Evolution ($10\,\mathrm{Hz} \rightarrow 57.6\,\mathrm{kHz}$) Across Forcing Amplitudes",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig2_path = FIGURES_DIR / "global_psd_full_nyquist_overlay.png"
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    print(f"Saved Full-Nyquist global evolution overlay to {fig2_path}", flush=True)

    # Save Full-Nyquist Scorecard CSV
    import csv
    scorecard_full_csv = OUTPUT_DIR / "scorecard_full_nyquist.csv"
    with open(scorecard_full_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Condition", "Forcing_Vpp", "Type", "Energy_Calib", "Corr_Full_Nyquist", "Corr_Wave_50_1000Hz", "Corr_HF_Cascade_1k_57k"])
        for c in CONDITIONS:
            r = results[c]
            tag = "Held-Out Zero-Shot" if r["is_held_out"] else "Training Condition"
            writer.writerow([c, f"{r['forcing_vpp']:.2f}", tag, f"{r['e_calib']:.3f}", f"{r['corr_full']:.4f}", f"{r['corr_wave']:.4f}", f"{r['corr_hf']:.4f}"])
    print(f"Saved scorecard to {scorecard_full_csv}", flush=True)

    # Copy figures and CSV to conversation artifact directory
    import shutil
    shutil.copy(fig1_path, ARTIFACT_DIR / fig1_path.name)
    shutil.copy(fig2_path, ARTIFACT_DIR / fig2_path.name)
    shutil.copy(scorecard_full_csv, ARTIFACT_DIR / scorecard_full_csv.name)
    print(f"Copied figures to artifact directory {ARTIFACT_DIR}", flush=True)


if __name__ == "__main__":
    main()
