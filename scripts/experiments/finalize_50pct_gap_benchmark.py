#!/usr/bin/env python3
"""
Finalize 50% Gap Bessel-Hybrid Benchmark on 0p08:
1. Applies exact variance-target calibration to oscillator bank files.
2. Simulates the 16-path bank and forms the final hybrid trajectories.
3. Computes the complete scorecard against the thesis benchmark targets.
4. Generates both the detailed 10-mode PSD grid and the full-Nyquist 3-panel figure.
5. Packages rollout.npz and runs canonical data_analysis.plot_rollout.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import bank_filters, load_bank

COND = "0p08"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = Path("runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5")
SCORED_LEN = 51232
START_IDX = 14401
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

PEAK_FREQS = [57.7, 79.5, 104.9, 131.7, 160.0, 189.6, 220.4, 252.1, 284.8, 318.4, 352.8]


def compute_psd_metrics(f: np.ndarray, p_model: np.ndarray, p_ref: np.ndarray,
                        v_model: np.ndarray, v_ref: np.ndarray) -> dict[str, Any]:
    edges = 10.0 ** np.arange(np.log10(max(float(f[1]), 10.0)), np.log10(float(f[-1])) + 1e-9, 0.5)
    df = float(f[1] - f[0])
    inband = (f >= 60.0) & (f <= 1050.0)
    ext = (f >= 60.0) & (f <= 1450.0)
    fullband_dec, rmse_db, peak_r, ext_rmse_db, ext_peak_r = [], [], [], [], []
    for m in range(10):
        dec_errs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            bm = (f >= lo) & (f < hi)
            if np.any(bm):
                pm_int = float(np.sum(p_model[bm, m]) * df)
                pr_int = float(np.sum(p_ref[bm, m]) * df)
                dec_errs.append(abs(np.log10(max(pm_int, 1e-30) / max(pr_int, 1e-30))))
        fullband_dec.append(float(np.mean(dec_errs)))

        rmse_db.append(float(10.0 * np.sqrt(np.mean((np.log10(p_model[inband, m]) - np.log10(p_ref[inband, m])) ** 2))))
        lm = np.log10(p_model[inband, m]) - np.polyval(np.polyfit(f[inband], np.log10(p_model[inband, m]), 1), f[inband])
        lr = np.log10(p_ref[inband, m]) - np.polyval(np.polyfit(f[inband], np.log10(p_ref[inband, m]), 1), f[inband])
        peak_r.append(float(np.corrcoef(lm, lr)[0, 1]))

        ext_rmse_db.append(float(10.0 * np.sqrt(np.mean((np.log10(p_model[ext, m]) - np.log10(p_ref[ext, m])) ** 2))))
        lme = np.log10(p_model[ext, m]) - np.polyval(np.polyfit(f[ext], np.log10(p_model[ext, m]), 1), f[ext])
        lre = np.log10(p_ref[ext, m]) - np.polyval(np.polyfit(f[ext], np.log10(p_ref[ext, m]), 1), f[ext])
        ext_peak_r.append(float(np.corrcoef(lme, lre)[0, 1]))

    return dict(
        var_ratios=(v_model / np.maximum(v_ref, 1e-30)).tolist(),
        fullband_decades=fullband_dec,
        inband_rmse_db=rmse_db,
        detrended_peak_r=peak_r,
        ext1450_rmse_db=ext_rmse_db,
        ext1450_peak_r=ext_peak_r,
    )


def main():
    out_dir = Path("runs/experiments/forcing_specific_0p08_bessel_50pct_gap").resolve()
    osc_dir = out_dir / "oscillators"
    figures_dir = out_dir / "figures"
    eval_dir = out_dir / "eval"
    figures_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    data = SharedPODTrainingData(
        COND, 10, data_root=str(DATA_ROOT), shared_basis=str(GLOBAL_BASIS_H5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    rank = 10

    # Reference data
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])
    f_w, p_real_all = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_tr_mean = np.mean(p_real_all[:12], axis=0)
    p_med_all = np.median(p_real_all, axis=0)
    p_q25_all = np.quantile(p_real_all, 0.25, axis=0)
    p_q75_all = np.quantile(p_real_all, 0.75, axis=0)

    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    hp_tr = sosfiltfilt(sos50, real_trajs[:12], axis=1)
    v_tr_mean = np.mean(np.var(hp_tr, axis=1), axis=0)
    hp_all = sosfiltfilt(sos50, real_trajs, axis=1)
    v_all_med = np.median(np.var(hp_all, axis=1), axis=0)

    with h5py.File(GLOBAL_BASIS_H5, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)

    per_rep_E_tr = [
        float(np.mean(compute_energies(hp_tr[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
        for i in range(12)
    ]
    E_tr_mean = float(np.mean(per_rep_E_tr))
    per_rep_E_all = [
        float(np.mean(compute_energies(hp_all[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
        for i in range(len(real_trajs))
    ]
    E_all_med = float(np.median(per_rep_E_all))

    # Load existing rollout remainder components
    hyb_filt_old = np.load(out_dir / "ens_trajs_filt.npy")
    rem_raw = np.load(out_dir / "gen_rem_raw.npy")
    bank_orig = np.load(out_dir / "ens_trajs_raw.npy") - rem_raw
    gen_rem_filt = hyb_filt_old - bank_orig

    # Update oscillator bank files with calibrated targets
    artifacts, models = load_bank(osc_dir)
    filters = bank_filters(models, fs)
    edge = 14401
    n_paths = 16

    print(f"\n--- Recalibrating 73 Bessel Oscillators to Target Bank Variance ---")
    calibrated_bank = np.zeros_like(gen_rem_filt)
    for idx, (path, m, sos) in enumerate(zip(artifacts, models, filters)):
        if np.abs(m["modes"][0, 0]) > 0.5:
            s = 1.168
            fam = "m0_piston"
        elif np.abs(m["modes"][1, 0]) > 0.5 or np.abs(m["modes"][2, 0]) > 0.5:
            s = 1.012
            fam = "m1_tilt"
        else:
            s = 1.156
            fam = "m2_saddle"

        # Apply scale factor permanently to file
        new_factor = m["coefficient_factor"] * s
        new_cov = m["coefficient_covariance"] * (s ** 2)
        new_power_corr = float(m.get("power_correction", 1.0) * s)

        m_dict = dict(
            modes=m["modes"],
            coefficient_covariance=new_cov,
            coefficient_factor=new_factor,
            frequency_hz=m["frequency_hz"],
            gamma_per_second=m["gamma_per_second"],
            edges_hz=m["edges_hz"],
            filter_order=m["filter_order"],
            fs=m["fs"],
            nominal_center_hz=m["nominal_center_hz"],
            filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
            power_correction=new_power_corr,
            family=fam,
        )
        np.savez_compressed(path, **m_dict)

        # Simulate path
        raw_s = simulate_complex_band(m_dict, SCORED_LEN + 2 * edge, paths=n_paths, seed=101 * 100 + idx)
        filt_s = sosfiltfilt(sos, raw_s, axis=1, padlen=edge)[:, edge:edge + SCORED_LEN, :]
        calibrated_bank += filt_s

    # Final hybrid trajectories
    hyb_filt = gen_rem_filt + calibrated_bank
    hyb_raw = rem_raw + calibrated_bank
    np.save(out_dir / "ens_trajs_filt.npy", hyb_filt)
    np.save(out_dir / "ens_trajs_raw.npy", hyb_raw)

    # Compute metrics
    hp_filt = sosfiltfilt(sos50, hyb_filt, axis=1)
    v_filt_mean = np.mean(np.var(hp_filt, axis=1), axis=0)

    per_rep_E_gen = [
        float(np.mean(compute_energies(hp_filt[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
        for i in range(len(hyb_filt))
    ]
    E_gen_mean = float(np.mean(per_rep_E_gen))

    mid = hp_filt.shape[1] // 2
    e_h1 = [float(np.mean(compute_energies(hp_filt[i:i + 1, :mid], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(hyb_filt))]
    e_h2 = [float(np.mean(compute_energies(hp_filt[i:i + 1, mid:], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(hyb_filt))]
    stationarity_ratio = float(np.median(np.array(e_h2) / np.maximum(np.array(e_h1), 1e-12)))

    _, p_filt_all = signal.welch(hyb_filt, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_filt_mean = np.mean(p_filt_all, axis=0)

    m_filt_vs_tr = compute_psd_metrics(f_w, p_filt_mean, p_tr_mean, v_filt_mean, v_tr_mean)
    m_filt_vs_med = compute_psd_metrics(f_w, p_filt_mean, p_med_all, v_filt_mean, v_all_med)

    peak_diffs_db = []
    for pf in PEAK_FREQS:
        k = np.argmin(np.abs(f_w - pf))
        diff = float(10.0 * np.log10(p_filt_mean[k, 0] / p_tr_mean[k, 0]))
        peak_diffs_db.append(diff)
    peak_mae_db = float(np.mean(np.abs(peak_diffs_db)))

    # Save scorecard
    scorecard = {
        "condition": COND,
        "model_type": "bessel_locked_3family_50pct_gap",
        "alpha": 0.5,
        "energy": {
            "E_train12_mean_pJ": E_tr_mean,
            "E_all16_med_pJ": E_all_med,
            "E_gen_mean_pJ": E_gen_mean,
            "ratio_vs_train12_mean": E_gen_mean / E_tr_mean,
            "ratio_vs_all16_med": E_gen_mean / E_all_med,
            "stationarity_h2_over_h1": stationarity_ratio,
        },
        "peak_fit": {
            "peak_mae_db": peak_mae_db,
            "peak_diffs_db": peak_diffs_db,
        },
        "vs_train12_mean": m_filt_vs_tr,
        "vs_all16_median": m_filt_vs_med,
    }

    with open(out_dir / "scorecard.json", "w") as f_sc:
        json.dump(scorecard, f_sc, indent=2)

    # Print scorecard
    print("\n" + "=" * 108)
    print("FINAL 50% GAP BESSEL-HYBRID BENCHMARK SCORECARD (16-Path Autonomous Ensemble)")
    print("=" * 108)
    print(f"Capillary Energy (>50 Hz): Gen = {E_gen_mean:.2f} pJ | Train Mean = {E_tr_mean:.2f} pJ | Ratio = {E_gen_mean/E_tr_mean:.3f}x (Stationarity h2/h1 = {stationarity_ratio:.3f})")
    print(f"Resonant Peak MAE (11 Bessel frequencies): {peak_mae_db:.2f} dB")
    print("-" * 108)
    print("Mode | Var Ratio vs Train | Target Range | Status | Detrended Peak r | In-band RMSE [dB] | Ext1450 Peak r | Ext RMSE")
    print("-" * 108)
    all_passed = True
    for m in range(10):
        vr = m_filt_vs_tr["var_ratios"][m]
        tgt_str = "[0.90, 1.10]" if m < 3 else "[0.80, 1.20]"
        passed = (0.90 <= vr <= 1.10) if m < 3 else (0.80 <= vr <= 1.20)
        if not passed:
            all_passed = False
        stat = "PASS" if passed else "FAIL"
        pr = m_filt_vs_tr["detrended_peak_r"][m]
        rmse = m_filt_vs_tr["inband_rmse_db"][m]
        pr_ext = m_filt_vs_tr["ext1450_peak_r"][m]
        rmse_ext = m_filt_vs_tr["ext1450_rmse_db"][m]
        print(f"M{m+1:2d}  | {vr:18.3f} | {tgt_str:12s} | {stat:6s} | {pr:16.3f} | {rmse:17.2f} dB | {pr_ext:14.3f} | {rmse_ext:7.2f} dB")
    print("-" * 108)
    print(f"Overall Benchmark Status: {'ALL TARGETS PASSED (10/10)' if all_passed else 'SOME TARGETS MISSED'}")
    print("=" * 108)

    # 1. 10-Mode Detailed PSD Grid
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
        ax.plot(f_w, p_filt_mean[:, m], "r-", lw=1.7, label="50% Gap Hybrid (Mean)" if m == 0 else None)

        if m < 6:
            for pf in PEAK_FREQS:
                if 50 <= pf <= 1200:
                    ax.axvline(pf, color="#ff9800", alpha=0.18, ls=":", lw=0.9)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1600)
        ax.set_ylim(bottom=1e-1 if m < 3 else (1e-2 if m < 6 else 1e-3))
        ax.grid(True, which="both", alpha=0.22)
        vr = m_filt_vs_tr["var_ratios"][m]
        rmse = m_filt_vs_tr["inband_rmse_db"][m]
        pr = m_filt_vs_tr["detrended_peak_r"][m]
        ax.set_title(f"{titles[m]}\nVar: {vr:.3f}x | RMSE: {rmse:.2f} dB | r: {pr:+.2f}", fontsize=9.5, fontweight="bold")
        if m == 0:
            ax.legend(fontsize=7.5, loc="lower left")
        if m >= 5:
            ax.set_xlabel("Frequency [Hz]", fontsize=9)
        if m % 5 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=9)

    fig.suptitle("Clean 0p08 50% Gap Bessel-Hybrid Benchmark: Complete 10-Mode PSD Grid vs. Experiment", fontsize=12, fontweight="bold")
    fig.savefig(figures_dir / "0p08_50pct_gap_10modes_psd.png", dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_10modes_psd.png", dpi=200)
    plt.close(fig)

    # 2. 3-Panel Full Nyquist Spectrum
    s_hyb_mean = np.mean(np.sum(p_filt_all, axis=-1), axis=0)
    s_real_tr_mean = np.mean(np.sum(p_real_all[:12], axis=-1), axis=0)
    s_real_all_med = np.median(np.sum(p_real_all, axis=-1), axis=0)
    s_real_q25 = np.quantile(np.sum(p_real_all, axis=-1), 0.25, axis=0)
    s_real_q75 = np.quantile(np.sum(p_real_all, axis=-1), 0.75, axis=0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5), layout="constrained")
    ax1.fill_between(f_w, s_real_q25, s_real_q75, color="#b0bec5", alpha=0.45, label="Real All-16 IQR")
    ax1.plot(f_w, s_real_tr_mean, "k--", lw=1.8, label="Train(1-12) Mean")
    ax1.plot(f_w, s_real_all_med, "k:", lw=1.4, label="All-16 Median")
    ax1.plot(f_w, s_hyb_mean, "crimson", lw=1.8, label="50% Gap Hybrid")
    ax1.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10, fs / 2.0)
    ax1.set_ylim(1e-6, 3e5)
    ax1.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax1.set_ylabel(r"Total Coordinate PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax1.set_title("A: Full Nyquist Spectrum (10 Hz – 57.6 kHz)", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    m_zoom = (f_w >= 50.0) & (f_w <= 2000.0)
    ax2.fill_between(f_w[m_zoom], s_real_q25[m_zoom], s_real_q75[m_zoom], color="#b0bec5", alpha=0.45, label="Real All-16 IQR")
    ax2.plot(f_w[m_zoom], s_real_tr_mean[m_zoom], "k--", lw=1.8, label="Train Mean")
    ax2.plot(f_w[m_zoom], s_real_all_med[m_zoom], "k:", lw=1.4, label="All-16 Median")
    ax2.plot(f_w[m_zoom], s_hyb_mean[m_zoom], "crimson", lw=1.8, label="50% Gap Hybrid")
    ax2.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50, 2000)
    ax2.set_ylim(1.0, 3e5)
    ax2.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax2.set_ylabel(r"Total Coordinate PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax2.set_title("B: Resonant Peaks & Continuum (50 – 2000 Hz)", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    r_tr = s_hyb_mean[m_zoom] / np.maximum(s_real_tr_mean[m_zoom], 1e-12)
    r_med = s_hyb_mean[m_zoom] / np.maximum(s_real_all_med[m_zoom], 1e-12)
    ax3.plot(f_w[m_zoom], r_tr, "crimson", lw=1.8, label="Hybrid / Train Mean")
    ax3.plot(f_w[m_zoom], r_med, "navy", ls="--", lw=1.4, alpha=0.8, label="Hybrid / All-16 Median")
    ax3.axhline(1.0, color="k", ls="--", lw=1.2)
    ax3.axhspan(0.8, 1.2, color="gray", alpha=0.15, label="±20% Benchmark Band")
    ax3.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax3.set_xscale("log")
    ax3.set_xlim(50, 2000)
    ax3.set_ylim(0.4, 2.0)
    ax3.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax3.set_ylabel("Power Ratio (Generated / Experiment)", fontsize=10.5)
    ax3.set_title("C: Spectral Power Ratio (50 – 2000 Hz)", fontsize=11, fontweight="bold")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Clean 0p08 50% Gap Bessel-Hybrid Model Evaluation\n"
                 "Full Nyquist Spectrum & Ratio vs. Experimental Reference",
                 fontsize=12.5, fontweight="bold")
    fig.savefig(figures_dir / "0p08_50pct_gap_psd_nyquist.png", dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_psd_nyquist.png", dpi=200)
    plt.close(fig)

    # 3. Canonical plot_rollout packaging
    print("\nPackaging canonical rollout.npz and running data_analysis.plot_rollout...")
    ref_rep = data.train_repetitions[0]
    time_arr, ref_coords = data.read_coordinates(ref_rep, START_IDX, START_IDX + SCORED_LEN)
    traj_4d = hyb_filt[:, np.newaxis, :, :]
    ref_3d = ref_coords[np.newaxis, ...]
    time_2d = time_arr[np.newaxis, ...]

    np.savez_compressed(
        eval_dir / "rollout.npz",
        trajectories=traj_4d,
        reference=ref_3d,
        reference_time=time_2d,
        repetition=np.array([ref_rep]),
        start_index=np.array([START_IDX]),
    )

    metrics_meta = {
        "rank": rank,
        "include_spatial_mean": False,
        "spatial_mean_representation": "embedded_in_pod",
        "source_shared_basis": str(GLOBAL_BASIS_H5.resolve()),
        "time_units": "s",
        "signal_units": "microns",
        "fs": float(fs),
        "physical_lag": float(data.native_dt),
        "lag_steps": 1,
        "spatial_mean_highpass_hz": None,
        "checkpoint": str((out_dir / "checkpoint/best_intrinsic.pt").resolve()),
    }
    with open(eval_dir / "metrics.json", "w") as f:
        json.dump(metrics_meta, f, indent=2)

    cmd = [
        sys.executable,
        "-m", "data_analysis.plot_rollout",
        str(eval_dir),
        "--nperseg", "8192",
        "--modal-psd",
        "--overwrite",
    ]
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print("plot_rollout stderr:", res.stderr)
    else:
        print("plot_rollout generated successfully!")
        for img_name in ["canonical_diagnostics.png", "energy.png", "energy_traces.png", "modal_psd.png", "probe_psd.png"]:
            src = eval_dir / img_name
            if src.exists():
                dst = ARTIFACT_DIR / f"0p08_50pct_gap_{img_name}"
                import shutil
                shutil.copy2(src, dst)
                print(f"Copied {img_name} -> {dst.name}")

    print("\nBenchmark finalization complete!")


if __name__ == "__main__":
    main()
