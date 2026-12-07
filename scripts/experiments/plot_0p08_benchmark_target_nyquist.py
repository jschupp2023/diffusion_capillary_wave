"""Generate 3-panel Full-Nyquist (10 Hz - 57.6 kHz) PSD comparison plot for Target-Calibrated 0p08 Hybrid."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData

MODEL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_benchmark_target"
FIGURES_DIR = MODEL_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"
START_IDX = 14384
SCORED_LEN = 51232
COND = "0p08"


def main():
    ens_trajs = np.load(MODEL_DIR / "ens_trajs.npy")
    rank = ens_trajs.shape[-1]

    data = SharedPODTrainingData(
        COND, rank, data_root=str(DATA_ROOT), shared_basis=str(GLOBAL_BASIS_H5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])

    # Compute Welch spectra (nperseg=8192)
    nperseg = 8192
    f, p_hyb = signal.welch(ens_trajs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    _, p_real = signal.welch(real_trajs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=1)

    # Sum across POD modes to obtain total spatial coordinate power spectrum
    s_hyb_all = np.sum(p_hyb, axis=-1)   # (16, n_freq)
    s_real_all = np.sum(p_real, axis=-1) # (16, n_freq)

    s_hyb_mean = np.mean(s_hyb_all, axis=0)
    s_hyb_med = np.median(s_hyb_all, axis=0)
    s_real_tr_mean = np.mean(s_real_all[:12], axis=0)
    s_real_all_med = np.median(s_real_all, axis=0)
    s_real_q25 = np.quantile(s_real_all, 0.25, axis=0)
    s_real_q75 = np.quantile(s_real_all, 0.75, axis=0)

    # In-band and full metrics
    mask_nyq = (f >= 10.0) & (f <= fs / 2.0)
    log_hyb_nyq = np.log10(np.maximum(s_hyb_mean[mask_nyq], 1e-12))
    log_ref_nyq = np.log10(np.maximum(s_real_tr_mean[mask_nyq], 1e-12))
    r_global = float(np.corrcoef(log_hyb_nyq, log_ref_nyq)[0, 1])
    rmse_nyq_db = float(10.0 * np.sqrt(np.mean((log_hyb_nyq - log_ref_nyq) ** 2)))

    mask_peak = (f >= 60.0) & (f <= 1450.0)
    log_hyb_peak = np.log10(np.maximum(s_hyb_mean[mask_peak], 1e-12))
    log_ref_peak = np.log10(np.maximum(s_real_tr_mean[mask_peak], 1e-12))
    rmse_peak_db = float(10.0 * np.sqrt(np.mean((log_hyb_peak - log_ref_peak) ** 2)))

    # 3-Panel Comprehensive Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5), layout="constrained")

    # Panel 1: Full Nyquist Log-Log (10 Hz to 57.6 kHz)
    ax1.fill_between(f, s_real_q25, s_real_q75, color="#b0bec5", alpha=0.45, label="Real All-16 IQR")
    ax1.plot(f, s_real_tr_mean, "k--", lw=1.8, label="Train(1-12) Mean")
    ax1.plot(f, s_real_all_med, "k:", lw=1.4, label="All-16 Median")
    ax1.plot(f, s_hyb_mean, "crimson", lw=1.8, label=f"Target-Calibrated Hybrid (RMSE={rmse_nyq_db:.2f} dB)")
    ax1.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(10, fs / 2.0)
    ax1.set_ylim(1e-6, 3e5)
    ax1.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax1.set_ylabel(r"Total Coordinate PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax1.set_title(f"A: Full Nyquist Spectrum (10 Hz – 57.6 kHz)\nFull-Band RMSE = {rmse_nyq_db:.2f} dB, Global r = {r_global:.4f}", fontsize=11, fontweight="bold")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel 2: Zoom 50 - 2000 Hz (Peaks & Continuum)
    m_zoom = (f >= 50.0) & (f <= 2000.0)
    ax2.fill_between(f[m_zoom], s_real_q25[m_zoom], s_real_q75[m_zoom], color="#b0bec5", alpha=0.45, label="Real All-16 IQR")
    ax2.plot(f[m_zoom], s_real_tr_mean[m_zoom], "k--", lw=1.8, label="Train Mean")
    ax2.plot(f[m_zoom], s_real_all_med[m_zoom], "k:", lw=1.4, label="All-16 Median")
    ax2.plot(f[m_zoom], s_hyb_mean[m_zoom], "crimson", lw=1.8, label=f"Target-Calibrated Hybrid")
    ax2.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(50, 2000)
    ax2.set_ylim(1.0, 3e5)
    ax2.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax2.set_ylabel(r"Total Coordinate PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10.5)
    ax2.set_title(f"B: Zoom 50 – 2000 Hz (Resonant Peaks & Continuum)\nResonant Band RMSE = {rmse_peak_db:.2f} dB", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Panel 3: Power Ratio Generated / Experiment
    r_tr = s_hyb_mean[m_zoom] / np.maximum(s_real_tr_mean[m_zoom], 1e-12)
    r_med = s_hyb_mean[m_zoom] / np.maximum(s_real_all_med[m_zoom], 1e-12)
    ax3.plot(f[m_zoom], r_tr, "crimson", lw=1.8, label="Hybrid / Train Mean")
    ax3.plot(f[m_zoom], r_med, "navy", ls="--", lw=1.4, alpha=0.8, label="Hybrid / All-16 Median")
    ax3.axhline(1.0, color="k", ls="--", lw=1.2)
    ax3.axhspan(0.8, 1.2, color="gray", alpha=0.15, label="±20% Benchmark Band")
    ax3.axvline(1450.0, color="darkviolet", ls=":", lw=1.3, label="1450 Hz Crossover")
    ax3.set_xscale("log")
    ax3.set_xlim(50, 2000)
    ax3.set_ylim(0.4, 2.0)
    ax3.set_xlabel("Frequency [Hz]", fontsize=10.5)
    ax3.set_ylabel("Power Ratio (Generated / Experiment)", fontsize=10.5)
    ax3.set_title("C: Spectral Power Ratio (50 – 2000 Hz)\nFlat Continuum Across Crossover; No Cliff or Notch", fontsize=11, fontweight="bold")
    ax3.grid(True, which="both", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle("Clean 0p08 Target-Calibrated Bessel-Hybrid Model Evaluation\n"
                 "Full Nyquist Coordinate Spectrum (10 Hz – 57.6 kHz) vs. Experimental Ensemble",
                 fontsize=12.5, fontweight="bold")

    out_fig = FIGURES_DIR / "0p08_benchmark_target_psd_nyquist.png"
    fig.savefig(out_fig, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_benchmark_target_psd_nyquist.png", dpi=200)
    plt.close(fig)
    print(f"Saved full-Nyquist figure to {out_fig} and {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
