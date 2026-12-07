"""Evaluate saved Baseline vs. Bessel-Locked 3-Family models on a 16-path ensemble against All-16 Median & Train-Mean 0p08 PSDs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.signal import butter, sosfiltfilt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.frequency_hybrid.study import write_json
from modelling.neural_sde.train import load_model

DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
PROTO_ROOT = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto"
SHARED_BASIS = PROTO_ROOT / "shared_pod_r200.h5"
EXP = "0p08"


def rollout_ensemble(model_dir: Path, n_paths: int = 16, scored_len: int = 51232, seed: int = 77) -> tuple[np.ndarray, float]:
    """Generate an n_paths autonomous hybrid ensemble (stationary interior of length scored_len)."""
    osc_dir = model_dir / "oscillators"
    manifest_path = model_dir / "remainder_data/data/manifest.json"
    intrinsic_pt = model_dir / "checkpoint/best_intrinsic.pt"

    with open(manifest_path) as f:
        manifest = json.load(f)
    edge = max(int(manifest["edge_samples"]), 14384)
    fs = float(manifest["fs"])
    horizon = scored_len + 2 * edge

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()

    data_dir = manifest_path.parent
    train_keys = [
        next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))
        for r in range(1, 13)
    ]
    rem_data = [np.load(data_dir / manifest["records"][k]["files"]["remainder"]["path"]) for k in train_keys]

    h_steps = model.config.history_steps
    inits = torch.tensor(np.stack([rem_data[i % len(rem_data)][h_steps] for i in range(n_paths)]),
                         dtype=torch.float32, device=device)
    hists = torch.tensor(np.stack([rem_data[i % len(rem_data)][h_steps - 1::-1].copy() for i in range(n_paths)]),
                         dtype=torch.float32, device=device)

    gen = torch.Generator(device=device).manual_seed(seed)
    state = inits[:, None, :].clone()
    history = hists[:, None, :h_steps].clone()
    vel = model._frame_velocity(state, history)
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    tcn_cache = model.new_tcn_cache()

    states = [state]
    with torch.no_grad():
        for _ in range(horizon):
            noise = torch.randn(state.shape, device=device, dtype=state.dtype, generator=gen)
            bm, nf = model.velocity_base_step_distribution(state, history, vel, tcn_cache=tcn_cache)
            vel = bm + torch.matmul(noise, nf.T)
            state = state + step_size * vel
            history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
            states.append(state)

    gen_rem = torch.stack(states, dim=2).cpu().numpy()[:, 0, edge:edge + scored_len, :]

    _, models_bank = load_bank(osc_dir)
    bank_draw = np.zeros((n_paths, scored_len, 10), dtype=np.float64)
    overlap = 0.0578
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(
            int(m.get("filter_order", 4)),
            [max(10.0, low - overlap * width), high + overlap * width],
            btype="bandpass", fs=fs, output="sos",
        )
        raw_sim = simulate_complex_band(m, horizon, paths=n_paths, seed=2000 + seed + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + scored_len, :]
        bank_draw += filt

    return gen_rem + bank_draw, fs


def psd_metrics(f: np.ndarray, p_model: np.ndarray, p_ref: np.ndarray,
                v_model: np.ndarray, v_ref: np.ndarray,
                hi_hz: float = 1050.0) -> dict:
    """Compute modal variance ratios, decade-integrated full-band error, in-band RMSE, and detrended peak r."""
    edges = 10.0 ** np.arange(np.log10(max(float(f[1]), 10.0)), np.log10(float(f[-1])) + 1e-9, 0.5)
    df = float(f[1] - f[0])
    inband = (f >= 60.0) & (f <= hi_hz)
    inband_ext = (f >= 60.0) & (f <= 1450.0)
    fullband_dec, rmse_db, rmse_ext_db, peak_r, peak_ext_r = [], [], [], [], []
    for m in range(10):
        # Decade-integrated band error (matching modal_psd metric convention: 2 bins/decade)
        dec_errs = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            bm = (f >= lo) & (f < hi)
            if not np.any(bm):
                continue
            pm_int = float(np.sum(p_model[bm, m]) * df)
            pr_int = float(np.sum(p_ref[bm, m]) * df)
            dec_errs.append(abs(np.log10(max(pm_int, 1e-30) / max(pr_int, 1e-30))))
        fullband_dec.append(float(np.mean(dec_errs)))

        # 60-1050 Hz log10 PSD RMSE [dB] and peak-shape correlation
        rmse_db.append(float(10.0 * np.sqrt(np.mean((np.log10(p_model[inband, m]) - np.log10(p_ref[inband, m])) ** 2))))
        lm = np.log10(p_model[inband, m]) - np.polyval(np.polyfit(f[inband], np.log10(p_model[inband, m]), 1), f[inband])
        lr = np.log10(p_ref[inband, m]) - np.polyval(np.polyfit(f[inband], np.log10(p_ref[inband, m]), 1), f[inband])
        peak_r.append(float(np.corrcoef(lm, lr)[0, 1]))

        # Extended 60-1450 Hz log10 PSD RMSE [dB] and peak-shape correlation
        rmse_ext_db.append(float(10.0 * np.sqrt(np.mean((np.log10(p_model[inband_ext, m]) - np.log10(p_ref[inband_ext, m])) ** 2))))
        lme = np.log10(p_model[inband_ext, m]) - np.polyval(np.polyfit(f[inband_ext], np.log10(p_model[inband_ext, m]), 1), f[inband_ext])
        lre = np.log10(p_ref[inband_ext, m]) - np.polyval(np.polyfit(f[inband_ext], np.log10(p_ref[inband_ext, m]), 1), f[inband_ext])
        peak_ext_r.append(float(np.corrcoef(lme, lre)[0, 1]))

    return dict(
        var_ratios=(v_model / np.maximum(v_ref, 1e-30)).tolist(),
        fullband_decades=fullband_dec,
        inband_rmse_db=rmse_db,
        detrended_peak_r=peak_r,
        ext1450_rmse_db=rmse_ext_db,
        ext1450_peak_r=peak_ext_r,
    )


def main():
    scored_len = 51232
    start_idx = 14384

    data = SharedPODTrainingData(
        EXP, 10, data_root=str(DATA_ROOT), shared_basis=str(SHARED_BASIS),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions

    # Read matching interior segments across all 16 real 0p08 repetitions
    real_trajs = np.stack([data.read_coordinates(name, start_idx, start_idx + scored_len)[1] for name in all_names])
    f_w, p_real_all = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)

    p_real_med = np.median(p_real_all, axis=0)
    p_real_q25 = np.quantile(p_real_all, 0.25, axis=0)
    p_real_q75 = np.quantile(p_real_all, 0.75, axis=0)
    p_real_q10 = np.quantile(p_real_all, 0.10, axis=0)
    p_real_q90 = np.quantile(p_real_all, 0.90, axis=0)
    p_train_mean = np.mean(p_real_all[:12], axis=0)

    # Energies (>50 Hz) & modal variances across real 16 reps
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    with h5py.File(SHARED_BASIS, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)

    def energy_hp50(arr):
        hp = sosfiltfilt(sos50, arr, axis=1)
        per_rep_E = np.array([
            float(np.mean(compute_energies(hp[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
            for i in range(len(arr))
        ])
        per_rep_var = np.var(hp, axis=1)  # (N, 10)
        return per_rep_E, per_rep_var

    E_real, v_real = energy_hp50(real_trajs)
    E_real_med = float(np.median(E_real))
    E_train_mean = float(np.mean(E_real[:12]))
    v_real_med = np.median(v_real, axis=0)
    v_train_mean = np.mean(v_real[:12], axis=0)

    print("Generating 16-path autonomous rollouts from saved Baseline, Bessel v1, and Bessel v2 checkpoints...")
    ens_base, _ = rollout_ensemble(PROTO_ROOT / "baseline_1family", n_paths=16, scored_len=scored_len, seed=101)
    ens_v1, _ = rollout_ensemble(PROTO_ROOT / "bessel_3family", n_paths=16, scored_len=scored_len, seed=101)
    has_v2 = (PROTO_ROOT / "bessel_3family_v2/checkpoint/best_intrinsic.pt").exists()
    ens_v2 = rollout_ensemble(PROTO_ROOT / "bessel_3family_v2", n_paths=16, scored_len=scored_len, seed=101)[0] if has_v2 else None

    _, p_base_all = signal.welch(ens_base, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    _, p_v1_all = signal.welch(ens_v1, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_base = np.mean(p_base_all, axis=0)
    p_v1 = np.mean(p_v1_all, axis=0)

    E_base, v_base = energy_hp50(ens_base)
    E_v1, v_v1 = energy_hp50(ens_v1)
    v_base_mean = np.mean(v_base, axis=0)
    v_v1_mean = np.mean(v_v1, axis=0)

    m_base_med = psd_metrics(f_w, p_base, p_real_med, v_base_mean, v_real_med)
    m_v1_med = psd_metrics(f_w, p_v1, p_real_med, v_v1_mean, v_real_med)
    m_base_trm = psd_metrics(f_w, p_base, p_train_mean, v_base_mean, v_train_mean)
    m_v1_trm = psd_metrics(f_w, p_v1, p_train_mean, v_v1_mean, v_train_mean)

    if has_v2:
        _, p_v2_all = signal.welch(ens_v2, fs=fs, nperseg=8192, noverlap=4096, axis=1)
        p_v2 = np.mean(p_v2_all, axis=0)
        E_v2, v_v2 = energy_hp50(ens_v2)
        v_v2_mean = np.mean(v_v2, axis=0)
        m_v2_med = psd_metrics(f_w, p_v2, p_real_med, v_v2_mean, v_real_med)
        m_v2_trm = psd_metrics(f_w, p_v2, p_train_mean, v_v2_mean, v_train_mean)

    print("\n" + "=" * 108)
    print("0p08 16-PATH ENSEMBLE COMPARISON AGAINST ALL-16 MEDIAN & TRAIN(1-12) MEAN")
    print("=" * 108)
    e_v2_str = f" | Bessel-v2={np.mean(E_v2):.2f} pJ" if has_v2 else ""
    print(f"Capillary Energy (>50 Hz): All-16 Median={E_real_med:.2f} pJ (IQR [{np.quantile(E_real,0.25):.2f}, {np.quantile(E_real,0.75):.2f}]), "
          f"Train(1-12) Mean={E_train_mean:.2f} pJ | Baseline={np.mean(E_base):.2f} pJ | Bessel-v1={np.mean(E_v1):.2f} pJ{e_v2_str}")

    if has_v2:
        print("\n--- vs. All-16 Median PSD (Base -> Bessel v1 -> Bessel v2) ---")
        print("Mode | VarRatio (Base / v1 / v2) | Full-Band [dec] | 60-1050 Hz RMSE | 60-1450 Hz RMSE | 60-1450 Peak r")
        print("-" * 108)
        for m in range(10):
            print(f" M{m+1:2d} | {m_base_med['var_ratios'][m]:4.2f} / {m_v1_med['var_ratios'][m]:4.2f} / {m_v2_med['var_ratios'][m]:4.2f}  | "
                  f"{m_base_med['fullband_decades'][m]:.3f}/{m_v1_med['fullband_decades'][m]:.3f}/{m_v2_med['fullband_decades'][m]:.3f} | "
                  f"{m_base_med['inband_rmse_db'][m]:4.2f}/{m_v1_med['inband_rmse_db'][m]:4.2f}/{m_v2_med['inband_rmse_db'][m]:4.2f} dB | "
                  f"{m_base_med['ext1450_rmse_db'][m]:4.2f}/{m_v1_med['ext1450_rmse_db'][m]:4.2f}/{m_v2_med['ext1450_rmse_db'][m]:4.2f} dB | "
                  f"{m_base_med['ext1450_peak_r'][m]:+.2f}/{m_v1_med['ext1450_peak_r'][m]:+.2f}/{m_v2_med['ext1450_peak_r'][m]:+.2f}")

        print("\n--- vs. Train(1-12) Mean PSD (Base -> Bessel v1 -> Bessel v2) ---")
        print("Mode | VarRatio (Base / v1 / v2) | Full-Band [dec] | 60-1050 Hz RMSE | 60-1450 Hz RMSE | 60-1450 Peak r")
        print("-" * 108)
        for m in range(10):
            print(f" M{m+1:2d} | {m_base_trm['var_ratios'][m]:4.2f} / {m_v1_trm['var_ratios'][m]:4.2f} / {m_v2_trm['var_ratios'][m]:4.2f}  | "
                  f"{m_base_trm['fullband_decades'][m]:.3f}/{m_v1_trm['fullband_decades'][m]:.3f}/{m_v2_trm['fullband_decades'][m]:.3f} | "
                  f"{m_base_trm['inband_rmse_db'][m]:4.2f}/{m_v1_trm['inband_rmse_db'][m]:4.2f}/{m_v2_trm['inband_rmse_db'][m]:4.2f} dB | "
                  f"{m_base_trm['ext1450_rmse_db'][m]:4.2f}/{m_v1_trm['ext1450_rmse_db'][m]:4.2f}/{m_v2_trm['ext1450_rmse_db'][m]:4.2f} dB | "
                  f"{m_base_trm['ext1450_peak_r'][m]:+.2f}/{m_v1_trm['ext1450_peak_r'][m]:+.2f}/{m_v2_trm['ext1450_peak_r'][m]:+.2f}")

    # Plot Modes 1..6 against All-16 Median + IQR/q10-90 + Train Mean
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.8), sharex=True)
    titles = [
        "POD Mode 1 (Piston m=0)", "POD Mode 2 (Tilt cos/y m=1)", "POD Mode 3 (Tilt sin/x m=1)",
        "POD Mode 4 (Radial Curvature)", "POD Mode 5 (Saddle xy m=2)", "POD Mode 6 (Saddle x²-y² m=2)",
    ]
    for idx, ax in enumerate(axes.ravel()):
        ax.fill_between(f_w, p_real_q10[:, idx], p_real_q90[:, idx], color="#d9d9d9", alpha=0.45,
                        label="Real 0p08 q10–q90 (16 reps)" if idx == 0 else None)
        ax.fill_between(f_w, p_real_q25[:, idx], p_real_q75[:, idx], color="#9e9e9e", alpha=0.45,
                        label="Real 0p08 IQR (q25–q75)" if idx == 0 else None)
        ax.semilogy(f_w, p_real_med[:, idx], "k", lw=1.6, label="Real 0p08 Median (16 reps)")
        ax.semilogy(f_w, p_train_mean[:, idx], "k:", lw=1.3, label="Train(1–12) Mean" if idx == 0 else None)
        ax.semilogy(f_w, p_base[:, idx], "#1f77b4", lw=1.15, ls="--", alpha=0.85,
                    label=f"Baseline ({m_base_med['ext1450_rmse_db'][idx]:.1f} dB, r={m_base_med['ext1450_peak_r'][idx]:+.2f})")
        if has_v2:
            ax.semilogy(f_w, p_v1[:, idx], "#ff7f0e", lw=1.0, ls="-.", alpha=0.75,
                        label=f"Bessel v1 ({m_v1_med['ext1450_rmse_db'][idx]:.1f} dB, r={m_v1_med['ext1450_peak_r'][idx]:+.2f})")
            ax.semilogy(f_w, p_v2[:, idx], "#d62728", lw=1.45,
                        label=f"Bessel v2 ({m_v2_med['ext1450_rmse_db'][idx]:.1f} dB, r={m_v2_med['ext1450_peak_r'][idx]:+.2f})")
            ax.set_xlim(50, 1600)
        else:
            ax.semilogy(f_w, p_v1[:, idx], "#d62728", lw=1.4,
                        label=f"Bessel 3-Fam ({m_v1_med['inband_rmse_db'][idx]:.1f} dB, r={m_v1_med['detrended_peak_r'][idx]:+.2f})")
            ax.set_xlim(50, 1200)
        ax.set_ylim(2e-1, 3e5 if idx < 3 else 3e3)
        ax.set_title(titles[idx], fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.3, loc="upper right", frameon=True)
        if idx >= 3:
            ax.set_xlabel("Frequency [Hz]")
        if idx % 3 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]")

    tag_title = "Baseline vs. Bessel v1 (≤1 kHz) vs. Bessel v2 (≤1.5 kHz + M1/M4)" if has_v2 else "Baseline vs. Bessel 3-Fam"
    fig.suptitle(
        f"Clean 0p08 16-Path Autonomous Ensemble vs. All-16 Median & IQR ({tag_title})",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout()
    suffix = "_v2" if has_v2 else ""
    fig.savefig(PROTO_ROOT / f"comparison_modes1_6{suffix}_vs_median.png", dpi=250)
    fig.savefig(PROJECT_ROOT / f"thesis_notes/figures/bessel_3family{suffix}_0p08_ensemble_vs_median.pdf")
    art_path = Path(f"/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee/bessel_3family{suffix}_0p08_ensemble_vs_median.png")
    fig.savefig(art_path, dpi=250)

    out_dict = dict(
        energy_hp50_pJ=dict(
            all16_median=E_real_med,
            all16_q25=float(np.quantile(E_real, 0.25)),
            all16_q75=float(np.quantile(E_real, 0.75)),
            train12_mean=E_train_mean,
            baseline_16path_mean=float(np.mean(E_base)),
            bessel_v1_16path_mean=float(np.mean(E_v1)),
        ),
        vs_all16_median=dict(baseline=m_base_med, bessel_v1=m_v1_med),
        vs_train12_mean=dict(baseline=m_base_trm, bessel_v1=m_v1_trm),
    )
    if has_v2:
        out_dict["energy_hp50_pJ"]["bessel_v2_16path_mean"] = float(np.mean(E_v2))
        out_dict["vs_all16_median"]["bessel_v2"] = m_v2_med
        out_dict["vs_train12_mean"]["bessel_v2"] = m_v2_trm

    write_json(PROTO_ROOT / f"comparison_ensemble{suffix}_vs_median.json", out_dict)
    print(f"\nSaved figure to {art_path}")


if __name__ == "__main__":
    main()
