"""Cross-condition Stage 2 pipeline: Bessel-Locked 3-Family vs Baseline 1-Family on Global Shared POD.

Uses the single purified equal-energy global Shared POD basis (0p07..0p25, R=200 with exact
2D (G4, G5) curvature/saddle symmetry purification) and exact experimental cavity diameter
D = 9.525 mm (R = 4.7625 mm) across forcing conditions (0p07, 0p08, 0p15, 0p20):

  1. Build canonical per-condition global basis adapter HDF5s via shared_pod_basis.write_output.
  2. Fit both Baseline 1-Family (11 empirical bands) and Bessel-Locked 3-Family v2
     (73 orthogonal oscillators: m=0 on {G1, G4}, m=1 on G2 & G3, m=2 on G5 & G6; R=4.7625 mm).
  3. Prepare remainder data (train 1-12, val 13-14, held-out test 15-16).
  4. Train TCN-15 Neural SDE (SPSD damped_residual + velocity energy score) on remainder.
  5. Calibrate diagonal diffusion with frozen drift on displacement variances [20, 50, 100, 200]
     selected via a fixed seeded 512-window benchmark batch (eliminating minibatch jitter).
  6. Evaluate 16-path autonomous rollouts (~445 ms, 51,232 scored frames) against:
     All-16 Median & IQR, Train(1-12) Mean, Held-Out Val(13-14), and Held-Out Test(15-16),
     plus official plot_rollout on held-out Test(15-16) and rollout stationarity checks.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.signal import butter, sosfiltfilt
from scipy.special import jn_zeros, jnp_zeros
import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
EXPERIMENTS_DIR = Path(__file__).resolve().parent
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.frequency_components import settling_samples
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.data_preparation.shared_pod_basis import (
    discover_repetitions,
    inspect_inputs,
    write_output,
)
from modelling.frequency_hybrid.local_excess import (
    complex_covariance,
    fit_filtered_band,
    local_excess_modes,
    projected_band,
    simulate_complex_band,
)
from modelling.frequency_hybrid.local_excess_remainder import load_bank, prepare_data
from modelling.frequency_hybrid.study import center_weights, matrices, write_json
from modelling.neural_sde.train import load_model
from prototype_bessel_3family_0p08 import (
    BASELINE_CENTERS,
    bessel_dispersion,
    extract_m0_axisymmetric_vector,
    fit_locked_freq_gamma,
    make_bands,
)

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/cross_condition_shared_pod/global_shared_pod_balanced_r200.h5"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

# Exact experimental chamber diameter D = 9.525 mm (3/8 inch) -> R = 4.7625 mm
R_BESSEL_M = 9.525e-3 / 2.0
DEFAULT_CONDITIONS = ["0p07", "0p08", "0p15", "0p20"]
SCORED_LEN = 51232
START_IDX = 14384
ROLLOUT_OVERLAP = 0.0578


def ensure_global_basis_adapter(cond: str, adapter_dir: Path, global_h5: Path = GLOBAL_BASIS_H5) -> Path:
    """Create canonical SharedPOD HDF5 for `cond` using the purified global spatial basis."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    out_path = adapter_dir / f"{cond}_global_shared_pod_r200.h5"
    if out_path.exists():
        return out_path

    with h5py.File(global_h5, "r") as fg:
        u_glob_flat = np.asarray(fg["pod/modes"][:], dtype=np.float64).reshape(200, -1).T  # (40000, 200)
        s_glob = np.asarray(fg["pod/singular_values"][:], dtype=np.float64)

    exp_dir = DATA_ROOT / cond
    paths = discover_repetitions(exp_dir, "pod_2d_r200.h5")
    records, reference = inspect_inputs(paths, 200)
    pooled_energy = float(np.sum(s_glob ** 2))
    dummy_args = SimpleNamespace(
        experiment=cond, solver="exact", oversampling=20, power_iterations=2, seed=12345
    )
    write_output(out_path, records, reference, u_glob_flat, s_glob, pooled_energy, dummy_args)
    return out_path


def _extract_general_excess_mode(freq_sub: np.ndarray, spec_sub: np.ndarray, cw_sub: np.ndarray, fc: float, band: np.ndarray) -> np.ndarray:
    """Extract rank-1 spectral excess mode vector with slope-safe fallback for flat/broad bands."""
    try:
        excess = local_excess_modes(freq_sub, spec_sub, cw_sub, float(fc), tuple(band), energy_fraction=0.95)
        vec = excess["modes"][:, :1]
    except ValueError:
        lo, hi = float(band[0]), float(band[1])
        width = hi - lo
        core = (freq_sub >= fc - 0.25 * width) & (freq_sub <= fc + 0.25 * width)
        if not np.any(core):
            core = (freq_sub >= lo) & (freq_sub <= hi)
        i_lo = int(np.argmin(np.abs(freq_sub - lo)))
        i_hi = int(np.argmin(np.abs(freq_sub - hi)))
        mat = np.mean(spec_sub[core], axis=0) - 0.5 * (spec_sub[i_lo] + spec_sub[i_hi])
        mat = 0.5 * (mat + mat.conj().T)
        evals, evecs = np.linalg.eigh(mat)
        if evals[-1] <= 0:
            cov_mat = np.mean(spec_sub[core], axis=0)
            cov_mat = 0.5 * (cov_mat + cov_mat.conj().T)
            _, evecs = np.linalg.eigh(cov_mat)
        vec = evecs[:, -1:]
    k_max = int(np.argmax(np.abs(vec[:, 0])))
    if vec[k_max, 0].real < 0:
        vec = -vec
    return vec / max(float(np.linalg.norm(vec)), 1e-12)


def _calibrate_power_corr(sub_idx: list[int], comps: list[np.ndarray], coeffs: list[np.ndarray],
                          v_sub: np.ndarray, freq_hz: float, gamma_hz: float, passed_frac: float,
                          band: np.ndarray, order: int, sos: np.ndarray, fs: float, edge: int,
                          seed: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build single-oscillator stats and match simulated filtered variance to empirical variance."""
    coeff_cov, coeff_factor = complex_covariance(coeffs)
    coeff_factor = coeff_factor / np.sqrt(passed_frac)

    temp_model = dict(
        modes=v_sub, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
        frequency_hz=float(freq_hz), gamma_per_second=float(gamma_hz),
        edges_hz=band, filter_order=int(order), fs=fs,
    )
    sim_raw = simulate_complex_band(temp_model, 40000, paths=2, seed=seed)
    sim_filt = sosfiltfilt(sos, sim_raw, axis=1, padlen=edge)[:, edge:-edge, :]
    sim_var = float(np.mean(np.sum(np.var(sim_filt, axis=1), axis=-1)))
    meas_var = float(np.mean([np.sum(np.var(c, axis=0)) for c in comps]))

    power_corr = float(np.sqrt(max(meas_var, 1e-12) / max(sim_var, 1e-12)))
    coeff_factor = coeff_factor * power_corr
    coeff_cov = coeff_cov * (power_corr ** 2)
    return coeff_cov, coeff_factor, power_corr, meas_var


def fit_baseline_1family_bank(cond: str, data: SharedPODTrainingData, raw: dict[str, tuple],
                               train_spectrum: np.ndarray, frequency: np.ndarray, fs: float,
                               output_dir: Path) -> Path:
    """Fit standard 11-band 1-Family empirical oscillator bank on purified global basis."""
    osc_dir = output_dir / "oscillators"
    if (osc_dir / "summary.json").exists():
        return osc_dir
    if osc_dir.exists():
        shutil.rmtree(osc_dir)
    osc_dir.mkdir(parents=True, exist_ok=True)

    centers = np.asarray(BASELINE_CENTERS, dtype=float)
    bands = make_bands(centers, low_edge=50.0)
    orders = np.r_[2, np.full(len(centers) - 1, 4, dtype=int)]
    filters = [butter(int(o), b, btype="bandpass", fs=fs, output="sos") for o, b in zip(orders, bands)]
    edge = max(int(np.ceil(0.1 * fs)), *(settling_samples(s, fs) for s in filters))
    weights = center_weights(data)

    band_rows = []
    for idx, (center, band, order, sos) in enumerate(zip(centers, bands, orders, filters)):
        modes = _extract_general_excess_mode(frequency, train_spectrum, weights, float(center), band)
        train_components, train_coeffs = [], []
        for name in data.train_repetitions:
            comp, coeff = projected_band(raw[name][1], sos, modes, edge)
            train_components.append(comp)
            train_coeffs.append(coeff)
        band_freq, band_spec = matrices(train_components, fs, 32768)
        temporal = fit_filtered_band(train_components, band_freq, band_spec, fs, band, sos)
        passed_frac = max(float(temporal["filter_passed_variance_fraction"]), 1e-4)
        coeff_cov, coeff_factor, power_corr, meas_var = _calibrate_power_corr(
            list(range(data.rank)), train_components, train_coeffs, modes,
            float(temporal["frequency_hz"]), float(temporal["gamma_per_second"]),
            passed_frac, band, int(order), sos, fs, edge, seed=100 + idx,
        )

        np.savez_compressed(
            osc_dir / f"band_{idx:02d}.npz",
            modes=modes, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
            frequency_hz=float(temporal["frequency_hz"]), gamma_per_second=float(temporal["gamma_per_second"]),
            edges_hz=band, filter_order=int(order), fs=fs, nominal_center_hz=float(center),
            filter_passed_variance_fraction=passed_frac, power_correction=power_corr,
        )
        band_rows.append(dict(
            index=idx, nominal_center_hz=float(center), fitted_frequency_hz=float(temporal["frequency_hz"]),
            gamma_per_second=float(temporal["gamma_per_second"]), power_correction=power_corr, meas_var=meas_var,
        ))

    pc_arr = [r["power_correction"] for r in band_rows]
    g_arr = [r["gamma_per_second"] for r in band_rows]
    print(f"  [{cond} Baseline-1Fam] 11 bands | gamma=[{min(g_arr):.1f}, {max(g_arr):.1f}]/s | "
          f"power_corr=[{min(pc_arr):.2f}, {max(pc_arr):.2f}]", flush=True)
    write_json(osc_dir / "summary.json", {"experiment": cond, "type": "baseline_1family", "bands": band_rows})
    return osc_dir


def fit_bessel_3family_v2_bank(cond: str, data: SharedPODTrainingData, raw: dict[str, tuple],
                                 fs: float, output_dir: Path, rank: int = 10,
                                 radius_m: float = R_BESSEL_M) -> Path:
    """Fit physics-locked 3-Family v2 oscillator bank (73 orthogonal oscillators, D=9.525 mm)."""
    osc_dir = output_dir / "oscillators"
    if (osc_dir / "summary.json").exists():
        return osc_dir
    if osc_dir.exists():
        shutil.rmtree(osc_dir)
    osc_dir.mkdir(parents=True, exist_ok=True)

    # Exact Neumann roots J'_m(x) = 0 using experimental chamber radius R = 4.7625 mm
    f_m0 = bessel_dispersion(jn_zeros(1, 18)[1:16], radius_m=radius_m)    # 15 modes -> {G1, G4}
    f_m1 = bessel_dispersion(jnp_zeros(1, 18)[2:16], radius_m=radius_m)   # 14 modes -> G2 & G3
    f_m2 = bessel_dispersion(jnp_zeros(2, 18)[1:16], radius_m=radius_m)   # 15 modes -> G5 & G6

    train_coords = [raw[name][1] for name in data.train_repetitions]
    m0_sub_idx = [0, 3]
    freq_14, spec_14 = matrices([arr[:, m0_sub_idx] for arr in train_coords], fs, 32768)
    cw_14 = center_weights(data)[m0_sub_idx]

    family_specs = [
        ("m0_piston", f_m0, 50.0, [m0_sub_idx]),
        ("m1_tilt", f_m1, 74.0, [[1], [2]]),
        ("m2_saddle", f_m2, 50.0, [[4], [5]]),
    ]

    band_idx = 0
    band_rows = []
    for fam_name, centers, f_low, pol_subspaces in family_specs:
        bands = make_bands(centers, low_edge=f_low)
        orders = np.r_[2 if f_low <= 55.0 else 4, np.full(len(centers) - 1, 4, dtype=int)]
        filters = [butter(int(o), b, btype="bandpass", fs=fs, output="sos") for o, b in zip(orders, bands)]
        edge = max(int(np.ceil(0.1 * fs)), *(settling_samples(s, fs) for s in filters))

        for k, (fc, band, order, sos) in enumerate(zip(centers, bands, orders, filters)):
            per_pol_components, per_pol_coeffs, per_pol_vecs = [], [], []
            pooled_for_gamma = []
            for sub_idx in pol_subspaces:
                if fam_name == "m0_piston":
                    v_sub = extract_m0_axisymmetric_vector(freq_14, spec_14, cw_14, float(fc), band)
                else:
                    v_sub = np.ones((len(sub_idx), 1), dtype=np.complex128)
                comps, coeffs = [], []
                for arr in train_coords:
                    comp_sub, coeff = projected_band(arr[:, sub_idx], sos, v_sub, edge)
                    comps.append(comp_sub)
                    coeffs.append(coeff)
                    pooled_for_gamma.append(comp_sub)
                per_pol_components.append(comps)
                per_pol_coeffs.append(coeffs)
                per_pol_vecs.append(v_sub)

            band_freq, band_spec = matrices(pooled_for_gamma, fs, 32768)
            temporal = fit_locked_freq_gamma(pooled_for_gamma, band_freq, band_spec, fs, band, sos, locked_freq_hz=float(fc))
            gamma_shared = float(temporal["gamma_per_second"])
            passed_frac = max(float(temporal["filter_passed_variance_fraction"]), 1e-4)

            for sub_idx, comps, coeffs, v_sub in zip(pol_subspaces, per_pol_components, per_pol_coeffs, per_pol_vecs):
                mode_vec = np.zeros((rank, 1), dtype=np.complex128)
                mode_vec[sub_idx, 0] = v_sub[:, 0]

                coeff_cov, coeff_factor, power_corr, meas_var = _calibrate_power_corr(
                    sub_idx, comps, coeffs, v_sub, float(fc), gamma_shared,
                    passed_frac, band, int(order), sos, fs, edge, seed=200 + band_idx,
                )

                np.savez_compressed(
                    osc_dir / f"band_{band_idx:02d}.npz",
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs, nominal_center_hz=float(fc),
                    filter_passed_variance_fraction=passed_frac, power_correction=power_corr,
                )
                m4_share = float(abs(mode_vec[3, 0]) ** 2) if fam_name == "m0_piston" else 0.0
                band_rows.append(dict(
                    index=band_idx, family=fam_name, pod_modes=[i + 1 for i in sub_idx],
                    bessel_locked_hz=float(fc), shared_gamma_per_second=gamma_shared,
                    spectral_fit_relative_rmse=float(temporal["spectral_fit_relative_rmse"]),
                    power_correction=power_corr, meas_var=meas_var, m4_share=m4_share,
                ))
                band_idx += 1

    pc_arr = [r["power_correction"] for r in band_rows]
    g_arr = [r["shared_gamma_per_second"] for r in band_rows]
    m4_arr = [r["m4_share"] for r in band_rows if r["family"] == "m0_piston"]
    rmse_arr = [r["spectral_fit_relative_rmse"] for r in band_rows]
    print(f"  [{cond} Bessel-3Fam] {band_idx} osc | gamma=[{min(g_arr):.1f}, {max(g_arr):.1f}]/s | "
          f"power_corr=[{min(pc_arr):.2f}, {max(pc_arr):.2f}] | M4_share=[{min(m4_arr):.3f}, {max(m4_arr):.3f}] | "
          f"spec_rmse=[{min(rmse_arr):.3f}, {max(rmse_arr):.3f}]", flush=True)
    write_json(osc_dir / "summary.json", {
        "experiment": cond, "type": "bessel_locked_3family_v2",
        "radius_m": radius_m, "diameter_mm": radius_m * 2000.0,
        "n_total_oscillators": band_idx, "bands": band_rows,
    })
    return osc_dir


def prepare_remainder(cond: str, adapter_h5: Path, osc_dir: Path, model_dir: Path) -> Path:
    """Decompose train (1-12), val (13-14), and held-out test (15-16) into full & remainder caches."""
    rem_output = model_dir / "remainder_data"
    manifest_path = rem_output / "data/manifest.json"
    if not manifest_path.exists():
        manifest_path = Path(prepare_data(
            rem_output, osc_dir, experiment=cond, rank=10,
            data_root=DATA_ROOT, shared_basis=adapter_h5, include_test=True,
        ))
    return manifest_path


def inspect_remainder_stats(cond: str, label: str, manifest_path: Path, fs: float) -> dict[str, Any]:
    """Report all-band and >50 Hz remainder variance ratios across training repetitions."""
    with open(manifest_path) as f:
        man = json.load(f)
    dd = manifest_path.parent
    train_keys = [next(k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in range(1, 13)]
    fulls = [np.load(dd / man["records"][k]["files"]["full"]["path"]) for k in train_keys]
    rems = [np.load(dd / man["records"][k]["files"]["remainder"]["path"]) for k in train_keys]

    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    hp_f = np.concatenate([sosfiltfilt(sos50, x, axis=0)[5000:-5000] for x in fulls], axis=0)
    hp_r = np.concatenate([sosfiltfilt(sos50, x, axis=0)[5000:-5000] for x in rems], axis=0)
    var_ratio_all = (np.var(np.concatenate(rems, axis=0), axis=0) / np.maximum(np.var(np.concatenate(fulls, axis=0), axis=0), 1e-30)).tolist()
    var_ratio_hp50 = (np.var(hp_r, axis=0) / np.maximum(np.var(hp_f, axis=0), 1e-30)).tolist()
    print(f"  [{cond} {label}] >50Hz rem/full M1..M6 = {[round(x, 3) for x in var_ratio_hp50[:6]]} | "
          f"all-band M1..M6 = {[round(x, 3) for x in var_ratio_all[:6]]}", flush=True)
    return dict(rem_var_ratio_all=var_ratio_all, rem_var_ratio_hp50=var_ratio_hp50)


def train_neural_sde(cond: str, tag: str, adapter_h5: Path, manifest_path: Path, model_dir: Path, epochs: int = 12) -> Path:
    """Train compact TCN-15 SPSD Neural SDE on the remainder component."""
    ckpt_dir = model_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"  [{tag}] Reusing checkpoint: {best_pt}", flush=True)
        return best_pt

    cmd = [
        PYTHON_BIN, "-m", "modelling.neural_sde", "train",
        "--experiment", cond, "--rank", "10",
        "--data-root", str(DATA_ROOT),
        "--shared-basis", str(adapter_h5),
        "--temporal-component-manifest", str(manifest_path),
        "--temporal-component", "remainder",
        "--validation-reps", "13", "14", "--test-reps", "15", "16",
        "--state-variable", "velocity", "--lag", "1", "--history", "15",
        "--drift-type", "damped_residual", "--damped-operator", "spsd",
        "--residual-architecture", "tcn", "--tcn-context-frames", "15",
        "--tcn-channels", "32", "--tcn-kernel-size", "3", "--tcn-dilations", "1", "2", "4",
        "--diffusion-type", "diagonal", "--train-mode", "joint",
        "--train-trim-percent", "0.0", "--diffusion-trim-percent", "0.0",
        "--multistep-objective", "energy_score", "--multistep-target", "velocity",
        "--multistep-weight", "0.03", "--multistep-horizons", "2", "5", "10", "20",
        "--multistep-particle-counts", "4", "4", "4", "4",
        "--multistep-window-fraction", "0.005", "--multistep-window-sampling", "batches",
        "--multistep-gradient-groups", "drift", "diffusion", "--tcn-rollout-cache",
        "--learning-rate", "0.0002", "--batch-size", "256", "--epochs", str(epochs),
        "--device", "cuda", "--output", str(ckpt_dir),
    ]
    print(f"  [{tag}] Training Neural SDE ({epochs} epochs)...", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"  [{tag}] Training finished in {(time.time() - t0)/60.0:.2f} min", flush=True)
    return best_pt


def _rollout_displacement_var_loss(model, z0: torch.Tensor, hist: torch.Tensor,
                                   horizons: list[int], target_vars: dict[int, torch.Tensor],
                                   step_size: float, noise_draws: torch.Tensor | None = None) -> torch.Tensor:
    max_h = max(horizons)
    h_set = set(horizons)
    vel = model._frame_velocity(z0, hist)
    state, history = z0, hist
    tcn_cache = model.new_tcn_cache()
    losses = []
    for step in range(1, max_h + 1):
        bm, nf = model.velocity_base_step_distribution(state, history, vel, tcn_cache=tcn_cache)
        noise = noise_draws[step - 1] if noise_draws is not None else torch.randn(state.shape, device=state.device, dtype=state.dtype)
        vel = bm + torch.matmul(noise, nf.T)
        state = state + step_size * vel
        history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
        if step in h_set:
            gvar = (state - z0).squeeze(1).var(dim=0)
            losses.append(((torch.log(gvar + 1e-8) - torch.log(target_vars[step] + 1e-8)) ** 2).mean())
    return torch.stack(losses).mean()


def finetune_diffusion_intrinsic(tag: str, best_pt: Path, manifest_path: Path,
                                 iterations: int = 200, batch_size: int = 128) -> Path:
    """Frozen-drift diagonal diffusion variance calibration with fixed-batch checkpoint selection."""
    intrinsic_pt = best_pt.parent / "best_intrinsic.pt"
    if intrinsic_pt.exists():
        print(f"  [{tag}] Reusing intrinsic checkpoint: {intrinsic_pt}", flush=True)
        return intrinsic_pt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model, _ = load_model(str(best_pt), device=device)
    model.eval()
    for p in model.drift_model.parameters():
        p.requires_grad = False
    model.diffusion_model.raw_diagonal.requires_grad = True
    trainable = [model.diffusion_model.raw_diagonal]

    with open(manifest_path) as f:
        man = json.load(f)
    dd = manifest_path.parent
    train_seqs = [
        torch.tensor(
            np.load(dd / man["records"][next(k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k))]["files"]["remainder"]["path"]),
            dtype=torch.float32,
        )
        for r in range(1, 13)
    ]

    horizons = [20, 50, 100, 200]
    target_vars = {H: torch.cat([s[H:] - s[:-H] for s in train_seqs], dim=0).var(dim=0).to(device) for H in horizons}
    h_steps = model.config.history_steps
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    max_h = max(horizons)

    # Fixed 512-window benchmark with frozen Gaussian draws for noise-free checkpoint selection
    def sample_batch(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        bz, bh = [], []
        for _ in range(n):
            seq = train_seqs[int(rng.integers(len(train_seqs)))]
            ts = int(rng.integers(h_steps, len(seq) - max_h - 1))
            bz.append(seq[ts])
            bh.append(seq[ts - h_steps:ts].flip(0))
        return torch.stack(bz).unsqueeze(1).to(device), torch.stack(bh).unsqueeze(1).to(device)

    eval_z0, eval_hist = sample_batch(512)
    eval_gen = torch.Generator(device=device).manual_seed(777)
    eval_noise = torch.randn((max_h,) + eval_z0.shape, device=device, dtype=eval_z0.dtype, generator=eval_gen)

    optimizer = optim.Adam(trainable, lr=0.015)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=0.002)

    with torch.no_grad():
        init_eval_loss = float(_rollout_displacement_var_loss(model, eval_z0, eval_hist, horizons, target_vars, step_size, eval_noise))
    best_eval_loss = init_eval_loss
    best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    for it in range(1, iterations + 1):
        bz, bh = sample_batch(batch_size)
        loss = _rollout_displacement_var_loss(model, bz, bh, horizons, target_vars, step_size)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if it % 10 == 0 or it == iterations:
            with torch.no_grad():
                ev_loss = float(_rollout_displacement_var_loss(model, eval_z0, eval_hist, horizons, target_vars, step_size, eval_noise))
            if ev_loss < best_eval_loss:
                best_eval_loss = ev_loss
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_weights)
    ckpt_data = torch.load(best_pt, map_location="cpu", weights_only=False)
    ckpt_data["model_state"] = model.state_dict()
    ckpt_data.setdefault("training", {})
    ckpt_data["training"]["diffusion_variance_finetuned"] = True
    ckpt_data["training"]["diffusion_eval_loss_init"] = init_eval_loss
    ckpt_data["training"]["diffusion_eval_loss_best"] = best_eval_loss
    torch.save(ckpt_data, intrinsic_pt)
    print(f"  [{tag}] Diffusion calibration: eval_loss {init_eval_loss:.4f} -> {best_eval_loss:.4f} | "
          f"diag={np.round(torch.diag(model.diffusion_matrix()).detach().cpu().numpy(), 4)}", flush=True)
    return intrinsic_pt


def rollout_ensemble(model_dir: Path, n_paths: int = 16, scored_len: int = SCORED_LEN, seed: int = 101) -> tuple[np.ndarray, float]:
    """Generate an n_paths autonomous hybrid rollout initialized from training remainder histories."""
    osc_dir = model_dir / "oscillators"
    manifest_path = model_dir / "remainder_data/data/manifest.json"
    intrinsic_pt = model_dir / "checkpoint/best_intrinsic.pt"

    with open(manifest_path) as f:
        man = json.load(f)
    edge = max(int(man["edge_samples"]), START_IDX)
    fs = float(man["fs"])
    horizon = scored_len + 2 * edge

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()

    dd = manifest_path.parent
    train_keys = [next(k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in range(1, 13)]
    rem_data = [np.load(dd / man["records"][k]["files"]["remainder"]["path"]) for k in train_keys]

    h_steps = model.config.history_steps
    inits = torch.tensor(np.stack([rem_data[i % len(rem_data)][h_steps] for i in range(n_paths)]), dtype=torch.float32, device=device)
    hists = torch.tensor(np.stack([rem_data[i % len(rem_data)][h_steps - 1::-1].copy() for i in range(n_paths)]), dtype=torch.float32, device=device)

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
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(
            int(m.get("filter_order", 4)),
            [max(10.0, low - ROLLOUT_OVERLAP * width), high + ROLLOUT_OVERLAP * width],
            btype="bandpass", fs=fs, output="sos",
        )
        raw_sim = simulate_complex_band(m, horizon, paths=n_paths, seed=2000 + seed + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + scored_len, :]
        bank_draw += filt

    hybrid = gen_rem + bank_draw
    if not np.isfinite(hybrid).all():
        raise FloatingPointError(f"Non-finite values encountered in rollout for {model_dir}")
    return hybrid, fs


def run_test_plot_rollout(cond: str, model_dir: Path, adapter_h5: Path) -> dict[str, Any]:
    """Run deterministic 2-path rollout initialized on held-out Test reps (15, 16) + official plot_rollout."""
    eval_dir = model_dir / "eval_test_plot_rollout"
    if (eval_dir / "psd/summary.json").exists() and (eval_dir / "modal_psd/summary.json").exists():
        with open(eval_dir / "psd/summary.json") as f:
            g_sum = json.load(f)
        with open(eval_dir / "modal_psd/summary.json") as f:
            m_sum = json.load(f)
        return dict(global_psd=g_sum, modal_psd_decades=[
            float(c["band_power_comparison"]["mean_absolute_log10_band_power_error_decades"]) for c in m_sum["modes"]
        ])

    eval_dir.mkdir(parents=True, exist_ok=True)
    osc_dir = model_dir / "oscillators"
    manifest_path = model_dir / "remainder_data/data/manifest.json"
    intrinsic_pt = model_dir / "checkpoint/best_intrinsic.pt"
    with open(manifest_path) as f:
        man = json.load(f)
    edge = int(man["edge_samples"])
    fs = float(man["fs"])
    horizon = 50000
    scored_len = horizon - 2 * edge
    dd = manifest_path.parent
    test_keys = [next(k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in (15, 16)]
    rem_data = [np.load(dd / man["records"][k]["files"]["remainder"]["path"]) for k in test_keys]
    full_data = np.stack([np.load(dd / man["records"][k]["files"]["full"]["path"]) for k in test_keys])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()
    h_steps = model.config.history_steps
    inits = torch.tensor(np.stack([r[h_steps] for r in rem_data]), dtype=torch.float32, device=device)
    hists = torch.tensor(np.stack([r[h_steps - 1::-1].copy() for r in rem_data]), dtype=torch.float32, device=device)
    gen = torch.Generator(device=device).manual_seed(141)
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
    gen_rem = torch.stack(states, dim=2).cpu().numpy()[:, :, edge:edge + scored_len, :]

    _, models_bank = load_bank(osc_dir)
    bank_draw = np.zeros((2, 1, scored_len, 10), dtype=np.float64)
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(
            int(m.get("filter_order", 4)),
            [max(10.0, low - ROLLOUT_OVERLAP * width), high + ROLLOUT_OVERLAP * width],
            btype="bandpass", fs=fs, output="sos",
        )
        raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=2, seed=3041 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:-edge, :]
        bank_draw += filt[:, None, :, :]

    hybrid = gen_rem + bank_draw
    ref_crop = full_data[:, edge:edge + scored_len]
    np.savez_compressed(
        eval_dir / "rollout.npz",
        trajectories=hybrid, reference=ref_crop,
        reference_time=np.stack([np.arange(scored_len) / fs, np.arange(scored_len) / fs]),
        repetition=np.array(test_keys), start_index=np.array([edge, edge]),
    )
    write_json(eval_dir / "metrics.json", {
        "rank": 10, "include_spatial_mean": False, "spatial_mean_representation": "embedded_in_pod",
        "source_shared_basis": str(adapter_h5), "time_units": "s", "signal_units": "microns",
        "fs": fs, "physical_lag": 1.0 / fs, "lag_steps": 1, "spatial_mean_highpass_hz": None,
        "checkpoint": str(intrinsic_pt),
    })
    subprocess.run([PYTHON_BIN, "-m", "data_analysis.plot_rollout", str(eval_dir), "--nperseg", "8192", "--modal-psd", "--overwrite"], check=True)
    with open(eval_dir / "psd/summary.json") as f:
        g_sum = json.load(f)
    with open(eval_dir / "modal_psd/summary.json") as f:
        m_sum = json.load(f)
    return dict(global_psd=g_sum, modal_psd_decades=[
        float(c["band_power_comparison"]["mean_absolute_log10_band_power_error_decades"]) for c in m_sum["modes"]
    ])


def compute_psd_metrics(f: np.ndarray, p_model: np.ndarray, p_ref: np.ndarray,
                        v_model: np.ndarray, v_ref: np.ndarray) -> dict[str, Any]:
    """Compute variance ratios, decade-integrated errors, inband (<=1050 Hz) & ext (<=1450 Hz) metrics."""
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


def build_reference_context(cond: str, adapter_h5: Path) -> dict[str, Any]:
    """Load all 16 real trajectories, Welch PSDs, >50 Hz energies, and modal variances."""
    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])
    f_w, p_real_all = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)

    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    with h5py.File(adapter_h5, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)

    def energy_hp50(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hp = sosfiltfilt(sos50, arr, axis=1)
        per_rep_E = np.array([
            float(np.mean(compute_energies(hp[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
            for i in range(len(arr))
        ])
        per_rep_var = np.var(hp, axis=1)
        # Split-half energy stationarity ratio across scored trajectory
        mid = hp.shape[1] // 2
        e_h1 = np.array([float(np.mean(compute_energies(hp[i:i + 1, :mid], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(arr))])
        e_h2 = np.array([float(np.mean(compute_energies(hp[i:i + 1, mid:], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(arr))])
        return per_rep_E, per_rep_var, e_h2 / np.maximum(e_h1, 1e-12)

    E_real, v_real, _ = energy_hp50(real_trajs)
    return dict(
        fs=fs, f_w=f_w, p_real_all=p_real_all,
        p_all16_med=np.median(p_real_all, axis=0),
        p_all16_q10=np.quantile(p_real_all, 0.10, axis=0),
        p_all16_q25=np.quantile(p_real_all, 0.25, axis=0),
        p_all16_q75=np.quantile(p_real_all, 0.75, axis=0),
        p_all16_q90=np.quantile(p_real_all, 0.90, axis=0),
        p_train12_mean=np.mean(p_real_all[:12], axis=0),
        p_val_mean=np.mean(p_real_all[12:14], axis=0),
        p_test_mean=np.mean(p_real_all[14:16], axis=0),
        E_real=E_real,
        E_all16_med=float(np.median(E_real)),
        E_all16_q10=float(np.quantile(E_real, 0.10)),
        E_all16_q25=float(np.quantile(E_real, 0.25)),
        E_all16_q75=float(np.quantile(E_real, 0.75)),
        E_all16_q90=float(np.quantile(E_real, 0.90)),
        E_train12_mean=float(np.mean(E_real[:12])),
        E_val_mean=float(np.mean(E_real[12:14])),
        E_test_mean=float(np.mean(E_real[14:16])),
        v_all16_med=np.median(v_real, axis=0),
        v_train12_mean=np.mean(v_real[:12], axis=0),
        v_val_mean=np.mean(v_real[12:14], axis=0),
        v_test_mean=np.mean(v_real[14:16], axis=0),
        energy_fn=energy_hp50,
    )


def plot_condition_psd(cond: str, ref: dict[str, Any], res_base: dict[str, Any], res_bes: dict[str, Any],
                       out_fig_dir: Path) -> None:
    """Save 6-mode and full 10-mode autonomous ensemble PSD comparison figures."""
    f = ref["f_w"]
    titles = [
        "G1 (Piston m=0)", "G2 (Tilt cos/y m=1)", "G3 (Tilt sin/x m=1)",
        "G4 (Radial Curv m=0)", "G5 (Saddle xy m=2)", "G6 (Saddle x²-y² m=2)",
        "G7 (Residual)", "G8 (Residual)", "G9 (Residual)", "G10 (Residual)",
    ]
    for tag_name, indices, nrows, ncols, figsize in [
        (f"cond_{cond}_modes1_6_ensemble", list(range(6)), 2, 3, (15.4, 8.6)),
        (f"cond_{cond}_modes1_10_ensemble", list(range(10)), 2, 5, (18.5, 7.6)),
    ]:
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True)
        for p_i, idx in enumerate(indices):
            ax = axes.ravel()[p_i]
            ax.fill_between(f, ref["p_all16_q10"][:, idx], ref["p_all16_q90"][:, idx], color="#d9d9d9", alpha=0.45,
                            label="Real q10–q90 (16 reps)" if p_i == 0 else None)
            ax.fill_between(f, ref["p_all16_q25"][:, idx], ref["p_all16_q75"][:, idx], color="#9e9e9e", alpha=0.45,
                            label="Real IQR (q25–q75)" if p_i == 0 else None)
            ax.semilogy(f, ref["p_all16_med"][:, idx], "k", lw=1.6, label="Real All-16 Median" if p_i == 0 else None)
            ax.semilogy(f, ref["p_train12_mean"][:, idx], "k:", lw=1.25, label="Train(1–12) Mean" if p_i == 0 else None)
            ax.semilogy(f, ref["p_test_mean"][:, idx], "#2ca02c", lw=1.0, ls=":", alpha=0.75,
                        label="Held-out Test(15–16)" if p_i == 0 else None)

            m_b = res_base["vs_all16_median"]
            m_3 = res_bes["vs_all16_median"]
            ax.semilogy(f, res_base["p_mean"][:, idx], "#1f77b4", lw=1.15, ls="--", alpha=0.88,
                        label=f"Base ({m_b['ext1450_rmse_db'][idx]:.1f} dB, r={m_b['ext1450_peak_r'][idx]:+.2f})")
            ax.semilogy(f, res_bes["p_mean"][:, idx], "#d62728", lw=1.45,
                        label=f"Bessel ({m_3['ext1450_rmse_db'][idx]:.1f} dB, r={m_3['ext1450_peak_r'][idx]:+.2f})")
            ax.set_xlim(50, 1600)
            y_hi = max(float(np.max(ref["p_all16_q90"][(f >= 50) & (f <= 1600), idx])) * 3.0, 1e3)
            y_lo = max(float(np.min(ref["p_all16_q10"][(f >= 50) & (f <= 1600), idx])) * 0.25, 1e-2)
            ax.set_ylim(y_lo, y_hi)
            ax.set_title(titles[idx], fontweight="bold", fontsize=10 if ncols == 3 else 8.8)
            ax.grid(True, which="both", alpha=0.22)
            ax.legend(fontsize=6.8 if ncols == 3 else 6.0, loc="upper right", frameon=True)
            if p_i >= (nrows - 1) * ncols:
                ax.set_xlabel("Frequency [Hz]")
            if p_i % ncols == 0:
                ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]")

        e_b, e_3 = res_base["energy_mean_pJ"], res_bes["energy_mean_pJ"]
        fig.suptitle(
            f"Clean {cond} (Global Purified POD, R=4.7625 mm): 16-Path Autonomous Ensemble\n"
            f">50 Hz Energy: All-16 Med={ref['E_all16_med']:.2f} pJ | Train Mean={ref['E_train12_mean']:.2f} pJ | "
            f"Base={e_b:.2f} pJ | Bessel-3Fam={e_3:.2f} pJ",
            fontsize=11.8, fontweight="bold",
        )
        plt.tight_layout()
        fig.savefig(out_fig_dir / f"{tag_name}.png", dpi=220)
        if ncols == 3:
            fig.savefig(ARTIFACT_DIR / f"stage2_{tag_name}.png", dpi=220)
        plt.close(fig)


def plot_cross_condition_scorecard(conditions: list[str], all_reports: dict[str, Any], out_fig_dir: Path) -> None:
    """Save compact cross-condition scorecard comparing Baseline 1-Fam vs Bessel 3-Fam."""
    x = np.arange(len(conditions))
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5), constrained_layout=True)

    # Panel (a): Normalized >50 Hz Energy vs Train(1-12) Mean (with All-16 IQR bar)
    ax = axes[0, 0]
    med_norm = [all_reports[c]["ref"]["E_all16_med"] / all_reports[c]["ref"]["E_train12_mean"] for c in conditions]
    q25_norm = [all_reports[c]["ref"]["E_all16_q25"] / all_reports[c]["ref"]["E_train12_mean"] for c in conditions]
    q75_norm = [all_reports[c]["ref"]["E_all16_q75"] / all_reports[c]["ref"]["E_train12_mean"] for c in conditions]
    q10_norm = [all_reports[c]["ref"]["E_all16_q10"] / all_reports[c]["ref"]["E_train12_mean"] for c in conditions]
    q90_norm = [all_reports[c]["ref"]["E_all16_q90"] / all_reports[c]["ref"]["E_train12_mean"] for c in conditions]
    e_base = [all_reports[c]["baseline"]["energy_ratio_vs_train12_mean"] for c in conditions]
    e_bes = [all_reports[c]["bessel_3family"]["energy_ratio_vs_train12_mean"] for c in conditions]

    ax.axhline(1.0, color="k", ls=":", lw=1.2, label="Train(1–12) Mean (1.0x)")
    ax.errorbar(x, med_norm, yerr=[np.array(med_norm) - np.array(q10_norm), np.array(q90_norm) - np.array(med_norm)],
                fmt="none", ecolor="#999999", elinewidth=2.0, capsize=6, label="Real q10–q90")
    ax.errorbar(x, med_norm, yerr=[np.array(med_norm) - np.array(q25_norm), np.array(q75_norm) - np.array(med_norm)],
                fmt="ko", ms=6, ecolor="#333333", elinewidth=4.0, capsize=0, label="Real Median + IQR")
    ax.bar(x - 0.16, e_base, width=0.28, color="#1f77b4", alpha=0.88, label="Baseline 1-Fam")
    ax.bar(x + 0.16, e_bes, width=0.28, color="#d62728", alpha=0.88, label="Bessel 3-Fam (R=4.7625 mm)")
    for i in range(len(conditions)):
        ax.text(x[i] - 0.16, e_base[i] + 0.03, f"{e_base[i]:.2f}x", ha="center", va="bottom", fontsize=7.8, color="#1f77b4", fontweight="bold")
        ax.text(x[i] + 0.16, e_bes[i] + 0.03, f"{e_bes[i]:.2f}x", ha="center", va="bottom", fontsize=7.8, color="#d62728", fontweight="bold")
    ax.set_xticks(x, conditions)
    ax.set_ylabel("Energy Ratio (Model / Train Mean)")
    ax.set_title("(a) >50 Hz Capillary Energy Ratio vs Real IQR & Mean", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel (b): 60-1450 Hz Detrended Peak-Shape Correlation across M1..M6
    ax = axes[0, 1]
    for ci, c in enumerate(conditions):
        rb = all_reports[c]["baseline"]["vs_all16_median"]["ext1450_peak_r"][:6]
        r3 = all_reports[c]["bessel_3family"]["vs_all16_median"]["ext1450_peak_r"][:6]
        xm = np.arange(6)
        ax.plot(xm, r3, "-o", lw=1.8, ms=5.5, label=f"{c} Bessel (mean={np.mean(r3):.2f})")
        ax.plot(xm, rb, "--s", lw=1.0, ms=4.0, alpha=0.65, label=f"{c} Base (mean={np.mean(rb):.2f})")
    ax.axhline(0.0, color="k", lw=0.8, alpha=0.4)
    ax.set_xticks(range(6), ["G1\nm=0", "G2\nm=1", "G3\nm=1", "G4\nm=0c", "G5\nm=2", "G6\nm=2"])
    ax.set_ylim(-0.35, 1.02)
    ax.set_ylabel("Detrended Log-PSD Peak Corr $r$")
    ax.set_title("(b) 60–1450 Hz Peak-Shape Correlation (M1–M6 vs All-16 Med)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="lower left")

    # Panel (c): Mean 60-1450 Hz Log-PSD RMSE [dB] for M1-M6 and M1-M10
    ax = axes[1, 0]
    w = 0.19
    b_m6 = [float(np.mean(all_reports[c]["baseline"]["vs_all16_median"]["ext1450_rmse_db"][:6])) for c in conditions]
    s_m6 = [float(np.mean(all_reports[c]["bessel_3family"]["vs_all16_median"]["ext1450_rmse_db"][:6])) for c in conditions]
    b_m10 = [float(np.mean(all_reports[c]["baseline"]["vs_all16_median"]["ext1450_rmse_db"])) for c in conditions]
    s_m10 = [float(np.mean(all_reports[c]["bessel_3family"]["vs_all16_median"]["ext1450_rmse_db"])) for c in conditions]
    ax.bar(x - 1.5 * w, b_m6, w, color="#1f77b4", alpha=0.85, label="Baseline (M1–M6)")
    ax.bar(x - 0.5 * w, s_m6, w, color="#d62728", alpha=0.88, label="Bessel-3Fam (M1–M6)")
    ax.bar(x + 0.5 * w, b_m10, w, color="#7fb3d5", alpha=0.85, label="Baseline (M1–M10)")
    ax.bar(x + 1.5 * w, s_m10, w, color="#f1948a", alpha=0.88, label="Bessel-3Fam (M1–M10)")
    for i in range(len(conditions)):
        ax.text(x[i] - 0.5 * w, s_m6[i] + 0.06, f"{s_m6[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#922b21", fontweight="bold")
        ax.text(x[i] - 1.5 * w, b_m6[i] + 0.06, f"{b_m6[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1f618d")
    ax.set_xticks(x, conditions)
    ax.set_ylabel("Mean 60–1450 Hz RMSE [dB]")
    ax.set_title("(c) In-Band + Extended Spectral RMSE vs All-16 Median", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2)

    # Panel (d): >50 Hz Modal Variance Ratios vs Train(1-12) Mean across G1..G10 (Bessel-3Fam)
    ax = axes[1, 1]
    ax.axhspan(0.85, 1.15, color="green", alpha=0.14, label="±15% Band")
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    gm = np.arange(1, 11)
    for c in conditions:
        vr = all_reports[c]["bessel_3family"]["vs_train12_mean"]["var_ratios"]
        ax.plot(gm, vr, "-o", lw=1.6, ms=4.8, label=f"{c} Bessel (mean={np.mean(vr):.2f}x)")
    ax.set_xticks(gm, [f"G{i}" for i in gm])
    ax.set_ylim(0.5, 1.55)
    ax.set_ylabel("Modal Variance Ratio (>50 Hz vs Train Mean)")
    ax.set_title("(d) Bessel-3Fam Modal Variance Calibration Across G1..G10", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2)

    fig.suptitle("Stage 2 Cross-Condition Scorecard (Single Purified Global Shared POD Basis, D = 9.525 mm)", fontsize=13.0, fontweight="bold")
    fig.savefig(out_fig_dir / "cross_condition_scorecard.png", dpi=220)
    fig.savefig(ARTIFACT_DIR / "stage2_cross_condition_scorecard.png", dpi=220)
    plt.close(fig)


def run_condition(cond: str, out_root: Path, adapter_dir: Path, epochs: int,
                  only_prepare: bool, eval_only: bool, run_baseline: bool) -> dict[str, Any]:
    cond_dir = out_root / cond
    cond_dir.mkdir(parents=True, exist_ok=True)
    adapter_h5 = ensure_global_basis_adapter(cond, adapter_dir)

    base_dir = cond_dir / "baseline_1family"
    bes_dir = cond_dir / "bessel_3family_v2"

    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(adapter_h5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt

    if not eval_only:
        names = data.train_repetitions + data.validation_repetitions
        raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in names}
        train_records = [raw[name][1] for name in data.train_repetitions]
        frequency, train_spectrum = matrices(train_records, fs, 32768)

        print(f"\n=== [{cond}] Step A: Fitting Oscillator Banks & Preparing Remainder ===", flush=True)
        if run_baseline:
            osc_base = fit_baseline_1family_bank(cond, data, raw, train_spectrum, frequency, fs, base_dir)
            man_base = prepare_remainder(cond, adapter_h5, osc_base, base_dir)
            base_rem_stats = inspect_remainder_stats(cond, "Baseline-1Fam", man_base, fs)
        osc_bes = fit_bessel_3family_v2_bank(cond, data, raw, fs, bes_dir, rank=10, radius_m=R_BESSEL_M)
        man_bes = prepare_remainder(cond, adapter_h5, osc_bes, bes_dir)
        bes_rem_stats = inspect_remainder_stats(cond, "Bessel-3Fam", man_bes, fs)
        del raw, train_records

        if only_prepare:
            return dict(cond=cond, status="prepared", bessel_rem_stats=bes_rem_stats)

        print(f"\n=== [{cond}] Step B: Training Neural SDE Remainders & Calibrating Diffusion ===", flush=True)
        if run_baseline:
            best_base = train_neural_sde(cond, f"{cond}/Base", adapter_h5, man_base, base_dir, epochs=epochs)
            finetune_diffusion_intrinsic(f"{cond}/Base", best_base, man_base, iterations=200, batch_size=128)
        best_bes = train_neural_sde(cond, f"{cond}/Bessel", adapter_h5, man_bes, bes_dir, epochs=epochs)
        finetune_diffusion_intrinsic(f"{cond}/Bessel", best_bes, man_bes, iterations=200, batch_size=128)

    print(f"\n=== [{cond}] Step C: 16-Path Autonomous Ensemble & Held-Out Test Rollout Evaluation ===", flush=True)
    ref = build_reference_context(cond, adapter_h5)

    def eval_variant(label: str, vdir: Path) -> dict[str, Any]:
        ens_trajs, _ = rollout_ensemble(vdir, n_paths=16, scored_len=SCORED_LEN, seed=101)
        _, p_all = signal.welch(ens_trajs, fs=ref["fs"], nperseg=8192, noverlap=4096, axis=1)
        p_mean = np.mean(p_all, axis=0)
        E_arr, v_arr, half_ratio = ref["energy_fn"](ens_trajs)
        v_mean = np.mean(v_arr, axis=0)
        test_rollout = run_test_plot_rollout(cond, vdir, adapter_h5)

        np.savez_compressed(
            vdir / "ensemble_16path_stats.npz",
            freqs=ref["f_w"], p_mean=p_mean, p_all=p_all, energies_pJ=E_arr,
            half2_over_half1=half_ratio, modal_var_hp50=v_arr,
        )

        # Epoch trace summary
        epoch_hist = []
        metrics_jsonl = vdir / "checkpoint/metrics.jsonl"
        if metrics_jsonl.exists():
            for line in metrics_jsonl.read_text().splitlines():
                d = json.loads(line)
                epoch_hist.append(dict(
                    epoch=d["epoch"], train_nll=d["train_nll"], val_nll=d["validation_nll"],
                    val_tot=d["validation_total_loss"], val_h20=d.get("validation_multistep_loss_h20"),
                ))

        rep_dict = dict(
            energy_mean_pJ=float(np.mean(E_arr)),
            energy_std_pJ=float(np.std(E_arr)),
            energy_median_pJ=float(np.median(E_arr)),
            energy_ratio_vs_all16_med=float(np.mean(E_arr) / ref["E_all16_med"]),
            energy_ratio_vs_train12_mean=float(np.mean(E_arr) / ref["E_train12_mean"]),
            energy_in_all16_q10_q90=bool(ref["E_all16_q10"] <= float(np.mean(E_arr)) <= ref["E_all16_q90"]),
            energy_in_all16_iqr=bool(ref["E_all16_q25"] <= float(np.mean(E_arr)) <= ref["E_all16_q75"]),
            half2_over_half1_median=float(np.median(half_ratio)),
            half2_over_half1_range=[float(np.min(half_ratio)), float(np.max(half_ratio))],
            max_abs_amplitude_um=float(np.max(np.abs(ens_trajs))),
            vs_all16_median=compute_psd_metrics(ref["f_w"], p_mean, ref["p_all16_med"], v_mean, ref["v_all16_med"]),
            vs_train12_mean=compute_psd_metrics(ref["f_w"], p_mean, ref["p_train12_mean"], v_mean, ref["v_train12_mean"]),
            vs_val_mean=compute_psd_metrics(ref["f_w"], p_mean, ref["p_val_mean"], v_mean, ref["v_val_mean"]),
            vs_test_mean=compute_psd_metrics(ref["f_w"], p_mean, ref["p_test_mean"], v_mean, ref["v_test_mean"]),
            heldout_test_plot_rollout=test_rollout,
            epoch_history=epoch_hist,
            p_mean=p_mean,
        )
        return rep_dict

    res_bes = eval_variant("Bessel-3Fam", bes_dir)
    res_base = eval_variant("Baseline-1Fam", base_dir) if (run_baseline and (base_dir / "checkpoint/best_intrinsic.pt").exists()) else res_bes

    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_condition_psd(cond, ref, res_base, res_bes, fig_dir)

    cond_report = dict(
        condition=cond,
        ref=dict(
            E_all16_med=ref["E_all16_med"], E_all16_q10=ref["E_all16_q10"],
            E_all16_q25=ref["E_all16_q25"], E_all16_q75=ref["E_all16_q75"],
            E_all16_q90=ref["E_all16_q90"], E_train12_mean=ref["E_train12_mean"],
            E_val_mean=ref["E_val_mean"], E_test_mean=ref["E_test_mean"],
        ),
        baseline={k: v for k, v in res_base.items() if k != "p_mean"},
        bessel_3family={k: v for k, v in res_bes.items() if k != "p_mean"},
    )
    write_json(cond_dir / "condition_report.json", cond_report)

    print(
        f"  [{cond} DONE] Energy(pJ): RefMed={ref['E_all16_med']:.2f}, TrainMean={ref['E_train12_mean']:.2f} | "
        f"Base={res_base['energy_mean_pJ']:.2f} ({res_base['energy_ratio_vs_train12_mean']:.2f}x) | "
        f"Bessel={res_bes['energy_mean_pJ']:.2f} ({res_bes['energy_ratio_vs_train12_mean']:.2f}x) | "
        f"M1-6 Peak-r: Base={np.mean(res_base['vs_all16_median']['ext1450_peak_r'][:6]):+.3f} -> "
        f"Bessel={np.mean(res_bes['vs_all16_median']['ext1450_peak_r'][:6]):+.3f}",
        flush=True,
    )
    return cond_report


def write_summary_table(conditions: list[str], reports: dict[str, Any], out_root: Path) -> None:
    """Write machine-readable CSV & JSON summary across all conditions."""
    rows = []
    for c in conditions:
        r = reports[c]
        if r.get("status") == "prepared":
            continue
        ref = r["ref"]
        for name, block in [("baseline_1family", r["baseline"]), ("bessel_3family_v2", r["bessel_3family"])]:
            vm = block["vs_all16_median"]
            vt = block["vs_train12_mean"]
            vte = block["vs_test_mean"]
            best_ep = min(block["epoch_history"], key=lambda e: e["val_tot"]) if block["epoch_history"] else {}
            rows.append(dict(
                condition=c,
                model=name,
                best_epoch=best_ep.get("epoch"),
                best_val_tot=f"{best_ep.get('val_tot', float('nan')):.3f}" if best_ep else "",
                ref_all16_med_pJ=f"{ref['E_all16_med']:.2f}",
                ref_train12_mean_pJ=f"{ref['E_train12_mean']:.2f}",
                gen_energy_mean_pJ=f"{block['energy_mean_pJ']:.2f}",
                gen_energy_std_pJ=f"{block['energy_std_pJ']:.2f}",
                ratio_vs_train12=f"{block['energy_ratio_vs_train12_mean']:.3f}",
                ratio_vs_all16_med=f"{block['energy_ratio_vs_all16_med']:.3f}",
                half2_over_half1_med=f"{block['half2_over_half1_median']:.3f}",
                m1_m6_ext1450_rmse_db=f"{np.mean(vm['ext1450_rmse_db'][:6]):.3f}",
                m1_m10_ext1450_rmse_db=f"{np.mean(vm['ext1450_rmse_db']):.3f}",
                m1_m6_ext1450_peak_r=f"{np.mean(vm['ext1450_peak_r'][:6]):+.3f}",
                m1_m10_fullband_dec=f"{np.mean(vm['fullband_decades']):.3f}",
                m1_m6_rmse_vs_train_db=f"{np.mean(vt['ext1450_rmse_db'][:6]):.3f}",
                m1_m6_rmse_vs_test_db=f"{np.mean(vte['ext1450_rmse_db'][:6]):.3f}",
                mean_var_ratio_vs_train=f"{np.mean(vt['var_ratios']):.3f}",
                m7_m10_var_ratio_vs_train=f"{np.mean(vt['var_ratios'][6:]):.3f}",
                test_center_psd_ratio=f"{block['heldout_test_plot_rollout']['global_psd']['signals']['center']['generated_over_reference']:.3f}",
            ))
    if not rows:
        return
    with (out_root / "cross_condition_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_json(out_root / "cross_condition_summary.json", reports)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--only-prepare", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    adapter_dir = out_root / "global_basis_adapters"
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    all_reports: dict[str, Any] = {}
    for cond in DEFAULT_CONDITIONS:
        cached = out_root / cond / "condition_report.json"
        if cached.exists():
            all_reports[cond] = json.loads(cached.read_text())

    for cond in args.conditions:
        t0 = time.time()
        rep = run_condition(
            cond, out_root, adapter_dir, epochs=args.epochs,
            only_prepare=args.only_prepare, eval_only=args.eval_only,
            run_baseline=not args.no_baseline,
        )
        all_reports[cond] = rep
        print(f"--- Condition {cond} finished in {(time.time() - t0)/60.0:.2f} min ---", flush=True)

    summary_conds = [c for c in DEFAULT_CONDITIONS if c in all_reports] + [
        c for c in args.conditions if c not in DEFAULT_CONDITIONS and c in all_reports
    ]
    write_summary_table(summary_conds, all_reports, out_root)
    if not args.only_prepare and all(c in all_reports and "bessel_3family" in all_reports[c] for c in summary_conds):
        plot_cross_condition_scorecard(summary_conds, all_reports, fig_dir)

    print(f"\nALL DONE in {(time.time() - t_all)/60.0:.2f} min! Outputs at {out_root}", flush=True)


if __name__ == "__main__":
    main()
