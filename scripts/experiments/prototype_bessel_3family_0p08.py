"""Prototype and benchmark a Bessel-locked 3-Family Hybrid Model on clean 0p08.

Compares:
1. Baseline 1-Family Hybrid (same architecture as run_clean_hybrid_pipeline.py):
   - 11 center-weighted bands on empirical CENTERS_GRID (dominantly Mode 1)
   - TCN-15 Neural SDE on remainder + 100-step diffusion variance fine-tuning
2. Bessel-Locked 3-Family Prototype:
   - Single droplet radius R = 4.7588 mm + deep-water capillary dispersion locks ALL
     resonant frequencies across:
       * m=0 (Mode 1):  n=2..12 (11 frequencies)
       * m=1 (Modes 2,3): n=3..12 (10 frequencies x 2 independent polarizations, shared f & gamma)
       * m=2 (Modes 5,6): n=2..12 (11 frequencies x 2 independent polarizations, shared f & gamma)
   - Zero free per-peak frequencies; only physical linewidth gamma per family-mode-index
     and empirical band variance are estimated from training repetitions 1..12.
   - TCN-15 Neural SDE trained on the modewise broadband remainder + 100-step fine-tuning.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.special import jn_zeros, jnp_zeros
import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.frequency_components import settling_samples
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import (
    complex_covariance, fit_filtered_band, local_excess_modes,
    projected_band, simulate_complex_band,
)
from modelling.frequency_hybrid.local_excess_remainder import load_bank, prepare_data
from modelling.frequency_hybrid.oscillators import oscillator_psd
from modelling.frequency_hybrid.study import center_weights, matrices, write_json
from modelling.neural_sde.train import load_model

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
EXP = "0p08"
SHARED_BASIS = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"

# Exact baseline centers from run_clean_hybrid_pipeline.py
BASELINE_CENTERS = [
    73.83, 126.56, 200.39, 274.22, 362.11,
    450.00, 537.89, 636.33, 741.80, 857.81, 980.86,
]

# Physical constants for the Bessel dispersion grid (from 0p10 audited basin radius)
BESSEL_RADIUS_M = 4.7588e-3
SIGMA = 0.0728
RHO = 998.0
GRAVITY = 9.81


def bessel_dispersion(roots: np.ndarray, radius_m: float = BESSEL_RADIUS_M) -> np.ndarray:
    k = np.asarray(roots, dtype=float) / radius_m
    omega = np.sqrt(GRAVITY * k + (SIGMA / RHO) * (k ** 3))
    return omega / (2.0 * np.pi)


def make_bands(centers: np.ndarray, low_edge: float = 50.0) -> np.ndarray:
    c = np.asarray(centers, dtype=float)
    middle = (c[:-1] + c[1:]) / 2.0
    low = max(low_edge, float(c[0] - (middle[0] - c[0])))
    upper = float(c[-1] + (c[-1] - middle[-1]))
    edges = np.r_[low, middle, upper]
    return np.column_stack((edges[:-1], edges[1:]))


def fit_locked_freq_gamma(records, frequency, spectral_matrix, fs, edges, sos, locked_freq_hz: float):
    """Fit ONLY damping gamma_per_second with frequency locked to the Bessel prediction."""
    covariance = np.mean([np.atleast_2d(np.cov(values, rowvar=False, bias=True)) for values in records], axis=0)
    spec_mat = np.asarray(spectral_matrix)
    if spec_mat.ndim == 2:
        spec_mat = spec_mat[:, None, None]
    elif spec_mat.ndim == 1:
        spec_mat = spec_mat[:, None, None]
    diagonal = np.diagonal(spec_mat, axis1=-2, axis2=-1).real
    # Project target spectrum strictly onto the active subspace variance
    total_var = max(float(np.sum(np.diag(covariance))), 1e-30)
    target = np.sum(diagonal, axis=-1) / total_var
    _, response = sosfreqz(sos, worN=2 * np.pi * np.asarray(frequency) / fs)
    response = abs(response) ** 4
    low, high = edges
    width = high - low
    nperseg = 2 * (len(frequency) - 1)
    mask = (frequency >= max(1.0, low - width)) & (frequency <= high + width)
    scale = max(float(target[mask].max()), 1e-30)

    def density(log_gamma):
        raw = oscillator_psd(locked_freq_hz, float(np.exp(log_gamma[0])), fs, nperseg)
        passed = float(np.sum(raw * response) / np.sum(raw))
        return raw * response / max(passed, 1e-30), passed

    def residual(log_gamma):
        return (density(log_gamma)[0][mask] - target[mask]) / scale

    init_gamma = np.clip(np.pi * width / 4.0, 2.0, min(np.pi * width, 2 * np.pi * low * 0.8))
    lo_g = np.log(1.0)
    hi_g = np.log(max(5.0, min(np.pi * width, 2 * np.pi * low * 0.9)))
    res = least_squares(residual, [np.log(init_gamma)], bounds=([lo_g], [hi_g]))
    gamma = float(np.exp(res.x[0]))
    _, passed = density(res.x)
    return dict(
        frequency_hz=float(locked_freq_hz),
        gamma_per_second=gamma,
        filter_passed_variance_fraction=passed,
        spectral_fit_relative_rmse=float(np.sqrt(np.mean(res.fun ** 2))),
    )


def fit_baseline_bank(data: SharedPODTrainingData, raw: dict, train_spectrum, frequency, fs: float, output_dir: Path) -> Path:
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
        excess = local_excess_modes(frequency, train_spectrum, weights, center, band, energy_fraction=0.95)
        if excess["rank"] > 1:
            excess["rank"] = 1
            excess["modes"] = excess["modes"][:, :1]
        train_components, train_coeffs = [], []
        for name in data.train_repetitions:
            comp, coeff = projected_band(raw[name][1], sos, excess["modes"], edge)
            train_components.append(comp)
            train_coeffs.append(coeff)
        band_freq, band_spec = matrices(train_components, fs, 32768)
        temporal = fit_filtered_band(train_components, band_freq, band_spec, fs, band, sos)
        coeff_cov, coeff_factor = complex_covariance(train_coeffs)
        passed_frac = max(float(temporal["filter_passed_variance_fraction"]), 1e-4)
        coeff_factor = coeff_factor / np.sqrt(passed_frac)

        temp_model = dict(
            modes=excess["modes"], coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
            frequency_hz=temporal["frequency_hz"], gamma_per_second=temporal["gamma_per_second"],
            edges_hz=band, filter_order=order, fs=fs,
        )
        sim_raw = simulate_complex_band(temp_model, 40000, paths=2, seed=100 + idx)
        sim_filt = sosfiltfilt(sos, sim_raw, axis=1, padlen=edge)[:, edge:-edge, :]
        sim_var = float(np.mean(np.var(sim_filt, axis=1)))
        meas_var = float(np.mean([np.var(c) for c in train_components]))
        power_corr = np.sqrt(max(meas_var, 1e-12) / max(sim_var, 1e-12))
        coeff_factor = coeff_factor * power_corr
        coeff_cov = coeff_cov * (power_corr ** 2)

        np.savez_compressed(
            osc_dir / f"band_{idx:02d}.npz",
            modes=excess["modes"], coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
            frequency_hz=temporal["frequency_hz"], gamma_per_second=temporal["gamma_per_second"],
            edges_hz=band, filter_order=order, fs=fs, nominal_center_hz=center,
            filter_passed_variance_fraction=passed_frac, power_correction=float(power_corr),
        )
        band_rows.append(dict(
            index=idx, nominal_center_hz=float(center), fitted_frequency_hz=float(temporal["frequency_hz"]),
            gamma_per_second=float(temporal["gamma_per_second"]), power_correction=float(power_corr),
        ))
        print(f"  [Baseline] Band {idx:02d} ({center:5.1f} Hz): fit={temporal['frequency_hz']:5.1f} Hz, gamma={temporal['gamma_per_second']:5.1f}/s")

    write_json(osc_dir / "summary.json", {"experiment": EXP, "type": "baseline_1family", "bands": band_rows})
    return osc_dir


def extract_m0_axisymmetric_vector(
    freq_sub: np.ndarray, spec_sub: np.ndarray, cw_sub: np.ndarray, fc: float, band: np.ndarray
) -> np.ndarray:
    """Extract rank-1 axisymmetric vector inside {M1, M4} via local spectral excess (slope-safe fallback)."""
    try:
        exc = local_excess_modes(freq_sub, spec_sub, cw_sub, float(fc), tuple(band), energy_fraction=0.95)
        vec = exc["modes"][:, :1]
    except ValueError:
        lo, hi = float(band[0]), float(band[1])
        width = hi - lo
        core = (freq_sub >= fc - 0.25 * width) & (freq_sub <= fc + 0.25 * width)
        if not np.any(core):
            core = (freq_sub >= lo) & (freq_sub <= hi)
        i_lo = int(np.argmin(np.abs(freq_sub - lo)))
        i_hi = int(np.argmin(np.abs(freq_sub - hi)))
        excess = np.mean(spec_sub[core], axis=0) - 0.5 * (spec_sub[i_lo] + spec_sub[i_hi])
        excess = 0.5 * (excess + excess.conj().T)
        evals, evecs = np.linalg.eigh(excess)
        if evals[-1] <= 0:
            cov_mat = np.mean(spec_sub[core], axis=0)
            cov_mat = 0.5 * (cov_mat + cov_mat.conj().T)
            _, evecs = np.linalg.eigh(cov_mat)
        vec = evecs[:, -1:]
    if vec[0, 0].real < 0:
        vec = -vec
    return vec / max(float(np.linalg.norm(vec)), 1e-12)


def fit_bessel_3family_bank(
    data: SharedPODTrainingData, raw: dict, fs: float, output_dir: Path, rank: int = 10, version: str = "v1"
) -> Path:
    osc_dir = output_dir / "oscillators"
    if (osc_dir / "summary.json").exists():
        return osc_dir
    if osc_dir.exists():
        shutil.rmtree(osc_dir)
    osc_dir.mkdir(parents=True, exist_ok=True)

    extend_ladder = (version == "v2")
    couple_m0_curv = (version == "v2")

    # Exact Bessel roots (Neumann J'_m = 0): v1 up to n=12 (~989 Hz), v2 up to n=16 (~1511-1581 Hz)
    if extend_ladder:
        f_m0 = bessel_dispersion(jn_zeros(1, 18)[1:16])    # 15 modes -> M1+M4
        f_m1 = bessel_dispersion(jnp_zeros(1, 18)[2:16])   # 14 modes -> M2 & M3
        f_m2 = bessel_dispersion(jnp_zeros(2, 18)[1:16])   # 15 modes -> M5 & M6
    else:
        f_m0 = bessel_dispersion(jn_zeros(1, 13)[1:12])    # 11 modes -> M1
        f_m1 = bessel_dispersion(jnp_zeros(1, 13)[2:12])   # 10 modes -> M2 & M3
        f_m2 = bessel_dispersion(jnp_zeros(2, 13)[1:12])   # 11 modes -> M5 & M6

    train_coords = [raw[name][1] for name in data.train_repetitions]
    if couple_m0_curv:
        m0_sub_idx = [0, 3]
        freq_14, spec_14 = matrices([arr[:, m0_sub_idx] for arr in train_coords], fs, 32768)
        cw_14 = center_weights(data)[m0_sub_idx]
    else:
        m0_sub_idx, freq_14, spec_14, cw_14 = [0], None, None, None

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

        n_pols = len(pol_subspaces)
        print(f"\n  --- Family {fam_name} ({len(centers)} Bessel frequencies x {n_pols} polarizations, {version}) ---")
        for k, (fc, band, order, sos) in enumerate(zip(centers, bands, orders, filters)):
            per_pol_components, per_pol_coeffs, per_pol_vecs = [], [], []
            pooled_for_gamma = []
            for sub_idx in pol_subspaces:
                if fam_name == "m0_piston" and couple_m0_curv:
                    v_sub = extract_m0_axisymmetric_vector(freq_14, spec_14, cw_14, float(fc), band)
                else:
                    v_sub = np.ones((len(sub_idx), 1), dtype=np.complex128)
                comps, coeffs = [], []
                for arr in train_coords:
                    comp_sub, coeff = projected_band(arr[:, sub_idx], sos, v_sub, edge)
                    comps.append(comp_sub)
                    coeffs.append(coeff)
                    # For 1-pol m=0 (2D subspace), pass comp_sub; for 2-pol m=1,2 (1D), pool 1D components
                    pooled_for_gamma.append(comp_sub)
                per_pol_components.append(comps)
                per_pol_coeffs.append(coeffs)
                per_pol_vecs.append(v_sub)

            band_freq, band_spec = matrices(pooled_for_gamma, fs, 32768)
            temporal = fit_locked_freq_gamma(pooled_for_gamma, band_freq, band_spec, fs, band, sos, locked_freq_hz=float(fc))
            gamma_shared = temporal["gamma_per_second"]
            passed_frac = max(float(temporal["filter_passed_variance_fraction"]), 1e-4)

            for sub_idx, comps, coeffs, v_sub in zip(pol_subspaces, per_pol_components, per_pol_coeffs, per_pol_vecs):
                mode_vec = np.zeros((rank, 1), dtype=np.complex128)
                mode_vec[sub_idx, 0] = v_sub[:, 0]

                coeff_cov, coeff_factor = complex_covariance(coeffs)
                coeff_factor = coeff_factor / np.sqrt(passed_frac)

                temp_model = dict(
                    modes=v_sub, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs,
                )
                sim_raw = simulate_complex_band(temp_model, 40000, paths=2, seed=200 + band_idx)
                sim_filt = sosfiltfilt(sos, sim_raw, axis=1, padlen=edge)[:, edge:-edge, :]
                sim_var = float(np.mean(np.sum(np.var(sim_filt, axis=1), axis=-1)))
                meas_var = float(np.mean([np.sum(np.var(c, axis=0)) for c in comps]))

                power_corr = np.sqrt(max(meas_var, 1e-12) / max(sim_var, 1e-12))
                coeff_factor = coeff_factor * power_corr
                coeff_cov = coeff_cov * (power_corr ** 2)

                np.savez_compressed(
                    osc_dir / f"band_{band_idx:02d}.npz",
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs, nominal_center_hz=float(fc),
                    filter_passed_variance_fraction=passed_frac, power_correction=float(power_corr),
                )
                m4_share = float(abs(mode_vec[3, 0]) ** 2) if fam_name == "m0_piston" else 0.0
                band_rows.append(dict(
                    index=band_idx, family=fam_name, pod_modes=[i + 1 for i in sub_idx],
                    bessel_locked_hz=float(fc), shared_gamma_per_second=float(gamma_shared),
                    power_correction=float(power_corr), meas_var=meas_var, m4_share=m4_share,
                ))
                band_idx += 1

            m4_info = f", M4_share={band_rows[-1]['m4_share']:.3f}" if fam_name == "m0_piston" and couple_m0_curv else ""
            print(f"    {fam_name} k={k+1:2d} (f_Bessel={fc:6.1f} Hz locked, [{band[0]:5.1f}-{band[1]:6.1f}]): gamma={gamma_shared:5.1f}/s{m4_info}")

    write_json(osc_dir / "summary.json", {
        "experiment": EXP, "type": f"bessel_locked_3family_{version}",
        "radius_m": BESSEL_RADIUS_M, "n_total_oscillators": band_idx, "bands": band_rows,
    })
    print(f"Saved Bessel-locked 3-family oscillator bank ({band_idx} orthogonal oscillators, {version}) to {osc_dir}")
    return osc_dir


def run_training_and_eval(tag: str, output_dir: Path, osc_dir: Path, epochs: int = 5, horizon: int = 50000) -> dict:
    rem_output = output_dir / "remainder_data"
    manifest_path = rem_output / "data/manifest.json"
    if not manifest_path.exists():
        print(f"\n[{tag}] Preparing remainder data...")
        manifest_path = Path(prepare_data(
            rem_output, osc_dir, experiment=EXP, rank=10,
            data_root=DATA_ROOT, shared_basis=SHARED_BASIS, include_test=False,
        ))
    else:
        print(f"\n[{tag}] Remainder manifest exists: {manifest_path}")

    ckpt_dir = output_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if not best_pt.exists():
        print(f"\n[{tag}] Training TCN-15 Neural SDE ({epochs} epochs)...")
        cmd = [
            PYTHON_BIN, "-m", "modelling.neural_sde", "train",
            "--experiment", EXP, "--rank", "10",
            "--data-root", str(DATA_ROOT),
            "--shared-basis", str(SHARED_BASIS),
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
        subprocess.run(cmd, check=True)

    # Fine-tune diffusion on displacement variance
    intrinsic_pt = ckpt_dir / "best_intrinsic.pt"
    if not intrinsic_pt.exists():
        print(f"\n[{tag}] Fine-tuning diagonal diffusion variance...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_model(str(best_pt), device=device)
        model.eval()
        for p in model.drift_model.parameters():
            p.requires_grad = False
        model.diffusion_model.raw_diagonal.requires_grad = True
        trainable_params = [model.diffusion_model.raw_diagonal]

        with open(manifest_path) as f:
            manifest = json.load(f)
        data_dir = manifest_path.parent
        train_seqs = []
        for r in range(1, 13):
            key = next((k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)), None)
            fpath = data_dir / manifest["records"][key]["files"]["remainder"]["path"]
            train_seqs.append(torch.tensor(np.load(fpath), dtype=torch.float32))

        horizons = [20, 50, 100, 200]
        target_vars = {H: torch.cat([s[H:] - s[:-H] for s in train_seqs], dim=0).var(dim=0).to(device) for H in horizons}
        optimizer = optim.Adam(trainable_params, lr=0.01)
        h_steps = model.config.history_steps
        step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
        max_h = max(horizons)
        h_set = set(horizons)
        best_loss, best_weights = float("inf"), None

        for it in range(1, 101):
            bz, bh = [], []
            for _ in range(64):
                seq = train_seqs[np.random.randint(len(train_seqs))]
                ts = np.random.randint(h_steps, len(seq) - max_h - 1)
                bz.append(seq[ts])
                bh.append(seq[ts - h_steps:ts].flip(0))
            z0 = torch.stack(bz).unsqueeze(1).to(device)
            hist = torch.stack(bh).unsqueeze(1).to(device)
            vel = model._frame_velocity(z0, hist)
            state, history = z0, hist
            tcn_cache = model.new_tcn_cache()
            losses = []
            for step in range(1, max_h + 1):
                bm, nf = model.velocity_base_step_distribution(state, history, vel, tcn_cache=tcn_cache)
                noise = torch.randn(state.shape, device=device, dtype=state.dtype)
                vel = bm + torch.matmul(noise, nf.T)
                state = state + step_size * vel
                history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
                if step in h_set:
                    gvar = (state - z0).squeeze(1).var(dim=0)
                    cw = torch.ones(10, device=device)
                    cw[4] = 2.0
                    losses.append((cw * ((torch.log(gvar + 1e-8) - torch.log(target_vars[step] + 1e-8)) ** 2)).mean())
            loss = torch.stack(losses).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_weights)
        ckpt_data = torch.load(best_pt, map_location="cpu", weights_only=False)
        ckpt_data["model_state"] = model.state_dict()
        torch.save(ckpt_data, intrinsic_pt)

    # Evaluate autonomous 50k rollout
    print(f"\n[{tag}] Evaluating 50,000-step autonomous rollout...")
    eval_dir = output_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()

    with open(manifest_path) as f:
        manifest = json.load(f)
    edge = int(manifest["edge_samples"])
    fs = float(manifest["fs"])
    scored_len = horizon - 2 * edge
    data_dir = manifest_path.parent
    val_keys = [next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in (13, 14)]
    rem_data = [np.load(data_dir / manifest["records"][k]["files"]["remainder"]["path"]) for k in val_keys]
    full_data = [np.load(data_dir / manifest["records"][k]["files"]["full"]["path"]) for k in val_keys]
    ref_full = np.stack(full_data)

    h_steps = model.config.history_steps
    inits = torch.tensor(np.stack([r[h_steps] for r in rem_data]), dtype=torch.float32, device=device)
    hists = torch.tensor(np.stack([r[h_steps - 1::-1].copy() for r in rem_data]), dtype=torch.float32, device=device)
    generator = torch.Generator(device=device).manual_seed(41)
    state = inits[:, None, :].expand(-1, 1, -1).clone()
    history = hists[:, None, :h_steps].expand(-1, 1, -1, -1).clone()
    vel = model._frame_velocity(state, history)
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    tcn_cache = model.new_tcn_cache()

    states = [state]
    with torch.no_grad():
        for _ in range(horizon):
            noise = torch.randn(state.shape, device=device, dtype=state.dtype, generator=generator)
            bm, nf = model.velocity_base_step_distribution(state, history, vel, tcn_cache=tcn_cache)
            vel = bm + torch.matmul(noise, nf.T)
            state = state + step_size * vel
            history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
            states.append(state)
    gen_rem = torch.stack(states, dim=2).cpu().numpy()[:, :, edge:edge + scored_len, :]

    _, models_bank = load_bank(osc_dir)
    bank_draw = np.zeros((2, 1, scored_len, 10), dtype=np.float64)
    overlap = 0.0578
    for idx, m in enumerate(models_bank):
        low, high = np.asarray(m["edges_hz"], dtype=float)
        width = high - low
        sos = butter(int(m.get("filter_order", 4)), [max(10.0, low - overlap * width), high + overlap * width],
                     btype="bandpass", fs=fs, output="sos")
        raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=2, seed=1041 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:-edge, :]
        bank_draw += filt[:, None, :, :]

    hybrid = gen_rem + bank_draw
    ref_crop = ref_full[:, edge:edge + scored_len]

    # Run canonical plot_rollout for standardized modal PSD and global PSD errors
    np.savez_compressed(
        eval_dir / "rollout.npz",
        trajectories=hybrid, reference=ref_crop,
        reference_time=np.stack([np.arange(scored_len) / fs, np.arange(scored_len) / fs]),
        repetition=np.array(val_keys), start_index=np.array([edge, edge]),
    )
    with open(eval_dir / "metrics.json", "w") as f:
        json.dump({
            "rank": 10, "include_spatial_mean": False, "spatial_mean_representation": "embedded_in_pod",
            "source_shared_basis": str(SHARED_BASIS), "time_units": "s", "signal_units": "microns",
            "fs": fs, "physical_lag": 1.0 / fs, "lag_steps": 1, "spatial_mean_highpass_hz": None,
            "checkpoint": str(intrinsic_pt),
        }, f, indent=2)

    subprocess.run([PYTHON_BIN, "-m", "data_analysis.plot_rollout", str(eval_dir), "--nperseg", "8192", "--modal-psd", "--overwrite"], check=True)

    # Read official summaries
    with open(eval_dir / "modal_psd/summary.json") as f:
        modal_psd_summary = json.load(f)
    with open(eval_dir / "psd/summary.json") as f:
        global_psd_summary = json.load(f)

    # Energy & modal variance ratios (> 50 Hz)
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    ref_hp = sosfiltfilt(sos50, ref_crop, axis=-2)
    hyb_hp = sosfiltfilt(sos50, hybrid[:, 0], axis=-2)
    with h5py.File(SHARED_BASIS, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)
    E_ref_hp = float(np.mean(compute_energies(ref_hp, pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"]))
    E_gen_hp = float(np.mean(compute_energies(hyb_hp, pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"]))

    var_ratios = (np.var(hyb_hp.reshape(-1, 10), axis=0) / np.var(ref_hp.reshape(-1, 10), axis=0)).tolist()

    # In-band (50-1100 Hz) log10 PSD RMSE per mode for direct resonant-range comparison
    f_w, p_ref_m = signal.welch(ref_crop, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    _, p_gen_m = signal.welch(hybrid[:, 0], fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_ref_mean = np.mean(p_ref_m, axis=0)  # (n_f, 10)
    p_gen_mean = np.mean(p_gen_m, axis=0)
    band_mask = (f_w >= 60.0) & (f_w <= 1050.0)
    mode_rmse_db = [float(10.0 * np.sqrt(np.mean((np.log10(p_gen_mean[band_mask, m]) - np.log10(p_ref_mean[band_mask, m])) ** 2))) for m in range(10)]

    summary = {
        "tag": tag,
        "energy_hp50_ref_pJ": E_ref_hp * 1e12,
        "energy_hp50_gen_pJ": E_gen_hp * 1e12,
        "energy_hp50_ratio": E_gen_hp / E_ref_hp,
        "modal_variance_ratios": var_ratios,
        "modal_psd_decades": [
            float(c["band_power_comparison"]["mean_absolute_log10_band_power_error_decades"])
            for c in modal_psd_summary["modes"]
        ],
        "mode_60_1050hz_rmse_db": mode_rmse_db,
        "global_center_psd_summary": global_psd_summary,
        "freqs": f_w,
        "p_ref_mean": p_ref_mean,
        "p_gen_mean": p_gen_mean,
        "rem_var_ratio": (np.var(rem_data[0], axis=0) / np.var(full_data[0], axis=0)).tolist(),
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--only-bank", action="store_true")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    args = parser.parse_args()

    proto_root = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto"
    data = SharedPODTrainingData(
        EXP, 10, data_root=str(DATA_ROOT), shared_basis=str(SHARED_BASIS),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    names = data.train_repetitions + data.validation_repetitions
    raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in names}
    train_records = [raw[name][1] for name in data.train_repetitions]
    frequency, train_spectrum = matrices(train_records, fs, 32768)

    base_dir = proto_root / "baseline_1family"
    suffix = "" if args.version == "v1" else f"_{args.version}"
    bessel_dir = proto_root / f"bessel_3family{suffix}"
    osc_base = fit_baseline_bank(data, raw, train_spectrum, frequency, fs, base_dir)
    osc_bessel = fit_bessel_3family_bank(data, raw, fs, bessel_dir, rank=10, version=args.version)

    if args.only_bank:
        return

    res_base = run_training_and_eval("Baseline (1-Fam Piston)", base_dir, osc_base, epochs=args.epochs)
    res_bessel = run_training_and_eval(f"Bessel (3-Fam {args.version})", bessel_dir, osc_bessel, epochs=args.epochs)

    print("\n" + "=" * 88)
    print(f"HEAD-TO-HEAD COMPARISON ON CLEAN 0p08 ({args.version}, Validation Reps 13-14, 50k Rollout)")
    print("=" * 88)
    print(f"Capillary Energy (>50 Hz) : Ref = {res_base['energy_hp50_ref_pJ']:.2f} pJ | "
          f"Baseline = {res_base['energy_hp50_gen_pJ']:.2f} pJ ({res_base['energy_hp50_ratio']:.2f}x) | "
          f"Bessel-{args.version} = {res_bessel['energy_hp50_gen_pJ']:.2f} pJ ({res_bessel['energy_hp50_ratio']:.2f}x)")
    print("\nMode | RemVar (Base->Bes) | VarRatio (Base vs Bes) | Full-Band PSD Err [dec] | 60-1050 Hz RMSE [dB]")
    print("-" * 88)
    for m in range(10):
        print(f" M{m+1:2d} | {res_base['rem_var_ratio'][m]:.3f} -> {res_bessel['rem_var_ratio'][m]:.3f}   | "
              f"{res_base['modal_variance_ratios'][m]:.2f}x  vs  {res_bessel['modal_variance_ratios'][m]:.2f}x   | "
              f"{res_base['modal_psd_decades'][m]:.3f}  vs  {res_bessel['modal_psd_decades'][m]:.3f}   | "
              f"{res_base['mode_60_1050hz_rmse_db'][m]:5.2f} dB vs {res_bessel['mode_60_1050hz_rmse_db'][m]:5.2f} dB")

    # Save clean summary & comparison figure (Modes 1, 2, 3, 4, 5, 6)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=True)
    f = res_base["freqs"]
    for idx, ax in enumerate(axes.ravel()):
        p_ref = res_base["p_ref_mean"][:, idx]
        p_bas = res_base["p_gen_mean"][:, idx]
        p_bes = res_bessel["p_gen_mean"][:, idx]
        ax.semilogy(f, p_ref, "k", lw=1.4, label="Ground Truth (0p08 Val)")
        ax.semilogy(f, p_bas, "#1f77b4", lw=1.1, ls="--", alpha=0.85,
                    label=f"Baseline 1-Fam ({res_base['mode_60_1050hz_rmse_db'][idx]:.1f} dB)")
        ax.semilogy(f, p_bes, "#d62728", lw=1.3,
                    label=f"Bessel 3-Fam {args.version} ({res_bessel['mode_60_1050hz_rmse_db'][idx]:.1f} dB)")
        ax.set_xlim(50, 1600 if args.version == "v2" else 1200)
        ax.set_ylim(1e-2, 1e8 if idx < 3 else 1e6)
        ax.set_title(f"POD Mode {idx+1}", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8.0, loc="upper right", frameon=True)
        if idx >= 3:
            ax.set_xlabel("Frequency [Hz]")
        if idx % 3 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]")

    fig.suptitle(f"Clean 0p08 Autonomous 50k Rollout: Baseline 1-Family vs. Bessel 3-Family ({args.version})", fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    fig_path = proto_root / f"comparison_modes1_6{suffix}.png"
    pdf_path = PROJECT_ROOT / f"thesis_notes/figures/bessel_3family{suffix}_0p08_proto.pdf"
    art_path = Path(f"/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee/bessel_3family{suffix}_0p08_proto.png")
    fig.savefig(fig_path, dpi=250)
    fig.savefig(pdf_path)
    fig.savefig(art_path, dpi=250)

    # Save machine-readable JSON (excluding huge arrays)
    out_json = {k: v for k, v in res_bessel.items() if k not in ("freqs", "p_ref_mean", "p_gen_mean")}
    base_json = {k: v for k, v in res_base.items() if k not in ("freqs", "p_ref_mean", "p_gen_mean")}
    write_json(proto_root / f"comparison_summary{suffix}.json", {"baseline": base_json, f"bessel_3family{suffix}": out_json})
    print(f"\nSaved comparison plot to {art_path} and {pdf_path}")


if __name__ == "__main__":
    main()
