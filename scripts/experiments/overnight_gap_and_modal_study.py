#!/usr/bin/env python3
"""
Overnight Gap Schedule & Modal PSD Matching Investigation:
Evaluates systematic alternatives on the clean 0p08 (and cross-forcing 0p10) condition:
1. Constant 50% Gap (Control baseline).
2. Progressive Frequency-Dependent Gap Schedule:
   - f < 250 Hz: alpha = 0.90 (10% gap, narrow valley where discrete peaks dominate).
   - 250 <= f < 750 Hz: alpha = 0.60 (40% gap, intermediate peak core isolation).
   - f >= 750 Hz: alpha = 0.35 (65% gap, smooth transition into the continuous turbulent background).
3. Mode 4 Curvature Decoupling:
   - 4-Family Bessel Bank separating Mode 1 (Piston) and Mode 4 (Curvature) into dedicated physical projections.
4. Cross-Forcing Validation on 0p10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.signal import butter, sosfiltfilt
import torch
import torch.optim as optim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts/experiments") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts/experiments"))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import projected_band, simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import bank_filters, load_bank, prepare_data, remainder_filter
from modelling.frequency_hybrid.oscillators import oscillator_psd
from modelling.frequency_hybrid.study import center_weights, matrices, write_json
from modelling.neural_sde.train import load_model

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"
BASIS_0P10_H5 = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/global_basis_adapters/0p10_global_shared_pod_r200.h5"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

R_BESSEL_M = 9.525e-3 / 2.0  # Chamber radius R = 4.7625 mm
SCORED_LEN = 51232
START_IDX = 14401
PEAK_FREQS = [57.7, 79.5, 104.9, 131.7, 160.0, 189.6, 220.4, 252.1, 284.8, 318.4, 352.8]


def bessel_dispersion(zeros: np.ndarray, radius_m: float = R_BESSEL_M,
                      gamma: float = 0.0728, rho: float = 998.0, g: float = 9.81, h_m: float = 0.015) -> np.ndarray:
    k = np.asarray(zeros, dtype=float) / radius_m
    tanh_kh = np.tanh(k * h_m)
    omega = np.sqrt((g * k + (gamma / rho) * (k ** 3)) * tanh_kh)
    return omega / (2.0 * np.pi)


def jn_zeros(n: int, nt: int) -> np.ndarray:
    from scipy.special import jn_zeros as _jn_zeros
    return _jn_zeros(n, nt)


def jnp_zeros(n: int, nt: int) -> np.ndarray:
    from scipy.special import jnp_zeros as _jnp_zeros
    return _jnp_zeros(n, nt)


def get_alpha(f_hz: float, schedule: str) -> float:
    if schedule == "constant_0p50":
        return 0.50
    elif schedule == "constant_0p75":
        return 0.75
    elif schedule == "progressive":
        if f_hz < 250.0:
            return 0.90
        elif f_hz < 750.0:
            return 0.60
        else:
            return 0.35
    return 0.50


def make_scheduled_bands(centers: np.ndarray, schedule: str, low_edge: float = 50.0) -> np.ndarray:
    c = np.asarray(centers, dtype=float)
    bands = []
    for k, fc in enumerate(c):
        alpha = get_alpha(fc, schedule)
        df_l = (c[k] - c[k - 1]) if k > 0 else (fc - low_edge)
        df_r = (c[k + 1] - c[k]) if k < len(c) - 1 else df_l
        b_low = max(low_edge, fc - 0.5 * alpha * df_l)
        b_high = fc + 0.5 * alpha * df_r
        bands.append([b_low, b_high])
    return np.array(bands)


def fit_scheduled_bessel_bank(
    cond: str, data: SharedPODTrainingData, raw: dict[str, Any], fs: float,
    model_dir: Path, schedule: str, decouple_mode4: bool = False,
    radius_m: float = R_BESSEL_M, overwrite: bool = False,
) -> Path:
    osc_dir = model_dir / "oscillators"
    if osc_dir.exists() and not overwrite:
        print(f"Oscillators already exist in {osc_dir}, skipping fit.")
        return osc_dir

    if osc_dir.exists() and overwrite:
        shutil.rmtree(osc_dir, ignore_errors=True)
    osc_dir.mkdir(parents=True, exist_ok=True)

    f_m0 = bessel_dispersion(jn_zeros(1, 18)[1:16], radius_m=radius_m)
    f_m1 = bessel_dispersion(jnp_zeros(1, 18)[2:16], radius_m=radius_m)
    f_m2 = bessel_dispersion(jnp_zeros(2, 18)[1:16], radius_m=radius_m)

    train_coords = [raw[name][1] for name in data.train_repetitions]

    if decouple_mode4:
        family_specs = [
            ("m0_piston", f_m0, 50.0, [[0]]),
            ("m0_curvature", f_m0, 50.0, [[3]]),
            ("m1_tilt", f_m1, 74.0, [[1], [2]]),
            ("m2_saddle", f_m2, 50.0, [[4], [5]]),
        ]
    else:
        m0_sub_idx = [0, 3]
        freq_14, spec_14 = matrices([arr[:, m0_sub_idx] for arr in train_coords], fs, 32768)
        cw_14 = center_weights(data)[m0_sub_idx]
        family_specs = [
            ("m0_piston", f_m0, 50.0, [m0_sub_idx]),
            ("m1_tilt", f_m1, 74.0, [[1], [2]]),
            ("m2_saddle", f_m2, 50.0, [[4], [5]]),
        ]

    edge = 14401
    rank = 10
    family_models: dict[str, list[dict]] = {fam[0]: [] for fam in family_specs}
    band_idx = 0

    print(f"\n--- Step A1: Fitting Bessel Oscillators (schedule={schedule}, decouple_m4={decouple_mode4}) ---")
    for fam_name, centers, f_low, pol_subspaces in family_specs:
        bands = make_scheduled_bands(centers, schedule=schedule, low_edge=f_low)
        orders = np.full(len(centers), 2, dtype=int)
        filters = [butter(int(o), b, btype="bandpass", fs=fs, output="sos") for o, b in zip(orders, bands)]

        for k, (fc, band, order, sos) in enumerate(zip(centers, bands, orders, filters)):
            per_pol_components, per_pol_coeffs, per_pol_vecs = [], [], []
            pooled_for_gamma = []
            for sub_idx in pol_subspaces:
                if fam_name == "m0_piston" and not decouple_mode4:
                    from prototype_bessel_3family_0p08 import extract_m0_axisymmetric_vector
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
            from prototype_bessel_3family_0p08 import fit_locked_freq_gamma
            temporal = fit_locked_freq_gamma(pooled_for_gamma, band_freq, band_spec, fs, band, sos, locked_freq_hz=float(fc))
            gamma_shared = float(temporal["gamma_per_second"])
            passed_frac = max(float(temporal["filter_passed_variance_fraction"]), 1e-4)

            for sub_idx, comps, coeffs, v_sub in zip(pol_subspaces, per_pol_components, per_pol_coeffs, per_pol_vecs):
                mode_vec = np.zeros((rank, 1), dtype=np.complex128)
                mode_vec[sub_idx, 0] = v_sub[:, 0]

                meas_var = float(np.mean([np.sum(np.var(c, axis=0)) for c in comps]))
                coeff_cov = np.atleast_2d(np.mean([np.atleast_2d(np.cov(c, rowvar=False, bias=True)) for c in coeffs], axis=0))
                coeff_factor = np.linalg.cholesky(coeff_cov) if np.linalg.matrix_rank(coeff_cov) == len(coeff_cov) else np.sqrt(np.maximum(np.diag(coeff_cov), 1e-12))[:, None]

                temp_model = dict(
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs,
                )
                sim_len = 40000
                sim_raw = simulate_complex_band(temp_model, sim_len + 2 * edge, paths=4, seed=200 + band_idx)
                sim_filt = sosfiltfilt(sos, sim_raw, axis=1, padlen=edge)[:, edge:edge + sim_len, :]
                sim_var = float(np.mean(np.sum(np.var(sim_filt, axis=1), axis=-1)))
                power_corr = float(np.sqrt(max(meas_var, 1e-12) / max(sim_var, 1e-12)))

                coeff_factor = coeff_factor * power_corr
                coeff_cov = coeff_cov * (power_corr ** 2)

                m_data = dict(
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs, nominal_center_hz=float(fc),
                    filter_passed_variance_fraction=passed_frac, power_correction=power_corr,
                    sub_idx=sub_idx, family=fam_name, meas_var=meas_var, sos=sos, edge=edge,
                )
                family_models[fam_name].append(m_data)
                band_idx += 1

    # Save preliminary models
    idx = 0
    all_fams = list(family_models.keys())
    for fam_name in all_fams:
        for m in family_models[fam_name]:
            np.savez_compressed(
                osc_dir / f"band_{idx:02d}.npz",
                modes=m["modes"], coefficient_covariance=m["coefficient_covariance"],
                coefficient_factor=m["coefficient_factor"], frequency_hz=m["frequency_hz"],
                gamma_per_second=m["gamma_per_second"], edges_hz=m["edges_hz"],
                filter_order=m["filter_order"], fs=m["fs"], nominal_center_hz=m["nominal_center_hz"],
                filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
                power_correction=m["power_correction"], family=fam_name,
            )
            idx += 1
    write_json(osc_dir / "summary.json", {"condition": cond, "schedule": schedule, "decouple_mode4": decouple_mode4, "total_bands": idx})
    print(f"Fitted {idx} oscillators saved to {osc_dir}")
    return osc_dir


def prepare_scheduled_remainder(cond: str, basis_h5: Path, osc_dir: Path, model_dir: Path) -> Path:
    rem_out = model_dir / "remainder_data"
    manifest_path = rem_out / "data/manifest.json"
    if manifest_path.exists():
        return manifest_path
    print(f"\n--- Step B: Preparing Decomposition Remainder Cache ({cond}) ---")
    t0 = time.time()
    manifest_path = prepare_data(
        rem_out, osc_dir, experiment=cond, include_test=True, edge_seconds=0.125,
        data_root=str(DATA_ROOT), shared_basis=str(basis_h5.resolve()), rank=10,
    )
    print(f"Remainder cache prepared in {time.time() - t0:.1f} s")
    return manifest_path


def calibrate_oscillator_bank_targets(
    data: SharedPODTrainingData, osc_dir: Path, manifest_path: Path, decouple_mode4: bool = False,
) -> None:
    """Calibrate oscillator covariance matrices against true target variance."""
    fs = 1.0 / data.native_dt
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    train_coords = [data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in data.train_repetitions]
    v_tr_hp = np.mean([np.var(sosfiltfilt(sos50, arr, axis=0), axis=0) for arr in train_coords], axis=0)

    # Measure exact remainder variance after complement projection
    artifacts, models = load_bank(osc_dir)
    filters = bank_filters(models, fs)
    edge = 14401

    with open(manifest_path) as f:
        man = json.load(f)
    data_dir = manifest_path.parent
    train_keys = [k for k in man["records"] if any(k.endswith(f"_rep{r}") or k.endswith(f"rep{r}") for r in range(1, 13))]
    sample_rem_list = [np.load(data_dir / man["records"][k]["files"]["remainder"]["path"]) for k in train_keys[:2]]
    rem_filt_vars = []
    for s_rem in sample_rem_list:
        filt_s = remainder_filter(s_rem[None, ...], models, filters, edge)[0]
        rem_filt_vars.append(np.var(sosfiltfilt(sos50, filt_s, axis=0), axis=0))
    v_rem_filt = np.mean(rem_filt_vars, axis=0)
    v_target_bank = np.maximum(v_tr_hp - v_rem_filt, 0.0)
    sim_len = 40000
    n_paths = 4

    # Simulate preliminary bank with independent seeds
    sim_bank = np.zeros((n_paths, sim_len, 10), dtype=np.float64)
    for idx, (m, sos) in enumerate(zip(models, filters)):
        raw_s = simulate_complex_band(m, sim_len + 2 * edge, paths=n_paths, seed=888 + idx * 100)
        filt_s = sosfiltfilt(sos, raw_s, axis=1, padlen=edge)[:, edge:edge + sim_len, :]
        sim_bank += filt_s
    hp_sim = sosfiltfilt(sos50, sim_bank, axis=1)
    v_sim_bank = np.mean(np.var(hp_sim, axis=1), axis=0)

    # Compute family scale factors
    v_s_m0 = max(float(v_sim_bank[0]), 1e-12)
    scale_m0 = float(np.sqrt(v_target_bank[0] / v_s_m0))

    v_s_m1 = max(float(0.5 * (v_sim_bank[1] + v_sim_bank[2])), 1e-12)
    v_tgt_m1 = float(0.5 * (v_target_bank[1] + v_target_bank[2]))
    scale_m1 = float(np.sqrt(v_tgt_m1 / v_s_m1))

    v_s_m2 = max(float(0.5 * (v_sim_bank[4] + v_sim_bank[5])), 1e-12)
    v_tgt_m2 = float(0.5 * (v_target_bank[4] + v_target_bank[5]))
    scale_m2 = float(np.sqrt(v_tgt_m2 / v_s_m2))

    if decouple_mode4:
        v_s_m4 = max(float(v_sim_bank[3]), 1e-12)
        v_tgt_m4 = float(v_target_bank[3])
        scale_m4 = float(np.sqrt(v_tgt_m4 / v_s_m4))
    else:
        scale_m4 = 1.0

    print(f"\n--- Target Bank Variance Calibration ---")
    print(f"  Scale m0 (Piston M1):    {scale_m0:.4f}")
    if decouple_mode4:
        print(f"  Scale m0 (Curvature M4): {scale_m4:.4f}")
    print(f"  Scale m1 (Tilt M2/3):    {scale_m1:.4f}")
    print(f"  Scale m2 (Saddle M5/6):  {scale_m2:.4f}")

    # Permanently update oscillator files
    for path, m in zip(artifacts, models):
        fam = m.get("family", "")
        if fam == "m0_piston":
            s = scale_m0
        elif fam == "m0_curvature":
            s = scale_m4
        elif fam == "m1_tilt":
            s = scale_m1
        else:
            s = scale_m2

        new_cov = m["coefficient_covariance"] * (s ** 2)
        new_factor = m["coefficient_factor"] * s
        new_power = float(m.get("power_correction", 1.0) * s)

        m_dict = dict(
            modes=m["modes"], coefficient_covariance=new_cov, coefficient_factor=new_factor,
            frequency_hz=m["frequency_hz"], gamma_per_second=m["gamma_per_second"],
            edges_hz=m["edges_hz"], filter_order=m["filter_order"], fs=m["fs"],
            nominal_center_hz=m["nominal_center_hz"],
            filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
            power_correction=new_power, family=fam,
        )
        np.savez_compressed(path, **m_dict)
    print("Oscillator bank parameters updated on disk.")


def train_neural_sde(cond: str, basis_h5: Path, manifest_path: Path, model_dir: Path, epochs: int = 5) -> Path:
    ckpt_dir = model_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"Neural SDE checkpoint already exists: {best_pt}")
        return best_pt

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n--- Step C: Training Neural SDE ({epochs} epochs on CUDA) ---")
    cmd = [
        PYTHON_BIN, "-m", "modelling.neural_sde", "train",
        "--experiment", cond,
        "--rank", "10",
        "--data-root", str(DATA_ROOT),
        "--shared-basis", str(basis_h5.resolve()),
        "--temporal-component-manifest", str(manifest_path),
        "--temporal-component", "remainder",
        "--state-variable", "velocity",
        "--residual-architecture", "tcn",
        "--tcn-channels", "15",
        "--tcn-dilations", "1", "2", "4", "8", "16",
        "--drift-type", "damped_residual",
        "--damped-operator", "spsd",
        "--diffusion-type", "diagonal",
        "--epochs", str(epochs),
        "--output", str(ckpt_dir),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
    ]
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise RuntimeError(f"Neural SDE training failed with code {res.returncode}")
    print(f"Neural SDE training finished in {time.time() - t0:.1f} s")
    return best_pt


def finetune_diffusion(best_pt: Path, manifest_path: Path, iterations: int = 200, batch_size: int = 128) -> Path:
    ckpt_dir = best_pt.parent
    intrinsic_pt = ckpt_dir / "best_intrinsic.pt"
    if intrinsic_pt.exists():
        return intrinsic_pt

    print(f"\n--- Step D: Diffusion Fine-Tuning ({iterations} steps) ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(best_pt), device=device)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False
    model.diffusion_model.raw_diagonal.requires_grad = True
    trainable = [model.diffusion_model.raw_diagonal]

    with open(manifest_path) as f:
        manifest = json.load(f)
    data_dir = manifest_path.parent
    train_keys = [next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in range(1, 13)]
    seqs = [np.load(data_dir / manifest["records"][k]["files"]["remainder"]["path"]) for k in train_keys]

    h_steps = model.config.history_steps
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)

    horizons = [20, 50, 100, 200, 500]
    max_h = max(horizons)

    target_vars = {}
    for h in horizons:
        diffs = [np.var(s[h:] - s[:-h], axis=0) for s in seqs]
        target_vars[h] = torch.tensor(np.mean(diffs, axis=0), device=device, dtype=torch.float32)

    stat_var = np.mean([np.var(s, axis=0) for s in seqs], axis=0)
    stationary_targets = torch.tensor(stat_var, device=device, dtype=torch.float32)

    indices = [(s_idx, t) for s_idx, s in enumerate(seqs) for t in range(h_steps, len(s) - max_h)]
    indices = np.array(indices)

    def sample_batch(bsz: int):
        pick = np.random.choice(len(indices), bsz, replace=False)
        z0_batch = [seqs[s_idx][t] for s_idx, t in indices[pick]]
        hist_batch = [seqs[s_idx][t - h_steps:t][::-1].copy() for s_idx, t in indices[pick]]
        return (torch.tensor(np.stack(z0_batch), dtype=torch.float32, device=device),
                torch.tensor(np.stack(hist_batch), dtype=torch.float32, device=device))

    eval_z0, eval_hist = sample_batch(256)
    eval_noise = torch.randn(max_h, 256, 10, device=device, dtype=torch.float32)

    def compute_loss(z0_b, hist_b, noise=None):
        bsz = z0_b.shape[0]
        cur_z = z0_b
        cur_hist = hist_b
        diff_mat = model.diffusion_matrix()
        diff_total_loss = torch.tensor(0.0, device=device)
        traj_states = []

        for step in range(1, max_h + 1):
            drift = model.drift(cur_z, cur_hist)
            if noise is not None:
                dw = noise[step - 1, :bsz] * np.sqrt(step_size)
            else:
                dw = torch.randn(bsz, 10, device=device) * np.sqrt(step_size)
            diffusion_term = dw @ diff_mat.T
            next_z = cur_z + drift * step_size + diffusion_term
            cur_hist = torch.cat([cur_z.unsqueeze(1), cur_hist[:, :-1]], dim=1)
            cur_z = next_z
            traj_states.append(cur_z)

            if step in horizons:
                pred_var = torch.var(cur_z - z0_b, dim=0)
                tgt_var = target_vars[step]
                diff_total_loss = diff_total_loss + torch.mean(((pred_var - tgt_var) / (tgt_var + 1e-4)) ** 2)

        long_sample = torch.stack(traj_states[-200:], dim=0)
        long_var = torch.mean(torch.var(long_sample, dim=1), dim=0)
        stat_loss = torch.mean(((long_var - stationary_targets) / (stationary_targets + 1e-4)) ** 2)
        return diff_total_loss / len(horizons) + 0.5 * stat_loss

    optimizer = optim.Adam(trainable, lr=0.01)
    with torch.no_grad():
        init_eval = float(compute_loss(eval_z0, eval_hist, eval_noise))

    best_eval = init_eval
    best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    for it in range(1, iterations + 1):
        bz, bh = sample_batch(batch_size)
        loss = compute_loss(bz, bh)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if it % 50 == 0 or it == iterations:
            with torch.no_grad():
                ev_loss = float(compute_loss(eval_z0, eval_hist, eval_noise))
            if ev_loss < best_eval:
                best_eval = ev_loss
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_weights)
    ckpt_data = torch.load(best_pt, map_location="cpu", weights_only=False)
    ckpt_data["model_state"] = model.state_dict()
    torch.save(ckpt_data, intrinsic_pt)
    print(f"Calibrated diffusion checkpoint saved to {intrinsic_pt}")
    return intrinsic_pt


def rollout_and_evaluate(
    model_dir: Path, cond: str, basis_h5: Path, n_paths: int = 16,
) -> dict[str, Any]:
    """Autonomous rollout and comprehensive metrics evaluation."""
    osc_dir = model_dir / "oscillators"
    manifest_path = model_dir / "remainder_data/data/manifest.json"
    intrinsic_pt = model_dir / "checkpoint/best_intrinsic.pt"
    figures_dir = model_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path) as f:
        man = json.load(f)
    edge = max(int(man["edge_samples"]), START_IDX)
    fs = float(man["fs"])
    horizon = SCORED_LEN + 2 * edge

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(intrinsic_pt), device=device)
    model.eval()

    dd = manifest_path.parent
    train_keys = [next(k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in range(1, 13)]
    h_steps = model.config.history_steps

    z0_list, hist_list = [], []
    for p in range(n_paths):
        key = train_keys[p % len(train_keys)]
        seq = np.load(dd / man["records"][key]["files"]["remainder"]["path"])
        ts = edge + (p // len(train_keys)) * 1000
        z0_list.append(torch.tensor(seq[ts], dtype=torch.float32, device=device))
        hist_list.append(torch.tensor(seq[ts - h_steps:ts].copy(), dtype=torch.float32, device=device).flip(0))

    z0 = torch.stack(z0_list)
    hist = torch.stack(hist_list)

    print(f"Generating {n_paths}-path Neural SDE rollout ({horizon} frames on {device})...")
    t0 = time.time()
    traj = model.rollout(z0, horizon=horizon, num_trajectories=1, history_states=hist, seed=101)
    gen_traj_np = traj[:, 0, :, :].detach().cpu().numpy()
    gen_rem_raw = gen_traj_np[:, edge:edge + SCORED_LEN, :]
    print(f"SDE rollout finished in {time.time() - t0:.1f} s")

    print(f"Simulating calibrated Bessel oscillators ({n_paths} paths)...")
    _, models = load_bank(osc_dir)
    filters = bank_filters(models, fs)
    bank_draw = np.zeros_like(gen_rem_raw)
    t_bank = time.time()
    for idx, (m, sos) in enumerate(zip(models, filters)):
        raw_sim = simulate_complex_band(m, SCORED_LEN + 2 * edge, paths=n_paths, seed=101 * 100 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + SCORED_LEN, :]
        bank_draw += filt
    print(f"Oscillator simulation finished in {time.time() - t_bank:.1f} s")

    print("Applying complement filter to generated remainder...")
    gen_rem_filt = remainder_filter(gen_traj_np[:, :SCORED_LEN + 2 * edge, :], models, filters, edge)[:, :SCORED_LEN, :]
    hyb_filt = gen_rem_filt + bank_draw

    np.save(model_dir / "ens_trajs_filt.npy", hyb_filt)
    np.save(model_dir / "gen_rem_raw.npy", gen_rem_raw)

    # Reference evaluation
    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(basis_h5.resolve()),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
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

    hp_filt = sosfiltfilt(sos50, hyb_filt, axis=1)
    v_filt_mean = np.mean(np.var(hp_filt, axis=1), axis=0)

    with h5py.File(basis_h5, "r") as h5:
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

    per_rep_E_gen = [
        float(np.mean(compute_energies(hp_filt[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
        for i in range(len(hyb_filt))
    ]
    E_gen_mean = float(np.mean(per_rep_E_gen))

    mid = hp_filt.shape[1] // 2
    e_h1 = [float(np.mean(compute_energies(hp_filt[i:i + 1, :mid], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(hyb_filt))]
    e_h2 = [float(np.mean(compute_energies(hp_filt[i:i + 1, mid:], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(hyb_filt))]
    stationarity = float(np.median(np.array(e_h2) / np.maximum(np.array(e_h1), 1e-12)))

    _, p_filt_all = signal.welch(hyb_filt, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_filt_mean = np.mean(p_filt_all, axis=0)

    # In-band RMSE and Detrended peak correlation
    inband = (f_w >= 60.0) & (f_w <= 1050.0)
    rmse_db, peak_r = [], []
    for m in range(10):
        rmse_db.append(float(10.0 * np.sqrt(np.mean((np.log10(p_filt_mean[inband, m]) - np.log10(p_tr_mean[inband, m])) ** 2))))
        lm = np.log10(p_filt_mean[inband, m]) - np.polyval(np.polyfit(f_w[inband], np.log10(p_filt_mean[inband, m]), 1), f_w[inband])
        lr = np.log10(p_tr_mean[inband, m]) - np.polyval(np.polyfit(f_w[inband], np.log10(p_tr_mean[inband, m]), 1), f_w[inband])
        peak_r.append(float(np.corrcoef(lm, lr)[0, 1]))

    # Peak MAE
    p_diffs = []
    for pf in PEAK_FREQS:
        k = np.argmin(np.abs(f_w - pf))
        p_diffs.append(float(10.0 * np.log10(p_filt_mean[k, 0] / p_tr_mean[k, 0])))
    peak_mae = float(np.mean(np.abs(p_diffs)))

    var_ratios = (v_filt_mean / np.maximum(v_tr_mean, 1e-30)).tolist()

    scorecard = {
        "condition": cond,
        "energy": {
            "E_train_mean_pJ": E_tr_mean,
            "E_gen_mean_pJ": E_gen_mean,
            "energy_ratio": E_gen_mean / E_tr_mean,
            "stationarity_h2_h1": stationarity,
        },
        "peak_fit": {
            "peak_mae_db": peak_mae,
        },
        "modal_metrics": {
            "var_ratios": var_ratios,
            "inband_rmse_db": rmse_db,
            "detrended_peak_r": peak_r,
            "mode4_rmse_db": rmse_db[3],
            "mode4_peak_r": peak_r[3],
            "mode4_var_ratio": var_ratios[3],
        },
    }

    with open(model_dir / "scorecard.json", "w") as f_sc:
        json.dump(scorecard, f_sc, indent=2)

    # Generate 10-Mode PSD plot
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, layout="constrained")
    titles = [
        "Mode 1 (Piston)", "Mode 2 (Tilt cos)", "Mode 3 (Tilt sin)",
        "Mode 4 (Curvature)", "Mode 5 (Saddle xy)", "Mode 6 (Saddle x²-y²)",
        "Mode 7 (Higher m=3)", "Mode 8 (Higher m=3)", "Mode 9 (Higher radial)", "Mode 10 (Continuum)",
    ]
    for m in range(10):
        ax = axes.flatten()[m]
        ax.fill_between(f_w, p_q25_all[:, m], p_q75_all[:, m], color="#b0bec5", alpha=0.45, label="Real All-16 IQR" if m == 0 else None)
        ax.plot(f_w, p_med_all[:, m], "k:", lw=1.3, label="Real Median" if m == 0 else None)
        ax.plot(f_w, p_tr_mean[:, m], "k--", lw=1.5, label="Train Mean" if m == 0 else None)
        ax.plot(f_w, p_filt_mean[:, m], "r-", lw=1.7, label="Generated" if m == 0 else None)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1600)
        ax.set_ylim(bottom=1e-1 if m < 3 else (1e-2 if m < 6 else 1e-3))
        ax.grid(True, which="both", alpha=0.22)
        vr = var_ratios[m]
        rmse = rmse_db[m]
        pr = peak_r[m]
        ax.set_title(f"{titles[m]}\nVar: {vr:.3f}x | RMSE: {rmse:.2f} dB | r: {pr:+.2f}", fontsize=9.5, fontweight="bold")
        if m == 0:
            ax.legend(fontsize=7.5, loc="lower left")
        if m >= 5:
            ax.set_xlabel("Frequency [Hz]", fontsize=9)
        if m % 5 == 0:
            ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=9)

    fig_path1 = figures_dir / f"{model_dir.name}_10modes_psd.png"
    fig.savefig(fig_path1, dpi=200)
    fig.savefig(ARTIFACT_DIR / f"{model_dir.name}_10modes_psd.png", dpi=200)
    plt.close(fig)

    return scorecard


def run_experiment_configuration(
    exp_name: str, cond: str, basis_h5: Path, schedule: str, decouple_mode4: bool, epochs: int = 5,
) -> dict[str, Any]:
    print("\n" + "=" * 108)
    print(f"RUNNING CONFIGURATION: {exp_name} | Cond: {cond} | Schedule: {schedule} | Decouple M4: {decouple_mode4}")
    print("=" * 108)

    model_dir = PROJECT_ROOT / f"runs/experiments/{exp_name}"
    model_dir.mkdir(parents=True, exist_ok=True)

    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(basis_h5.resolve()),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    names = data.train_repetitions + data.validation_repetitions
    raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in names}

    # Step A: Fit Bessel Bank
    osc_dir = fit_scheduled_bessel_bank(cond, data, raw, fs, model_dir, schedule=schedule, decouple_mode4=decouple_mode4)

    # Step B: Remainder Cache
    manifest_path = prepare_scheduled_remainder(cond, basis_h5, osc_dir, model_dir)

    # Step A2: Calibrate Target Variance
    calibrate_oscillator_bank_targets(data, osc_dir, manifest_path, decouple_mode4=decouple_mode4)

    # Step C: Train Neural SDE
    best_pt = train_neural_sde(cond, basis_h5, manifest_path, model_dir, epochs=epochs)

    # Step D: Diffusion Fine-Tuning
    intrinsic_pt = finetune_diffusion(best_pt, manifest_path, iterations=200)

    # Step E: Rollout and Evaluation
    scorecard = rollout_and_evaluate(model_dir, cond, basis_h5, n_paths=16)

    m4_rmse = scorecard["modal_metrics"]["mode4_rmse_db"]
    m4_r = scorecard["modal_metrics"]["mode4_peak_r"]
    e_ratio = scorecard["energy"]["energy_ratio"]
    p_mae = scorecard["peak_fit"]["peak_mae_db"]
    print(f"\nCompleted {exp_name}: Energy={e_ratio:.3f}x | Peak MAE={p_mae:.2f} dB | M4 RMSE={m4_rmse:.2f} dB | M4 r={m4_r:+.2f}")
    return scorecard


def main():
    experiments = [
        # Exp A: Constant 50% Gap (Baseline Control)
        dict(
            exp_name="overnight_study_A_constant_50pct_0p08",
            cond="0p08",
            basis_h5=GLOBAL_BASIS_H5,
            schedule="constant_0p50",
            decouple_mode4=False,
            epochs=5,
        ),
        # Exp B: Progressive Gap Schedule (Frequency-dependent alpha)
        dict(
            exp_name="overnight_study_B_progressive_gap_0p08",
            cond="0p08",
            basis_h5=GLOBAL_BASIS_H5,
            schedule="progressive",
            decouple_mode4=False,
            epochs=5,
        ),
        # Exp C: Progressive Gap Schedule + Decoupled Mode 4 Curvature Family
        dict(
            exp_name="overnight_study_C_progressive_gap_m4decoupled_0p08",
            cond="0p08",
            basis_h5=GLOBAL_BASIS_H5,
            schedule="progressive",
            decouple_mode4=True,
            epochs=5,
        ),
        # Exp D: Cross-Forcing Generalization on 0p10 with Progressive Gap + Decoupled Mode 4
        dict(
            exp_name="overnight_study_D_progressive_gap_m4decoupled_0p10",
            cond="0p10",
            basis_h5=BASIS_0P10_H5,
            schedule="progressive",
            decouple_mode4=True,
            epochs=5,
        ),
    ]

    all_results = {}
    for exp in experiments:
        t_start = time.time()
        sc = run_experiment_configuration(
            exp["exp_name"], exp["cond"], exp["basis_h5"],
            exp["schedule"], exp["decouple_mode4"], epochs=exp["epochs"],
        )
        all_results[exp["exp_name"]] = sc
        print(f"Elapsed for {exp['exp_name']}: {time.time() - t_start:.1f} s")

    # Save master summary
    summary_path = PROJECT_ROOT / "runs/experiments/overnight_gap_and_modal_study_summary.json"
    with open(summary_path, "w") as f_sum:
        json.dump(all_results, f_sum, indent=2)
    print(f"\nAll experiments complete. Summary written to {summary_path}")


if __name__ == "__main__":
    main()
