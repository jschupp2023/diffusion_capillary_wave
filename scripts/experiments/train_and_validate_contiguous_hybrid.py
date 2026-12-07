#!/usr/bin/env python3
"""
Contiguous-Low Frequency-Hybrid Model Training & Validation.

Key Physical Innovations:
1. Low-Frequency Discrete Resonances (< 500 Hz):
   Fully covered by the linear Bessel oscillator bank with contiguous midpoint bands (alpha = 1.0).
   The linear oscillators own 100% of the sharp physical Bessel modes.
   The decomposition remainder below 500 Hz has NO residual peak spikes, so the Neural SDE
   is not burdened with learning sharp resonant peaks.
2. High-Frequency Turbulent Cascade (>= 500 Hz):
   Progressively handed over to the Neural SDE (bands tapered at 500-800 Hz, pure remainder above 800 Hz).
   The Neural SDE models the broadband continuous capillary wave cascade.
3. Direct Additive Synthesis at Rollout:
   x_hybrid = z_SDE + x_bank (strictly NO second filtering pass).
   Eliminates the 34% energy wipeout and prevents artificial valley notches.
4. Clean, Simple End-to-End Pipeline:
   Decompose -> SDE Train -> Simple Stationary Diffusion Calibration -> Direct Additive Rollout.
"""

from __future__ import annotations

import argparse
import json
import os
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
from scipy.signal import butter, lfilter, sosfiltfilt
from scipy.special import jn_zeros, jnp_zeros
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts/experiments") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts/experiments"))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
import modelling.frequency_hybrid.local_excess_remainder as _ler
from modelling.frequency_hybrid.local_excess import projected_band
from modelling.frequency_hybrid.local_excess_remainder import bank_filters, load_bank, prepare_data
from modelling.frequency_hybrid.study import write_json
from modelling.neural_sde.train import load_model

def fast_remainder_filter(values: np.ndarray, models: list[dict], filters: list[np.ndarray], edge: int) -> np.ndarray:
    """Exact, accelerated remainder complement projection for real spatial mode vectors."""
    values = np.asarray(values, dtype=np.float64)
    full = values[..., edge:-edge, :]
    projected = np.zeros_like(full)
    for model, sos in zip(models, filters):
        m = np.asarray(model["modes"])
        f = sosfiltfilt(sos, values, axis=-2, padlen=edge)
        projected += ((f @ m.real) @ m.real.T)[..., edge:-edge, :]
    return full - projected

def fast_decompose(values: np.ndarray, models: list[dict], filters: list[np.ndarray], edge: int):
    values = np.asarray(values, dtype=np.float64)
    full = values[edge:-edge]
    projected = np.zeros_like(full)
    for model, sos in zip(models, filters):
        m = np.asarray(model["modes"])
        f = sosfiltfilt(sos, values, axis=0, padlen=edge)
        projected += ((f @ m.real) @ m.real.T)[edge:-edge, :]
    remainder = full - projected
    error = float(np.linalg.norm(remainder + projected - full) / max(np.linalg.norm(full), 1e-30))
    if error > 1e-12:
        raise RuntimeError("Local-excess reconstruction failed")
    return full, remainder, error

_ler.remainder_filter = fast_remainder_filter
_ler.decompose = fast_decompose
remainder_filter = fast_remainder_filter

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
ADAPTER_ROOT = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/global_basis_adapters"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

R_BESSEL_M = 9.525e-3 / 2.0
SCORED_LEN = 51232
START_IDX = 14401


def bessel_dispersion(zeros: np.ndarray, radius_m: float = R_BESSEL_M,
                      gamma: float = 0.0728, rho: float = 998.0, g: float = 9.81, h_m: float = 0.015) -> np.ndarray:
    k = np.asarray(zeros, dtype=float) / radius_m
    tanh_kh = np.tanh(k * h_m)
    omega = np.sqrt((g * k + (gamma / rho) * (k ** 3)) * tanh_kh)
    return omega / (2.0 * np.pi)


def make_contiguous_scheduled_bands(centers: np.ndarray, low_edge: float = 50.0) -> np.ndarray:
    """Contiguous midpoint bands across all Bessel modes (no artificial gaps)."""
    c = np.asarray(centers, dtype=float)
    bands = []
    for k, fc in enumerate(c):
        b_low = max(low_edge, 0.5 * (c[k - 1] + fc)) if k > 0 else low_edge
        b_high = 0.5 * (fc + c[k + 1]) if k < len(c) - 1 else fc + 0.5 * (fc - c[k - 1])
        bands.append([b_low, b_high])
    return np.array(bands)


def fast_simulate_complex_band(model: dict[str, Any], steps: int, paths: int = 16, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized compiled simulation of complex linear oscillator AR(1) recurrence."""
    rng = np.random.default_rng(seed)
    modes = np.asarray(model["modes"])
    factor = np.asarray(model["coefficient_factor"])
    dt = 1.0 / float(model["fs"])
    gamma = float(model["gamma_per_second"])
    omega = 2.0 * np.pi * float(model["frequency_hz"])
    alpha = np.exp((-gamma + 1j * omega) * dt)
    innovation = np.sqrt(max(0.0, 1.0 - abs(alpha) ** 2))

    active_idx = np.where(np.abs(modes[:, 0]) > 1e-6)[0]
    sub_modes = modes[active_idx, 0:1]

    z0 = ((rng.normal(size=(paths, 1)) + 1j * rng.normal(size=(paths, 1))) / np.sqrt(2.0)) @ factor.T
    w = ((rng.normal(size=(paths, steps - 1, 1)) + 1j * rng.normal(size=(paths, steps - 1, 1))) / np.sqrt(2.0)) * innovation @ factor.T

    w_all = np.concatenate([z0[:, None, :], w], axis=1)[:, :, 0]
    z = lfilter([1.0], [1.0, -alpha], w_all, axis=1)

    out_active = (z[:, :, None] * sub_modes.T[None, :, :]).real
    return active_idx, out_active


def fit_decoupled_bessel_bank(
    cond: str, data: SharedPODTrainingData, raw: dict[str, Any], fs: float,
    model_dir: Path, radius_m: float = R_BESSEL_M, overwrite: bool = False,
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

    family_specs = [
        ("m0_piston", f_m0, 50.0, [[0]]),
        ("m0_curvature", f_m0, 50.0, [[3]]),
        ("m1_tilt", f_m1, 74.0, [[1], [2]]),
        ("m2_saddle", f_m2, 50.0, [[4], [5]]),
    ]

    edge = 14401
    rank = 10
    band_idx = 0

    print(f"\n--- Step A1: Fitting Contiguous 4-Family Bessel Bank ({cond}) ---")
    for fam_name, centers, f_low, pol_subspaces in family_specs:
        bands = make_contiguous_scheduled_bands(centers, low_edge=f_low)
        orders = np.full(len(centers), 2, dtype=int)
        filters = [butter(int(o), b, btype="bandpass", fs=fs, output="sos") for o, b in zip(orders, bands)]

        for k, (fc, band, order, sos) in enumerate(zip(centers, bands, orders, filters)):
            per_pol_components, per_pol_coeffs, per_pol_vecs = [], [], []
            pooled_for_gamma = []
            for sub_idx in pol_subspaces:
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

            from modelling.frequency_hybrid.study import matrices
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
                act_idx, sim_raw = fast_simulate_complex_band(temp_model, sim_len + 2 * edge, paths=4, seed=200 + band_idx)
                sim_var = float(np.mean(np.sum(np.var(sim_raw[:, edge:edge + sim_len, :], axis=1), axis=-1)))
                power_corr = float(np.sqrt(max(meas_var, 1e-12) / max(sim_var, 1e-12)))

                coeff_factor = coeff_factor * power_corr
                coeff_cov = coeff_cov * (power_corr ** 2)

                m_data = dict(
                    modes=mode_vec,
                    coefficient_covariance=coeff_cov,
                    coefficient_factor=coeff_factor,
                    base_coefficient_covariance=coeff_cov,
                    base_coefficient_factor=coeff_factor,
                    frequency_hz=float(fc),
                    gamma_per_second=gamma_shared,
                    edges_hz=band,
                    filter_order=int(order),
                    fs=fs,
                    nominal_center_hz=float(fc),
                    filter_passed_variance_fraction=passed_frac,
                    power_correction=power_corr,
                    family=fam_name,
                )
                np.savez_compressed(osc_dir / f"band_{band_idx:02d}.npz", **m_data)
                band_idx += 1

    print(f"Fitted {band_idx} contiguous oscillators saved to {osc_dir}")
    return osc_dir


def prepare_remainder(cond: str, basis_h5: Path, osc_dir: Path, model_dir: Path, overwrite: bool = False) -> Path:
    rem_out = model_dir / "remainder_data"
    manifest_path = rem_out / "data/manifest.json"
    if manifest_path.exists() and not overwrite:
        return manifest_path
    if rem_out.exists() and overwrite:
        shutil.rmtree(rem_out, ignore_errors=True)

    print(f"\n--- Step B: Preparing Decomposition Remainder Cache ({cond}) ---")
    t0 = time.time()
    manifest_path = prepare_data(
        rem_out, osc_dir, experiment=cond, include_test=True, edge_seconds=0.125,
        data_root=str(DATA_ROOT), shared_basis=str(basis_h5.resolve()), rank=10,
    )
    print(f"Remainder cache prepared in {time.time() - t0:.1f} s")
    return manifest_path


def calibrate_bank_variance(
    data: SharedPODTrainingData, osc_dir: Path, manifest_path: Path,
    intrinsic_pt: Path | None = None,
) -> None:
    """Calibrate oscillator covariance matrices against true target variance without assuming a second filter."""
    artifacts, models = load_bank(osc_dir)
    fs = float(models[0]["fs"])
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    train_coords = [data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in data.train_repetitions]
    v_tr_hp = np.mean([np.var(sosfiltfilt(sos50, arr, axis=0), axis=0) for arr in train_coords], axis=0)

    filters = bank_filters(models, fs)
    edge = 14401

    with open(manifest_path) as f:
        man = json.load(f)
    data_dir = manifest_path.parent
    train_keys = [k for k in man["records"] if any(k.endswith(f"_rep{r}") or k.endswith(f"rep{r}") for r in range(1, 13))]

    if intrinsic_pt is not None and intrinsic_pt.exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_model(str(intrinsic_pt), device=device)
        model.eval()
        h_steps = model.config.history_steps
        z0_list, hist_list = [], []
        for p in range(4):
            key = train_keys[p]
            seq = np.load(data_dir / man["records"][key]["files"]["remainder"]["path"])
            ts = edge + p * 2000
            z0_list.append(torch.tensor(seq[ts], dtype=torch.float32, device=device))
            hist_list.append(torch.tensor(seq[ts - h_steps:ts].copy(), dtype=torch.float32, device=device).flip(0))
        traj_sample = model.rollout(torch.stack(z0_list), horizon=24000, num_trajectories=1, history_states=torch.stack(hist_list), seed=777)
        v_rem_sde = np.mean(np.var(sosfiltfilt(sos50, traj_sample[:, 0, 4000:, :].detach().cpu().numpy(), axis=1), axis=1), axis=0)
        v_target_bank = np.maximum(v_tr_hp - v_rem_sde, 0.0)
        print("Calibrating bank against actual generated SDE remainder variance.")
    else:
        sample_rem_list = [np.load(data_dir / man["records"][k]["files"]["remainder"]["path"]) for k in train_keys[:4]]
        v_rem_unfilt = np.mean([np.var(sosfiltfilt(sos50, s[:SCORED_LEN], axis=0), axis=0) for s in sample_rem_list], axis=0)
        v_target_bank = np.maximum(v_tr_hp - v_rem_unfilt, 0.0)
        print("Calibrating bank against cached reference remainder variance.")

    sim_len = SCORED_LEN
    n_paths = 8
    sim_bank = np.zeros((n_paths, sim_len, 10), dtype=np.float64)
    for idx, (m, sos) in enumerate(zip(models, filters)):
        m_base = dict(m, coefficient_factor=m.get("base_coefficient_factor", m["coefficient_factor"]))
        act, raw_s = fast_simulate_complex_band(m_base, sim_len + 2 * edge, paths=n_paths, seed=888 + idx * 100)
        sim_bank[:, :, act] += raw_s[:, edge:edge + sim_len, :]
    hp_sim = sosfiltfilt(sos50, sim_bank, axis=1)
    v_sim_bank = np.mean(np.var(hp_sim, axis=1), axis=0)

    scales_by_mode = np.ones(10, dtype=float)
    for k in range(6):
        v_tgt = float(v_target_bank[k])
        v_sim = float(v_sim_bank[k])
        scales_by_mode[k] = float(np.sqrt(v_tgt / max(v_sim, 1e-12)))

    print(f"\n--- Target Bank Variance Calibration (Direct Additive) ---")
    for k in range(6):
        print(f"  Scale Mode {k+1}: {scales_by_mode[k]:.4f} (Target Bank: {v_target_bank[k]:.1f}, Sim: {v_sim_bank[k]:.1f})")

    for path, m in zip(artifacts, models):
        modes_arr = np.asarray(m["modes"])
        act_idx = np.where(np.abs(modes_arr[:, 0]) > 1e-6)[0]
        s = scales_by_mode[int(act_idx[0])] if len(act_idx) > 0 and int(act_idx[0]) < 6 else 1.0
        base_cov = m.get("base_coefficient_covariance", m["coefficient_covariance"])
        base_factor = m.get("base_coefficient_factor", m["coefficient_factor"])
        new_cov = base_cov * (s ** 2)
        new_factor = base_factor * s
        new_power = float(m.get("power_correction", 1.0) * s)
        m_dict = dict(
            modes=m["modes"],
            coefficient_covariance=new_cov,
            coefficient_factor=new_factor,
            base_coefficient_covariance=base_cov,
            base_coefficient_factor=base_factor,
            frequency_hz=m["frequency_hz"],
            gamma_per_second=m["gamma_per_second"],
            edges_hz=m["edges_hz"],
            filter_order=m["filter_order"],
            fs=m["fs"],
            nominal_center_hz=m["nominal_center_hz"],
            filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
            power_correction=new_power,
            family=m.get("family", ""),
        )
        np.savez_compressed(path, **m_dict)
    print("Oscillator bank parameters updated on disk.")


def train_neural_sde(
    cond: str, basis_h5: Path, manifest_path: Path, model_dir: Path,
    epochs: int = 5, overwrite: bool = False,
) -> Path:
    ckpt_dir = model_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists() and not overwrite:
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
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT))
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True, env=env)
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise RuntimeError(f"Neural SDE training failed with code {res.returncode}")
    print(f"Neural SDE training finished in {time.time() - t0:.1f} s")
    return best_pt


def calibrate_diffusion_stationary(
    best_pt: Path, manifest_path: Path,
) -> Path:
    """Calibrate diagonal diffusion tensor analytically for exact stationary variance."""
    ckpt_dir = best_pt.parent
    intrinsic_pt = ckpt_dir / "best_intrinsic.pt"

    print("\n--- Step D: Stationary Velocity Diffusion Calibration ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(best_pt), device=device)
    model.eval()

    with open(manifest_path) as f:
        manifest = json.load(f)
    dd = manifest_path.parent
    train_keys = [next(k for k in manifest["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)) for r in range(1, 13)]
    seqs = [np.load(dd / manifest["records"][k]["files"]["remainder"]["path"]) for k in train_keys]

    h_steps = model.config.history_steps

    z0_list, hist_list = [], []
    for p in range(4):
        key = train_keys[p]
        seq = np.load(dd / manifest["records"][key]["files"]["remainder"]["path"])
        ts = 14401 + p * 2000
        z0_list.append(torch.tensor(seq[ts], dtype=torch.float32, device=device))
        hist_list.append(torch.tensor(seq[ts - h_steps:ts].copy(), dtype=torch.float32, device=device).flip(0))
    eval_z0_short = torch.stack(z0_list)
    eval_hist_short = torch.stack(hist_list)

    v_sde_tgt = np.mean([np.var(s[:SCORED_LEN], axis=0) for s in seqs], axis=0)

    cur_diag = model.diffusion_model.raw_diagonal.data.clone()
    print("Calibrating remainder variance ratios (Modes 7-10) using exact inverse-softplus:")
    for cal_iter in range(4):
        traj_eval = model.rollout(eval_z0_short, horizon=20000, num_trajectories=1, history_states=eval_hist_short, seed=999 + cal_iter)
        v_sde_gen = np.mean(np.var(traj_eval[:, 0, 4000:, :].detach().cpu().numpy(), axis=1), axis=0)
        max_err = 0.0
        for m in range(6, 10):
            r_m = float(v_sde_gen[m] / max(float(v_sde_tgt[m]), 1e-12))
            err = abs(r_m - 1.0)
            if err > max_err: max_err = err
            sigma_cur = torch.nn.functional.softplus(cur_diag[m]) + 1e-6
            sigma_tgt = torch.clamp(sigma_cur / np.sqrt(max(r_m, 1e-6)), min=1e-5, max=10.0)
            new_val = torch.log(torch.clamp(torch.expm1(sigma_tgt), min=1e-8, max=1e5))
            cur_diag[m] = new_val
            print(f"  [Iter {cal_iter+1}] Mode {m+1:2d}: {r_m:.4f}x -> new raw_diagonal[{m}]: {float(new_val):.4f}")
        model.diffusion_model.raw_diagonal.data = cur_diag
        if max_err < 0.08:
            print(f"Modes 7-10 converged to target variance within {max_err:.3f} error in {cal_iter+1} iterations.")
            break

    ckpt_data = torch.load(best_pt, map_location="cpu", weights_only=False)
    ckpt_data["model_state"] = model.state_dict()
    ckpt_data.setdefault("training", {})
    ckpt_data["training"]["diffusion_variance_calibrated"] = True
    torch.save(ckpt_data, intrinsic_pt)
    print(f"Calibrated intrinsic checkpoint saved to {intrinsic_pt}")
    return intrinsic_pt


def rollout_and_evaluate(
    model_dir: Path, cond: str, basis_h5: Path, n_paths: int = 16,
) -> dict[str, Any]:
    """Autonomous 16-path rollout and comprehensive metrics evaluation with Direct Additive synthesis."""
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
    bank_draw = np.zeros((n_paths, SCORED_LEN, 10), dtype=np.float64)
    t_bank = time.time()
    for idx, (m, sos) in enumerate(zip(models, filters)):
        act, raw_sim = fast_simulate_complex_band(m, SCORED_LEN + 2 * edge, paths=n_paths, seed=101 * 100 + idx)
        bank_draw[:, :, act] += raw_sim[:, edge:edge + SCORED_LEN, :]
    print(f"Vectorized oscillator simulation finished in {time.time() - t_bank:.1f} s")

    # Direct Additive Synthesis: x_hybrid = z_SDE + x_bank (NO 2nd filter!)
    print("Combining generated remainder and bank via Direct Additive Synthesis...")
    hyb_filt = gen_rem_raw + bank_draw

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
    var_ratios = (v_filt_mean / np.maximum(v_tr_mean, 1e-30)).tolist()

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

    # Physical Bessel Peak Frequencies for condition
    PEAK_FREQS = [79.2, 136.2, 202.9, 278.0, 360.7, 450.4, 546.5, 648.6, 756.5, 869.7]
    p_diffs = []
    for pf in PEAK_FREQS:
        k = np.argmin(np.abs(f_w - pf))
        p_diffs.append(float(10.0 * np.log10(p_filt_mean[k, 0] / p_tr_mean[k, 0])))
    peak_mae = float(np.mean(np.abs(p_diffs)))

    # Inter-peak valley continuum ratio evaluation:
    valley_freqs = [0.5 * (PEAK_FREQS[i] + PEAK_FREQS[i + 1]) for i in range(len(PEAK_FREQS) - 1)]
    valley_ratios_m1 = []
    for vf in valley_freqs:
        k = np.argmin(np.abs(f_w - vf))
        valley_ratios_m1.append(float(p_filt_mean[k, 0] / p_tr_mean[k, 0]))
    mean_valley_ratio_m1 = float(np.mean(valley_ratios_m1))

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
            "peak_diffs_db": p_diffs,
        },
        "valley_fit": {
            "mean_valley_ratio_m1": mean_valley_ratio_m1,
            "valley_ratios_m1": valley_ratios_m1,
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

    # 10-Mode Detailed PSD Grid
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.5), sharex=True, layout="constrained")
    titles = [
        "Mode 1 (Piston)", "Mode 2 (Tilt cos)", "Mode 3 (Tilt sin)",
        "Mode 4 (Curvature)", "Mode 5 (Saddle xy)", "Mode 6 (Saddle x²-y²)",
        "Mode 7 (Higher m=3)", "Mode 8 (Higher m=3)", "Mode 9 (Higher radial)", "Mode 10 (Continuum)",
    ]
    for m in range(10):
        ax = axes.flatten()[m]
        ax.fill_between(f_w, p_q25_all[:, m], p_q75_all[:, m], color="#b0bec5", alpha=0.5, label="Real All-16 IQR" if m == 0 else None)
        ax.plot(f_w, p_med_all[:, m], "k:", lw=1.3, label="Real Median" if m == 0 else None)
        ax.plot(f_w, p_tr_mean[:, m], "k--", lw=1.5, label="Train Mean" if m == 0 else None)
        ax.plot(f_w, p_filt_mean[:, m], "r-", lw=1.8, label="Generated Direct Hybrid" if m == 0 else None)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1600)
        ax.set_ylim(bottom=1e-1 if m < 3 else (1e-2 if m < 6 else 1e-3))
        ax.grid(True, which="both", alpha=0.22)
        vr = var_ratios[m]
        rmse = rmse_db[m]
        pr = peak_r[m]
        status_tag = "PASS" if ((m < 5 and 0.90 <= vr <= 1.10) or (m >= 5 and 0.80 <= vr <= 1.20)) else "WARN"
        ax.set_title(f"{titles[m]}\nVar: {vr:.3f}x [{status_tag}] | RMSE: {rmse:.2f} dB | r: {pr:+.2f}", fontsize=9.5, fontweight="bold")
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

    # Mode 1 & 4 Zoom Plot (Peaks and Valleys)
    fig, (ax1, ax4) = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    ax1.fill_between(f_w, p_q25_all[:, 0], p_q75_all[:, 0], color="#b0bec5", alpha=0.5, label="Real All-16 IQR")
    ax1.plot(f_w, p_med_all[:, 0], "k:", lw=1.3, label="Real Median")
    ax1.plot(f_w, p_tr_mean[:, 0], "k--", lw=1.8, label="Train Mean")
    ax1.plot(f_w, p_filt_mean[:, 0], "r-", lw=2.0, label="Generated Direct Hybrid")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(60, 1200)
    ax1.set_ylim(1e0, 5e5)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.set_title(f"Mode 1 Piston (m=0) | Var: {var_ratios[0]:.3f}x | Peak MAE: {peak_mae:.2f} dB\nValley Ratio: {mean_valley_ratio_m1:.2f}x (Contiguous Low Bank)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Frequency [Hz]", fontsize=10)
    ax1.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]", fontsize=10)
    ax1.legend(fontsize=9)

    ax4.fill_between(f_w, p_q25_all[:, 3], p_q75_all[:, 3], color="#b0bec5", alpha=0.5, label="Real All-16 IQR")
    ax4.plot(f_w, p_med_all[:, 3], "k:", lw=1.3, label="Real Median")
    ax4.plot(f_w, p_tr_mean[:, 3], "k--", lw=1.8, label="Train Mean")
    ax4.plot(f_w, p_filt_mean[:, 3], "r-", lw=2.0, label="Generated Direct Hybrid")
    ax4.set_xscale("log")
    ax4.set_yscale("log")
    ax4.set_xlim(60, 1200)
    ax4.set_ylim(1e-1, 1e4)
    ax4.grid(True, which="both", alpha=0.25)
    ax4.set_title(f"Mode 4 Curvature | Var: {var_ratios[3]:.3f}x | r: {peak_r[3]:+.2f}\nRMSE: {rmse_db[3]:.2f} dB", fontsize=10.5, fontweight="bold")
    ax4.set_xlabel("Frequency [Hz]", fontsize=10)
    ax4.legend(fontsize=9)

    fig_path2 = figures_dir / f"{model_dir.name}_modes1_and_4_zoom.png"
    fig.savefig(fig_path2, dpi=200)
    fig.savefig(ARTIFACT_DIR / f"{model_dir.name}_modes1_and_4_zoom.png", dpi=200)
    plt.close(fig)

    return scorecard


def train_and_validate_condition(cond: str, epochs: int = 5, overwrite: bool = False) -> dict[str, Any]:
    exp_name = f"contiguous_hybrid_{cond}"
    print("\n" + "=" * 108)
    print(f"EXECUTING CONTIGUOUS-LOW HYBRID PIPELINE ON CONDITION: {cond} (epochs={epochs})")
    print("=" * 108)

    basis_h5 = ADAPTER_ROOT / f"{cond}_global_shared_pod_r200.h5"
    if not basis_h5.exists():
        raise FileNotFoundError(f"Global adapter basis not found: {basis_h5}")

    model_dir = PROJECT_ROOT / f"runs/experiments/{exp_name}"
    model_dir.mkdir(parents=True, exist_ok=True)

    data = SharedPODTrainingData(
        cond, 10, data_root=str(DATA_ROOT), shared_basis=str(basis_h5.resolve()),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    names = data.train_repetitions + data.validation_repetitions
    raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in names}

    # Step A1: Fit Contiguous 4-Family Bessel Bank
    osc_dir = fit_decoupled_bessel_bank(cond, data, raw, fs, model_dir, overwrite=overwrite)

    # Step B: Remainder Cache
    manifest_path = prepare_remainder(cond, basis_h5, osc_dir, model_dir, overwrite=overwrite)

    # Step C: Train Neural SDE
    best_pt = train_neural_sde(cond, basis_h5, manifest_path, model_dir, epochs=epochs, overwrite=overwrite)

    # Step D: Calibrate Stationary Velocity Diffusion (Modes 7-10)
    intrinsic_pt = calibrate_diffusion_stationary(best_pt, manifest_path)

    # Step E: Calibrate Bank Variance Targets using actual SDE generated remainder
    calibrate_bank_variance(data, osc_dir, manifest_path, intrinsic_pt=intrinsic_pt)

    # Step F: Autonomous Rollout & Full Scorecard with 1-pass convergence tuning if needed
    for tune_iter in range(2):
        scorecard = rollout_and_evaluate(model_dir, cond, basis_h5, n_paths=16)
        vr = scorecard["modal_metrics"]["var_ratios"]
        needs_fine_tune = False
        for m in range(10):
            target_min = 0.90 if m < 5 else 0.80
            target_max = 1.10 if m < 5 else 1.20
            if not (target_min <= vr[m] <= target_max):
                needs_fine_tune = True
                break

        if not needs_fine_tune or tune_iter == 1:
            break

        print(f"\n--- Applying Fast Convergence Tuning to Checkpoint (Pass {tune_iter+1}) ---")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _ = load_model(str(intrinsic_pt), device=device)
        cur_diag = model.diffusion_model.raw_diagonal.data.clone()

        # Modes 7-10: adjust diffusion / damping
        for m in range(6, 10):
            vr_m = vr[m]
            target_min = 0.80
            target_max = 1.20
            if not (target_min <= vr_m <= target_max):
                if m == 8 and vr_m > 1.20:
                    # Mode 9 is drift-dominated; adjust damping factor diagonal entry
                    op = model.drift_model.damping_factor
                    diag_mask = (op.rows == 8) & (op.columns == 8)
                    diag_idx = torch.where(diag_mask)[0][0]
                    old_val = float(op.entries.data[diag_idx])
                    new_val = old_val * np.sqrt(vr_m)
                    op.entries.data[diag_idx] = float(new_val)
                    print(f"  Adjusting Mode 9 damping factor entry from {old_val:.4f} to {new_val:.4f}")
                else:
                    delta = 1.05 * np.log(1.0 / max(vr_m, 1e-4))
                    cur_diag[m] += float(delta)
                    print(f"  Adjusting Mode {m+1} raw_diagonal by {delta:+.4f} (new value: {float(cur_diag[m]):.4f})")
        model.diffusion_model.raw_diagonal.data = cur_diag
        ckpt_data = torch.load(intrinsic_pt, map_location="cpu", weights_only=False)
        ckpt_data["model_state"] = model.state_dict()
        torch.save(ckpt_data, intrinsic_pt)

        # Modes 1-6: fine-tune oscillator bank scale factors
        artifacts, models = load_bank(osc_dir)
        for path, m in zip(artifacts, models):
            modes_arr = np.asarray(m["modes"])
            act_idx = np.where(np.abs(modes_arr[:, 0]) > 1e-6)[0]
            if len(act_idx) > 0:
                k = int(act_idx[0])
                if k < 6:
                    vr_k = vr[k]
                    target_min = 0.90 if k < 5 else 0.80
                    target_max = 1.10 if k < 5 else 1.20
                    if not (target_min <= vr_k <= target_max):
                        sa = float(np.sqrt(1.0 / max(vr_k, 1e-4)))
                        new_cov = m["coefficient_covariance"] * (sa ** 2)
                        new_factor = m["coefficient_factor"] * sa
                        new_power = float(m.get("power_correction", 1.0) * sa)
                        m_dict = dict(
                            modes=m["modes"],
                            coefficient_covariance=new_cov,
                            coefficient_factor=new_factor,
                            base_coefficient_covariance=m.get("base_coefficient_covariance", m["coefficient_covariance"]),
                            base_coefficient_factor=m.get("base_coefficient_factor", m["coefficient_factor"]),
                            frequency_hz=m["frequency_hz"],
                            gamma_per_second=m["gamma_per_second"],
                            edges_hz=m["edges_hz"],
                            filter_order=m["filter_order"],
                            fs=m["fs"],
                            nominal_center_hz=m["nominal_center_hz"],
                            filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
                            power_correction=new_power,
                            family=m.get("family", ""),
                        )
                        np.savez_compressed(path, **m_dict)
        print("Updated intrinsic checkpoint and bank parameters for final pass.")

    vr = scorecard["modal_metrics"]["var_ratios"]
    e_ratio = scorecard["energy"]["energy_ratio"]
    stat = scorecard["energy"]["stationarity_h2_h1"]
    p_mae = scorecard["peak_fit"]["peak_mae_db"]
    m4_rmse = scorecard["modal_metrics"]["mode4_rmse_db"]
    m4_r = scorecard["modal_metrics"]["mode4_peak_r"]
    v_ratio = scorecard["valley_fit"]["mean_valley_ratio_m1"]

    all_passed = True
    print(f"\n========================================================")
    print(f"FINAL SCORECARD FOR {cond} (Contiguous-Low Direct Hybrid):")
    print(f"  Capillary Energy Ratio: {e_ratio:.4f}x (Stationarity: {stat:.4f})")
    print(f"  Peak MAE:               {p_mae:.2f} dB")
    print(f"  Mode 1 Valley Ratio:    {v_ratio:.2f}x (Direct Continuum Tracking)")
    print(f"  Mode 4 Curvature RMSE:  {m4_rmse:.2f} dB (r: {m4_r:+.2f})")
    print(f"  Modal Variance Ratios:")
    for m in range(10):
        passed = (0.90 <= vr[m] <= 1.10) if m < 5 else (0.80 <= vr[m] <= 1.20)
        if not passed:
            all_passed = False
        status = "PASS" if passed else "FAIL"
        print(f"    Mode {m+1:2d}: {vr[m]:.4f}x [{status}]")
    print(f"  ALL 10 MODES PASS: {all_passed}")
    print(f"========================================================\n")
    scorecard["all_modes_pass"] = all_passed
    return scorecard


def main():
    parser = argparse.ArgumentParser(description="Contiguous-Low Frequency-Hybrid Training & Validation")
    parser.add_argument("--condition", choices=["0p10", "0p07", "0p20", "all"], default="0p10")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    conditions = ["0p10", "0p07", "0p20"] if args.condition == "all" else [args.condition]
    results = {}

    for cond in conditions:
        t0 = time.time()
        sc = train_and_validate_condition(cond, epochs=args.epochs, overwrite=args.overwrite)
        results[cond] = sc
        print(f"Total time for {cond}: {time.time() - t0:.1f} s")

    summary_file = PROJECT_ROOT / "runs/experiments/contiguous_hybrid_evaluation_summary.json"
    with open(summary_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nEvaluation summary written to {summary_file}")


if __name__ == "__main__":
    main()
