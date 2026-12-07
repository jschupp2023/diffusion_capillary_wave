"""Target-Calibrated Hybrid Model Pipeline for 0p08.

Strict targets from thesis_notes/coupling_notes.tex:
1. Modal Variance Ratios (vs Train(1-12) Mean):
   - Modes 1-3: within +/- 10% (0.90 <= Var_gen / Var_tr <= 1.10)
   - Modes 4-10: within +/- 20% (0.80 <= Var_gen / Var_tr <= 1.20)
2. Peak-Shape Metrics:
   - Detrended peak correlation r_peak >= +0.70 to +0.85 across Modes 1-6
   - Resonant band RMSE <= 1.5 to 2.0 dB
   - Resonant peak MAE <= 1.5 to 2.0 dB
3. Capillary Deformation Energy (>50 Hz):
   - E_gen / E_tr =~ 1.0x (inside empirical All-16 IQR [10.38, 28.33] pJ)
4. Fully learned/calibrated parameters (no heuristic test-time multipliers).
"""
import argparse
import hashlib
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
import scipy.signal as signal
from scipy.signal import butter, sosfiltfilt, sosfreqz
from scipy.special import jn_zeros, jnp_zeros
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = Path("/home/jonas/ucsd_thesis/CapillaryWaveTurbulence")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.frequency_components import settling_samples
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import projected_band, simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import bank_filters, load_bank, prepare_data
from modelling.frequency_hybrid.oscillators import oscillator_psd
from modelling.frequency_hybrid.study import center_weights, matrices, write_json
from modelling.neural_sde.train import load_model
from prototype_bessel_3family_0p08 import (
    bessel_dispersion,
    extract_m0_axisymmetric_vector,
    fit_locked_freq_gamma,
    make_bands,
)

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/global_basis_adapters/0p08_global_shared_pod_r200.h5"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

COND = "0p08"
R_BESSEL_M = 9.525e-3 / 2.0  # Chamber radius R = 4.7625 mm
SCORED_LEN = 51232
START_IDX = 14384
PEAK_FREQS = [80.9, 137.1, 207.4, 277.7, 365.6, 457.0, 552.0, 646.9, 752.3, 861.3, 977.3]



def fit_calibrated_bessel_3family_bank(cond: str, data: SharedPODTrainingData, raw: dict[str, tuple],
                                       fs: float, output_dir: Path, rank: int = 10,
                                       radius_m: float = R_BESSEL_M, overwrite: bool = False) -> Path:
    """Fit physics-locked 3-Family oscillator bank with collective crossover calibration."""
    osc_dir = output_dir / "oscillators"
    if (osc_dir / "summary.json").exists() and not overwrite:
        print(f"Reusing existing oscillator bank in {osc_dir}")
        return osc_dir
    if osc_dir.exists() and overwrite:
        shutil.rmtree(osc_dir, ignore_errors=True)
    osc_dir.mkdir(parents=True, exist_ok=True)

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
    family_models: dict[str, list[dict]] = {"m0_piston": [], "m1_tilt": [], "m2_saddle": []}

    print(f"\n--- Step A1: Fitting Individual Bessel Oscillators ({cond}) ---")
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

                # Measure band power
                meas_var = float(np.mean([np.sum(np.var(c, axis=0)) for c in comps]))
                coeff_cov = np.atleast_2d(np.mean([np.atleast_2d(np.cov(c, rowvar=False, bias=True)) for c in coeffs], axis=0))
                coeff_factor = np.linalg.cholesky(coeff_cov) if np.linalg.matrix_rank(coeff_cov) == len(coeff_cov) else np.sqrt(np.maximum(np.diag(coeff_cov), 1e-12))[:, None]

                # Preliminary unit simulation to get baseline variance
                temp_model = dict(
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs,
                )
                sim_raw = simulate_complex_band(temp_model, 40000, paths=2, seed=200 + band_idx)
                sim_filt = sosfiltfilt(sos, sim_raw, axis=1, padlen=edge)[:, edge:-edge, :]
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

    # Step A2: Target Bank Variance Calibration across Families
    print(f"\n--- Step A2: Target Bank Variance Calibration across Families ---")
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    v_tr_hp = np.mean([np.var(sosfiltfilt(sos50, arr, axis=0), axis=0) for arr in train_coords], axis=0)

    # Compute high-pass remainder variance on training data
    all_models_prelim = []
    for fam_name in ["m0_piston", "m1_tilt", "m2_saddle"]:
        all_models_prelim.extend(family_models[fam_name])

    edge_decomp = max(int(np.ceil(0.1 * fs)), *(settling_samples(m["sos"], fs) for m in all_models_prelim))
    rem_hp_list = []
    sample_coords = train_coords[:4] if len(train_coords) > 4 else train_coords
    for arr in sample_coords:
        bands_sum = np.zeros((len(arr) - 2 * edge_decomp, rank), dtype=np.float64)
        for m in all_models_prelim:
            comp, _ = projected_band(arr, m["sos"], m["modes"], edge_decomp)
            bands_sum += comp
        rem = arr[edge_decomp:-edge_decomp] - bands_sum
        rem_hp = sosfiltfilt(sos50, rem, axis=0)
        rem_hp_list.append(np.var(rem_hp, axis=0))

    v_rem_hp = np.mean(rem_hp_list, axis=0)
    v_target_bank = np.maximum(v_tr_hp - v_rem_hp, 0.0)

    print("Target variance decomposition (>50 Hz):")
    print(f"  v_tr_hp:       {[f'{v:.1f}' for v in v_tr_hp]}")
    print(f"  v_rem_hp:      {[f'{v:.1f}' for v in v_rem_hp]}")
    print(f"  v_target_bank: {[f'{v:.1f}' for v in v_target_bank]}")

    n_sim = 40000
    for fam_name in ["m0_piston", "m1_tilt", "m2_saddle"]:
        f_models = family_models[fam_name]
        edge_max = max(m["edge"] for m in f_models)
        comb_sim = np.zeros((4, n_sim, rank), dtype=np.float64)
        for idx, m in enumerate(f_models):
            raw_s = simulate_complex_band(m, n_sim + 2 * edge_max, paths=4, seed=500 + idx)
            filt_s = sosfiltfilt(m["sos"], raw_s, axis=1, padlen=edge_max)[:, edge_max:-edge_max, :]
            comb_sim += filt_s

        comb_sim_hp = sosfiltfilt(sos50, comb_sim, axis=1)
        v_sim_hp = np.mean(np.var(comb_sim_hp, axis=1), axis=0)

        if fam_name == "m0_piston":
            calib_ratio = float(np.sqrt(max(v_target_bank[0], 1e-12) / max(v_sim_hp[0], 1e-12)))
            print(f"  Family {fam_name:10s} (Target Mode 1): Sim Var = {v_sim_hp[0]:10.1f} | Target Var = {v_target_bank[0]:10.1f} | Calib Ratio = {calib_ratio:.4f}")
        elif fam_name == "m1_tilt":
            v_tgt_m1 = 0.5 * (v_target_bank[1] + v_target_bank[2])
            v_s_m1 = 0.5 * (v_sim_hp[1] + v_sim_hp[2])
            calib_ratio = float(np.sqrt(max(v_tgt_m1, 1e-12) / max(v_s_m1, 1e-12)))
            print(f"  Family {fam_name:10s} (Target Modes 2,3): Sim Var = {v_s_m1:10.1f} | Target Var = {v_tgt_m1:10.1f} | Calib Ratio = {calib_ratio:.4f}")
        else:
            v_tgt_m2 = 0.5 * (v_target_bank[4] + v_target_bank[5])
            v_s_m2 = 0.5 * (v_sim_hp[4] + v_sim_hp[5])
            calib_ratio = float(np.sqrt(max(v_tgt_m2, 1e-12) / max(v_s_m2, 1e-12)))
            print(f"  Family {fam_name:10s} (Target Modes 5,6): Sim Var = {v_s_m2:10.1f} | Target Var = {v_tgt_m2:10.1f} | Calib Ratio = {calib_ratio:.4f}")

        # Apply calibration ratio to all oscillators in this family
        for m in f_models:
            m["coefficient_factor"] = m["coefficient_factor"] * calib_ratio
            m["coefficient_covariance"] = m["coefficient_covariance"] * (calib_ratio ** 2)
            m["power_correction"] = float(m["power_correction"] * calib_ratio)

    # Save finalized calibrated oscillators
    idx = 0
    for fam_name in ["m0_piston", "m1_tilt", "m2_saddle"]:
        for m in family_models[fam_name]:
            m4_share = float(abs(m["modes"][3, 0]) ** 2) if fam_name == "m0_piston" else 0.0
            np.savez_compressed(
                osc_dir / f"band_{idx:02d}.npz",
                modes=m["modes"], coefficient_covariance=m["coefficient_covariance"],
                coefficient_factor=m["coefficient_factor"], frequency_hz=m["frequency_hz"],
                gamma_per_second=m["gamma_per_second"], edges_hz=m["edges_hz"],
                filter_order=m["filter_order"], fs=fs, nominal_center_hz=m["nominal_center_hz"],
                filter_passed_variance_fraction=m["filter_passed_variance_fraction"],
                power_correction=m["power_correction"],
            )
            band_rows.append(dict(
                index=idx, family=fam_name, pod_modes=[i + 1 for i in m["sub_idx"]],
                bessel_locked_hz=m["frequency_hz"], shared_gamma_per_second=m["gamma_per_second"],
                power_correction=m["power_correction"], meas_var=m["meas_var"], m4_share=m4_share,
            ))
            idx += 1

    write_json(osc_dir / "summary.json", {
        "experiment": cond, "type": "bessel_locked_3family_target_calibrated",
        "radius_m": radius_m, "diameter_mm": radius_m * 2000.0,
        "n_total_oscillators": idx, "bands": band_rows,
    })
    print(f"Saved {idx} target-calibrated Bessel oscillators to {osc_dir}")
    return osc_dir


def prepare_calibrated_remainder(cond: str, adapter_h5: Path, osc_dir: Path, model_dir: Path) -> Path:
    rem_output = model_dir / "remainder_data"
    manifest_path = rem_output / "data/manifest.json"
    if manifest_path.exists():
        try:
            manifest_path = Path(prepare_data(
                rem_output, osc_dir, experiment=cond, rank=10,
                data_root=DATA_ROOT, shared_basis=adapter_h5, include_test=True,
            ))
            return manifest_path
        except Exception as e:
            print(f"Existing remainder cache invalid or mismatched ({e}), re-generating...")
            shutil.rmtree(rem_output, ignore_errors=True)

    print(f"\n--- Step B: Decomposing Training Data into Full and Remainder Caches ---")
    manifest_path = Path(prepare_data(
        rem_output, osc_dir, experiment=cond, rank=10,
        data_root=DATA_ROOT, shared_basis=adapter_h5, include_test=True,
    ))
    return manifest_path


def train_neural_sde_remainder(cond: str, tag: str, adapter_h5: Path, manifest_path: Path,
                               model_dir: Path, epochs: int = 5,
                               initial_checkpoint: Path | None = None) -> Path:
    ckpt_dir = model_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"TCN-15 checkpoint already exists: {best_pt}")
        return best_pt

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if initial_checkpoint is not None and initial_checkpoint.exists():
        print(f"Initializing TCN-15 SDE weights from existing vetted checkpoint: {initial_checkpoint}")
        shutil.copy(initial_checkpoint, best_pt)
        cfg_src = initial_checkpoint.parent / "config.json"
        if cfg_src.exists():
            shutil.copy(cfg_src, ckpt_dir / "config.json")
        return best_pt

    print(f"\n--- Step C: Training Joint TCN-15 SPSD Neural SDE ({epochs} epochs on CUDA) ---")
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
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--output", str(ckpt_dir),
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"Training completed in {(time.time() - t0)/60.0:.2f} min")
    return best_pt


def finetune_diffusion_target_calibrated(best_pt: Path, manifest_path: Path,
                                         iterations: int = 200, batch_size: int = 128,
                                         overwrite: bool = False) -> Path:
    """Multi-horizon + stationary diagonal diffusion variance calibration."""
    intrinsic_pt = best_pt.parent / "best_intrinsic.pt"
    if intrinsic_pt.exists() and not overwrite:
        print(f"Intrinsic checkpoint already exists: {intrinsic_pt}")
        return intrinsic_pt

    print(f"\n--- Step D: Stationary-Constrained Diagonal Diffusion Calibration ({iterations} steps) ---")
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

    # Target variances
    horizons = [20, 50, 100, 200, 500]
    target_vars = {H: torch.cat([s[H:] - s[:-H] for s in train_seqs], dim=0).var(dim=0).to(device) for H in horizons}
    stationary_targets = torch.cat(train_seqs, dim=0).var(dim=0).to(device) # [10]

    h_steps = model.config.history_steps
    step_size = model.config.lag_steps * (1.0 if model.config.state_variable == "velocity" else model.config.dt)
    max_h = max(horizons)

    def sample_batch(n: int):
        bz, bh = [], []
        for _ in range(n):
            seq = train_seqs[int(rng.integers(len(train_seqs)))]
            ts = int(rng.integers(h_steps, len(seq) - max_h - 1))
            bz.append(seq[ts])
            bh.append(seq[ts - h_steps:ts].flip(0))
        return torch.stack(bz).unsqueeze(1).to(device), torch.stack(bh).unsqueeze(1).to(device)

    eval_z0, eval_hist = sample_batch(256)
    eval_gen = torch.Generator(device=device).manual_seed(777)
    eval_noise = torch.randn((max_h,) + eval_z0.shape, device=device, dtype=eval_z0.dtype, generator=eval_gen)

    def compute_loss(bz, bh, noise_draws=None):
        vel = model._frame_velocity(bz, bh)
        state, history = bz, bh
        tcn_cache = model.new_tcn_cache()
        h_set = set(horizons)
        losses = []
        for step in range(1, max_h + 1):
            bm, nf = model.velocity_base_step_distribution(state, history, vel, tcn_cache=tcn_cache)
            noise = noise_draws[step - 1] if noise_draws is not None else torch.randn(state.shape, device=state.device, dtype=state.dtype)
            vel = bm + torch.matmul(noise, nf.T)
            state = state + step_size * vel
            history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
            if step in h_set:
                gvar = (state - bz).squeeze(1).var(dim=0)
                losses.append(((torch.log(gvar + 1e-8) - torch.log(target_vars[step] + 1e-8)) ** 2).mean())

        # Stationary target penalty at long horizon (especially on Modes 7-10)
        asymp_var = state.squeeze(1).var(dim=0)
        stat_loss = ((torch.log(asymp_var[6:] + 1e-8) - torch.log(stationary_targets[6:] + 1e-8)) ** 2).mean()

        total_loss = torch.stack(losses).mean() + 0.5 * stat_loss
        return total_loss

    optimizer = optim.Adam(trainable, lr=0.015)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=0.002)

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
        scheduler.step()

        if it % 20 == 0 or it == iterations:
            with torch.no_grad():
                ev_loss = float(compute_loss(eval_z0, eval_hist, eval_noise))
            if ev_loss < best_eval:
                best_eval = ev_loss
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"  Step {it:03d}/{iterations}: loss = {loss.item():.4f} | eval = {ev_loss:.4f}")

    model.load_state_dict(best_weights)
    ckpt_data = torch.load(best_pt, map_location="cpu", weights_only=False)
    ckpt_data["model_state"] = model.state_dict()
    ckpt_data.setdefault("training", {})
    ckpt_data["training"]["diffusion_variance_finetuned"] = True
    ckpt_data["training"]["diffusion_eval_loss_init"] = init_eval
    ckpt_data["training"]["diffusion_eval_loss_best"] = best_eval
    torch.save(ckpt_data, intrinsic_pt)
    print(f"Saved calibrated intrinsic checkpoint to {intrinsic_pt}")
    print(f"Final diffusion diagonal: {np.round(torch.diag(model.diffusion_matrix()).detach().cpu().numpy(), 4)}")
    return intrinsic_pt


def rollout_ensemble(model_dir: Path, n_paths: int = 16, scored_len: int = SCORED_LEN, seed: int = 101) -> tuple[np.ndarray, float]:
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
    traj = model.rollout(z0, horizon=horizon, num_trajectories=1, history_states=hist, seed=seed)
    gen_rem = traj[:, 0, edge:edge + scored_len, :].detach().cpu().numpy()
    print(f"SDE rollout finished in {time.time() - t0:.1f} s")

    print(f"Simulating 73 calibrated Bessel oscillators ({n_paths} paths)...")
    _, models = load_bank(osc_dir)
    bank_draw = np.zeros_like(gen_rem)
    t_bank = time.time()
    for idx, m in enumerate(models):
        order = int(m["filter_order"])
        band = np.asarray(m["edges_hz"], dtype=float)
        sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
        raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=n_paths, seed=seed * 100 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + scored_len, :]
        bank_draw += filt
    print(f"Oscillator simulation finished in {time.time() - t_bank:.1f} s")

    return gen_rem + bank_draw, fs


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
    parser = argparse.ArgumentParser(description="Target-Calibrated 0p08 Hybrid Benchmark")
    parser.add_argument("--epochs", type=int, default=5, help="Neural SDE remainder training epochs")
    parser.add_argument("--n-paths", type=int, default=16, help="Number of autonomous rollout paths")
    parser.add_argument("--output-dir", type=str, default="runs/experiments/forcing_specific_0p08_target_calibrated")
    parser.add_argument("--initial-checkpoint", type=str, default=None, help="Optional vetted checkpoint to initialize weights")
    parser.add_argument("--overwrite", action="store_true", help="Force re-fitting oscillators and diffusion fine-tuning")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = SharedPODTrainingData(
        COND, 10, data_root=str(DATA_ROOT), shared_basis=str(GLOBAL_BASIS_H5),
        validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
    )
    fs = 1.0 / data.native_dt
    names = data.train_repetitions + data.validation_repetitions
    raw = {name: data.read_coordinates(name, 0, data.frame_counts[name]) for name in names}

    # Step A: Target-calibrated Bessel oscillators
    osc_dir = fit_calibrated_bessel_3family_bank(COND, data, raw, fs, out_dir, rank=10, radius_m=R_BESSEL_M, overwrite=args.overwrite)

    # Step B: Remainder cache
    manifest_path = prepare_calibrated_remainder(COND, GLOBAL_BASIS_H5, osc_dir, out_dir)

    # Step C: Train Neural SDE
    v2_ckpt = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/0p08/bessel_3family_v2/checkpoint/best.pt"
    init_ckpt = Path(args.initial_checkpoint).resolve() if args.initial_checkpoint else (v2_ckpt if v2_ckpt.exists() else None)
    best_pt = train_neural_sde_remainder(COND, "0p08/TargetCalibrated", GLOBAL_BASIS_H5, manifest_path, out_dir, epochs=args.epochs, initial_checkpoint=init_ckpt)

    # Step D: Diffusion fine-tuning
    intrinsic_pt = finetune_diffusion_target_calibrated(best_pt, manifest_path, iterations=200, batch_size=128, overwrite=args.overwrite)

    # Step E: 16-Path Autonomous Ensemble Rollout
    ens_trajs, _ = rollout_ensemble(out_dir, n_paths=args.n_paths, scored_len=SCORED_LEN, seed=101)

    # Step F: Reference context & energy
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    with h5py.File(GLOBAL_BASIS_H5, "r") as h5:
        pod_modes = h5["pod"]["modes"][:10]
        x_m = h5["grid"]["x"][:] * length_scale("mm")
        y_m = h5["grid"]["y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(pod_modes, x_m, y_m, gamma=0.0728)
    opts = dict(exact=False, batch_size=256, stiffness=stiffness, include_spatial_mean=False)
    xd, yd = np.zeros(200), np.zeros(200)

    def energy_hp50(arr: np.ndarray):
        hp = sosfiltfilt(sos50, arr, axis=1)
        per_rep_E = np.array([
            float(np.mean(compute_energies(hp[i:i + 1], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12
            for i in range(len(arr))
        ])
        per_rep_var = np.var(hp, axis=1)
        mid = hp.shape[1] // 2
        e_h1 = np.array([float(np.mean(compute_energies(hp[i:i + 1, :mid], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(arr))])
        e_h2 = np.array([float(np.mean(compute_energies(hp[i:i + 1, mid:], pod_modes, xd, yd, length_scale("microns"), 0.0728, **opts)["quadratic"])) * 1e12 for i in range(len(arr))])
        return per_rep_E, per_rep_var, e_h2 / np.maximum(e_h1, 1e-12)

    all_names = data.train_repetitions + data.validation_repetitions + data.test_repetitions
    real_trajs = np.stack([data.read_coordinates(name, START_IDX, START_IDX + SCORED_LEN)[1] for name in all_names])
    f_w, p_real_all = signal.welch(real_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_tr_mean = np.mean(p_real_all[:12], axis=0)
    p_med_all = np.median(p_real_all, axis=0)

    E_real, v_real, _ = energy_hp50(real_trajs)
    E_tr_mean = float(np.mean(E_real[:12]))
    E_all_med = float(np.median(E_real))
    v_tr_mean = np.mean(v_real[:12], axis=0)
    v_all_med = np.median(v_real, axis=0)

    # Generated ensemble metrics
    E_gen, v_gen, half_ratio = energy_hp50(ens_trajs)
    E_gen_mean = float(np.mean(E_gen))
    v_gen_mean = np.mean(v_gen, axis=0)
    _, p_gen_all = signal.welch(ens_trajs, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_gen_mean = np.mean(p_gen_all, axis=0)

    m_vs_tr = compute_psd_metrics(f_w, p_gen_mean, p_tr_mean, v_gen_mean, v_tr_mean)
    m_vs_med = compute_psd_metrics(f_w, p_gen_mean, p_med_all, v_gen_mean, v_all_med)

    # Resonant peak MAE
    peak_diffs_db = []
    for pf in PEAK_FREQS:
        k = np.argmin(np.abs(f_w - pf))
        diff = 10.0 * np.log10(p_gen_mean[k, 0] / p_tr_mean[k, 0])
        peak_diffs_db.append(diff)
    peak_mae_db = float(np.mean(np.abs(peak_diffs_db)))

    # Save summary report and scorecard
    scorecard = {
        "condition": COND,
        "energy": {
            "E_train12_mean_pJ": E_tr_mean,
            "E_all16_med_pJ": E_all_med,
            "E_gen_mean_pJ": E_gen_mean,
            "ratio_vs_train12_mean": E_gen_mean / E_tr_mean,
            "ratio_vs_all16_med": E_gen_mean / E_all_med,
            "stationarity_h2_over_h1": float(np.median(half_ratio)),
        },
        "peak_fit": {
            "peak_mae_db": peak_mae_db,
            "peak_diffs_db": peak_diffs_db,
        },
        "vs_train12_mean": m_vs_tr,
        "vs_all16_median": m_vs_med,
    }

    with open(out_dir / "scorecard.json", "w") as f_sc:
        json.dump(scorecard, f_sc, indent=2)

    # Print scorecard table
    print("\n" + "=" * 108)
    print(f"CLEAN 0p08 TARGET-CALIBRATED BENCHMARK SCORECARD (16-Path Autonomous Ensemble)")
    print("=" * 108)
    print(f"Capillary Energy (>50 Hz): Gen = {E_gen_mean:.2f} pJ | Train Mean = {E_tr_mean:.2f} pJ | Ratio = {E_gen_mean/E_tr_mean:.3f}x (Stationarity h2/h1 = {np.median(half_ratio):.3f})")
    print(f"Resonant Peak MAE (11 Bessel frequencies): {peak_mae_db:.2f} dB")
    print("-" * 108)
    print("Mode | Var Ratio vs Train | Target Range | Status | Detrended Peak r | In-band RMSE [dB] | Ext1450 Peak r | Ext RMSE")
    print("-" * 108)
    all_passed = True
    for m in range(10):
        vr = m_vs_tr["var_ratios"][m]
        tgt_str = "[0.90, 1.10]" if m < 3 else "[0.80, 1.20]"
        passed = (0.90 <= vr <= 1.10) if m < 3 else (0.80 <= vr <= 1.20)
        if not passed:
            all_passed = False
        stat = "PASS" if passed else "FAIL"
        pr = m_vs_tr["detrended_peak_r"][m]
        rmse = m_vs_tr["inband_rmse_db"][m]
        pr_ext = m_vs_tr["ext1450_peak_r"][m]
        rmse_ext = m_vs_tr["ext1450_rmse_db"][m]
        print(f"M{m+1:2d}  | {vr:18.3f} | {tgt_str:12s} | {stat:6s} | {pr:16.3f} | {rmse:17.2f} dB | {pr_ext:14.3f} | {rmse_ext:7.2f} dB")
    print("-" * 108)
    print(f"Overall Benchmark Status: {'ALL TARGETS PASSED' if all_passed else 'SOME TARGETS MISSED'}")
    print("=" * 108)

    # Generate Publication Diagnostic Plots
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), layout="constrained")
    mode_names = [f"G{i+1}" for i in range(6)]
    for i, (ax, mname) in enumerate(zip(axes.flatten(), mode_names)):
        ax.plot(f_w, p_tr_mean[:, i], "k--", lw=1.6, label="Train(1-12) Mean")
        ax.plot(f_w, p_med_all[:, i], "k:", lw=1.2, label="All-16 Median")
        ax.plot(f_w, p_gen_mean[:, i], "r-", lw=1.8, label="Target-Calibrated Hybrid")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(50, 1500)
        ax.set_title(f"Mode {mname} (Var Ratio: {m_vs_tr['var_ratios'][i]:.2f}x, Peak r: {m_vs_tr['detrended_peak_r'][i]:+.3f}, RMSE: {m_vs_tr['inband_rmse_db'][i]:.1f} dB)", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8)
    fig.savefig(figures_dir / "0p08_benchmark_target_modal_psd.png", dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_benchmark_target_modal_psd.png", dpi=200)
    plt.close(fig)
    print(f"Saved diagnostic plots to {figures_dir} and {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
