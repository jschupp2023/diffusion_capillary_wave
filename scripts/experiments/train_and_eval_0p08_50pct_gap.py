"""Train and evaluate 50% Gap Bessel-Hybrid model on clean 0p08.

Features:
1. 50% Gap Bessel Bank: Each oscillator band covers the inner 50% of the frequency interval
   around each peak, leaving the middle 50% between adjacent peaks as an untouched gap.
2. Target Bank Variance Calibration: Exactly matches the missing peak power per family.
3. Neural SDE Remainder Training: Trained for 5 epochs on the 50% gap remainder, directly
   exposed to the true turbulent continuum in every inter-peak valley.
4. Stationary-Constrained Diffusion Calibration (200 steps): Calibrates diagonal diffusion
   to ensure all 10 POD modes satisfy strict variance targets.
5. Autonomous 16-Path Ensemble Rollout & Comprehensive Scorecard + Publication Diagnostics.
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

from data_analysis.energy.rollout_energy import capillary_stiffness, compute_energies, length_scale
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import projected_band, simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import (
    bank_filters,
    load_bank,
    prepare_data,
    remainder_filter,
)
from modelling.frequency_hybrid.oscillators import oscillator_psd
from modelling.frequency_hybrid.study import center_weights, matrices, write_json
from modelling.neural_sde.train import load_model
from prototype_bessel_3family_0p08 import (
    bessel_dispersion,
    extract_m0_axisymmetric_vector,
    fit_locked_freq_gamma,
    jn_zeros,
    jnp_zeros,
    settling_samples,
)

PYTHON_BIN = "/home/jonas/miniforge3/envs/diff-model-mit/bin/python"
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

COND = "0p08"
R_BESSEL_M = 9.525e-3 / 2.0  # Chamber radius R = 4.7625 mm
SCORED_LEN = 51232
START_IDX = 14384
PEAK_FREQS = [80.9, 137.1, 207.4, 277.7, 365.6, 457.0, 552.0, 646.9, 752.3, 861.3, 977.3]


def make_gap_bands(centers: np.ndarray, alpha: float = 0.5, low_edge: float = 50.0) -> np.ndarray:
    """Create bandpass filter edges centered on peaks with fractional width alpha.
    alpha = 0.5 leaves 50% untouched gap between adjacent peaks.
    """
    c = np.asarray(centers, dtype=float)
    bands = []
    for k, fc in enumerate(c):
        df_l = (c[k] - c[k - 1]) if k > 0 else (fc - low_edge)
        df_r = (c[k + 1] - c[k]) if k < len(c) - 1 else df_l
        b_low = max(low_edge, fc - 0.5 * alpha * df_l)
        b_high = fc + 0.5 * alpha * df_r
        bands.append([b_low, b_high])
    return np.array(bands)


def fit_calibrated_bessel_50pct_gap_bank(
    cond: str, data: SharedPODTrainingData, raw: dict[str, Any], fs: float,
    model_dir: Path, rank: int = 10, radius_m: float = R_BESSEL_M, alpha: float = 0.5,
    overwrite: bool = False,
) -> Path:
    osc_dir = model_dir / "oscillators"
    if osc_dir.exists() and not overwrite:
        print(f"Oscillators already exist in {osc_dir}, skipping fit.")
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

    print(f"\n--- Step A1: Fitting Individual Bessel Oscillators with {int(alpha*100)}% Bands ({cond}) ---")
    edge = 14401
    for fam_name, centers, f_low, pol_subspaces in family_specs:
        bands = make_gap_bands(centers, alpha=alpha, low_edge=f_low)
        orders = np.full(len(centers), 2, dtype=int)
        filters = [butter(int(o), b, btype="bandpass", fs=fs, output="sos") for o, b in zip(orders, bands)]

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

                meas_var = float(np.mean([np.sum(np.var(c, axis=0)) for c in comps]))
                coeff_cov = np.atleast_2d(np.mean([np.atleast_2d(np.cov(c, rowvar=False, bias=True)) for c in coeffs], axis=0))
                coeff_factor = np.linalg.cholesky(coeff_cov) if np.linalg.matrix_rank(coeff_cov) == len(coeff_cov) else np.sqrt(np.maximum(np.diag(coeff_cov), 1e-12))[:, None]

                # Canonical simulation calibration for unit matching
                temp_model = dict(
                    modes=mode_vec, coefficient_covariance=coeff_cov, coefficient_factor=coeff_factor,
                    frequency_hz=float(fc), gamma_per_second=gamma_shared,
                    edges_hz=band, filter_order=int(order), fs=fs,
                )
                sim_len = 40000
                sim_raw = simulate_complex_band(temp_model, sim_len + 2 * edge, paths=2, seed=200 + band_idx)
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

    # Step A2: Target Bank Variance Calibration across Families
    print(f"\n--- Step A2: Target Bank Variance Calibration across Families (50% Gap) ---")
    sos50 = butter(4, 50.0, btype="highpass", fs=fs, output="sos")
    v_tr_hp = np.mean([np.var(sosfiltfilt(sos50, arr, axis=0), axis=0) for arr in train_coords], axis=0)

    all_models_prelim = []
    for fam_name in ["m0_piston", "m1_tilt", "m2_saddle"]:
        all_models_prelim.extend(family_models[fam_name])

    edge_decomp = 14401
    rem_hp_list = []
    sample_coords = train_coords[:4] if len(train_coords) > 4 else train_coords
    for arr in sample_coords:
        sub_sum = np.zeros_like(arr[edge_decomp:-edge_decomp])
        for m in all_models_prelim:
            comp_sub, _ = projected_band(arr, m["sos"], m["modes"], edge_decomp)
            sub_sum += comp_sub
        rem_arr = arr[edge_decomp:-edge_decomp] - sub_sum
        rem_hp_list.append(np.var(sosfiltfilt(sos50, rem_arr, axis=0), axis=0))
    v_rem_hp = np.mean(rem_hp_list, axis=0)

    v_target_bank = np.maximum(v_tr_hp - v_rem_hp, 0.0)

    print(f"Target variance decomposition (>50 Hz):")
    print(f"  v_tr_hp:       {[f'{x:.1f}' for x in v_tr_hp]}")
    print(f"  v_rem_hp:      {[f'{x:.1f}' for x in v_rem_hp]}")
    print(f"  v_target_bank: {[f'{x:.1f}' for x in v_target_bank]}")

    for fam_name in ["m0_piston", "m1_tilt", "m2_saddle"]:
        f_models = family_models[fam_name]
        edge_f = 14401
        sim_len_f = 40000
        sim_draw = np.zeros((2, sim_len_f, rank), dtype=np.float64)
        for m in f_models:
            raw_s = simulate_complex_band(m, sim_len_f + 2 * edge_f, paths=2, seed=888 + band_idx)
            filt_s = sosfiltfilt(m["sos"], raw_s, axis=1, padlen=edge_f)[:, edge_f:edge_f + sim_len_f, :]
            sim_draw += filt_s
        hp_sim = sosfiltfilt(sos50, sim_draw, axis=1)
        v_sim_hp = np.mean(np.var(hp_sim, axis=1), axis=0)

        if fam_name == "m0_piston":
            v_tgt_m0 = v_target_bank[0]
            v_s_m0 = v_sim_hp[0]
            calib_ratio = float(np.sqrt(max(v_tgt_m0, 1e-12) / max(v_s_m0, 1e-12)))
            print(f"  Family {fam_name:10s} (Target Mode 1): Sim Var = {v_s_m0:10.1f} | Target Var = {v_tgt_m0:10.1f} | Calib Ratio = {calib_ratio:.4f}")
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

        for m in f_models:
            m["coefficient_factor"] = m["coefficient_factor"] * calib_ratio
            m["coefficient_covariance"] = m["coefficient_covariance"] * (calib_ratio ** 2)
            m["power_correction"] = float(m["power_correction"] * calib_ratio)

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
        "experiment": cond, "type": "bessel_locked_3family_50pct_gap",
        "radius_m": radius_m, "diameter_mm": radius_m * 2000.0,
        "n_total_oscillators": idx, "alpha": alpha, "bands": band_rows,
    })
    print(f"Saved {idx} 50% gap Bessel oscillators to {osc_dir}")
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

    print(f"\n--- Step B: Decomposing Training Data into Full and 50% Gap Remainder Caches ---")
    manifest_path = Path(prepare_data(
        rem_output, osc_dir, experiment=cond, rank=10,
        data_root=DATA_ROOT, shared_basis=adapter_h5, include_test=True,
    ))
    return manifest_path


def train_neural_sde_remainder(
    cond: str, manifest_path: Path, model_dir: Path, epochs: int = 5,
    initial_checkpoint: Path | None = None,
) -> Path:
    ckpt_dir = model_dir / "checkpoint"
    best_pt = ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"TCN-15 checkpoint already exists: {best_pt}")
        return best_pt

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n--- Step C: Training Joint TCN-15 SPSD Neural SDE ({epochs} epochs on CUDA) ---")
    cmd = [
        PYTHON_BIN, "-m", "modelling.neural_sde", "train",
        "--experiment", cond,
        "--rank", "10",
        "--data-root", str(DATA_ROOT),
        "--shared-basis", str(GLOBAL_BASIS_H5.resolve()),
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
    # Train fresh on this 50% gap remainder so the TCN directly learns the true continuum in the valleys
    # (Warm-start CLI requires identical manifest source, which differs here).

    print(f"Running: {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print("STDERR:", res.stderr)
        raise RuntimeError(f"Neural SDE training failed with code {res.returncode}")
    print(f"Neural SDE training finished in {time.time() - t0:.1f} s")
    return best_pt


def finetune_diffusion_target_calibrated(
    best_pt: Path, manifest_path: Path, iterations: int = 200, batch_size: int = 128,
    overwrite: bool = False,
) -> Path:
    ckpt_dir = best_pt.parent
    intrinsic_pt = ckpt_dir / "best_intrinsic.pt"
    if intrinsic_pt.exists() and not overwrite:
        print(f"Calibrated intrinsic checkpoint already exists: {intrinsic_pt}")
        return intrinsic_pt

    print(f"\n--- Step D: Stationary-Constrained Diagonal Diffusion Calibration ({iterations} steps) ---")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_model(str(best_pt), device=device)
    model.eval()

    for p in model.parameters():
        p.requires_grad = False
    trainable = []
    if hasattr(model, "diffusion_model") and hasattr(model.diffusion_model, "raw_diagonal"):
        model.diffusion_model.raw_diagonal.requires_grad = True
        trainable.append(model.diffusion_model.raw_diagonal)
    else:
        raise AttributeError("Expected model.diffusion_model.raw_diagonal to exist")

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
        diffs = []
        for s in seqs:
            d = s[h:] - s[:-h]
            diffs.append(np.var(d, axis=0))
        target_vars[h] = torch.tensor(np.mean(diffs, axis=0), device=device, dtype=torch.float32)

    stat_var = np.mean([np.var(s, axis=0) for s in seqs], axis=0)
    stationary_targets = torch.tensor(stat_var, device=device, dtype=torch.float32)

    total_samples = sum(len(s) - h_steps - max_h for s in seqs)
    indices = []
    for s_idx, s in enumerate(seqs):
        for t in range(h_steps, len(s) - max_h):
            indices.append((s_idx, t))
    indices = np.array(indices)

    def sample_batch(bsz: int):
        pick = np.random.choice(len(indices), bsz, replace=False)
        z0_batch = []
        hist_batch = []
        for s_idx, t in indices[pick]:
            s = seqs[s_idx]
            z0_batch.append(s[t])
            hist_batch.append(s[t - h_steps:t].copy()[::-1])
        z0_tensor = torch.tensor(np.stack(z0_batch), device=device, dtype=torch.float32).unsqueeze(1)
        hist_tensor = torch.tensor(np.stack(hist_batch), device=device, dtype=torch.float32).unsqueeze(1)
        return z0_tensor, hist_tensor

    eval_gen = torch.Generator(device=device).manual_seed(999)
    eval_z0, eval_hist = sample_batch(256)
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

        asymp_var = state.squeeze(1).var(dim=0)
        stat_loss = ((torch.log(asymp_var[6:] + 1e-8) - torch.log(stationary_targets[6:] + 1e-8)) ** 2).mean()
        return torch.stack(losses).mean() + 0.5 * stat_loss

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


def rollout_ensemble(
    model_dir: Path, n_paths: int = 16, scored_len: int = SCORED_LEN, seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Roll out ensemble and return (hybrid_raw_rem, hybrid_filt_rem, gen_rem_raw, fs)."""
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
    gen_traj_np = traj[:, 0, :, :].detach().cpu().numpy()
    gen_rem_raw = gen_traj_np[:, edge:edge + scored_len, :]
    print(f"SDE rollout finished in {time.time() - t0:.1f} s")

    print(f"Simulating 73 calibrated 50% gap Bessel oscillators ({n_paths} paths)...")
    _, models = load_bank(osc_dir)
    filters = bank_filters(models, fs)
    bank_draw = np.zeros_like(gen_rem_raw)
    t_bank = time.time()
    for idx, (m, sos) in enumerate(zip(models, filters)):
        raw_sim = simulate_complex_band(m, scored_len + 2 * edge, paths=n_paths, seed=seed * 100 + idx)
        filt = sosfiltfilt(sos, raw_sim, axis=1, padlen=edge)[:, edge:edge + scored_len, :]
        bank_draw += filt
    print(f"Oscillator simulation finished in {time.time() - t_bank:.1f} s")

    # Filtered remainder using complement projection
    print("Applying complement filter to generated remainder...")
    gen_rem_filt = remainder_filter(gen_traj_np[:, :scored_len + 2 * edge, :], models, filters, edge)[:, :scored_len, :]

    hyb_raw = gen_rem_raw + bank_draw
    hyb_filt = gen_rem_filt + bank_draw
    return hyb_raw, hyb_filt, gen_rem_raw, fs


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
    parser = argparse.ArgumentParser(description="50% Gap Bessel-Hybrid Benchmark on 0p08")
    parser.add_argument("--epochs", type=int, default=5, help="Neural SDE remainder training epochs")
    parser.add_argument("--n-paths", type=int, default=16, help="Number of autonomous rollout paths")
    parser.add_argument("--output-dir", type=str, default="runs/experiments/forcing_specific_0p08_bessel_50pct_gap")
    parser.add_argument("--alpha", type=float, default=0.5, help="Fractional peak filter width (0.5 = 50% gap)")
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

    # Step A: 50% Gap Bessel oscillators
    osc_dir = fit_calibrated_bessel_50pct_gap_bank(
        COND, data, raw, fs, out_dir, rank=10, radius_m=R_BESSEL_M, alpha=args.alpha, overwrite=args.overwrite,
    )

    # Step B: Remainder cache
    manifest_path = prepare_calibrated_remainder(COND, GLOBAL_BASIS_H5, osc_dir, out_dir)

    # Step C: Train Neural SDE
    v2_ckpt = PROJECT_ROOT / "runs/experiments/bessel_3family_global_r47625/0p08/bessel_3family_v2/checkpoint/best.pt"
    best_pt = train_neural_sde_remainder(
        COND, manifest_path, out_dir, epochs=args.epochs, initial_checkpoint=v2_ckpt if v2_ckpt.exists() else None,
    )

    # Step D: Diffusion fine-tuning
    intrinsic_pt = finetune_diffusion_target_calibrated(best_pt, manifest_path, iterations=200, batch_size=128, overwrite=args.overwrite)

    # Step E: 16-Path Autonomous Ensemble Rollout
    hyb_raw, hyb_filt, gen_rem_raw, _ = rollout_ensemble(out_dir, n_paths=args.n_paths, scored_len=SCORED_LEN, seed=101)
    np.save(out_dir / "ens_trajs_filt.npy", hyb_filt)
    np.save(out_dir / "ens_trajs_raw.npy", hyb_raw)
    np.save(out_dir / "gen_rem_raw.npy", gen_rem_raw)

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
    p_q25_all = np.quantile(p_real_all, 0.25, axis=0)
    p_q75_all = np.quantile(p_real_all, 0.75, axis=0)

    E_real, v_real, _ = energy_hp50(real_trajs)
    E_tr_mean = float(np.mean(E_real[:12]))
    E_all_med = float(np.median(E_real))
    v_tr_mean = np.mean(v_real[:12], axis=0)
    v_all_med = np.median(v_real, axis=0)

    # Generated ensemble metrics (evaluate both filtered remainder hybrid and raw remainder hybrid)
    E_filt, v_filt, half_ratio_filt = energy_hp50(hyb_filt)
    E_filt_mean = float(np.mean(E_filt))
    v_filt_mean = np.mean(v_filt, axis=0)
    _, p_filt_all = signal.welch(hyb_filt, fs=fs, nperseg=8192, noverlap=4096, axis=1)
    p_filt_mean = np.mean(p_filt_all, axis=0)

    m_filt_vs_tr = compute_psd_metrics(f_w, p_filt_mean, p_tr_mean, v_filt_mean, v_tr_mean)
    m_filt_vs_med = compute_psd_metrics(f_w, p_filt_mean, p_med_all, v_filt_mean, v_all_med)

    # Resonant peak MAE
    peak_diffs_db = []
    for pf in PEAK_FREQS:
        k = np.argmin(np.abs(f_w - pf))
        diff = 10.0 * np.log10(p_filt_mean[k, 0] / p_tr_mean[k, 0])
        peak_diffs_db.append(diff)
    peak_mae_db = float(np.mean(np.abs(peak_diffs_db)))

    # Save summary report and scorecard
    scorecard = {
        "condition": COND,
        "model_type": "bessel_locked_3family_50pct_gap",
        "alpha": args.alpha,
        "energy": {
            "E_train12_mean_pJ": E_tr_mean,
            "E_all16_med_pJ": E_all_med,
            "E_gen_mean_pJ": E_filt_mean,
            "ratio_vs_train12_mean": E_filt_mean / E_tr_mean,
            "ratio_vs_all16_med": E_filt_mean / E_all_med,
            "stationarity_h2_over_h1": float(np.median(half_ratio_filt)),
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

    # Print scorecard table
    print("\n" + "=" * 108)
    print(f"50% GAP BESSEL-HYBRID BENCHMARK SCORECARD (16-Path Autonomous Ensemble)")
    print("=" * 108)
    print(f"Capillary Energy (>50 Hz): Gen = {E_filt_mean:.2f} pJ | Train Mean = {E_tr_mean:.2f} pJ | Ratio = {E_filt_mean/E_tr_mean:.3f}x (Stationarity h2/h1 = {np.median(half_ratio_filt):.3f})")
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
    print(f"Overall Benchmark Status: {'ALL TARGETS PASSED' if all_passed else 'SOME TARGETS MISSED'}")
    print("=" * 108)

    # 1. Complete 10-Mode Detailed PSD Grid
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
    fig_path1 = figures_dir / "0p08_50pct_gap_10modes_psd.png"
    fig.savefig(fig_path1, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_10modes_psd.png", dpi=200)
    plt.close(fig)

    # 2. 3-Panel Full Nyquist Spectrum (10 Hz - 57.6 kHz)
    s_hyb_mean = np.mean(np.sum(p_filt_all, axis=-1), axis=0)
    s_real_tr_mean = np.mean(np.sum(p_real_all[:12], axis=-1), axis=0)
    s_real_all_med = np.median(np.sum(p_real_all, axis=-1), axis=0)
    s_real_q25 = np.quantile(np.sum(p_real_all, axis=-1), 0.25, axis=0)
    s_real_q75 = np.quantile(np.sum(p_real_all, axis=-1), 0.75, axis=0)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.5, 5.5), layout="constrained")

    # Panel 1: Full Nyquist Log-Log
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

    # Panel 2: Zoom 50 - 2000 Hz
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

    # Panel 3: Power Ratio Generated / Experiment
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
    fig_path2 = figures_dir / "0p08_50pct_gap_psd_nyquist.png"
    fig.savefig(fig_path2, dpi=200)
    fig.savefig(ARTIFACT_DIR / "0p08_50pct_gap_psd_nyquist.png", dpi=200)
    plt.close(fig)

    print(f"Saved diagnostic figures to {figures_dir} and {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
