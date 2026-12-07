"""Core mathematical and statistical routines for Bessel-family and POD-aware coupling analysis.

Supports:
1. Theoretical Bessel overlap matrices P_{ij} = <G_i, psi_j|_W>_W and spatial-frame alignment
   for m=0 (G1, G4), m=1 (G2, G3), m=2 (G5, G6), and m=3 (G7, G8) modes.
2. Ensemble and per-repetition cross-spectral coherence with circular-shift surrogates.
3. Azimuthal selection-rule cross-bicoherence (m3 = |m1 +/- m2|) in both aligned real
   coordinates and complex helical coordinates u_m = a_{m,c} + i a_{m,s}.
4. 3-family Bessel bandpass envelope extraction, timescale decomposition (fast vs. slow),
   within-repetition / aggregate Monte Carlo circular-shift screening, and lag asymmetry.
5. Doubly complementary quadrature-filter (H_R, H_O) surrogate baseline for oscillator-remainder
   (o <-> r) lagged linear and envelope coupling audits.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from numpy.fft import irfft, rfft, rfftfreq
from scipy.fft import next_fast_len
from scipy.signal import butter, decimate, hilbert, resample_poly, sosfiltfilt
from scipy.special import jn_zeros, jnp_zeros, jv

R_BESSEL_M = 9.525e-3 / 2.0
SIGMA_N_M = 0.0728
RHO_KG_M3 = 998.0
GRAVITY_M_S2 = 9.81
DEPTH_M = 0.015


def bessel_dispersion_hz(
    roots: np.ndarray,
    radius_m: float = R_BESSEL_M,
    sigma: float = SIGMA_N_M,
    rho: float = RHO_KG_M3,
    g: float = GRAVITY_M_S2,
    depth_m: float = DEPTH_M,
) -> np.ndarray:
    """Linear gravity-capillary dispersion frequency [Hz] for Bessel wavenumbers k = root/R."""
    k = np.asarray(roots, dtype=np.float64) / radius_m
    omega = np.sqrt((g * k + (sigma / rho) * (k**3)) * np.tanh(k * depth_m))
    return omega / (2.0 * np.pi)


def build_cartesian_templates(x_m: np.ndarray, y_m: np.ndarray) -> dict[str, np.ndarray]:
    """Build centered Cartesian harmonic templates on the camera window grid [m]."""
    xm = np.asarray(x_m, dtype=np.float64) - np.mean(x_m)
    ym = np.asarray(y_m, dtype=np.float64) - np.mean(y_m)
    xx, yy = np.meshgrid(xm, ym)
    rr2 = xx**2 + yy**2

    def _unit(arr: np.ndarray) -> np.ndarray:
        flat = arr.reshape(-1)
        return flat / max(float(np.linalg.norm(flat)), 1e-30)

    def _gram_schmidt(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ua = _unit(a)
        b_orth = b.reshape(-1) - float(np.dot(b.reshape(-1), ua)) * ua
        return ua, b_orth / max(float(np.linalg.norm(b_orth)), 1e-30)

    c1, s1 = _gram_schmidt(xx, yy)
    c2, s2 = _gram_schmidt(xx**2 - yy**2, 2.0 * xx * yy)
    c3, s3 = _gram_schmidt(xx**3 - 3.0 * xx * (yy**2), 3.0 * (xx**2) * yy - yy**3)

    return {
        "m0_piston": _unit(np.ones_like(xx)),
        "m0_curv": _unit(rr2 - np.mean(rr2)),
        "m1_c": c1,
        "m1_s": s1,
        "m2_c": c2,
        "m2_s": s2,
        "m3_c": c3,
        "m3_s": s3,
    }


def compute_doublet_alignment(
    modes_flat: np.ndarray,
    idx_pair: tuple[int, int],
    tmpl_c: np.ndarray,
    tmpl_s: np.ndarray,
) -> np.ndarray:
    """Return 2x2 orthogonal matrix Q such that modes[:, idx_pair] @ Q aligns with (tmpl_c, tmpl_s)."""
    u_pair = modes_flat[:, list(idx_pair)]  # (n_space, 2)
    t_pair = np.column_stack([tmpl_c, tmpl_s])  # (n_space, 2)
    overlap = u_pair.T @ t_pair  # (2, 2)
    u_svd, _, vt_svd = np.linalg.svd(overlap)
    q = u_svd @ vt_svd
    return q


def build_aligned_frame_transform(modes_3d: np.ndarray, x_m: np.ndarray, y_m: np.ndarray) -> dict[str, Any]:
    """Compute orthogonal alignments for m=1 (G2,G3), m=2 (G5,G6), and m=3-dominant (G7,G8)."""
    n_modes, ny, nx = modes_3d.shape
    modes_flat = modes_3d.reshape(n_modes, ny * nx).T  # (n_space, 10)
    tmpls = build_cartesian_templates(x_m, y_m)

    q_m1 = compute_doublet_alignment(modes_flat, (1, 2), tmpls["m1_c"], tmpls["m1_s"])
    q_m2 = compute_doublet_alignment(modes_flat, (4, 5), tmpls["m2_c"], tmpls["m2_s"])
    q_m3 = compute_doublet_alignment(modes_flat, (6, 7), tmpls["m3_c"], tmpls["m3_s"])

    return {
        "q_m1": q_m1,
        "q_m2": q_m2,
        "q_m3": q_m3,
        "det_m1": float(np.linalg.det(q_m1)),
        "det_m2": float(np.linalg.det(q_m2)),
        "det_m3": float(np.linalg.det(q_m3)),
        "m1_overlap_after": (modes_flat[:, [1, 2]] @ q_m1).T @ np.column_stack([tmpls["m1_c"], tmpls["m1_s"]]),
        "m2_overlap_after": (modes_flat[:, [4, 5]] @ q_m2).T @ np.column_stack([tmpls["m2_c"], tmpls["m2_s"]]),
        "m3_overlap_after": (modes_flat[:, [6, 7]] @ q_m3).T @ np.column_stack([tmpls["m3_c"], tmpls["m3_s"]]),
    }


def apply_aligned_frame(coords: np.ndarray, align_info: dict[str, Any]) -> dict[str, np.ndarray]:
    """Map Global Shared POD coordinates (..., 10) into aligned physical harmonic channels."""
    m1_aligned = coords[..., [1, 2]] @ align_info["q_m1"]
    m2_aligned = coords[..., [4, 5]] @ align_info["q_m2"]
    m3_aligned = coords[..., [6, 7]] @ align_info["q_m3"]
    return {
        "a0": coords[..., 0],
        "a0_curv": coords[..., 3],
        "a1c": m1_aligned[..., 0],
        "a1s": m1_aligned[..., 1],
        "a2c": m2_aligned[..., 0],
        "a2s": m2_aligned[..., 1],
        "a3c": m3_aligned[..., 0],
        "a3s": m3_aligned[..., 1],
        "u1": m1_aligned[..., 0] + 1j * m1_aligned[..., 1],
        "u2": m2_aligned[..., 0] + 1j * m2_aligned[..., 1],
        "u3": m3_aligned[..., 0] + 1j * m3_aligned[..., 1],
    }


def compute_bessel_pod_overlap(
    modes_3d: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    radius_m: float = R_BESSEL_M,
    max_m: int = 3,
    n_radial: int = 16,
    center_offset_m: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Compute window-normalized and disk-normalized overlap P_{ij} = <G_i, psi_j|_W>_W."""
    n_pod, ny, nx = modes_3d.shape
    modes_flat = modes_3d.reshape(n_pod, ny * nx).T  # (n_space, n_pod)
    xm = np.asarray(x_m, dtype=np.float64) - np.mean(x_m) + center_offset_m[0]
    ym = np.asarray(y_m, dtype=np.float64) - np.mean(y_m) + center_offset_m[1]
    xx, yy = np.meshgrid(xm, ym)
    rr = np.hypot(xx, yy).reshape(-1)
    tt = np.arctan2(yy, xx).reshape(-1)

    dx = float(np.mean(np.diff(x_m)))
    dy = float(np.mean(np.diff(y_m)))
    dA_pixel = abs(dx * dy)

    catalog: list[dict[str, Any]] = []
    p_win_cols = []
    p_disk_cols = []

    for m in range(max_m + 1):
        if m == 0:
            roots = jn_zeros(1, n_radial)  # strictly positive roots of J_0' = -J_1 (n=1..n_radial)
            branches = [("c", np.ones_like(tt))]
        else:
            roots = jnp_zeros(m, n_radial)
            branches = [("c", np.cos(m * tt)), ("s", np.sin(m * tt))]

        freqs = bessel_dispersion_hz(roots, radius_m=radius_m)
        for n_idx, (root, f_hz) in enumerate(zip(roots, freqs), start=1):
            k_mn = float(root / radius_m)
            # For m=0, n_idx=1 here corresponds to the first positive root (root ~ 3.8317, ~31 Hz)
            # so n_radial_label = n_idx + 1 if m==0 else n_idx? Keep exact 1-based positive root index!
            radial = jv(m, k_mn * rr)
            jm_edge = float(jv(m, root))
            if m == 0:
                norm_disk = 1.0 / (np.sqrt(np.pi) * radius_m * abs(jm_edge))
            else:
                norm_disk = np.sqrt(2.0 / (np.pi * (radius_m**2) * (1.0 - (m / root) ** 2) * (jm_edge**2)))

            for br, ang in branches:
                psi_w = radial * ang
                psi_w_norm = max(float(np.linalg.norm(psi_w)), 1e-30)
                p_win = modes_flat.T @ (psi_w / psi_w_norm)
                # Integral <G_i, psi_disk> over W using discrete pixel area sqrt(dA_pixel) * G_i
                p_disk = modes_flat.T @ (psi_w * norm_disk * np.sqrt(dA_pixel))
                p_win_cols.append(p_win)
                p_disk_cols.append(p_disk)
                catalog.append(
                    {
                        "m": int(m),
                        "positive_root_index": int(n_idx),
                        "branch": br,
                        "root": float(root),
                        "k_rad_per_m": k_mn,
                        "frequency_hz": float(f_hz),
                        "window_norm_fraction": float(np.sum(p_win**2)),
                    }
                )

    return {
        "catalog": catalog,
        "P_window": np.column_stack(p_win_cols),  # (n_pod, n_modes)
        "P_disk": np.column_stack(p_disk_cols),    # (n_pod, n_modes)
    }


def radial_triple_bessel_overlap(
    m1: int, k1: float, m2: int, k2: float, m3: int, k3: float, radius_m: float = R_BESSEL_M, n_quad: int = 800
) -> float:
    """Normalized dimensionless triple Bessel integral over [0, R]."""
    r = np.linspace(0.0, radius_m, n_quad)
    j1 = jv(m1, k1 * r)
    j2 = jv(m2, k2 * r)
    j3 = jv(m3, k3 * r)
    num = float(np.trapezoid(r * j1 * j2 * j3, r))
    n1 = float(np.trapezoid(r * j1**2, r))
    n2 = float(np.trapezoid(r * j2**2, r))
    n3 = float(np.trapezoid(r * j3**2, r))
    # Dimensionless Cauchy-Schwarz style overlap bounded in [-1, 1] via L2/L4 or R*num / sqrt(n1*n2*n3)
    denom = max(np.sqrt(n1 * n2 * n3) / radius_m, 1e-30)
    return abs(num) / denom


def enumerate_bessel_triads(
    bessel_modes: list[dict[str, Any]],
    max_detuning_hz: float = 20.0,
    f_min_hz: float = 55.0,
    f_max_hz: float = 1550.0,
) -> list[dict[str, Any]]:
    """Enumerate discrete Bessel sum triads f1 + f2 ≈ f3 satisfying m3 in {|m1 - m2|, m1 + m2}."""
    filtered = [m for m in bessel_modes if f_min_hz <= m["frequency_hz"] <= f_max_hz]
    by_m: dict[int, list[dict[str, Any]]] = {}
    for mode in filtered:
        by_m.setdefault(int(mode["m"]), []).append(mode)

    triads: list[dict[str, Any]] = []
    for i, a in enumerate(filtered):
        for b in filtered[i:]:
            m1, m2 = int(a["m"]), int(b["m"])
            allowed_m3 = sorted({abs(m1 - m2), m1 + m2})
            f_sum = float(a["frequency_hz"] + b["frequency_hz"])
            if f_sum > f_max_hz:
                continue
            for m3 in allowed_m3:
                for c in by_m.get(m3, []):
                    detuning = f_sum - float(c["frequency_hz"])
                    if abs(detuning) <= max_detuning_hz:
                        ov = radial_triple_bessel_overlap(
                            m1, float(a["k_rad_per_m"]),
                            m2, float(b["k_rad_per_m"]),
                            m3, float(c["k_rad_per_m"]),
                        )
                        triads.append(
                            {
                                "m1": m1,
                                "n1": int(a["n_label"]),
                                "f1_hz": float(a["frequency_hz"]),
                                "m2": m2,
                                "n2": int(b["n_label"]),
                                "f2_hz": float(b["frequency_hz"]),
                                "m3": m3,
                                "n3": int(c["n_label"]),
                                "f3_hz": float(c["frequency_hz"]),
                                "detuning_hz": float(detuning),
                                "radial_overlap": float(ov),
                            }
                        )
    triads.sort(key=lambda t: (abs(t["detuning_hz"]), -t["radial_overlap"]))
    return triads


def segment_fft(
    trajectories: list[np.ndarray],
    fs: float,
    nperseg: int = 16384,
    noverlap: int = 8192,
    complex_full: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hann-windowed segment FFTs for a list of (T, C) arrays -> (freqs, [R, W, F, C])."""
    step = nperseg - noverlap
    win = np.hanning(nperseg).astype(np.float64)
    win_norm = np.sqrt(np.sum(win**2) * fs)  # spectral density scaling (not needed for normalized ratios, good hygiene)
    all_specs = []
    for arr in trajectories:
        n = arr.shape[0]
        starts = np.arange(0, n - nperseg + 1, step, dtype=int)
        segs = arr[starts[:, None] + np.arange(nperseg)[None, :]]  # (W, N, C)
        segs = segs - np.mean(segs, axis=1, keepdims=True)
        segs_w = segs * win[None, :, None]
        if complex_full:
            spec = np.fft.fft(segs_w, axis=1) / win_norm
        else:
            spec = np.fft.rfft(segs_w, axis=1) / win_norm
        all_specs.append(spec)
    freqs = np.fft.fftfreq(nperseg, 1.0 / fs) if complex_full else np.fft.rfftfreq(nperseg, 1.0 / fs)
    return freqs, np.stack(all_specs, axis=0)


def ensemble_coherence_matrix(
    spec_reps: np.ndarray,
    n_surrogates: int = 400,
    seed: int = 20261130,
    surrogate_freq_indices: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute ensemble coherence |<X_i X_j*>|^2 / (<|X_i|^2><|X_j|^2>) and circular-shift surrogate null.

    spec_reps: complex array of shape (R, W, F, C)
    surrogate_freq_indices: optional subset of frequency indices on which to evaluate surrogates
    (significantly accelerates large frequency grids; if None, all F bins are evaluated).
    """
    r_cnt, w_cnt, n_f, n_c = spec_reps.shape
    flat = spec_reps.reshape(r_cnt * w_cnt, n_f, n_c)  # (N_tot, F, C)

    # Power per coordinate
    p_flat = np.abs(flat) ** 2  # (N_tot, F, C)
    p_ens = np.mean(p_flat, axis=0)  # (F, C)

    # Ensemble cross-spectrum via batched BLAS matmul: transpose to (F, C, N_tot) @ (F, N_tot, C)
    flat_fcn = np.transpose(flat, (1, 2, 0))  # (F, C, N_tot)
    s_ens = np.matmul(flat_fcn, np.conj(np.transpose(flat, (1, 0, 2)))) / flat.shape[0]
    denom = np.maximum(p_ens[:, :, None] * p_ens[:, None, :], 1e-30)
    coh_ens = np.minimum(1.0, (np.abs(s_ens) ** 2) / denom)
    cross_phase = np.angle(s_ens)

    # Per-repetition coherence mean: (R, F, C, C) -> (F, C, C)
    p_rep = np.mean(np.abs(spec_reps) ** 2, axis=1)  # (R, F, C)
    spec_rfcn = np.transpose(spec_reps, (0, 2, 3, 1))  # (R, F, C, W)
    s_rep = np.matmul(spec_rfcn, np.conj(np.transpose(spec_reps, (0, 2, 1, 3)))) / w_cnt
    denom_rep = np.maximum(p_rep[:, :, :, None] * p_rep[:, :, None, :], 1e-30)
    coh_rep_mean = np.mean(np.minimum(1.0, (np.abs(s_rep) ** 2) / denom_rep), axis=0)

    # Surrogate null for ensemble coherence: circularly shift flattened window index of channel j
    if n_surrogates <= 0:
        zeros = np.zeros((n_f, n_c, n_c), dtype=np.float64)
        return {
            "coh_ens": coh_ens,
            "cross_phase_rad": cross_phase,
            "coh_rep_mean": coh_rep_mean,
            "surr_mean": zeros,
            "surr_p95": zeros,
            "surr_p99": zeros,
        }

    f_idx = np.arange(n_f) if surrogate_freq_indices is None else np.asarray(surrogate_freq_indices, dtype=int)
    flat_sub = flat[:, f_idx, :]  # (N_tot, F_sub, C)
    flat_sub_fcn = np.transpose(flat_sub, (1, 2, 0))  # (F_sub, C, N_tot)
    flat_sub_fnc = np.transpose(flat_sub, (1, 0, 2))  # (F_sub, N_tot, C)
    denom_sub = denom[f_idx]

    rng = np.random.default_rng(seed)
    n_tot = flat.shape[0]
    min_shift = max(1, w_cnt)
    shifts = rng.integers(min_shift, max(min_shift + 1, n_tot - min_shift), size=n_surrogates)
    surr_draws = np.empty((n_surrogates, len(f_idx), n_c, n_c), dtype=np.float64)
    for b_idx, sh in enumerate(shifts):
        shifted_fnc = np.roll(flat_sub_fnc, int(sh), axis=1)
        s_null = np.matmul(flat_sub_fcn, np.conj(shifted_fnc)) / n_tot
        surr_draws[b_idx] = np.minimum(1.0, (np.abs(s_null) ** 2) / denom_sub)

    surr_mean = np.zeros((n_f, n_c, n_c), dtype=np.float64)
    surr_p95 = np.zeros((n_f, n_c, n_c), dtype=np.float64)
    surr_p99 = np.zeros((n_f, n_c, n_c), dtype=np.float64)
    surr_mean[f_idx] = np.mean(surr_draws, axis=0)
    surr_p95[f_idx] = np.quantile(surr_draws, 0.95, axis=0)
    surr_p99[f_idx] = np.quantile(surr_draws, 0.99, axis=0)

    return {
        "coh_ens": coh_ens,
        "cross_phase_rad": cross_phase,
        "coh_rep_mean": coh_rep_mean,
        "surr_mean": surr_mean,
        "surr_p95": surr_p95,
        "surr_p99": surr_p99,
    }


def compute_cross_bicoherence_triples(
    x1_reps: np.ndarray,
    x2_reps: np.ndarray,
    x3_reps: np.ndarray,
    k1_bins: np.ndarray,
    k2_bins: np.ndarray,
    k3_bins: np.ndarray,
    n_surrogates: int = 400,
    seed: int = 20261130,
) -> dict[str, np.ndarray]:
    """Compute ensemble and per-rep cross-bicoherence for a list of frequency-bin triples.

    Inputs x*_reps have shape (R, W, F_full). Bin indices may be negative (handled via modulo F_full).
    Returns arrays of shape (N_triples,) for b2_ens, b2_rep_mean, surr_ens_mean, surr_ens_p95, p_ens.
    """
    r_cnt, w_cnt, n_f = x1_reps.shape
    k1 = np.asarray(k1_bins, dtype=int) % n_f
    k2 = np.asarray(k2_bins, dtype=int) % n_f
    k3 = np.asarray(k3_bins, dtype=int) % n_f

    z1 = x1_reps[:, :, k1]  # (R, W, T)
    z2 = x2_reps[:, :, k2]
    z3 = x3_reps[:, :, k3]

    prod = z1 * z2  # (R, W, T)
    prod_flat = prod.reshape(r_cnt * w_cnt, -1)
    z3_flat = z3.reshape(r_cnt * w_cnt, -1)

    denom_ens = np.maximum(
        np.mean(np.abs(prod_flat) ** 2, axis=0) * np.mean(np.abs(z3_flat) ** 2, axis=0),
        1e-30,
    )
    b2_ens = np.minimum(1.0, (np.abs(np.mean(prod_flat * z3_flat.conj(), axis=0)) ** 2) / denom_ens)

    denom_rep = np.maximum(
        np.mean(np.abs(prod) ** 2, axis=1) * np.mean(np.abs(z3) ** 2, axis=1),
        1e-30,
    )
    b2_rep = np.minimum(1.0, (np.abs(np.mean(prod * z3.conj(), axis=1)) ** 2) / denom_rep)
    b2_rep_mean = np.mean(b2_rep, axis=0)

    # Surrogate: circular shift of z3 along the flattened window axis (preserves marginals)
    rng = np.random.default_rng(seed)
    n_tot = prod_flat.shape[0]
    min_shift = max(1, w_cnt)
    shifts = rng.integers(min_shift, max(min_shift + 1, n_tot - min_shift), size=n_surrogates)
    surr_ens = np.empty((n_surrogates, len(k1)), dtype=np.float64)
    surr_rep = np.empty((n_surrogates, len(k1)), dtype=np.float64)
    rep_shifts = rng.integers(1, max(2, w_cnt), size=(n_surrogates, r_cnt))

    for s_idx in range(n_surrogates):
        z3_sh = np.roll(z3_flat, int(shifts[s_idx]), axis=0)
        surr_ens[s_idx] = np.minimum(1.0, (np.abs(np.mean(prod_flat * z3_sh.conj(), axis=0)) ** 2) / denom_ens)

        z3_r = np.empty_like(z3)
        for r in range(r_cnt):
            z3_r[r] = np.roll(z3[r], int(rep_shifts[s_idx, r]), axis=0)
        b2_r_s = np.minimum(1.0, (np.abs(np.mean(prod * z3_r.conj(), axis=1)) ** 2) / denom_rep)
        surr_rep[s_idx] = np.mean(b2_r_s, axis=0)

    p_ens = (1.0 + np.sum(surr_ens >= b2_ens[None, :], axis=0)) / (n_surrogates + 1.0)
    p_rep = (1.0 + np.sum(surr_rep >= b2_rep_mean[None, :], axis=0)) / (n_surrogates + 1.0)

    return {
        "b2_ens": b2_ens,
        "b2_rep_mean": b2_rep_mean,
        "surr_ens_mean": np.mean(surr_ens, axis=0),
        "surr_ens_p95": np.quantile(surr_ens, 0.95, axis=0),
        "surr_rep_mean": np.mean(surr_rep, axis=0),
        "surr_rep_p95": np.quantile(surr_rep, 0.95, axis=0),
        "p_ens": p_ens,
        "p_rep": p_rep,
    }


def extract_bessel_band_envelopes(
    coords_native: np.ndarray,
    fs_native: float,
    band_specs: list[dict[str, Any]],
    decimate_q1: int = 16,
    decimate_q2: int = 8,
    edge_trim_env: int = 10,
) -> dict[str, Any]:
    """Extract analytic power envelopes for Bessel bands across G1..G6 (+ G4 at m=0 bands).

    Downsamples by decimate_q1 (115.2 kHz -> 7.2 kHz) for <=1.6 kHz bandpass filtering,
    then downsamples power envelopes by decimate_q2 (7.2 kHz -> 900 Hz) and trims edge_trim_env.
    """
    sig_dec = decimate(coords_native, decimate_q1, ftype="fir", zero_phase=True, axis=0)
    fs_dec = fs_native / decimate_q1
    padlen = min(len(sig_dec) - 1, int(round(0.1 * fs_dec)))

    powers = []
    analytic_sigs = []
    for spec in band_specs:
        coord_idx = int(spec["coord_idx"])
        lo, hi = float(spec["edges_hz"][0]), float(spec["edges_hz"][1])
        order = int(spec["filter_order"])
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs_dec, output="sos")
        filt = sosfiltfilt(sos, sig_dec[:, coord_idx], axis=0, padlen=padlen)
        z = hilbert(filt, axis=0)
        p_raw = np.abs(z) ** 2
        p_env = resample_poly(p_raw, 1, decimate_q2, axis=0, padtype="line")[edge_trim_env:-edge_trim_env]
        z_sub = resample_poly(z, 1, decimate_q2, axis=0, padtype="line")[edge_trim_env:-edge_trim_env]
        powers.append(np.maximum(p_env, 0.0))
        analytic_sigs.append(z_sub)

    fs_env = fs_dec / decimate_q2
    return {
        "power": np.stack(powers, axis=-1),      # (T_env, N_bands)
        "analytic_ds": np.stack(analytic_sigs, axis=-1),
        "fs_env": float(fs_env),
    }


def extract_remainder_band_envelopes(
    rem_native: np.ndarray,
    fs_native: float,
    total_down_factor: int = 128,
    edge_trim_env: int = 10,
) -> dict[str, np.ndarray]:
    """Extract remainder power envelopes by frequency band and POD family from native 115.2 kHz signal."""
    padlen = min(len(rem_native) - 1, int(round(0.05 * fs_native)))
    bands = [
        ("rem_lt500", 50.0, 500.0, 2),
        ("rem_500_1500", 500.0, 1500.0, 4),
        ("rem_1k_5k", 1000.0, 5000.0, 4),
        ("rem_5k_20k", 5000.0, 20000.0, 4),
    ]
    n_fft = next_fast_len(len(rem_native))
    out: dict[str, np.ndarray] = {}
    for bname, lo, hi, order in bands:
        sos = butter(order, [lo, hi], btype="bandpass", fs=fs_native, output="sos")
        filt = sosfiltfilt(sos, rem_native, axis=0, padlen=padlen)
        # Hilbert along axis 0 for instantaneous envelope squared (fast FFT length)
        p_inst = np.abs(hilbert(filt, N=n_fft, axis=0)[: len(rem_native)]) ** 2  # (T, 10)
        # Group into total, G1, G23, G4, G56, G7_10
        groups = {
            f"{bname}_all": np.sum(p_inst, axis=1),
            f"{bname}_G1": p_inst[:, 0],
            f"{bname}_G23": p_inst[:, 1] + p_inst[:, 2],
            f"{bname}_G4": p_inst[:, 3],
            f"{bname}_G56": p_inst[:, 4] + p_inst[:, 5],
            f"{bname}_G7_10": np.sum(p_inst[:, 6:10], axis=1),
        }
        for k, v in groups.items():
            ds = resample_poly(v, 1, total_down_factor, axis=0, padtype="line")[edge_trim_env:-edge_trim_env]
            out[k] = np.maximum(ds, 0.0)
    return out


def split_envelope_timescales(
    env: np.ndarray, fs_env: float, cutoff_hz: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    """Split envelope trajectories into slow (<= cutoff_hz) and fast (> cutoff_hz) fluctuations."""
    padlen = min(len(env) - 1, int(round(0.15 * fs_env)))
    sos_lp = butter(2, cutoff_hz, btype="lowpass", fs=fs_env, output="sos")
    slow = sosfiltfilt(sos_lp, env, axis=0, padlen=padlen)
    fast = env - slow
    return slow, fast


def standardized(x: np.ndarray) -> np.ndarray:
    c = x - np.mean(x, axis=0, keepdims=True)
    s = np.std(c, axis=0, keepdims=True)
    return c / np.where(s > 1e-12, s, 1.0)


def pairwise_corr_with_aggregate_null(
    rep_arrays: list[np.ndarray],
    pairs: np.ndarray,
    fs_env: float,
    n_null_per_rep: int = 400,
    n_agg_draws: int = 5000,
    min_shift_sec: float = 0.1,
    seed: int = 20261130,
) -> dict[str, np.ndarray]:
    """Evaluate within-repetition mean correlations and aggregate circular-shift Monte Carlo p-values."""
    r_cnt = len(rep_arrays)
    n_pairs = len(pairs)
    rng = np.random.default_rng(seed)
    min_shift = max(1, int(np.ceil(min_shift_sec * fs_env)))

    rep_corrs = np.empty((r_cnt, n_pairs), dtype=np.float64)
    null_per_rep = np.empty((r_cnt, n_null_per_rep, n_pairs), dtype=np.float64)

    p0, p1 = pairs[:, 0], pairs[:, 1]
    for r_idx, arr in enumerate(rep_arrays):
        z = standardized(arr)
        rep_corrs[r_idx] = np.mean(z[:, p0] * z[:, p1], axis=0)
        n_t = len(z)
        lo_sh = min(min_shift, max(1, n_t // 4))
        hi_sh = max(lo_sh + 1, n_t - lo_sh + 1)
        shifts = rng.integers(lo_sh, hi_sh, size=n_null_per_rep)
        for d_idx, sh in enumerate(shifts):
            z_sh = np.roll(z, int(sh), axis=0)
            null_per_rep[r_idx, d_idx] = np.mean(z[:, p0] * z_sh[:, p1], axis=0)

    mean_r = np.mean(rep_corrs, axis=0)
    se_r = np.std(rep_corrs, axis=0, ddof=1) / np.sqrt(max(1, r_cnt))

    # Independent aggregate Monte Carlo draws across repetitions
    agg_null = np.zeros((n_agg_draws, n_pairs), dtype=np.float64)
    for r_idx in range(r_cnt):
        chosen = rng.integers(0, n_null_per_rep, size=n_agg_draws)
        agg_null += null_per_rep[r_idx, chosen, :] / r_cnt

    exceed = np.sum(np.abs(agg_null) >= np.abs(mean_r)[None, :], axis=0)
    p_raw = (1.0 + exceed) / (n_agg_draws + 1.0)

    return {
        "rep_corrs": rep_corrs,
        "mean_r": mean_r,
        "se_r": se_r,
        "null_p95_abs": np.quantile(np.abs(agg_null), 0.95, axis=0),
        "p_raw": p_raw,
        "p_holm": holm_adjust(p_raw),
        "p_fdr": fdr_adjust(p_raw),
    }


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (n - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def fdr_adjust(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=np.float64)
    running_min = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, float(p[idx]) * n / (rank + 1))
        running_min = min(running_min, val)
        adj[idx] = running_min
    return adj


def lag_cross_correlation(x: np.ndarray, y: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Compute Corr(x(t), y(t + lag)) for integer lag steps (positive lag means x leads y)."""
    zx = (x - np.mean(x)) / max(float(np.std(x)), 1e-12)
    zy = (y - np.mean(y)) / max(float(np.std(y)), 1e-12)
    out = np.empty(len(lags), dtype=np.float64)
    for i, lag in enumerate(lags):
        if lag == 0:
            out[i] = float(np.mean(zx * zy))
        elif lag > 0:
            out[i] = float(np.mean(zx[:-lag] * zy[lag:]))
        else:
            k = -int(lag)
            out[i] = float(np.mean(zx[k:] * zy[:-k]))
    return out


def apply_quadrature_split(
    full_coords: np.ndarray,
    fs: float,
    f_w: np.ndarray,
    p_x: np.ndarray,
    b_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the exact doubly complementary quadrature filters (H_R, H_O) to coordinates."""
    n_frames, n_dims = full_coords.shape
    x_fft = rfft(full_coords, axis=0)
    freqs = rfftfreq(n_frames, 1.0 / fs)
    r_fft = np.zeros_like(x_fft)
    o_fft = np.zeros_like(x_fft)

    for k in range(n_dims):
        sx_k = np.interp(freqs, f_w, p_x[:, k])
        b_k = np.interp(freqs, f_w, b_w[:, k])
        beta_k = np.clip(b_k / np.maximum(sx_k, 1e-30), 0.0, 1.0)
        quad = np.sqrt(beta_k * (1.0 - beta_k))
        h_r = beta_k + 1j * quad
        h_o = (1.0 - beta_k) - 1j * quad
        h_r[0] = beta_k[0]
        h_o[0] = 1.0 - beta_k[0]
        r_fft[:, k] = h_r * x_fft[:, k]
        o_fft[:, k] = h_o * x_fft[:, k]

    r_out = irfft(r_fft, n=n_frames, axis=0)
    o_out = irfft(o_fft, n=n_frames, axis=0)
    return r_out, o_out


def phase_randomize_independent(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently randomize Fourier phases of each coordinate column (destroying cross-coord & nonlinear coupling)."""
    n_frames, n_dims = coords.shape
    x_fft = rfft(coords, axis=0)
    n_bins = x_fft.shape[0]
    out_fft = x_fft.copy()
    pos_slice = slice(1, n_bins - 1 if n_frames % 2 == 0 else n_bins)
    phases = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(pos_slice.stop - pos_slice.start, n_dims)))
    out_fft[pos_slice] *= phases
    return irfft(out_fft, n=n_frames, axis=0)
