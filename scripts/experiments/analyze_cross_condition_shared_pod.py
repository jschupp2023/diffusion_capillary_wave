"""Analyze a global cross-condition Shared POD basis across 0p07..0p25 before model training.

Stage 1 cross-condition generalization audit:
1. Build/load condition-specific r=200 shared POD bases across all clean forcing
   conditions (0p07, 0p08, 0p10, 0p15, 0p18, 0p20, 0p25; 16 repetitions each).
2. Construct global cross-condition shared POD bases pooling all 7 forcing levels:
   - `global_balanced`: equal total snapshot energy weight per condition (primary),
   - `global_raw`: raw unnormalized snapshot energy pooling,
   - `global_hp50_balanced`: equal >50 Hz capillary energy weight per condition.
3. Quantify rank-10 (and r=1..20) variance loss vs condition-specific rank-10 POD
   for BOTH full-band and high-pass (>50 Hz) capillary energy, plus subspace
   alignment (Grassmann similarity, principal angles, family-wise overlaps).
4. Project all 112 recordings onto the global balanced rank-10 basis and re-assess
   spatial mode families, Bessel root dispersion alignment (R = 4.7625 mm, D = 9.525 mm),
   degenerate-pair cross-spectral coherence, and spectral correlation structure.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import sys
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import svd
from scipy.signal import butter, csd, find_peaks, sosfiltfilt, welch
from scipy.special import jn_zeros, jnp_zeros

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.data_preparation.frequency_components import settling_samples
from modelling.data_preparation.shared_pod_basis import (
    assemble_weighted_modes,
    compute_shared_basis,
    discover_repetitions,
    inspect_inputs,
    write_output,
)

DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
OUT_DIR = PROJECT_ROOT / "runs/diagnostics/cross_condition_shared_pod"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee")

CONDITIONS = ["0p07", "0p08", "0p10", "0p15", "0p18", "0p20", "0p25"]
COND_LABELS = {
    "0p07": "0.07",
    "0p08": "0.08",
    "0p10": "0.10",
    "0p15": "0.15",
    "0p18": "0.18",
    "0p20": "0.20",
    "0p25": "0.25",
}
R_BESSEL_M = 9.525e-3 / 2.0  # 4.7625 mm radius (9.525 mm diameter from experiment)
SIGMA = 0.0728
RHO = 998.0
GRAVITY = 9.81
RANK = 10
IN_RANK = 200
FS_DEFAULT = 115200.0044


def bessel_dispersion(roots: np.ndarray, radius_m: float = R_BESSEL_M) -> np.ndarray:
    k = np.asarray(roots, dtype=float) / radius_m
    omega = np.sqrt(GRAVITY * k + (SIGMA / RHO) * (k ** 3))
    return omega / (2.0 * np.pi)


class _DummyArgs:
    def __init__(self, experiment: str, rank: int = IN_RANK):
        self.experiment = experiment
        self.rank = rank
        self.solver = "exact"
        self.oversampling = 20
        self.power_iterations = 2
        self.seed = 12345


def ensure_condition_basis(cond: str, cond_cache_dir: Path) -> Path:
    """Locate existing clean_red_data shared_pod_r200.h5 or compute via exact SVD."""
    standard = DATA_ROOT / cond / "shared_pod" / f"shared_pod_r{IN_RANK}.h5"
    if standard.is_file():
        return standard
    cached = cond_cache_dir / f"{cond}_shared_pod_r{IN_RANK}.h5"
    if cached.is_file():
        return cached
    print(f"[{cond}] Computing condition-specific shared POD (r={IN_RANK}) from pod_2d_r{IN_RANK}.h5...", flush=True)
    paths = discover_repetitions(DATA_ROOT / cond, f"pod_2d_r{IN_RANK}.h5")
    records, reference = inspect_inputs(paths, IN_RANK)
    n_space = int(np.prod(reference["frame_shape"]))
    matrix = assemble_weighted_modes(records, n_space)
    pooled_energy = float(np.einsum("ij,ij->", matrix, matrix))
    modes, singular = compute_shared_basis(matrix, IN_RANK, solver="exact")
    del matrix
    write_output(cached, records, reference, modes, singular, pooled_energy, _DummyArgs(cond, IN_RANK))
    return cached


def load_shared_basis(h5_path: Path) -> dict[str, Any]:
    """Load orthonormal spatial modes (n_space, r) and singular values."""
    with h5py.File(h5_path, "r") as f:
        modes_3d = np.asarray(f["pod/modes"], dtype=np.float64)
        singular = np.asarray(f["pod/singular_values"], dtype=np.float64)
        x = np.asarray(f["grid/x"], dtype=np.float64)
        y = np.asarray(f["grid/y"], dtype=np.float64)
        total_e = float(f["pod"].attrs["total_preprocessed_snapshot_energy"])
        pooled_e = float(f["pod"].attrs.get("pooled_retained_input_energy", np.sum(singular ** 2)))
        projections = {}
        sources = {}
        for name in f["repetitions"]:
            grp = f[f"repetitions/{name}"]
            projections[name] = np.asarray(grp["projection"], dtype=np.float64)
            local_p = (DATA_ROOT / str(f.attrs["experiment"]) / name / Path(str(grp.attrs["source_pod_file"])).name)
            sources[name] = local_p if local_p.is_file() else Path(str(grp.attrs["source_pod_file"]))
    n_modes, ny, nx = modes_3d.shape
    modes_flat = modes_3d.reshape(n_modes, ny * nx).T  # (n_space, r)
    return dict(
        path=h5_path,
        modes_flat=modes_flat,
        modes_3d=modes_3d,
        singular=singular,
        x=x,
        y=y,
        total_energy=total_e,
        pooled_energy=pooled_e,
        projections=projections,
        sources=sources,
    )


def orient_signs(modes: np.ndarray) -> np.ndarray:
    """Apply deterministic max-magnitude sign convention per mode column."""
    u = modes.copy()
    r = u.shape[1]
    signs = np.where(u[np.argmax(np.abs(u), axis=0), np.arange(r)] < 0, -1.0, 1.0)
    u *= signs
    return u


def align_global_signs(u: np.ndarray, ref_modes: np.ndarray) -> np.ndarray:
    """Align sign of each global mode to match reference 0p10/0p08 sign when strongly overlapping."""
    out = orient_signs(u)
    for k in range(out.shape[1]):
        if np.dot(out[:, k], ref_modes[:, k]) < 0 and abs(np.dot(out[:, k], ref_modes[:, k])) > 0.3:
            out[:, k] *= -1.0
    return out


def compute_subspace_metrics(basis_a: np.ndarray, basis_b: np.ndarray) -> dict[str, Any]:
    """Principal angles and Grassmann similarity between two (n_space, k) orthonormal bases."""
    m = basis_a.T @ basis_b
    s = svd(m, compute_uv=False, check_finite=False)
    s_clipped = np.clip(s, 0.0, 1.0)
    angles = np.degrees(np.arccos(s_clipped))
    return dict(
        grassmann_similarity=float(np.mean(s_clipped ** 2)),
        principal_cosines=s_clipped.tolist(),
        principal_angles_deg=angles.tolist(),
        mean_angle_deg=float(np.mean(angles)),
        median_angle_deg=float(np.median(angles)),
        max_angle_deg=float(np.max(angles)),
        overlap_matrix=np.abs(m).tolist(),
    )


def build_analytic_spatial_templates(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Normalized small-r Taylor templates on the FOV for automatic Bessel-family labeling."""
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    xx, yy = np.meshgrid(xm, ym)
    rr2 = xx ** 2 + yy ** 2
    r_max2 = np.max(rr2)
    t_piston = np.ones_like(xx)
    t_curv = -(rr2 / r_max2)
    t_curv = t_curv - np.mean(t_curv)
    t_x = xx
    t_y = yy
    t_quad1 = xx ** 2 - yy ** 2
    t_quad2 = 2.0 * xx * yy

    templates = {
        "m0_piston": t_piston,
        "m0_curv": t_curv,
        "m1_x": t_x,
        "m1_y": t_y,
        "m2_x2_y2": t_quad1,
        "m2_2xy": t_quad2,
    }
    return {k: (v.reshape(-1) / np.linalg.norm(v)) for k, v in templates.items()}


def identify_family_indices(modes_10: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Check and identify global modes corresponding to m=0, m=1, m=2 families."""
    tmpl = build_analytic_spatial_templates(x, y)
    scores = {}
    for idx in range(modes_10.shape[1]):
        phi = modes_10[:, idx]
        m0_piston = abs(float(np.dot(phi, tmpl["m0_piston"])))
        m0_curv = abs(float(np.dot(phi, tmpl["m0_curv"])))
        m1 = float(np.hypot(np.dot(phi, tmpl["m1_x"]), np.dot(phi, tmpl["m1_y"])))
        m2 = float(np.hypot(np.dot(phi, tmpl["m2_x2_y2"]), np.dot(phi, tmpl["m2_2xy"])))
        scores[f"M{idx + 1}"] = dict(
            m0_piston=m0_piston,
            m0_curv=m0_curv,
            m1_tilt_subspace=m1,
            m2_saddle_subspace=m2,
        )
    return scores


def purify_curv_saddle_pair(
    u: np.ndarray, x: np.ndarray, y: np.ndarray, idx_a: int = 3, idx_b: int = 4
) -> tuple[np.ndarray, float]:
    """Orthogonally rotate span{idx_a, idx_b} so idx_a maximizes radial curvature (m=0) purity."""
    t_curv = build_analytic_spatial_templates(x, y)["m0_curv"]
    ca = float(np.dot(u[:, idx_a], t_curv))
    cb = float(np.dot(u[:, idx_b], t_curv))
    norm = max(float(np.hypot(ca, cb)), 1e-12)
    cos_a, sin_a = ca / norm, cb / norm
    out = u.copy()
    out[:, idx_a] = cos_a * u[:, idx_a] + sin_a * u[:, idx_b]
    out[:, idx_b] = -sin_a * u[:, idx_a] + cos_a * u[:, idx_b]
    # Keep deterministic max-abs positive orientation on both modes
    for idx in (idx_a, idx_b):
        if out[np.argmax(np.abs(out[:, idx])), idx] < 0:
            out[:, idx] *= -1.0
    return out, float(np.degrees(np.arctan2(sin_a, cos_a)))


def extract_family_indices(modes_10: np.ndarray, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Identify piston, curv, dipole-tilt pair, and quadrupole-saddle pair from 10 POD modes."""
    scores = identify_family_indices(modes_10, x, y)
    m0_idx = int(np.argmax([scores[f"M{k+1}"]["m0_piston"] for k in range(10)]))
    m0_curv_idx = int(np.argmax([scores[f"M{k+1}"]["m0_curv"] for k in range(10)]))
    m1_pair = sorted(np.argsort([scores[f"M{k+1}"]["m1_tilt_subspace"] for k in range(10)])[-2:].tolist())
    m2_pair = sorted(np.argsort([scores[f"M{k+1}"]["m2_saddle_subspace"] for k in range(10)])[-2:].tolist())
    return dict(
        scores=scores,
        m0_piston=m0_idx,
        m0_curv=m0_curv_idx,
        m1_pair=m1_pair,
        m2_pair=m2_pair,
    )


def match_bessel_peaks(
    freqs: np.ndarray, psd: np.ndarray, theoretical_hz: np.ndarray, fmin: float = 50.0, fmax: float = 1050.0
) -> dict[str, Any]:
    """Detect spectral peaks on log-PSD and match to theoretical Bessel roots."""
    mask = (freqs >= fmin) & (freqs <= fmax)
    f_sub = freqs[mask]
    y_sub = np.log10(np.maximum(psd[mask], 1e-30))
    # Prominence threshold scaled to detect well-defined cavity peaks above background floor
    peaks_idx, props = find_peaks(y_sub, prominence=0.12, distance=4)
    det_f = f_sub[peaks_idx]

    th = theoretical_hz[(theoretical_hz >= fmin) & (theoretical_hz <= fmax)]
    matched_errors = []
    pairs = []
    for f_th in th:
        if len(det_f) == 0:
            break
        j = int(np.argmin(np.abs(det_f - f_th)))
        err = float(abs(det_f[j] - f_th))
        if err <= 25.0:
            matched_errors.append(err)
            pairs.append((float(f_th), float(det_f[j]), err))
    return dict(
        n_theoretical=int(len(th)),
        n_detected=int(len(det_f)),
        n_matched=int(len(matched_errors)),
        mean_abs_err_hz=float(np.mean(matched_errors)) if matched_errors else None,
        median_abs_err_hz=float(np.median(matched_errors)) if matched_errors else None,
        max_abs_err_hz=float(np.max(matched_errors)) if matched_errors else None,
        matched_pairs=pairs,
    )


def eval_basis_on_condition(
    basis_modes: np.ndarray, cond_basis: dict[str, Any], cov_hp50: np.ndarray | None = None
) -> dict[str, Any]:
    """Evaluate all-band and optional >50 Hz variance capture across rank R=1..20."""
    u_c = cond_basis["modes_flat"]  # (n_space, 200)
    s_c = cond_basis["singular"]    # (200,)
    b_c = u_c * s_c[None, :]
    tot_200 = float(cond_basis["pooled_energy"])
    spec_cum = np.cumsum(s_c ** 2)

    proj = basis_modes[:, :20].T @ b_c  # (20, 200)
    cand_cum = np.cumsum(np.sum(proj ** 2, axis=1))

    r10_spec = float(spec_cum[9])
    r10_cand = float(cand_cum[9])
    spec_frac10 = r10_spec / tot_200
    cand_frac10 = r10_cand / tot_200
    unexp_spec = max(tot_200 - r10_spec, 1e-30)
    unexp_cand = max(tot_200 - r10_cand, 1e-30)

    out = dict(
        allband_curve_r1_20=(cand_cum / tot_200).tolist(),
        spec_curve_r1_20=(spec_cum[:20] / tot_200).tolist(),
        spec_r10_frac=spec_frac10,
        cand_r10_frac=cand_frac10,
        allband_drop_pp=float((spec_frac10 - cand_frac10) * 100.0),
        allband_retained_of_spec10=float(r10_cand / max(r10_spec, 1e-30)),
        allband_unexplained_ratio=float(unexp_cand / unexp_spec),
    )

    if cov_hp50 is not None:
        tr_tot = float(np.trace(cov_hp50))
        evals_hp50, evecs_hp50 = np.linalg.eigh(cov_hp50)
        idx_desc = np.argsort(evals_hp50)[::-1]
        evals_hp50 = evals_hp50[idx_desc]
        hp50_opt10 = float(np.sum(evals_hp50[:10]))

        hp50_spec10 = float(np.sum(np.diag(cov_hp50)[:10]))
        t_cand = basis_modes[:, :20].T @ u_c  # (20, 200)
        per_mode_hp50 = np.einsum("ij,jk,ik->i", t_cand, cov_hp50, t_cand)
        cand_hp50_cum = np.cumsum(per_mode_hp50)
        hp50_cand10 = float(cand_hp50_cum[9])

        spec_hp50_cum = np.cumsum(np.diag(cov_hp50)[:20])
        opt_hp50_cum = np.cumsum(evals_hp50[:20])

        out.update(
            hp50_total_var=tr_tot,
            hp50_tail_150_200_frac=float(np.sum(np.diag(cov_hp50)[150:]) / tr_tot),
            hp50_opt10_frac=float(hp50_opt10 / tr_tot),
            hp50_spec10_frac=float(hp50_spec10 / tr_tot),
            hp50_cand10_frac=float(hp50_cand10 / tr_tot),
            hp50_drop_vs_spec_pp=float((hp50_spec10 - hp50_cand10) / tr_tot * 100.0),
            hp50_drop_vs_opt_pp=float((hp50_opt10 - hp50_cand10) / tr_tot * 100.0),
            hp50_retained_of_spec10=float(hp50_cand10 / max(hp50_spec10, 1e-30)),
            hp50_unexplained_ratio_vs_spec=float((tr_tot - hp50_cand10) / max(tr_tot - hp50_spec10, 1e-30)),
            hp50_per_mode_frac_10=(per_mode_hp50[:10] / tr_tot).tolist(),
            hp50_spec_per_mode_frac_10=(np.diag(cov_hp50)[:10] / tr_tot).tolist(),
            hp50_curve_cand_r1_20=(cand_hp50_cum / tr_tot).tolist(),
            hp50_curve_spec_r1_20=(spec_hp50_cum / tr_tot).tolist(),
            hp50_curve_opt_r1_20=(opt_hp50_cum / tr_tot).tolist(),
        )
    return out


def save_global_hdf5(
    out_path: Path,
    ref_basis_path: Path,
    u_bal: np.ndarray,
    s_bal: np.ndarray,
    u_unrot: np.ndarray,
    u_raw: np.ndarray,
    s_raw: np.ndarray,
    u_hp50: np.ndarray,
    s_hp50: np.ndarray,
    purify_angle_deg: float,
) -> None:
    """Save global cross-condition POD bases and condition metadata."""
    with h5py.File(ref_basis_path, "r") as ref, h5py.File(out_path, "w") as out:
        out.attrs["schema_version"] = "cross_condition_shared_pod_1.0"
        out.attrs["conditions"] = CONDITIONS
        out.attrs["rank"] = IN_RANK
        out.attrs["weighting"] = "equal_total_energy_per_condition"
        out.attrs["curv_saddle_purification_angle_deg"] = float(purify_angle_deg)
        for name in ("instantaneous_spatial_mean_removed", "temporal_mean_field_removed"):
            out.attrs[name] = bool(ref.attrs[name])
        for axis in ("x", "y"):
            d = out.create_dataset(f"grid/{axis}", data=np.asarray(ref[f"grid/{axis}"]))
            d.attrs["units"] = ref[f"grid/{axis}"].attrs["units"]

        ny, nx = len(ref["grid/y"]), len(ref["grid/x"])
        for grp_name, u, s in [
            ("pod", u_bal, s_bal),
            ("pod_unrotated", u_unrot, s_bal),
            ("pod_raw_pooled", u_raw, s_raw),
            ("pod_hp50_balanced", u_hp50, s_hp50),
        ]:
            g = out.create_group(grp_name)
            g.create_dataset("modes", data=u.T.reshape(u.shape[1], ny, nx), compression="lzf")
            g.create_dataset("singular_values", data=s)
            g.create_dataset("cumulative_energy_fraction", data=np.cumsum(s ** 2) / np.sum(s ** 2))
            g.attrs["max_orthonormality_error"] = float(np.max(np.abs(u.T @ u - np.eye(u.shape[1]))))


def make_figures(
    conds_data: dict[str, dict[str, Any]],
    u_bal: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    results: dict[str, Any],
    psd_data: dict[str, dict[str, Any]],
    f0_th: np.ndarray,
    f1_th: np.ndarray,
    f2_th: np.ndarray,
) -> None:
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
    })

    x_labels = [COND_LABELS[c] for c in CONDITIONS]
    x_pos = np.arange(len(CONDITIONS))

    # --- Figure 1: Variance Loss & Subspace Alignment ---
    fig1, axes1 = plt.subplots(2, 2, figsize=(13.5, 9.5), constrained_layout=True)

    # (a) Rank-10 Variance Captured: All-band vs >50Hz
    ax = axes1[0, 0]
    spec_all = [results["per_condition"][c]["global_balanced"]["spec_r10_frac"] * 100.0 for c in CONDITIONS]
    glob_all = [results["per_condition"][c]["global_balanced"]["cand_r10_frac"] * 100.0 for c in CONDITIONS]
    spec_hp = [results["per_condition"][c]["global_balanced"]["hp50_spec10_frac"] * 100.0 for c in CONDITIONS]
    glob_hp = [results["per_condition"][c]["global_balanced"]["hp50_cand10_frac"] * 100.0 for c in CONDITIONS]
    opt_hp = [results["per_condition"][c]["global_balanced"]["hp50_opt10_frac"] * 100.0 for c in CONDITIONS]

    ax.plot(x_pos, spec_all, "o-", color="#1f77b4", lw=2.0, label="Cond-Specific R=10 (All-band)")
    ax.plot(x_pos, glob_all, "s--", color="#4e9af1", lw=1.8, label="Global Balanced R=10 (All-band)")
    ax.plot(x_pos, opt_hp, "^:", color="#2ca02c", lw=1.6, label="Optimal >50 Hz R=10 (Upper bound)")
    ax.plot(x_pos, spec_hp, "o-", color="#d62728", lw=2.0, label="Cond-Specific R=10 (>50 Hz)")
    ax.plot(x_pos, glob_hp, "s--", color="#ff7f0e", lw=1.8, label="Global Balanced R=10 (>50 Hz)")
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel(r"Forcing Amplitude $a$ [$V_{\mathrm{pp}}$]")
    ax.set_ylabel("Captured Variance at Rank 10 [%]")
    ax.set_title("(a) Rank-10 Captured Variance: Condition-Specific vs. Global Shared Basis", fontweight="bold")
    ax.set_ylim(min(min(glob_hp), 92.0) - 1.5, 100.3)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower left")

    # (b) Rank-10 Loss (pp) comparing balanced, raw, hp50_balanced on >50 Hz & All-band
    ax = axes1[0, 1]
    w = 0.22
    drop_all_bal = [results["per_condition"][c]["global_balanced"]["allband_drop_pp"] for c in CONDITIONS]
    drop_all_raw = [results["per_condition"][c]["global_raw"]["allband_drop_pp"] for c in CONDITIONS]
    drop_hp_bal = [results["per_condition"][c]["global_balanced"]["hp50_drop_vs_spec_pp"] for c in CONDITIONS]
    drop_hp_raw = [results["per_condition"][c]["global_raw"]["hp50_drop_vs_spec_pp"] for c in CONDITIONS]
    ax.bar(x_pos - 1.5 * w, drop_all_bal, width=w, color="#1f77b4", label="Global Balanced (All-band loss)")
    ax.bar(x_pos - 0.5 * w, drop_all_raw, width=w, color="#aec7e8", label="Global Raw (All-band loss)")
    ax.bar(x_pos + 0.5 * w, drop_hp_bal, width=w, color="#d62728", label="Global Balanced (>50 Hz loss)")
    ax.bar(x_pos + 1.5 * w, drop_hp_raw, width=w, color="#ff9896", label="Global Raw (>50 Hz loss)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel(r"Forcing Amplitude $a$ [$V_{\mathrm{pp}}$]")
    ax.set_ylabel("Rank-10 Loss vs. Cond-Specific R=10 [pp]")
    ax.set_title("(b) Variance Penalty Using Single Global Basis Instead of Cond-Specific", fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left")

    # (c) Principal Angles vs Condition
    ax = axes1[1, 0]
    cmap_c = plt.cm.viridis(np.linspace(0.08, 0.92, len(CONDITIONS)))
    for i, c in enumerate(CONDITIONS):
        angles = results["per_condition"][c]["subspace_r10_vs_global_balanced"]["principal_angles_deg"]
        gsim = results["per_condition"][c]["subspace_r10_vs_global_balanced"]["grassmann_similarity"]
        ax.plot(np.arange(1, 11), angles, "o-", color=cmap_c[i], lw=1.7, ms=5,
                label=f"{COND_LABELS[c]} $V_{{pp}}$ (sim={gsim*100:.1f}%)")
    ax.set_xticks(np.arange(1, 11))
    ax.set_xlabel("Principal Angle Index $k$")
    ax.set_ylabel("Principal Angle $\\theta_k$ [deg]")
    ax.set_title("(c) R=10 Principal Angles: Global Balanced Basis vs. Each Condition", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, fontsize=7.5)

    # (d) R=1..20 >50 Hz curve for Global vs Spec (selected extreme/mid regimes)
    ax = axes1[1, 1]
    ranks = np.arange(1, 21)
    for c, col in [("0p07", "#1f77b4"), ("0p08", "#17becf"), ("0p15", "#2ca02c"), ("0p25", "#d62728")]:
        c_spec = np.array(results["per_condition"][c]["global_balanced"]["hp50_curve_spec_r1_20"]) * 100.0
        c_glob = np.array(results["per_condition"][c]["global_balanced"]["hp50_curve_cand_r1_20"]) * 100.0
        ax.plot(ranks, c_spec, "-", color=col, lw=1.8, label=f"{c} Spec")
        ax.plot(ranks, c_glob, "--", color=col, lw=1.8, label=f"{c} Global")
    ax.axvline(10, color="k", ls=":", lw=1.3, label="Rank R = 10")
    ax.set_xticks(np.arange(2, 21, 2))
    ax.set_xlabel("POD Truncation Rank $R$")
    ax.set_ylabel("Captured >50 Hz Capillary Variance [%]")
    ax.set_title("(d) Rank-Truncation Convergence in Capillary Band (>50 Hz)", fontweight="bold")
    ax.set_ylim(75, 100.2)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, fontsize=7.5)

    p1_png = OUT_DIR / "fig1_subspace_alignment_and_loss.png"
    fig1.savefig(p1_png, dpi=220)
    fig1.savefig(ARTIFACT_DIR / p1_png.name, dpi=220)
    plt.close(fig1)

    # --- Figure 2: Global Modes 1-10 Spatial Profiles & Pairwise Spectral Correlation Matrices ---
    fig2 = plt.figure(figsize=(14.5, 9.5), constrained_layout=True)
    gs2 = fig2.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.3])
    extent = [x[0], x[-1], y[0], y[-1]]
    ny, nx = len(y), len(x)

    # Mean & range of >50 Hz and total share across conditions for titles
    mean_all_shares = np.mean([
        (np.sum((u_bal[:, :10].T @ (conds_data[c]["modes_flat"] * conds_data[c]["singular"][None, :])) ** 2, axis=1)
         / conds_data[c]["pooled_energy"] * 100.0)
        for c in CONDITIONS
    ], axis=0)
    mean_hp_shares = np.mean([
        np.array(results["per_condition"][c]["global_balanced"]["hp50_per_mode_frac_10"]) * 100.0
        for c in CONDITIONS
    ], axis=0)

    fam_names = ["Piston m=0", "Tilt m=1", "Tilt m=1", "Curv m=0", "Saddle m=2", "Saddle m=2",
                 "Res 7", "Res 8", "Res 9", "Res 10"]
    for idx in range(10):
        ax = fig2.add_subplot(gs2[idx // 5, idx % 5])
        m2d = u_bal[:, idx].reshape(ny, nx)
        if idx == 0:
            ax.imshow(m2d, origin="lower", extent=extent, cmap="Blues")
        else:
            vmax = max(abs(m2d.min()), abs(m2d.max()))
            ax.imshow(m2d, origin="lower", extent=extent, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"G{idx+1}: {fam_names[idx]}\nAll {mean_all_shares[idx]:.1f}% | >50Hz {mean_hp_shares[idx]:.1f}%", fontsize=8.0)
        if idx // 5 == 1:
            ax.set_xlabel(r"$x$ [$\mu\mathrm{m}$]")
        else:
            ax.set_xticklabels([])
        if idx % 5 == 0:
            ax.set_ylabel(r"$y$ [$\mu\mathrm{m}$]")
        else:
            ax.set_yticklabels([])

    # Bottom row: spectral correlation matrices for 5 conditions
    show_corr_conds = ["0p07", "0p08", "0p15", "0p20", "0p25"]
    for col_i, c in enumerate(show_corr_conds):
        ax = fig2.add_subplot(gs2[2, col_i])
        cmat = np.array(psd_data[c]["spectral_corr_matrix"])
        im = ax.imshow(cmat, vmin=0.0, vmax=1.0, cmap="magma", origin="lower")
        ax.set_xticks(range(10), [f"{k+1}" for k in range(10)], fontsize=7)
        ax.set_yticks(range(10), [f"{k+1}" for k in range(10)], fontsize=7)
        ax.set_title(f"{c} Log-PSD Corr", fontsize=9.0, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Global POD Mode")
        ax.set_xlabel("Global POD Mode")
    cbar2 = fig2.colorbar(im, ax=fig2.get_axes()[-5:], fraction=0.015, pad=0.02)
    cbar2.set_label("Log-PSD Corr (60-1100 Hz)")

    p2_png = OUT_DIR / "fig2_global_pod_modes_and_correlations.png"
    fig2.savefig(p2_png, dpi=220)
    fig2.savefig(ARTIFACT_DIR / p2_png.name, dpi=220)
    plt.close(fig2)

    # --- Figure 3: Bessel Peak Alignment & Polarization Coherence Across All Forcing Levels ---
    fig3, axes3 = plt.subplots(4, 1, figsize=(13.5, 13.0), sharex=True, constrained_layout=True)
    c_palette = plt.cm.plasma(np.linspace(0.05, 0.88, len(CONDITIONS)))

    # Row 0: m=0 (G1)
    # Row 1: m=1 (0.5*(G2+G3))
    # Row 2: m=2 (0.5*(G5+G6))
    # Row 3: Cross-spectral coherence |Coh_23|^2 and |Coh_56|^2
    fam_plot_specs = [
        (0, "p_m0", f0_th, r"(a) Global M1 ($m=0$ Piston) Median PSDs vs. Bessel $J'_0=0$"),
        (1, "p_m1", f1_th, r"(b) Global M2--M3 ($m=1$ Dipole Tilts) Median PSDs vs. Bessel $J'_1=0$"),
        (2, "p_m2", f2_th, r"(c) Global M5--M6 ($m=2$ Quadrupole Saddles) Median PSDs vs. Bessel $J'_2=0$"),
    ]
    freqs = psd_data[CONDITIONS[0]]["freqs"]
    fmask = (freqs >= 50.0) & (freqs <= 1050.0)

    for row_i, key, th_roots, title in fam_plot_specs:
        ax = axes3[row_i]
        for ci, c in enumerate(CONDITIONS):
            ax.semilogy(freqs[fmask], psd_data[c][key][fmask], color=c_palette[ci], lw=1.25, label=f"{c}")
        for fi, fv in enumerate(th_roots):
            if 50.0 <= fv <= 1050.0:
                ax.axvline(fv, color="k", ls="--", alpha=0.38, lw=0.95,
                           label="Bessel roots (R=4.7625 mm, D=9.525 mm)" if fi == 1 else None)
        ax.set_ylabel(r"PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]")
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(50, 1050)
        ax.grid(True, which="both", alpha=0.22)
        if row_i == 0:
            ax.legend(loc="upper right", ncol=4, fontsize=7.8)

    axc = axes3[3]
    for ci, c in enumerate(CONDITIONS):
        axc.plot(freqs[fmask], psd_data[c]["coh23"][fmask], color=c_palette[ci], lw=1.1, label=f"{c} |Coh23|^2")
        axc.plot(freqs[fmask], psd_data[c]["coh56"][fmask], color=c_palette[ci], ls=":", lw=1.0, alpha=0.75)
    for fv in f1_th:
        if 50.0 <= fv <= 1050.0:
            axc.axvline(fv, color="green", ls="--", alpha=0.22, lw=0.8)
    for fv in f2_th:
        if 50.0 <= fv <= 1050.0:
            axc.axvline(fv, color="purple", ls=":", alpha=0.22, lw=0.8)
    axc.set_ylim(-0.02, 0.55)
    axc.set_xlabel("Frequency [Hz]")
    axc.set_ylabel(r"Coherence $|\mathrm{Coh}_{ij}|^2$")
    axc.set_title(r"(d) Degenerate-Pair Ensemble Coherence: $|\mathrm{Coh}_{23}|^2$ (solid, $m=1$) and $|\mathrm{Coh}_{56}|^2$ (dotted, $m=2$)", fontweight="bold")
    axc.grid(True, alpha=0.25)
    axc.legend(loc="upper right", ncol=4, fontsize=7.8)

    p3_png = OUT_DIR / "fig3_bessel_peaks_and_coherence_across_forcing.png"
    fig3.savefig(p3_png, dpi=220)
    fig3.savefig(ARTIFACT_DIR / p3_png.name, dpi=220)
    plt.close(fig3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cond_cache_dir = OUT_DIR / "cond_bases"
    cond_cache_dir.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Load / Compute Condition-Specific r=200 Shared POD Bases ===", flush=True)
    conds_data: dict[str, dict[str, Any]] = {}
    for c in CONDITIONS:
        h5_path = ensure_condition_basis(c, cond_cache_dir)
        d = load_shared_basis(h5_path)
        conds_data[c] = d
        print(f"  {c:4s}: r10={np.sum(d['singular'][:10]**2)/d['pooled_energy']*100:.3f}%, "
              f"pooled_E={d['pooled_energy']:.3e} (ratio vs 0p07: {d['pooled_energy']/conds_data['0p07']['pooled_energy']:.2f}x)",
              flush=True)

    ref_c = "0p10"
    n_space = conds_data[ref_c]["modes_flat"].shape[0]
    x = conds_data[ref_c]["x"]
    y = conds_data[ref_c]["y"]

    print("\n=== Step 2: Compute Global Cross-Condition Shared Bases (0p07..0p25) ===", flush=True)
    blocks_bal = []
    blocks_raw = []
    for c in CONDITIONS:
        uc = conds_data[c]["modes_flat"]
        sc = conds_data[c]["singular"]
        weighted = uc * sc[None, :]
        blocks_raw.append(weighted)
        blocks_bal.append(weighted / np.sqrt(conds_data[c]["pooled_energy"]))

    mat_bal = np.hstack(blocks_bal)  # (40000, 1400)
    u_bal, s_bal, _ = svd(mat_bal, full_matrices=False, check_finite=False)
    u_bal = align_global_signs(u_bal[:, :IN_RANK], conds_data[ref_c]["modes_flat"][:, :IN_RANK])
    s_bal = s_bal[:IN_RANK].copy()
    del mat_bal, blocks_bal

    mat_raw = np.hstack(blocks_raw)
    u_raw, s_raw, _ = svd(mat_raw, full_matrices=False, check_finite=False)
    u_raw = align_global_signs(u_raw[:, :IN_RANK], conds_data[ref_c]["modes_flat"][:, :IN_RANK])
    s_raw = s_raw[:IN_RANK].copy()
    del mat_raw, blocks_raw

    print("  Global balanced singular value energy shares (R=1..10) [%]:",
          np.round(s_bal[:10] ** 2 / np.sum(s_bal ** 2) * 100.0, 2), flush=True)
    u_unrot = u_bal.copy()
    raw_info = extract_family_indices(u_unrot[:, :10], x, y)
    # G4 (idx 3) and G5 (idx 4) share near-degenerate energy (1.64% vs 1.53%) and mix slightly under SVD.
    # An exact 2x2 orthogonal Givens rotation inside span{G4, G5} isolates pure m=0 curvature vs m=2 saddle
    # with zero subspace loss across R>=5.
    u_bal, purify_angle_deg = purify_curv_saddle_pair(u_unrot, x, y, idx_a=3, idx_b=4)
    fam_info = extract_family_indices(u_bal[:, :10], x, y)
    fam_scores = fam_info["scores"]
    m0_idx = fam_info["m0_piston"]
    m0_curv_idx = fam_info["m0_curv"]
    m1_pair = fam_info["m1_pair"]
    m2_pair = fam_info["m2_pair"]
    print(f"  Applied exact 2D (G4, G5) symmetry purification (angle={purify_angle_deg:.2f} deg):", flush=True)
    print(f"  Identified global families: m0_piston=G{m0_idx+1}, m0_curv=G{m0_curv_idx+1}, "
          f"m1_tilts=G{[i+1 for i in m1_pair]}, m2_saddles=G{[i+1 for i in m2_pair]}", flush=True)
    for k in range(10):
        sc = fam_scores[f"M{k+1}"]
        print(f"    G{k+1:2d}: piston={sc['m0_piston']:.3f}, curv={sc['m0_curv']:.3f}, m1={sc['m1_tilt_subspace']:.3f}, m2={sc['m2_saddle_subspace']:.3f}", flush=True)

    print("\n=== Step 3: Exact >50 Hz Covariances & Welch PSD / Coherence Across All 112 Recordings ===", flush=True)
    sos_50 = butter(4, 50.0, btype="highpass", fs=FS_DEFAULT, output="sos")
    edge = max(int(np.ceil(0.1 * FS_DEFAULT)), settling_samples(sos_50, FS_DEFAULT))
    nperseg = 16384
    noverlap = nperseg // 2

    cov_cache_path = OUT_DIR / "cov_hp50_per_condition.npz"
    cached_covs = dict(np.load(cov_cache_path)) if cov_cache_path.is_file() else {}
    cov_hp50_dict: dict[str, np.ndarray] = {}
    psd_data: dict[str, dict[str, Any]] = {}

    for c in CONDITIONS:
        d = conds_data[c]
        u_c = d["modes_flat"]
        t_c10 = u_bal[:, :RANK].T @ u_c
        cov_key = f"cov_{c}"
        have_cov = cov_key in cached_covs
        cov_c_hp = np.asarray(cached_covs[cov_key], dtype=np.float64) if have_cov else np.zeros((IN_RANK, IN_RANK), dtype=np.float64)
        rep_psds = []
        s22_list, s33_list, s23_list = [], [], []
        s55_list, s66_list, s56_list = [], [], []

        rep_names = list(d["projections"].keys())
        n_reps = len(rep_names)
        for rep_name in rep_names:
            proj_cr = d["projections"][rep_name]  # (200, 200)
            src_path = d["sources"][rep_name]
            with h5py.File(src_path, "r") as f:
                local_c = np.asarray(f["reduced/coefficients"], dtype=np.float64)

            if not have_cov:
                hp_local = sosfiltfilt(sos_50, local_c, axis=0, padlen=edge)[edge:-edge]
                cov_local = (hp_local.T @ hp_local) / len(hp_local)
                cov_c_hp += (proj_cr @ cov_local @ proj_cr.T) / n_reps

            # Project full trajectory onto global R=10 modes (zero 50 Hz rolloff distortion in Welch PSD)
            m_rep10 = t_c10 @ proj_cr  # (10, 200)
            c_glob10 = local_c @ m_rep10.T  # (100001, 10)
            freqs, psd_rep = welch(c_glob10, fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap, axis=0)
            rep_psds.append(psd_rep)

            _, p22 = welch(c_glob10[:, m1_pair[0]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            _, p33 = welch(c_glob10[:, m1_pair[1]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            _, p23 = csd(c_glob10[:, m1_pair[0]], c_glob10[:, m1_pair[1]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            s22_list.append(p22); s33_list.append(p33); s23_list.append(p23)

            _, p55 = welch(c_glob10[:, m2_pair[0]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            _, p66 = welch(c_glob10[:, m2_pair[1]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            _, p56 = csd(c_glob10[:, m2_pair[0]], c_glob10[:, m2_pair[1]], fs=FS_DEFAULT, nperseg=nperseg, noverlap=noverlap)
            s55_list.append(p55); s66_list.append(p66); s56_list.append(p56)

        cov_c_hp = 0.5 * (cov_c_hp + cov_c_hp.T)
        cov_hp50_dict[c] = cov_c_hp

        rep_psds_arr = np.stack(rep_psds, axis=0)  # (16, n_f, 10)
        med_psd = np.median(rep_psds_arr, axis=0)  # (n_f, 10)
        coh23 = np.abs(np.mean(s23_list, axis=0)) ** 2 / np.maximum(np.mean(s22_list, axis=0) * np.mean(s33_list, axis=0), 1e-30)
        coh56 = np.abs(np.mean(s56_list, axis=0)) ** 2 / np.maximum(np.mean(s55_list, axis=0) * np.mean(s66_list, axis=0), 1e-30)

        fcorr = (freqs >= 60.0) & (freqs <= 1100.0)
        corr_mat = np.corrcoef(np.log10(np.maximum(med_psd[fcorr, :], 1e-30)), rowvar=False)

        psd_data[c] = dict(
            freqs=freqs,
            med_psd=med_psd,
            p_m0=med_psd[:, m0_idx],
            p_m1=0.5 * (med_psd[:, m1_pair[0]] + med_psd[:, m1_pair[1]]),
            p_m2=0.5 * (med_psd[:, m2_pair[0]] + med_psd[:, m2_pair[1]]),
            coh23=coh23,
            coh56=coh56,
            spectral_corr_matrix=corr_mat.tolist(),
        )
        print(f"  {c:4s}: >50 Hz trace={np.trace(cov_c_hp):.3e}, tail(150..200)={np.sum(np.diag(cov_c_hp)[150:])/np.trace(cov_c_hp)*100:.3f}%",
              flush=True)

    # Also build global >50 Hz balanced cross-condition POD basis from normalized spatial covariances
    hp50_blocks = []
    for c in CONDITIONS:
        uc = conds_data[c]["modes_flat"]
        ev, evec = np.linalg.eigh(cov_hp50_dict[c])
        ev = np.maximum(ev, 0.0)
        spatial_factor = (uc @ evec) * np.sqrt(ev / np.trace(cov_hp50_dict[c]))[None, :]
        hp50_blocks.append(spatial_factor)
    mat_hp50 = np.hstack(hp50_blocks)
    u_hp50, s_hp50, _ = svd(mat_hp50, full_matrices=False, check_finite=False)
    u_hp50 = align_global_signs(u_hp50[:, :IN_RANK], u_bal[:, :IN_RANK])
    s_hp50 = s_hp50[:IN_RANK].copy()
    del mat_hp50, hp50_blocks

    # Save global HDF5 and hp50 covariances
    save_global_hdf5(
        OUT_DIR / "global_shared_pod_balanced_r200.h5",
        conds_data[ref_c]["path"],
        u_bal, s_bal, u_unrot, u_raw, s_raw, u_hp50, s_hp50, purify_angle_deg,
    )
    if not cov_cache_path.is_file():
        np.savez_compressed(cov_cache_path, **{f"cov_{c}": cov_hp50_dict[c] for c in CONDITIONS})

    print("\n=== Step 4: Rank-10 Variance Loss, Subspace Alignment & Bessel Peak Re-Assessment ===", flush=True)
    f0_th = bessel_dispersion(jn_zeros(1, 15))
    f1_th = bessel_dispersion(jnp_zeros(1, 15))
    f2_th = bessel_dispersion(jnp_zeros(2, 15))

    summary: dict[str, Any] = {
        "conditions": CONDITIONS,
        "radius_m": R_BESSEL_M,
        "fs": FS_DEFAULT,
        "nperseg": nperseg,
        "df_hz": float(freqs[1] - freqs[0]),
        "curv_saddle_purification_angle_deg": purify_angle_deg,
        "global_balanced_mode_family_scores_unrot": raw_info["scores"],
        "global_balanced_mode_family_scores": fam_scores,
        "global_bal_vs_hp50_r10_alignment": compute_subspace_metrics(u_bal[:, :10], u_hp50[:, :10]),
        "global_bal_vs_raw_r10_alignment": compute_subspace_metrics(u_bal[:, :10], u_raw[:, :10]),
        "per_condition": {},
    }

    bessel_summary: dict[str, Any] = {}
    csv_rows = []

    for c in CONDITIONS:
        uc = conds_data[c]["modes_flat"]
        ev_bal = eval_basis_on_condition(u_bal, conds_data[c], cov_hp50_dict[c])
        ev_raw = eval_basis_on_condition(u_raw, conds_data[c], cov_hp50_dict[c])
        ev_hp = eval_basis_on_condition(u_hp50, conds_data[c], cov_hp50_dict[c])
        align_10 = compute_subspace_metrics(u_bal[:, :10], uc[:, :10])
        align_6 = compute_subspace_metrics(u_bal[:, :6], uc[:, :6])
        c_fam = extract_family_indices(uc[:, :10], x, y)
        align_m0 = compute_subspace_metrics(u_bal[:, [m0_idx, m0_curv_idx]], uc[:, [c_fam["m0_piston"], c_fam["m0_curv"]]])
        align_m1 = compute_subspace_metrics(u_bal[:, m1_pair], uc[:, c_fam["m1_pair"]])
        align_m2 = compute_subspace_metrics(u_bal[:, m2_pair], uc[:, c_fam["m2_pair"]])

        summary["per_condition"][c] = dict(
            global_balanced=ev_bal,
            global_raw=ev_raw,
            global_hp50_balanced=ev_hp,
            subspace_r10_vs_global_balanced=align_10,
            subspace_r6_vs_global_balanced=align_6,
            cond_specific_family_indices=dict(
                m0=[c_fam["m0_piston"] + 1, c_fam["m0_curv"] + 1],
                m1=[i + 1 for i in c_fam["m1_pair"]],
                m2=[i + 1 for i in c_fam["m2_pair"]],
            ),
            family_subspace_similarity=dict(
                m0_true=align_m0["grassmann_similarity"],
                m1_true=align_m1["grassmann_similarity"],
                m2_true=align_m2["grassmann_similarity"],
            ),
        )

        # Bessel peak & coherence analysis under global balanced basis
        pm0 = match_bessel_peaks(freqs, psd_data[c]["p_m0"], f0_th)
        pm1 = match_bessel_peaks(freqs, psd_data[c]["p_m1"], f1_th)
        pm2 = match_bessel_peaks(freqs, psd_data[c]["p_m2"], f2_th)

        f1_peaks = f1_th[(f1_th >= 50) & (f1_th <= 1050)]
        f2_peaks = f2_th[(f2_th >= 50) & (f2_th <= 1050)]
        coh23_at_peaks = [float(psd_data[c]["coh23"][int(np.argmin(np.abs(freqs - fp)))]) for fp in f1_peaks]
        coh56_at_peaks = [float(psd_data[c]["coh56"][int(np.argmin(np.abs(freqs - fp)))]) for fp in f2_peaks]

        bessel_summary[c] = dict(
            m0_peaks=pm0,
            m1_peaks=pm1,
            m2_peaks=pm2,
            coh23_peak_min=float(np.min(coh23_at_peaks)),
            coh23_peak_median=float(np.median(coh23_at_peaks)),
            coh23_peak_max=float(np.max(coh23_at_peaks)),
            coh56_peak_min=float(np.min(coh56_at_peaks)),
            coh56_peak_median=float(np.median(coh56_at_peaks)),
            coh56_peak_max=float(np.max(coh56_at_peaks)),
            spectral_corr_matrix=psd_data[c]["spectral_corr_matrix"],
        )

        csv_rows.append(dict(
            condition=c,
            spec_allband_r10_pct=f"{ev_bal['spec_r10_frac']*100:.3f}",
            glob_bal_allband_r10_pct=f"{ev_bal['cand_r10_frac']*100:.3f}",
            allband_loss_pp=f"{ev_bal['allband_drop_pp']:.3f}",
            glob_raw_allband_loss_pp=f"{ev_raw['allband_drop_pp']:.3f}",
            spec_hp50_r10_pct=f"{ev_bal['hp50_spec10_frac']*100:.3f}",
            glob_bal_hp50_r10_pct=f"{ev_bal['hp50_cand10_frac']*100:.3f}",
            hp50_loss_vs_spec_pp=f"{ev_bal['hp50_drop_vs_spec_pp']:.3f}",
            hp50_bal_basis_hp50_loss_vs_spec_pp=f"{ev_hp['hp50_drop_vs_spec_pp']:.3f}",
            opt_hp50_r10_pct=f"{ev_bal['hp50_opt10_frac']*100:.3f}",
            grassmann_r10_pct=f"{align_10['grassmann_similarity']*100:.2f}",
            grassmann_r6_pct=f"{align_6['grassmann_similarity']*100:.2f}",
            mean_angle_deg=f"{align_10['mean_angle_deg']:.2f}",
            max_angle_deg=f"{align_10['max_angle_deg']:.2f}",
            m0_median_err_hz=pm0["median_abs_err_hz"],
            m1_median_err_hz=pm1["median_abs_err_hz"],
            m2_median_err_hz=pm2["median_abs_err_hz"],
            coh23_med=f"{np.median(coh23_at_peaks):.3f}",
            coh56_med=f"{np.median(coh56_at_peaks):.3f}",
            fam_m0_sim_pct=f"{align_m0['grassmann_similarity']*100:.2f}",
            fam_m1_sim_pct=f"{align_m1['grassmann_similarity']*100:.2f}",
            fam_m2_sim_pct=f"{align_m2['grassmann_similarity']*100:.2f}",
            cond_curv_idx=int(c_fam["m0_curv"] + 1),
        ))

        print(
            f"  {c:4s} | All loss=-{ev_bal['allband_drop_pp']:.3f}pp | "
            f">50Hz loss=-{ev_bal['hp50_drop_vs_spec_pp']:.3f}pp | "
            f"Grass10={align_10['grassmann_similarity']*100:5.2f}% (R6={align_6['grassmann_similarity']*100:5.2f}%) | "
            f"Fam=({align_m0['grassmann_similarity']*100:.1f},{align_m1['grassmann_similarity']*100:.1f},{align_m2['grassmann_similarity']*100:.1f})% "
            f"[cond curv=M{c_fam['m0_curv']+1}]",
            flush=True,
        )

    (OUT_DIR / "rank10_comparison_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "bessel_families_summary.json").write_text(json.dumps(bessel_summary, indent=2) + "\n")
    with (OUT_DIR / "rank10_comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== Step 5: Generate Diagnostic Figures ===", flush=True)
    make_figures(conds_data, u_bal, x, y, summary, psd_data, f0_th, f1_th, f2_th)
    print(f"Done! Artifacts saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
