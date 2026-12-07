#!/usr/bin/env python3
"""Bessel-Family and POD-Aware Coupling Analysis across all 7 clean forcing conditions.

Revisits the earlier coupling diagnostics using:
1. Theoretical Bessel overlap matrix P_{ij} = <G_i, psi_j|_W>_W and 10x10 cross-coordinate
   linear coherence (including G1 <-> G4 shared m=0 projection and G4/G5 isolation).
2. Azimuthal selection-rule cross-bicoherence (m3 = |m1 +/- m2|) in aligned harmonic and
   complex helical coordinates across discrete Bessel triads and peak-continuum slices.
3. 3-family Bessel bandpass envelope coupling (m=0, 1, 2), doublet polarization envelopes,
   G1 <-> G4 envelopes, near-degenerate m=0 <-> m=2 pairs, and fast vs. slow timescales.
4. Oscillator-remainder (o <-> r) coupling audited against exact doubly complementary
   quadrature-filter (H_R, H_O) phase-randomized surrogates.
5. Side-by-side audit of observed data vs. autonomous decoupled PureNeuralSDE hybrid rollouts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/bessel-pod-coupling-mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, decimate, hilbert, lfilter, sosfiltfilt
from scipy.special import jn_zeros, jnp_zeros

ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = ROOT / "runs/adaptive/cross_condition_pure_sde_simplified"
OUT_DIR = ROOT / "runs/diagnostics/bessel_pod_coupling_analysis"

for p in (ROOT, EXP_ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bessel_pod_coupling_lib import (
    R_BESSEL_M,
    apply_aligned_frame,
    apply_quadrature_split,
    bessel_dispersion_hz,
    build_aligned_frame_transform,
    compute_bessel_pod_overlap,
    compute_cross_bicoherence_triples,
    ensemble_coherence_matrix,
    enumerate_bessel_triads,
    extract_bessel_band_envelopes,
    extract_remainder_band_envelopes,
    lag_cross_correlation,
    pairwise_corr_with_aggregate_null,
    phase_randomize_independent,
    segment_fft,
    split_envelope_timescales,
)
from modelling.data_preparation.frequency_components import FrequencyComponentData
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.neural_sde.multi_condition_data import MultiConditionRemainderDataset
from run_pure_sde_simplified_pipeline import PureNeuralSDE
from simplified_bank_interpolator import parse_forcing_amplitude

CONDITIONS = ["0p07", "0p08", "0p10", "0p15", "0p18", "0p20", "0p25"]
FORCINGS = [float(c.replace("p", ".")) for c in CONDITIONS]
N_ROLLOUTS = 12
ROLLOUT_LEN = 49152
EVAL_START = 32


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def savefig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def load_global_pod_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the shared purified Global POD rank-10 spatial modes and grid [m]."""
    path = ROOT / "runs/experiments/bessel_3family_global_r47625/global_basis_adapters/0p10_global_shared_pod_r200.h5"
    with h5py.File(path, "r") as f:
        modes = np.asarray(f["pod/modes"][:10], dtype=np.float64)
        x = np.asarray(f["grid/x"][:], dtype=np.float64) * 1e-6
        y = np.asarray(f["grid/y"][:], dtype=np.float64) * 1e-6
    return modes, x, y


def load_condition_recordings(cond: str, kinds: tuple[str, ...] = ("full",)) -> tuple[dict[str, list[np.ndarray]], dict[str, Any]]:
    """Load all 16 repetition arrays (sorted rep1..rep16) for a condition."""
    data_dir = EXP_ROOT / cond / "remainder_data/data"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    keys = sorted(
        manifest["records"].keys(),
        key=lambda k: int(re.search(r"rep(\d+)$", k).group(1)),
    )
    out = {kind: [] for kind in kinds}
    for k in keys:
        for kind in kinds:
            p = data_dir / manifest["records"][k]["files"][kind]["path"]
            out[kind].append(np.load(p).astype(np.float64))
    return out, manifest


def load_bessel_band_specs(cond: str) -> list[dict[str, Any]]:
    """Build clean, symmetric 3-family band catalog (+ matching G4 probe bands for m=0)."""
    bank_dir = EXP_ROOT / cond / "oscillators_analytical"
    _, models = load_bank(bank_dir)

    # First 15: m=0 on G1 (n=2..16). Next 28: m=1 alternating G2, G3 (n=3..16). Next 30: m=2 alternating G5, G6 (n=2..16).
    specs: list[dict[str, Any]] = []

    # Enforce identical symmetric passbands on polarization pairs and >= 50 Hz highpass floor
    def _clean_edges(raw_edges: np.ndarray) -> tuple[float, float]:
        return (max(50.0, float(raw_edges[0])), float(raw_edges[1]))

    # m=0 on G1 (idx 0..14)
    for k in range(15):
        m = models[k]
        edges = _clean_edges(m["edges_hz"])
        specs.append({
            "band_id": len(specs),
            "family": "m0_G1",
            "m": 0,
            "n_label": k + 2,
            "pol": "c",
            "coord_idx": 0,
            "frequency_hz": float(m["frequency_hz"]),
            "edges_hz": edges,
            "filter_order": int(m["filter_order"]),
        })

    # m=0 mirrored on G4 (for G1 <-> G4 shared-mode testing)
    for k in range(15):
        m = models[k]
        edges = _clean_edges(m["edges_hz"])
        specs.append({
            "band_id": len(specs),
            "family": "m0_G4",
            "m": 0,
            "n_label": k + 2,
            "pol": "curv",
            "coord_idx": 3,
            "frequency_hz": float(m["frequency_hz"]),
            "edges_hz": edges,
            "filter_order": int(m["filter_order"]),
        })

    # m=1 on G2 & G3 (indices 15..42, pairs (15,16), (17,18), ...)
    for pair_idx in range(14):
        m_a = models[15 + 2 * pair_idx]
        m_b = models[15 + 2 * pair_idx + 1]
        # Use symmetric lower bound from m_b (74.19 Hz for pair 0) >= 50 Hz
        edges = (max(50.0, float(m_b["edges_hz"][0])), float(m_b["edges_hz"][1]))
        order = int(m_b["filter_order"])
        for pol, c_idx in [("G2", 1), ("G3", 2)]:
            specs.append({
                "band_id": len(specs),
                "family": f"m1_{pol}",
                "m": 1,
                "n_label": pair_idx + 3,
                "pol": pol,
                "coord_idx": c_idx,
                "frequency_hz": float(m_a["frequency_hz"]),
                "edges_hz": edges,
                "filter_order": order,
            })

    # m=2 on G5 & G6 (indices 43..72, pairs (43,44), ...)
    for pair_idx in range(15):
        m_a = models[43 + 2 * pair_idx]
        m_b = models[43 + 2 * pair_idx + 1]
        edges = (max(50.0, float(m_b["edges_hz"][0])), float(m_b["edges_hz"][1]))
        order = int(m_b["filter_order"])
        for pol, c_idx in [("G5", 4), ("G6", 5)]:
            specs.append({
                "band_id": len(specs),
                "family": f"m2_{pol}",
                "m": 2,
                "n_label": pair_idx + 2,
                "pol": pol,
                "coord_idx": c_idx,
                "frequency_hz": float(m_a["frequency_hz"]),
                "edges_hz": edges,
                "filter_order": order,
            })

    return specs


def build_bessel_triad_mode_list() -> list[dict[str, Any]]:
    """Mode list (m=0..3) in [50, 1550] Hz for selection-rule triad enumeration."""
    modes: list[dict[str, Any]] = []
    # m=0: n=2..16 (positive roots of J1, index 1..15)
    r0 = jn_zeros(1, 18)[1:16]
    f0 = bessel_dispersion_hz(r0)
    for idx, (rt, fz) in enumerate(zip(r0, f0), start=2):
        modes.append({"m": 0, "n_label": idx, "k_rad_per_m": float(rt / R_BESSEL_M), "frequency_hz": float(fz)})

    # m=1: n=2..16 (include n=2 ~52.6 Hz as well as n=3..16 in bank)
    r1 = jnp_zeros(1, 18)[1:16]
    f1 = bessel_dispersion_hz(r1)
    for idx, (rt, fz) in enumerate(zip(r1, f1), start=2):
        modes.append({"m": 1, "n_label": idx, "k_rad_per_m": float(rt / R_BESSEL_M), "frequency_hz": float(fz)})

    # m=2: n=2..16
    r2 = jnp_zeros(2, 18)[1:16]
    f2 = bessel_dispersion_hz(r2)
    for idx, (rt, fz) in enumerate(zip(r2, f2), start=2):
        modes.append({"m": 2, "n_label": idx, "k_rad_per_m": float(rt / R_BESSEL_M), "frequency_hz": float(fz)})

    # m=3: n=1..14 inside [50, 1550] Hz
    r3 = jnp_zeros(3, 18)
    f3 = bessel_dispersion_hz(r3)
    for idx, (rt, fz) in enumerate(zip(r3, f3), start=1):
        if 50.0 <= fz <= 1550.0:
            modes.append({"m": 3, "n_label": idx, "k_rad_per_m": float(rt / R_BESSEL_M), "frequency_hz": float(fz)})

    return modes


# =============================================================================
# STAGE 1: Linear POD Projection Matrix P_{ij} & Cross-Coordinate Coherence
# =============================================================================

def run_stage1_linear_coherence(modes_3d: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, cache_dir: Path) -> dict[str, Any]:
    cache_path = cache_dir / "stage1_linear_coherence.npz"
    summary_path = cache_dir / "stage1_summary.json"
    if cache_path.exists() and summary_path.exists():
        print("[Stage 1] Loading cached linear projection & coherence...", flush=True)
        return {
            "summary": json.loads(summary_path.read_text()),
            "npz": dict(np.load(cache_path, allow_pickle=True)),
        }

    print("\n=== Stage 1: Linear POD Projection P_{ij} & 10x10 Cross-Coordinate Coherence ===", flush=True)
    ov_centered = compute_bessel_pod_overlap(modes_3d, x_m, y_m, max_m=3, n_radial=16, center_offset_m=(0.0, 0.0))
    ov_offset20 = compute_bessel_pod_overlap(modes_3d, x_m, y_m, max_m=2, n_radial=16, center_offset_m=(20e-6, 0.0))

    # Extract peak frequencies per family
    specs_ref = load_bessel_band_specs("0p10")
    f_m0 = np.array([s["frequency_hz"] for s in specs_ref if s["family"] == "m0_G1"])
    f_m1 = np.array([s["frequency_hz"] for s in specs_ref if s["family"] == "m1_G2"])
    f_m2 = np.array([s["frequency_hz"] for s in specs_ref if s["family"] == "m2_G5"])

    cond_rows = []
    g14_profiles = {}
    coh_mats_50_1500 = {}
    coh_mats_1500_5k = {}
    g14_peaks_all = {}
    f_axis = None

    for cond in CONDITIONS:
        t0 = time.perf_counter()
        recs, manifest = load_condition_recordings(cond, kinds=("full",))
        fs = float(manifest["fs"])
        freqs, specs = segment_fft(recs["full"], fs, nperseg=16384, noverlap=8192, complex_full=False)
        f_axis = freqs
        # Nearest FFT bins for m=0, m=1, m=2 peaks
        b_m0 = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_m0])
        b_m1 = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_m1])
        b_m2 = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_m2])
        b_eval = np.unique(np.concatenate([b_m0, b_m1, b_m2]))
        coh_res = ensemble_coherence_matrix(
            specs, n_surrogates=400, seed=20261130 + CONDITIONS.index(cond), surrogate_freq_indices=b_eval
        )
        coh_ens = coh_res["coh_ens"]
        phase = coh_res["cross_phase_rad"]
        surr_p95 = coh_res["surr_p95"]

        # G1 <-> G4 at m=0 peaks
        g14_coh = coh_ens[b_m0, 0, 3]
        g14_cos = np.cos(phase[b_m0, 0, 3])
        g14_null = surr_p95[b_m0, 0, 3]
        g14_rep = coh_res["coh_rep_mean"][b_m0, 0, 3]

        # Also evaluate G1 <-> G4 coherence at off-peak valleys (midpoints between m=0 peaks)
        f_valleys = 0.5 * (f_m0[:-1] + f_m0[1:])
        b_val = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_valleys])
        g14_val_coh = coh_ens[b_val, 0, 3]

        # Doublet polarizations
        c23 = coh_ens[b_m1, 1, 2]
        c56 = coh_ens[b_m2, 4, 5]

        # Cross-family leakage at peaks
        # (G1,G4) vs (G5,G6) at m=0 and m=2 peaks
        b_02 = np.concatenate([b_m0, b_m2])
        c_0_vs_2 = coh_ens[np.ix_(b_02, [0, 3], [4, 5])]
        # (G1,G4) vs (G2,G3) at m=0 and m=1 peaks
        b_01 = np.concatenate([b_m0, b_m1])
        c_0_vs_1 = coh_ens[np.ix_(b_01, [0, 3], [1, 2])]
        # (G2,G3) vs (G7..G10) at m=1 peaks
        c_1_vs_7_10 = coh_ens[np.ix_(b_m1, [1, 2], [6, 7, 8, 9])]
        # (G1,G4) vs (G7..G10) at m=0 peaks
        c_0_vs_7_10 = coh_ens[np.ix_(b_m0, [0, 3], [6, 7, 8, 9])]

        # Broadband summary coherence matrices
        m_low = (freqs >= 50.0) & (freqs <= 1500.0)
        m_mid = (freqs >= 1500.0) & (freqs <= 5000.0)
        coh_mats_50_1500[cond] = np.mean(coh_ens[m_low], axis=0)
        coh_mats_1500_5k[cond] = np.mean(coh_ens[m_mid], axis=0)

        g14_profiles[cond] = coh_ens[(freqs >= 40.0) & (freqs <= 1600.0), 0, 3]
        g14_peaks_all[cond] = {
            "f_m0": f_m0.tolist(),
            "coh_ens": g14_coh.tolist(),
            "cos_phase": g14_cos.tolist(),
            "surr_p95": g14_null.tolist(),
            "coh_rep_mean": g14_rep.tolist(),
        }

        row = {
            "condition": cond,
            "forcing_Vpp": parse_forcing_amplitude(cond),
            "g14_m0_med_coh": float(np.median(g14_coh)),
            "g14_m0_max_coh": float(np.max(g14_coh)),
            "g14_m0_lt600_mean_coh": float(np.mean(g14_coh[f_m0 < 600.0])),
            "g14_m0_ge600_mean_coh": float(np.mean(g14_coh[f_m0 >= 600.0])),
            "g14_m0_valleys_med_coh": float(np.median(g14_val_coh)),
            "g14_m0_med_cos_phase": float(np.median(g14_cos)),
            "g14_m0_frac_above_p95": float(np.mean(g14_coh > g14_null)),
            "g14_surr_p95_med": float(np.median(g14_null)),
            "g23_m1_med_coh": float(np.median(c23)),
            "g23_m1_max_coh": float(np.max(c23)),
            "g56_m2_med_coh": float(np.median(c56)),
            "g56_m2_max_coh": float(np.max(c56)),
            "m0_vs_m2_med_coh": float(np.median(c_0_vs_2)),
            "m0_vs_m2_max_coh": float(np.max(c_0_vs_2)),
            "m0_vs_m1_med_coh": float(np.median(c_0_vs_1)),
            "m0_vs_m1_max_coh": float(np.max(c_0_vs_1)),
            "m1_vs_G7_10_med_coh": float(np.median(c_1_vs_7_10)),
            "m1_vs_G7_10_max_coh": float(np.max(c_1_vs_7_10)),
            "m0_vs_G7_10_max_coh": float(np.max(c_0_vs_7_10)),
        }
        cond_rows.append(row)
        print(
            f"  [{cond}] G1<->G4 @ m=0 peaks: med={row['g14_m0_med_coh']:.3f} "
            f"(>=600Hz={row['g14_m0_ge600_mean_coh']:.3f}, cos(dphi)={row['g14_m0_med_cos_phase']:+.3f}, "
            f"p95={row['g14_surr_p95_med']:.3f}) | m0-m2 max={row['m0_vs_m2_max_coh']:.3f} | "
            f"m1-G7..10 max={row['m1_vs_G7_10_max_coh']:.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    # Extract concise P_window stats for m=0..3
    cat = ov_centered["catalog"]
    p_win = ov_centered["P_window"]
    p_disk = ov_centered["P_disk"]
    m0_entries = []
    for col_i, item in enumerate(cat):
        if item["m"] == 0 and item["positive_root_index"] >= 2:
            m0_entries.append({
                "n": item["positive_root_index"],
                "freq_hz": item["frequency_hz"],
                "P_win_G1": float(p_win[0, col_i]),
                "P_win_G4": float(p_win[3, col_i]),
                "G4_share_of_m0": float(p_win[3, col_i] ** 2 / max(p_win[0, col_i] ** 2 + p_win[3, col_i] ** 2, 1e-12)),
                "P_disk_G1": float(p_disk[0, col_i]),
                "P_disk_G4": float(p_disk[3, col_i]),
            })

    m1_entries = []
    for col_i, item in enumerate(cat):
        if item["m"] == 1 and item["branch"] == "c" and item["positive_root_index"] >= 3:
            m1_entries.append({
                "n": item["positive_root_index"],
                "freq_hz": item["frequency_hz"],
                "G23_share": float(p_win[1, col_i] ** 2 + p_win[2, col_i] ** 2),
                "G7_10_share": float(np.sum(p_win[6:10, col_i] ** 2)),
            })

    # Also compute off-center 20 um leakage m=0 -> G2,G3
    cat_off = ov_offset20["catalog"]
    pw_off = ov_offset20["P_window"]
    m0_off_leak = [
        float(pw_off[1, i] ** 2 + pw_off[2, i] ** 2)
        for i, item in enumerate(cat_off)
        if item["m"] == 0 and item["positive_root_index"] >= 2
    ]

    summary = {
        "condition_rows": cond_rows,
        "m0_projection_profile": m0_entries,
        "m1_projection_profile": m1_entries,
        "offset20um_m0_into_G23_max_share": float(max(m0_off_leak)),
        "g14_peaks_by_cond": g14_peaks_all,
    }
    write_json(summary_path, summary)
    write_csv(OUT_DIR / "linear_projection_coherence.csv", cond_rows)

    np.savez_compressed(
        cache_path,
        f_axis=f_axis,
        f_profile=f_axis[(f_axis >= 40.0) & (f_axis <= 1600.0)],
        p_window=p_win,
        p_disk=p_disk,
        **{f"g14_prof_{c}": g14_profiles[c] for c in CONDITIONS},
        **{f"coh50_1500_{c}": coh_mats_50_1500[c] for c in CONDITIONS},
        **{f"coh1500_5k_{c}": coh_mats_1500_5k[c] for c in CONDITIONS},
    )
    return {"summary": summary, "npz": dict(np.load(cache_path, allow_pickle=True))}


# =============================================================================
# STAGE 2: Azimuthal Selection-Rule Cross-Bicoherence
# =============================================================================

def run_stage2_bicoherence(modes_3d: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, cache_dir: Path) -> dict[str, Any]:
    cache_path = cache_dir / "stage2_bicoherence.npz"
    summary_path = cache_dir / "stage2_summary.json"
    if cache_path.exists() and summary_path.exists():
        print("[Stage 2] Loading cached selection-rule bicoherence...", flush=True)
        return {
            "summary": json.loads(summary_path.read_text()),
            "npz": dict(np.load(cache_path, allow_pickle=True)),
        }

    print("\n=== Stage 2: Azimuthal Selection-Rule Cross-Bicoherence (All 7 Conditions) ===", flush=True)
    align = build_aligned_frame_transform(modes_3d, x_m, y_m)
    triad_modes = build_bessel_triad_mode_list()
    triads = enumerate_bessel_triads(triad_modes, max_detuning_hz=18.0, f_min_hz=50.0, f_max_hz=1550.0)
    print(f"  Enumerated {len(triads)} discrete Bessel triads (|df| <= 18 Hz) across m=0..3.", flush=True)

    # Channel mapping rules for azimuthal selection rules m3 = |m1 +/- m2|
    # Note: u_m = a_{mc} + i a_{ms}, and u_m* carries opposite azimuthal index -m
    channel_specs = {
        (0, 0, 0): [("a0", "a0", "a0", "m0+m0->m0 (G1)")],
        (0, 1, 1): [("a0", "u1", "u1", "m0+m1->m1 (helical)")],
        (0, 2, 2): [("a0", "u2", "u2", "m0+m2->m2 (helical)")],
        (1, 1, 0): [("u1", "u1_conj", "a0", "(+1)+(-1)->0 (helical)"), ("a1c", "a1c", "a0", "a1c^2->m0"), ("a1s", "a1s", "a0", "a1s^2->m0")],
        (1, 1, 2): [("u1", "u1", "u2", "(+1)+(+1)->+2 (helical)"), ("a1c", "a1s", "a2s", "a1c*a1s->a2s")],
        (1, 2, 1): [("u1_conj", "u2", "u1", "(-1)+(+2)->+1 (helical)")],
        (1, 2, 3): [("u1", "u2", "u3", "(+1)+(+2)->+3 (G7,G8)")],
    }

    triad_rows = []
    cond_summary_rows = []
    slice_curves = {}

    # Representative peak frequencies for full peak-continuum bicoherence slices (m=0, m=1, m=2)
    slice_targets = [
        ("m0_79Hz", "a0", "a0", "a0", 79.20),
        ("m0_649Hz", "a0", "a0", "a0", 648.63),
        ("m1_105Hz", "u1", "a0", "u1", 105.29),
        ("m1_701Hz", "u1", "a0", "u1", 701.29),
        ("m1_701_into_m2", "u1", "u1", "u2", 701.29),
        ("m2_647Hz", "u2", "a0", "u2", 646.97),
    ]

    for cond in CONDITIONS:
        t0 = time.perf_counter()
        recs, manifest = load_condition_recordings(cond, kinds=("full",))
        fs = float(manifest["fs"])
        dec_factor = 16
        fs_dec = fs / dec_factor
        nperseg = 1024
        noverlap = 768  # 75% overlap -> 14 windows/rep x 16 reps = 224 windows, df = 7.03125 Hz
        df = fs_dec / nperseg

        aligned_dec = []
        for arr in recs["full"]:
            arr_d = decimate(arr, dec_factor, ftype="fir", zero_phase=True, axis=0)
            aligned_dec.append(apply_aligned_frame(arr_d, align))

        # Compute complex FFTs once per channel (shape R, W, F_full)
        ch_names = ["a0", "a0_curv", "a1c", "a1s", "a2c", "a2s", "u1", "u2", "u3"]
        ch_specs: dict[str, np.ndarray] = {}
        for cname in ch_names:
            seq_list = [d[cname][:, None] for d in aligned_dec]
            freqs_full, sp = segment_fft(seq_list, fs_dec, nperseg=nperseg, noverlap=noverlap, complex_full=True)
            ch_specs[cname] = sp[..., 0]
        # Conjugated complex signals for -m branches
        for base_u in ("u1", "u2", "u3"):
            seq_list = [np.conj(d[base_u])[:, None] for d in aligned_dec]
            _, sp = segment_fft(seq_list, fs_dec, nperseg=nperseg, noverlap=noverlap, complex_full=True)
            ch_specs[f"{base_u}_conj"] = sp[..., 0]

        n_bins_full = len(freqs_full)
        max_pos_bin = n_bins_full // 2 - 2

        # Group discrete triads by (c1, c2, c3) channel spec and evaluate with +/-1 bin neighborhood pooling
        cond_triad_results = []
        for (m1, m2, m3), ch_list in channel_specs.items():
            sub_triads = [t for t in triads if (t["m1"], t["m2"], t["m3"]) == (m1, m2, m3)]
            if not sub_triads:
                continue
            for c1, c2, c3, label in ch_list:
                # For each triad, build 3x3 bin offsets (-1, 0, +1) around (k1, k2) with k3 = k1' + k2'
                k1_all, k2_all, k3_all, owners = [], [], [], []
                for t_idx, tr in enumerate(sub_triads):
                    k1_c = int(round(tr["f1_hz"] / df))
                    k2_c = int(round(tr["f2_hz"] / df))
                    for dk1 in (-1, 0, 1):
                        for dk2 in (-1, 0, 1):
                            ka = k1_c + dk1
                            kb = k2_c + dk2
                            kc = ka + kb
                            if 2 <= ka < max_pos_bin and 2 <= kb < max_pos_bin and 4 <= kc < max_pos_bin:
                                k1_all.append(ka)
                                k2_all.append(kb)
                                k3_all.append(kc)
                                owners.append(t_idx)
                if not k1_all:
                    continue
                res = compute_cross_bicoherence_triples(
                    ch_specs[c1], ch_specs[c2], ch_specs[c3],
                    np.asarray(k1_all), np.asarray(k2_all), np.asarray(k3_all),
                    n_surrogates=300, seed=20261130 + CONDITIONS.index(cond),
                )
                owners_arr = np.asarray(owners)
                for t_idx, tr in enumerate(sub_triads):
                    mask = owners_arr == t_idx
                    if not np.any(mask):
                        continue
                    # Use max-bin and mean-neighborhood both: report 3x3 mean (robust) and peak bin
                    b2_ens_val = float(np.max(res["b2_ens"][mask]))
                    # Compare max over the 3x3 patch fairly against max of surrogate over the same 3x3 patch?
                    # Use the central/mean over 3x3 bins for strict single-test p-value consistency
                    b2_mean_ens = float(np.mean(res["b2_ens"][mask]))
                    p95_mean_ens = float(np.mean(res["surr_ens_p95"][mask]))
                    b2_mean_rep = float(np.mean(res["b2_rep_mean"][mask]))
                    p95_mean_rep = float(np.mean(res["surr_rep_p95"][mask]))
                    min_p_ens = float(np.min(res["p_ens"][mask]))
                    min_p_rep = float(np.min(res["p_rep"][mask]))
                    rec_row = {
                        "condition": cond,
                        "channel": label,
                        "m1": m1, "n1": tr["n1"], "f1_hz": tr["f1_hz"],
                        "m2": m2, "n2": tr["n2"], "f2_hz": tr["f2_hz"],
                        "m3": m3, "n3": tr["n3"], "f3_hz": tr["f3_hz"],
                        "detuning_hz": tr["detuning_hz"],
                        "radial_overlap": tr["radial_overlap"],
                        "b2_ens_patch_mean": b2_mean_ens,
                        "b2_ens_patch_max": b2_ens_val,
                        "surr_ens_p95": p95_mean_ens,
                        "b2_rep_patch_mean": b2_mean_rep,
                        "surr_rep_p95": p95_mean_rep,
                        "min_p_ens": min_p_ens,
                        "min_p_rep": min_p_rep,
                        "ratio_ens": b2_mean_ens / max(float(np.mean(res["surr_ens_mean"][mask])), 1e-12),
                    }
                    cond_triad_results.append(rec_row)
                    triad_rows.append(rec_row)

        # Summarize per condition and per channel family
        # Apply Holm across all triads tested in this condition using min_p_ens (Bonferroni 9x within patch conservative check)
        from bessel_pod_coupling_lib import fdr_adjust
        p_patch_ens = np.minimum(1.0, np.array([r["min_p_ens"] * 9.0 for r in cond_triad_results]))
        p_patch_rep = np.minimum(1.0, np.array([r["min_p_rep"] * 9.0 for r in cond_triad_results]))
        fdr_ens = fdr_adjust(p_patch_ens)
        fdr_rep = fdr_adjust(p_patch_rep)
        for r_item, q_e, q_r in zip(cond_triad_results, fdr_ens, fdr_rep):
            r_item["fdr_ens"] = float(q_e)
            r_item["fdr_rep"] = float(q_r)

        # Also evaluate representative fixed-input slices b^2(f_peak, f) over f in [50, 1500] Hz
        f_scan_bins = np.arange(int(round(50.0 / df)), int(round(1500.0 / df)) + 1)
        f_scan_hz = f_scan_bins * df
        for s_name, c1, c2, c3, f_pk in slice_targets:
            k_pk = int(round(f_pk / df))
            k1_s = np.full_like(f_scan_bins, k_pk)
            k2_s = f_scan_bins
            k3_s = k1_s + k2_s
            s_res = compute_cross_bicoherence_triples(
                ch_specs[c1], ch_specs[c2], ch_specs[c3],
                k1_s, k2_s, k3_s, n_surrogates=200, seed=9900 + CONDITIONS.index(cond),
            )
            slice_curves[f"{cond}_{s_name}_f"] = f_scan_hz
            slice_curves[f"{cond}_{s_name}_b2_ens"] = s_res["b2_ens"]
            slice_curves[f"{cond}_{s_name}_p95_ens"] = s_res["surr_ens_p95"]
            slice_curves[f"{cond}_{s_name}_b2_rep"] = s_res["b2_rep_mean"]
            slice_curves[f"{cond}_{s_name}_p95_rep"] = s_res["surr_rep_p95"]

        # Summary per channel type
        by_ch: dict[str, list[dict[str, Any]]] = {}
        for r_item in cond_triad_results:
            by_ch.setdefault(r_item["channel"], []).append(r_item)
        for ch_label, items in by_ch.items():
            cond_summary_rows.append({
                "condition": cond,
                "forcing_Vpp": parse_forcing_amplitude(cond),
                "channel": ch_label,
                "n_triads": len(items),
                "max_b2_ens": float(max(x["b2_ens_patch_mean"] for x in items)),
                "med_b2_ens": float(np.median([x["b2_ens_patch_mean"] for x in items])),
                "med_surr_ens_p95": float(np.median([x["surr_ens_p95"] for x in items])),
                "n_fdr05_ens": int(sum(x["fdr_ens"] < 0.05 for x in items)),
                "max_b2_rep": float(max(x["b2_rep_patch_mean"] for x in items)),
                "med_surr_rep_p95": float(np.median([x["surr_rep_p95"] for x in items])),
                "n_fdr05_rep": int(sum(x["fdr_rep"] < 0.05 for x in items)),
            })

        n_sig_e = sum(x["fdr_ens"] < 0.05 for x in cond_triad_results)
        n_sig_r = sum(x["fdr_rep"] < 0.05 for x in cond_triad_results)
        top_tr = max(cond_triad_results, key=lambda x: x["b2_ens_patch_mean"])
        print(
            f"  [{cond}] {len(cond_triad_results)} triad-channels | FDR<0.05 ens={n_sig_e}, rep={n_sig_r} | "
            f"max b2_ens={top_tr['b2_ens_patch_mean']:.4f} ({top_tr['channel']}: "
            f"{top_tr['f1_hz']:.0f}+{top_tr['f2_hz']:.0f}->{top_tr['f3_hz']:.0f} Hz) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    top_hits = sorted([r for r in triad_rows if r.get("fdr_ens", 1.0) < 0.10 or r["b2_ens_patch_mean"] > 0.06],
                      key=lambda x: -x["b2_ens_patch_mean"])[:40]
    summary = {
        "channel_summary": cond_summary_rows,
        "top_triads": top_hits,
        "n_unique_triads": len(triads),
    }
    write_json(summary_path, summary)
    write_csv(OUT_DIR / "selection_rule_bicoherence.csv", cond_summary_rows)
    write_csv(OUT_DIR / "selection_rule_top_triads.csv", top_hits)
    np.savez_compressed(cache_path, **slice_curves)
    return {"summary": summary, "npz": dict(np.load(cache_path, allow_pickle=True))}


# =============================================================================
# STAGE 3: 3-Family Envelope, Polarization & Timescale-Resolved Coupling
# =============================================================================

def _extract_condition_envelopes(cond: str, specs: list[dict[str, Any]], align: dict[str, Any]) -> dict[str, Any]:
    recs, manifest = load_condition_recordings(cond, kinds=("full",))
    fs = float(manifest["fs"])
    env_full, env_slow, env_fast, z_ds = [], [], [], []
    # Also extract aligned m=1 (a1c, a1s) and m=2 (a2c, a2s) envelopes for polarization invariance check
    aligned_specs = []
    for s in specs:
        if s["family"] in ("m1_G2", "m1_G3"):
            aligned_specs.append({**s, "coord_idx": 0 if s["family"] == "m1_G2" else 1})
        elif s["family"] in ("m2_G5", "m2_G6"):
            aligned_specs.append({**s, "coord_idx": 2 if s["family"] == "m2_G5" else 3})

    env_lab_m12 = []
    fs_env = None
    for arr in recs["full"]:
        res = extract_bessel_band_envelopes(arr, fs, specs)
        fs_env = res["fs_env"]
        p = res["power"]
        sl, fa = split_envelope_timescales(p, fs_env, cutoff_hz=10.0)
        env_full.append(p)
        env_slow.append(sl)
        env_fast.append(fa)
        z_ds.append(res["analytic_ds"])

        af = apply_aligned_frame(arr, align)
        lab_arr = np.column_stack([af["a1c"], af["a1s"], af["a2c"], af["a2s"]])
        res_lab = extract_bessel_band_envelopes(lab_arr, fs, aligned_specs)
        env_lab_m12.append(res_lab["power"])

    return {
        "fs_env": float(fs_env),
        "env_full": env_full,
        "env_slow": env_slow,
        "env_fast": env_fast,
        "z_ds": z_ds,
        "env_lab_m12": env_lab_m12,
        "aligned_specs": aligned_specs,
    }


def _build_structured_pairs(specs: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Build categorized pairs across the 88 extracted bands (m0_G1, m0_G4, m1_G2/G3, m2_G5/G6)."""
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for s in specs:
        by_fam.setdefault(s["family"], []).append(s)

    pair_list = []
    meta_list = []

    def _add(i: int, j: int, cat: str, desc: str) -> None:
        pair_list.append([i, j])
        meta_list.append({
            "i": i, "j": j,
            "category": cat,
            "desc": desc,
            "f_i": specs[i]["frequency_hz"],
            "f_j": specs[j]["frequency_hz"],
            "n_i": specs[i]["n_label"],
            "n_j": specs[j]["n_label"],
        })

    # 1. G1 <-> G4 at identical m=0 radial orders (n=2..16)
    for a, b in zip(by_fam["m0_G1"], by_fam["m0_G4"]):
        _add(a["band_id"], b["band_id"], "G1_vs_G4_m0", f"m0 n={a['n_label']} ({a['frequency_hz']:.0f}Hz)")

    # 2. Same-frequency doublet polarization pairs: G2<->G3 (m=1) and G5<->G6 (m=2)
    for a, b in zip(by_fam["m1_G2"], by_fam["m1_G3"]):
        _add(a["band_id"], b["band_id"], "pol_m1_G2_G3", f"m1 n={a['n_label']} ({a['frequency_hz']:.0f}Hz)")
    for a, b in zip(by_fam["m2_G5"], by_fam["m2_G6"]):
        _add(a["band_id"], b["band_id"], "pol_m2_G5_G6", f"m2 n={a['n_label']} ({a['frequency_hz']:.0f}Hz)")

    # 3. Intra-family adjacent & non-adjacent pairs for m0_G1, m1_G2, m1_G3, m2_G5, m2_G6
    for fam in ("m0_G1", "m1_G2", "m1_G3", "m2_G5", "m2_G6"):
        items = by_fam[fam]
        for p in range(len(items)):
            for q in range(p + 1, len(items)):
                cat = f"intra_{fam}_adj" if q == p + 1 else f"intra_{fam}_nonadj"
                _add(items[p]["band_id"], items[q]["band_id"], cat, f"{fam} n={items[p]['n_label']}-{items[q]['n_label']}")

    # 4. Near-degenerate cross-family m=0 (G1) vs m=2 (G5, G6) at matched radial index n=2..16
    for a, b5, b6 in zip(by_fam["m0_G1"], by_fam["m2_G5"], by_fam["m2_G6"]):
        _add(a["band_id"], b5["band_id"], "cross_m0_m2_same_n", f"m0/m2G5 n={a['n_label']}")
        _add(a["band_id"], b6["band_id"], "cross_m0_m2_same_n", f"m0/m2G6 n={a['n_label']}")

    # 5. Interleaved closest-frequency m=0 (G1) vs m=1 (G2, G3)
    for a in by_fam["m0_G1"]:
        # nearest m1 frequency
        idx_near = int(np.argmin([abs(b["frequency_hz"] - a["frequency_hz"]) for b in by_fam["m1_G2"]]))
        _add(a["band_id"], by_fam["m1_G2"][idx_near]["band_id"], "cross_m0_m1_near", f"m0({a['frequency_hz']:.0f})/m1G2({by_fam['m1_G2'][idx_near]['frequency_hz']:.0f})")
        _add(a["band_id"], by_fam["m1_G3"][idx_near]["band_id"], "cross_m0_m1_near", f"m0({a['frequency_hz']:.0f})/m1G3({by_fam['m1_G3'][idx_near]['frequency_hz']:.0f})")

    return np.asarray(pair_list, dtype=int), meta_list


def run_stage3_envelopes(modes_3d: np.ndarray, x_m: np.ndarray, y_m: np.ndarray, cache_dir: Path) -> dict[str, Any]:
    cache_path = cache_dir / "stage3_envelopes.npz"
    summary_path = cache_dir / "stage3_summary.json"
    if cache_path.exists() and summary_path.exists():
        print("[Stage 3] Loading cached 3-family envelope coupling...", flush=True)
        return {
            "summary": json.loads(summary_path.read_text()),
            "npz": dict(np.load(cache_path, allow_pickle=True)),
        }

    print("\n=== Stage 3: 3-Family Bessel Envelope, Polarization & Timescale Coupling ===", flush=True)
    align = build_aligned_frame_transform(modes_3d, x_m, y_m)
    specs = load_bessel_band_specs("0p10")
    pairs, meta = _build_structured_pairs(specs)
    categories = sorted(set(m["category"] for m in meta))

    cat_summary_rows = []
    pair_detail_rows = []
    saved_arrays: dict[str, Any] = {}

    for cond in CONDITIONS:
        t0 = time.perf_counter()
        ext = _extract_condition_envelopes(cond, specs, align)
        fs_env = ext["fs_env"]

        res_full = pairwise_corr_with_aggregate_null(ext["env_full"], pairs, fs_env, n_null_per_rep=400, n_agg_draws=25000, seed=100 + CONDITIONS.index(cond))
        res_fast = pairwise_corr_with_aggregate_null(ext["env_fast"], pairs, fs_env, n_null_per_rep=400, n_agg_draws=25000, seed=200 + CONDITIONS.index(cond))
        res_slow = pairwise_corr_with_aggregate_null(ext["env_slow"], pairs, fs_env, n_null_per_rep=400, n_agg_draws=25000, seed=300 + CONDITIONS.index(cond))

        # Lab-aligned polarization check for m=1 (a1c vs a1s) and m=2 (a2c vs a2s)
        al_specs = ext["aligned_specs"]
        al_pairs = []
        for idx in range(0, 28, 2):  # m=1 pairs
            al_pairs.append([idx, idx + 1])
        for idx in range(28, 58, 2):  # m=2 pairs
            al_pairs.append([idx, idx + 1])
        al_res = pairwise_corr_with_aggregate_null(ext["env_lab_m12"], np.asarray(al_pairs), fs_env, n_null_per_rep=300, n_agg_draws=25000, seed=400 + CONDITIONS.index(cond))

        # Also check complex zero-lag correlation rho_z for G1 <-> G4 m=0 bands (same frequency!)
        g14_complex_abs = []
        g14_complex_cos = []
        for k in range(15):
            r_vals = []
            c_vals = []
            for z_rep in ext["z_ds"]:
                z1 = z_rep[:, k]
                z4 = z_rep[:, 15 + k]
                num = np.mean(z1 * np.conj(z4))
                den = np.sqrt(np.mean(np.abs(z1) ** 2) * np.mean(np.abs(z4) ** 2)) + 1e-30
                rz = num / den
                r_vals.append(abs(rz))
                c_vals.append(np.real(rz) / max(abs(rz), 1e-12))
            g14_complex_abs.append(float(np.mean(r_vals)))
            g14_complex_cos.append(float(np.mean(c_vals)))

        # Train (1..12) vs Held-out (13..16) split check on full-envelope correlations
        train_mean = np.mean(res_full["rep_corrs"][:12], axis=0)
        held_mean = np.mean(res_full["rep_corrs"][12:], axis=0)

        # Lag curves for representative adjacent pairs (G1 870<->988 Hz, G2 812<->928 Hz, G5 868<->986 Hz, pol G2<->G3 701 Hz, G1<->G2 870<->928)
        lags = np.arange(-36, 37, 2)  # +/- 40 ms at ~900 Hz
        lag_dict = {}
        # Find indices
        id_m0_870 = next(s["band_id"] for s in specs if s["family"] == "m0_G1" and s["n_label"] == 10)
        id_m0_988 = next(s["band_id"] for s in specs if s["family"] == "m0_G1" and s["n_label"] == 11)
        id_m1_812 = next(s["band_id"] for s in specs if s["family"] == "m1_G2" and s["n_label"] == 10)
        id_m1_928 = next(s["band_id"] for s in specs if s["family"] == "m1_G2" and s["n_label"] == 11)
        id_m1_701_g2 = next(s["band_id"] for s in specs if s["family"] == "m1_G2" and s["n_label"] == 9)
        id_m1_701_g3 = next(s["band_id"] for s in specs if s["family"] == "m1_G3" and s["n_label"] == 9)
        id_m2_868 = next(s["band_id"] for s in specs if s["family"] == "m2_G5" and s["n_label"] == 10)
        id_m2_986 = next(s["band_id"] for s in specs if s["family"] == "m2_G5" and s["n_label"] == 11)

        lag_specs = [
            ("m0_870_988", id_m0_870, id_m0_988),
            ("m1_812_928", id_m1_812, id_m1_928),
            ("m2_868_986", id_m2_868, id_m2_986),
            ("pol_m1_701", id_m1_701_g2, id_m1_701_g3),
            ("cross_m0_870_m2_868", id_m0_870, id_m2_868),
        ]
        for lname, ia, ib in lag_specs:
            curves = np.stack([lag_cross_correlation(e[:, ia], e[:, ib], lags) for e in ext["env_full"]], axis=0)
            saved_arrays[f"{cond}_lag_{lname}"] = np.mean(curves, axis=0)
            saved_arrays[f"{cond}_lag_se_{lname}"] = np.std(curves, axis=0, ddof=1) / np.sqrt(len(curves))
        saved_arrays[f"{cond}_lags_ms"] = lags / fs_env * 1e3

        # Category summaries
        for cat in categories:
            idxs = [idx for idx, m in enumerate(meta) if m["category"] == cat]
            r_f = res_full["mean_r"][idxs]
            r_fast = res_fast["mean_r"][idxs]
            r_slow = res_slow["mean_r"][idxs]
            p_h = res_full["p_holm"][idxs]
            p_fdr = res_full["p_fdr"][idxs]
            p_fast_fdr = res_fast["p_fdr"][idxs]
            p_slow_fdr = res_slow["p_fdr"][idxs]
            # High-frequency subset (>= 600 Hz)
            hf = [idx for idx in idxs if meta[idx]["f_i"] >= 600.0 and meta[idx]["f_j"] >= 600.0]
            cat_summary_rows.append({
                "condition": cond,
                "forcing_Vpp": parse_forcing_amplitude(cond),
                "category": cat,
                "n_pairs": len(idxs),
                "mean_r_full": float(np.mean(r_f)),
                "max_r_full": float(np.max(r_f)),
                "mean_r_fast": float(np.mean(r_fast)),
                "max_r_fast": float(np.max(r_fast)),
                "mean_r_slow": float(np.mean(r_slow)),
                "max_r_slow": float(np.max(r_slow)),
                "mean_r_hf600_full": float(np.mean(res_full["mean_r"][hf])) if hf else float("nan"),
                "mean_r_hf600_fast": float(np.mean(res_fast["mean_r"][hf])) if hf else float("nan"),
                "n_sig_fdr05_full": int(np.sum(p_fdr < 0.05)),
                "n_sig_fdr05_fast": int(np.sum(p_fast_fdr < 0.05)),
                "n_sig_fdr05_slow": int(np.sum(p_slow_fdr < 0.05)),
                "n_sig_holm05_full": int(np.sum(p_h < 0.05)),
                "train_vs_heldout_corr": float(np.corrcoef(train_mean[idxs], held_mean[idxs])[0, 1]) if len(idxs) > 2 and np.std(train_mean[idxs]) > 1e-12 and np.std(held_mean[idxs]) > 1e-12 else float("nan"),
            })

        # Lab-aligned polarization summary row
        cat_summary_rows.append({
            "condition": cond,
            "forcing_Vpp": parse_forcing_amplitude(cond),
            "category": "pol_m1_lab_aligned",
            "n_pairs": 14,
            "mean_r_full": float(np.mean(al_res["mean_r"][:14])),
            "max_r_full": float(np.max(al_res["mean_r"][:14])),
            "mean_r_fast": float("nan"),
            "max_r_fast": float("nan"),
            "mean_r_slow": float("nan"),
            "max_r_slow": float("nan"),
            "mean_r_hf600_full": float(np.mean(al_res["mean_r"][7:14])),
            "mean_r_hf600_fast": float("nan"),
            "n_sig_fdr05_full": int(np.sum(al_res["p_fdr"][:14] < 0.05)),
            "n_sig_fdr05_fast": 0,
            "n_sig_fdr05_slow": 0,
            "n_sig_holm05_full": int(np.sum(al_res["p_holm"][:14] < 0.05)),
            "train_vs_heldout_corr": float("nan"),
        })

        # Record notable individual pairs (for detailed inspection)
        for p_idx, m in enumerate(meta):
            if m["category"] in ("G1_vs_G4_m0", "pol_m1_G2_G3", "pol_m2_G5_G6", "intra_m0_G1_adj", "intra_m1_G2_adj", "intra_m2_G5_adj", "cross_m0_m2_same_n"):
                pair_detail_rows.append({
                    "condition": cond,
                    **m,
                    "r_full": float(res_full["mean_r"][p_idx]),
                    "se_full": float(res_full["se_r"][p_idx]),
                    "r_fast": float(res_fast["mean_r"][p_idx]),
                    "r_slow": float(res_slow["mean_r"][p_idx]),
                    "p_fdr_full": float(res_full["p_fdr"][p_idx]),
                    "p_fdr_fast": float(res_fast["p_fdr"][p_idx]),
                    "p_fdr_slow": float(res_slow["p_fdr"][p_idx]),
                    "train_r": float(train_mean[p_idx]),
                    "heldout_r": float(held_mean[p_idx]),
                    "pos_reps": int(np.sum(res_full["rep_corrs"][:, p_idx] > 0)),
                })

        saved_arrays[f"{cond}_g14_complex_abs"] = np.asarray(g14_complex_abs)
        saved_arrays[f"{cond}_g14_complex_cos"] = np.asarray(g14_complex_cos)
        saved_arrays[f"{cond}_mean_r_full"] = res_full["mean_r"]
        saved_arrays[f"{cond}_mean_r_fast"] = res_fast["mean_r"]
        saved_arrays[f"{cond}_mean_r_slow"] = res_slow["mean_r"]
        saved_arrays[f"{cond}_p_fdr_full"] = res_full["p_fdr"]

        # Quick status log
        c_row = {r["category"]: r for r in cat_summary_rows if r["condition"] == cond}
        print(
            f"  [{cond}] pol_m1={c_row['pol_m1_G2_G3']['mean_r_full']:+.3f} (lab={c_row['pol_m1_lab_aligned']['mean_r_full']:+.3f}) | "
            f"pol_m2={c_row['pol_m2_G5_G6']['mean_r_full']:+.3f} | "
            f"m0_adj={c_row['intra_m0_G1_adj']['mean_r_full']:+.3f} (hf={c_row['intra_m0_G1_adj']['mean_r_hf600_full']:+.3f}, fast={c_row['intra_m0_G1_adj']['mean_r_hf600_fast']:+.3f}) | "
            f"m1_adj={c_row['intra_m1_G2_adj']['mean_r_full']:+.3f} (hf={c_row['intra_m1_G2_adj']['mean_r_hf600_full']:+.3f}) | "
            f"m0-m2={c_row['cross_m0_m2_same_n']['mean_r_full']:+.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    summary = {"category_rows": cat_summary_rows}
    write_json(summary_path, summary)
    write_csv(OUT_DIR / "envelope_coupling_summary.csv", cat_summary_rows)
    write_csv(OUT_DIR / "envelope_coupling_pairs.csv", pair_detail_rows)
    np.savez_compressed(cache_path, **saved_arrays)
    return {"summary": summary, "npz": dict(np.load(cache_path, allow_pickle=True))}


# =============================================================================
# STAGE 4: Oscillator <-> Remainder (o <-> r) Coupling + Quadrature-Filter Control
# =============================================================================

def run_stage4_osc_rem_coupling(cache_dir: Path) -> dict[str, Any]:
    cache_path = cache_dir / "stage4_osc_rem.npz"
    summary_path = cache_dir / "stage4_summary.json"
    if cache_path.exists() and summary_path.exists():
        print("[Stage 4] Loading cached oscillator-remainder coupling...", flush=True)
        return {
            "summary": json.loads(summary_path.read_text()),
            "npz": dict(np.load(cache_path, allow_pickle=True)),
        }

    print("\n=== Stage 4: Oscillator <-> Remainder Coupling & Quadrature-Filter Null Audit ===", flush=True)
    specs_ref = load_bessel_band_specs("0p10")
    # Build 6 family-level oscillator summary signals from full/oscillator:
    # For each rep: m0_G1 total, m1_G23 total, m2_G56 total, plus high-freq m0 (600-1050 Hz), m1 (600-1050 Hz), m2 (600-1050 Hz)
    m0_ids = [s["band_id"] for s in specs_ref if s["family"] == "m0_G1"]
    m1_ids = [s["band_id"] for s in specs_ref if s["family"] in ("m1_G2", "m1_G3")]
    m2_ids = [s["band_id"] for s in specs_ref if s["family"] in ("m2_G5", "m2_G6")]
    m0_hf_ids = [s["band_id"] for s in specs_ref if s["family"] == "m0_G1" and 580.0 <= s["frequency_hz"] <= 1050.0]
    m1_hf_ids = [s["band_id"] for s in specs_ref if s["family"] in ("m1_G2", "m1_G3") and 580.0 <= s["frequency_hz"] <= 1050.0]
    m2_hf_ids = [s["band_id"] for s in specs_ref if s["family"] in ("m2_G5", "m2_G6") and 580.0 <= s["frequency_hz"] <= 1050.0]

    summary_rows = []
    rem_coh_rows = []
    saved: dict[str, Any] = {}

    for cond in CONDITIONS:
        t0 = time.perf_counter()
        recs, manifest = load_condition_recordings(cond, kinds=("full", "remainder", "oscillator"))
        fs = float(manifest["fs"])
        psd_z = np.load(EXP_ROOT / cond / "training_median_psd.npz")
        bg_z = np.load(EXP_ROOT / cond / "clean_background.npz")
        f_w, p_x, b_w = psd_z["f_w"], psd_z["p_x"], bg_z["B_w"]

        # 1. Remainder 10x10 cross-coordinate coherence
        freqs_r, sp_rem = segment_fft(recs["remainder"], fs, nperseg=16384, noverlap=8192, complex_full=False)
        rem_coh = ensemble_coherence_matrix(sp_rem, n_surrogates=0)["coh_ens"]
        m_low = (freqs_r >= 50.0) & (freqs_r <= 500.0)
        m_trans = (freqs_r > 500.0) & (freqs_r <= 1500.0)
        m_casc = (freqs_r > 1500.0) & (freqs_r <= 5000.0)
        rem_coh_rows.append({
            "condition": cond,
            "rem_G1_G4_lt500": float(np.mean(rem_coh[m_low, 0, 3])),
            "rem_G1_G4_500_1500": float(np.mean(rem_coh[m_trans, 0, 3])),
            "rem_G1_G4_1500_5k": float(np.mean(rem_coh[m_casc, 0, 3])),
            "rem_G2_G3_500_1500": float(np.mean(rem_coh[m_trans, 1, 2])),
            "rem_G5_G6_500_1500": float(np.mean(rem_coh[m_trans, 4, 5])),
            "rem_G14_vs_G7_10_max_500_1500": float(np.max(np.mean(rem_coh[np.ix_(m_trans, [0, 3], [6, 7, 8, 9])], axis=0))),
            "rem_G23_vs_G7_10_max_500_1500": float(np.max(np.mean(rem_coh[np.ix_(m_trans, [1, 2], [6, 7, 8, 9])], axis=0))),
            "rem_G23_vs_G7_10_max_1500_5k": float(np.max(np.mean(rem_coh[np.ix_(m_casc, [1, 2], [6, 7, 8, 9])], axis=0))),
            "rem_offdiag_mean_1500_5k": float(np.mean(rem_coh[m_casc][..., ~np.eye(10, dtype=bool)])),
        })

        # 2. Linear quadrature-filter lag correlation R_{o_j, r_j}(tau): actual vs phase-randomized Gaussian surrogate
        lags_lin = np.arange(-128, 129, 8)  # decimated by 16? No, decimate by 16 -> 7200 Hz, +/- 128 samples = +/- 17.8 ms
        rng_surr = np.random.default_rng(7700 + CONDITIONS.index(cond))
        obs_lin_curves = np.zeros((16, 10, len(lags_lin)), dtype=np.float64)
        surr_lin_curves = np.zeros((16, 10, len(lags_lin)), dtype=np.float64)

        osc_rem_env_reps = []
        env_col_names = None
        fs_env = None

        for r_idx in range(16):
            full_arr = recs["full"][r_idx]
            rem_arr = recs["remainder"][r_idx]
            osc_arr = recs["oscillator"][r_idx]

            # Decimate by 16 for linear lag correlation in oscillator band (<3.6 kHz)
            o_dec = decimate(osc_arr, 16, ftype="fir", zero_phase=True, axis=0)
            r_dec = decimate(rem_arr, 16, ftype="fir", zero_phase=True, axis=0)

            full_surr = phase_randomize_independent(full_arr, rng_surr)
            r_surr, o_surr = apply_quadrature_split(full_surr, fs, f_w, p_x, b_w)
            os_dec = decimate(o_surr, 16, ftype="fir", zero_phase=True, axis=0)
            rs_dec = decimate(r_surr, 16, ftype="fir", zero_phase=True, axis=0)

            for ch in range(10):
                if np.std(o_dec[:, ch]) > 1e-12 and np.std(r_dec[:, ch]) > 1e-12:
                    obs_lin_curves[r_idx, ch] = lag_cross_correlation(o_dec[:, ch], r_dec[:, ch], lags_lin)
                if np.std(os_dec[:, ch]) > 1e-12 and np.std(rs_dec[:, ch]) > 1e-12:
                    surr_lin_curves[r_idx, ch] = lag_cross_correlation(os_dec[:, ch], rs_dec[:, ch], lags_lin)

            # 3. Family-resolved oscillator vs remainder power envelopes
            osc_env = extract_bessel_band_envelopes(osc_arr, fs, specs_ref)
            fs_env = osc_env["fs_env"]
            p_osc = osc_env["power"]
            rem_env = extract_remainder_band_envelopes(rem_arr, fs)

            min_l = min(len(p_osc), len(rem_env["rem_1k_5k_all"]))
            osc_cols = {
                "osc_m0_all": np.sum(p_osc[:min_l, m0_ids], axis=1),
                "osc_m1_all": np.sum(p_osc[:min_l, m1_ids], axis=1),
                "osc_m2_all": np.sum(p_osc[:min_l, m2_ids], axis=1),
                "osc_m0_hf": np.sum(p_osc[:min_l, m0_hf_ids], axis=1),
                "osc_m1_hf": np.sum(p_osc[:min_l, m1_hf_ids], axis=1),
                "osc_m2_hf": np.sum(p_osc[:min_l, m2_hf_ids], axis=1),
                "osc_total": np.sum(p_osc[:min_l, m0_ids + m1_ids + m2_ids], axis=1),
            }
            rem_keys = [
                "rem_lt500_all", "rem_500_1500_all", "rem_1k_5k_all", "rem_5k_20k_all",
                "rem_500_1500_G4", "rem_1k_5k_G4", "rem_500_1500_G7_10", "rem_1k_5k_G7_10",
                "rem_1k_5k_G1", "rem_1k_5k_G23", "rem_1k_5k_G56",
            ]
            if env_col_names is None:
                env_col_names = list(osc_cols.keys()) + rem_keys
            mat = np.column_stack([osc_cols[k] for k in osc_cols] + [rem_env[k][:min_l] for k in rem_keys])
            osc_rem_env_reps.append(mat)

        saved[f"{cond}_lags_lin_ms"] = lags_lin / (fs / 16.0) * 1e3
        saved[f"{cond}_obs_lin_o_r"] = np.mean(obs_lin_curves, axis=0)
        saved[f"{cond}_surr_lin_o_r"] = np.mean(surr_lin_curves, axis=0)

        # Evaluate zero-lag correlations between the 7 osc groups and 11 rem groups
        n_osc_g = 7
        n_rem_g = 11
        or_pairs = np.array([[i, n_osc_g + j] for i in range(n_osc_g) for j in range(n_rem_g)], dtype=int)
        or_res = pairwise_corr_with_aggregate_null(osc_rem_env_reps, or_pairs, float(fs_env), n_null_per_rep=400, n_agg_draws=4000, seed=800 + CONDITIONS.index(cond))

        # Fast-burst (>10 Hz) vs slow (<10 Hz) split on osc<->rem envelopes
        osc_rem_fast = [split_envelope_timescales(m, float(fs_env), cutoff_hz=10.0)[1] for m in osc_rem_env_reps]
        or_res_fast = pairwise_corr_with_aggregate_null(osc_rem_fast, or_pairs, float(fs_env), n_null_per_rep=300, n_agg_draws=3000, seed=900 + CONDITIONS.index(cond))

        # Lagged o <-> r envelope curves for key family -> 1-5 kHz cascade pairs
        lags_env = np.arange(-36, 37, 2)
        saved[f"{cond}_lags_env_ms"] = lags_env / float(fs_env) * 1e3
        for oi, o_name in enumerate(["osc_m0_all", "osc_m1_all", "osc_m2_all"]):
            for ri_name in ("rem_1k_5k_all", "rem_1k_5k_G7_10", "rem_500_1500_G4"):
                rj = env_col_names.index(ri_name)
                curves = np.stack([lag_cross_correlation(m[:, oi], m[:, rj], lags_env) for m in osc_rem_env_reps], axis=0)
                saved[f"{cond}_envlag_{o_name}_{ri_name}"] = np.mean(curves, axis=0)

        for p_idx, (i, j) in enumerate(or_pairs):
            summary_rows.append({
                "condition": cond,
                "forcing_Vpp": parse_forcing_amplitude(cond),
                "osc_group": env_col_names[i],
                "rem_group": env_col_names[j],
                "r_full": float(or_res["mean_r"][p_idx]),
                "se_full": float(or_res["se_r"][p_idx]),
                "p_fdr_full": float(or_res["p_fdr"][p_idx]),
                "r_fast": float(or_res_fast["mean_r"][p_idx]),
                "p_fdr_fast": float(or_res_fast["p_fdr"][p_idx]),
            })

        # Print concise diagnostics
        max_lin_diff_g1 = float(np.max(np.abs(np.mean(obs_lin_curves[:, 0], axis=0) - np.mean(surr_lin_curves[:, 0], axis=0))))
        max_lin_surr_g1 = float(np.max(np.abs(np.mean(surr_lin_curves[:, 0], axis=0))))
        sig_or = [r for r in summary_rows if r["condition"] == cond and r["p_fdr_full"] < 0.05]
        top_or = max([r for r in summary_rows if r["condition"] == cond], key=lambda x: abs(x["r_full"]))
        print(
            f"  [{cond}] G1 lin o<->r max|surr|={max_lin_surr_g1:.3f}, max|obs-surr|={max_lin_diff_g1:.3f} | "
            f"sig env pairs={len(sig_or)}/{len(or_pairs)} | top={top_or['osc_group']}<->{top_or['rem_group']} "
            f"r={top_or['r_full']:+.3f} (fast={top_or['r_fast']:+.3f}) ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    summary = {"osc_rem_rows": summary_rows, "remainder_coherence_rows": rem_coh_rows}
    write_json(summary_path, summary)
    write_csv(OUT_DIR / "oscillator_remainder_coupling.csv", summary_rows)
    write_csv(OUT_DIR / "remainder_coherence_summary.csv", rem_coh_rows)
    np.savez_compressed(cache_path, **saved)
    return {"summary": summary, "npz": dict(np.load(cache_path, allow_pickle=True))}


# =============================================================================
# STAGE 5: Decoupled Hybrid Model Rollout Audit (Obs vs PureNeuralSDE + Bank)
# =============================================================================

def _simulate_analytical_oscillators(cond: str, fs: float, edge: int, length: int = ROLLOUT_LEN, n_trajs: int = N_ROLLOUTS, seed_base: int = 20261120) -> np.ndarray:
    _, base_models = load_bank(EXP_ROOT / cond / "oscillators_analytical")
    raw_steps = length + 2 * edge
    total_osc = np.zeros((n_trajs, length, 10), dtype=np.float64)
    dt = 1.0 / fs
    for b_idx, b_model in enumerate(base_models):
        omega = 2.0 * np.pi * float(b_model["frequency_hz"])
        alpha = np.exp((-float(b_model["gamma_per_second"]) + 1j * omega) * dt)
        innovation = np.sqrt(max(0.0, 1.0 - abs(alpha) ** 2))
        factor = np.asarray(b_model["coefficient_factor"])
        modes_b = np.asarray(b_model["modes"])
        active = np.flatnonzero(np.any(np.abs(modes_b) > 0, axis=1))
        sos = butter(int(b_model["filter_order"]), np.asarray(b_model["edges_hz"], float), fs=fs, btype="bandpass", output="sos")
        rng = np.random.default_rng(seed_base + b_idx * 17)
        w = (rng.normal(size=(n_trajs, raw_steps, len(factor))) + 1j * rng.normal(size=(n_trajs, raw_steps, len(factor)))) / np.sqrt(2.0)
        z0 = ((rng.normal(size=(n_trajs, 1, len(factor))) + 1j * rng.normal(size=(n_trajs, 1, len(factor)))) / np.sqrt(2.0)) @ factor.T
        z, _ = lfilter([1.0], [1.0, -alpha], innovation * (w @ factor.T), zi=z0 * alpha, axis=1)
        filt_sub = sosfiltfilt(sos, (z @ modes_b[active].T).real, axis=1, padlen=edge)
        total_osc[:, :, active] += filt_sub[:, edge:-edge, :]
    return total_osc


def _rollout_pure_sde(cond: str, device: Any, length: int = ROLLOUT_LEN, n_trajs: int = N_ROLLOUTS) -> np.ndarray:
    import torch
    mp = EXP_ROOT / cond / "remainder_data/data/manifest.json"
    dataset = MultiConditionRemainderDataset({cond: mp}, history_steps=15)
    q_a = parse_forcing_amplitude(cond)
    eta_np = dataset.standardizer.get_eta(q_a)
    sig_x_np = dataset.standardizer.get_state_sigma(q_a)

    model = PureNeuralSDE().to(device)
    ckpt = torch.load(EXP_ROOT / cond / "checkpoints/checkpoint_B_refined/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    seqs = dataset.norm_data[cond].get("val", dataset.norm_data[cond]["train"])
    inits, hists = [], []
    for i in range(n_trajs):
        s = seqs[i % len(seqs)]
        offset = 15 + (i * 1000) % (len(s) - length - 30)
        inits.append(s[offset : offset + 1])
        hists.append(s[offset - 15 : offset][::-1].copy())
    init_b = torch.as_tensor(np.concatenate(inits, axis=0), dtype=torch.float32, device=device)
    hist_b = torch.as_tensor(np.stack(hists, axis=0), dtype=torch.float32, device=device)
    eta_t = torch.as_tensor(eta_np, dtype=torch.float32, device=device).unsqueeze(0).expand(n_trajs, -1)

    torch.manual_seed(20261120)
    with torch.no_grad():
        gen_states, _ = model.rollout(init_b, hist_b, eta=eta_t, steps=length)
    return gen_states[:, 1:, :].cpu().numpy().astype(np.float64) * sig_x_np


def run_stage5_hybrid_audit(cache_dir: Path) -> dict[str, Any]:
    import torch
    cache_path = cache_dir / "stage5_hybrid_audit.npz"
    summary_path = cache_dir / "stage5_summary.json"
    if cache_path.exists() and summary_path.exists():
        print("[Stage 5] Loading cached hybrid rollout coupling audit...", flush=True)
        return {
            "summary": json.loads(summary_path.read_text()),
            "npz": dict(np.load(cache_path, allow_pickle=True)),
        }

    print("\n=== Stage 5: Observed vs. Decoupled PureNeuralSDE Hybrid Rollout Coupling Audit ===", flush=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    specs = load_bessel_band_specs("0p10")
    pairs, meta = _build_structured_pairs(specs)
    m0_ids = [s["band_id"] for s in specs if s["family"] == "m0_G1"]
    m1_ids = [s["band_id"] for s in specs if s["family"] in ("m1_G2", "m1_G3")]
    m2_ids = [s["band_id"] for s in specs if s["family"] in ("m2_G5", "m2_G6")]
    f_m0 = np.array([s["frequency_hz"] for s in specs if s["family"] == "m0_G1"])
    f_m1 = np.array([s["frequency_hz"] for s in specs if s["family"] in ("m1_G2", "m1_G3")][::2])

    rows = []
    for cond in CONDITIONS:
        t0 = time.perf_counter()
        recs, manifest = load_condition_recordings(cond, kinds=("full", "remainder", "oscillator"))
        fs = float(manifest["fs"])
        edge = int(manifest["edge_samples"])

        # Matched 12-path 49,152-step observed training window
        obs_full = [arr[EVAL_START : EVAL_START + ROLLOUT_LEN] for arr in recs["full"][:N_ROLLOUTS]]
        obs_rem = [arr[EVAL_START : EVAL_START + ROLLOUT_LEN] for arr in recs["remainder"][:N_ROLLOUTS]]
        obs_osc = [arr[EVAL_START : EVAL_START + ROLLOUT_LEN] for arr in recs["oscillator"][:N_ROLLOUTS]]

        # Rollout hybrid model
        gen_osc_arr = _simulate_analytical_oscillators(cond, fs, edge)
        gen_rem_arr = _rollout_pure_sde(cond, device)
        gen_full = [gen_rem_arr[i] + gen_osc_arr[i] for i in range(N_ROLLOUTS)]
        gen_rem = [gen_rem_arr[i] for i in range(N_ROLLOUTS)]
        gen_osc = [gen_osc_arr[i] for i in range(N_ROLLOUTS)]

        for tag, full_list, rem_list, osc_list in [
            ("observed_12x49k", obs_full, obs_rem, obs_osc),
            ("hybrid_sde_12x49k", gen_full, gen_rem, gen_osc),
        ]:
            # 1. Coherence
            freqs, sp_full = segment_fft(full_list, fs, nperseg=16384, noverlap=8192, complex_full=False)
            coh_full = ensemble_coherence_matrix(sp_full, n_surrogates=0)["coh_ens"]
            _, sp_rem = segment_fft(rem_list, fs, nperseg=16384, noverlap=8192, complex_full=False)
            coh_rem = ensemble_coherence_matrix(sp_rem, n_surrogates=0)["coh_ens"]

            b_m0 = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_m0])
            b_m1 = np.array([int(np.argmin(np.abs(freqs - f))) for f in f_m1])
            m_trans = (freqs >= 500.0) & (freqs <= 1500.0)
            m_casc = (freqs > 1500.0) & (freqs <= 5000.0)

            # 2. Envelopes across the 88 bands
            env_reps = [extract_bessel_band_envelopes(arr, fs, specs)["power"] for arr in full_list]
            fs_env = float(extract_bessel_band_envelopes(full_list[0], fs, specs)["fs_env"])
            # Fast Pearson r without heavy null draws (null already established in Stage 3)
            p0, p1 = pairs[:, 0], pairs[:, 1]
            corrs = []
            for e in env_reps:
                z = (e - e.mean(axis=0)) / np.maximum(e.std(axis=0), 1e-12)
                corrs.append(np.mean(z[:, p0] * z[:, p1], axis=0))
            mean_r = np.mean(corrs, axis=0)

            def _cat_mean(cat_name: str, hf_only: bool = False) -> float:
                idxs = [
                    k for k, m in enumerate(meta)
                    if m["category"] == cat_name and (not hf_only or (m["f_i"] >= 600.0 and m["f_j"] >= 600.0))
                ]
                return float(np.mean(mean_r[idxs]))

            # 3. Family energy & osc-to-1..5kHz cascade coupling inside each trajectory
            fam_corrs_01, fam_corrs_02, fam_corrs_12, osc_casc_corrs = [], [], [], []
            for idx_tr in range(N_ROLLOUTS):
                e_osc = extract_bessel_band_envelopes(osc_list[idx_tr], fs, specs)["power"]
                r_env = extract_remainder_band_envelopes(rem_list[idx_tr], fs)
                ml = min(len(e_osc), len(r_env["rem_1k_5k_all"]))
                e0 = np.sum(e_osc[:ml, m0_ids], axis=1)
                e1 = np.sum(e_osc[:ml, m1_ids], axis=1)
                e2 = np.sum(e_osc[:ml, m2_ids], axis=1)
                e_casc = r_env["rem_1k_5k_all"][:ml]
                e_osc_tot = e0 + e1 + e2
                fam_corrs_01.append(float(np.corrcoef(e0, e1)[0, 1]))
                fam_corrs_02.append(float(np.corrcoef(e0, e2)[0, 1]))
                fam_corrs_12.append(float(np.corrcoef(e1, e2)[0, 1]))
                osc_casc_corrs.append(float(np.corrcoef(e_osc_tot, e_casc)[0, 1]))

            rows.append({
                "condition": cond,
                "forcing_Vpp": parse_forcing_amplitude(cond),
                "source": tag,
                "g14_m0_med_coh": float(np.median(coh_full[b_m0, 0, 3])),
                "g14_m0_ge600_mean_coh": float(np.mean(coh_full[b_m0[f_m0 >= 600.0], 0, 3])),
                "m1_vs_G7_10_max_coh": float(np.max(coh_full[np.ix_(b_m1, [1, 2], [6, 7, 8, 9])])),
                "rem_G23_vs_G7_10_max_trans": float(np.max(np.mean(coh_rem[np.ix_(m_trans, [1, 2], [6, 7, 8, 9])], axis=0))),
                "rem_offdiag_1500_5k": float(np.mean(coh_rem[m_casc][..., ~np.eye(10, dtype=bool)])),
                "env_pol_m1": _cat_mean("pol_m1_G2_G3"),
                "env_pol_m2": _cat_mean("pol_m2_G5_G6"),
                "env_m0_adj_hf600": _cat_mean("intra_m0_G1_adj", hf_only=True),
                "env_m1_adj_hf600": _cat_mean("intra_m1_G2_adj", hf_only=True),
                "env_m2_adj_hf600": _cat_mean("intra_m2_G5_adj", hf_only=True),
                "env_cross_m0_m2": _cat_mean("cross_m0_m2_same_n"),
                "fam_E0_E1_corr": float(np.mean(fam_corrs_01)),
                "fam_E0_E2_corr": float(np.mean(fam_corrs_02)),
                "fam_E1_E2_corr": float(np.mean(fam_corrs_12)),
                "osc_tot_vs_rem1k5k_corr": float(np.mean(osc_casc_corrs)),
            })

        obs_r = rows[-2]
        hyb_r = rows[-1]
        print(
            f"  [{cond}] Obs vs Hybrid | G14_coh={obs_r['g14_m0_med_coh']:.3f} vs {hyb_r['g14_m0_med_coh']:.3f} | "
            f"m0_hf_adj={obs_r['env_m0_adj_hf600']:+.3f} vs {hyb_r['env_m0_adj_hf600']:+.3f} | "
            f"pol_m1={obs_r['env_pol_m1']:+.3f} vs {hyb_r['env_pol_m1']:+.3f} | "
            f"osc-casc={obs_r['osc_tot_vs_rem1k5k_corr']:+.3f} vs {hyb_r['osc_tot_vs_rem1k5k_corr']:+.3f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    summary = {"audit_rows": rows}
    write_json(summary_path, summary)
    write_csv(OUT_DIR / "hybrid_model_coupling_audit.csv", rows)
    np.savez_compressed(cache_path, placeholder=np.array([1]))
    return {"summary": summary, "npz": {}}


# =============================================================================
# Plotting & Markdown Report Generation
# =============================================================================

def generate_figures_and_report(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    s4: dict[str, Any],
    s5: dict[str, Any] | None,
) -> None:
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure 1: Linear POD Projection & Coherence (G1<->G4, cross-family leakage, m=1->G7..10) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), layout="constrained")
    s1_rows = s1["summary"]["condition_rows"]
    m0_prof = s1["summary"]["m0_projection_profile"]
    f0 = np.array([r["freq_hz"] for r in m0_prof])
    g4_th_share = np.array([r["G4_share_of_m0"] for r in m0_prof])

    # Panel A: Theoretical G4 share vs observed G1<->G4 coherence at m=0 peaks
    ax = axes[0]
    ax.plot(f0, g4_th_share, "k--o", ms=3.5, lw=1.4, label=r"Theory $P_{4,(0,n)}^2 / (P_{1,(0,n)}^2+P_{4,(0,n)}^2)$")
    for c, col in [("0p07", "#1f77b4"), ("0p10", "#2ca02c"), ("0p15", "#ff7f0e"), ("0p20", "#d62728"), ("0p25", "#9467bd")]:
        pk = s1["summary"]["g14_peaks_by_cond"][c]
        ax.plot(pk["f_m0"], pk["coh_ens"], "o-", ms=3.5, lw=1.4, color=col, label=f"{c.replace('p','.')} Vpp")
    p95_ref = np.median(s1["summary"]["g14_peaks_by_cond"]["0p10"]["surr_p95"])
    ax.axhline(p95_ref, color="0.4", ls=":", lw=1.2, label=f"Surrogate 95% ({p95_ref:.3f})")
    ax.set(xlabel="m=0 Bessel frequency [Hz]", ylabel=r"Ensemble coherence $|\mathrm{Coh}_{14}|^2$ / theory share",
           title=r"(a) $G_1 \leftrightarrow G_4$ Shared $m=0$ Coherence", ylim=(0, 1.02))
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.grid(alpha=0.2)

    # Panel B: Cross-family coherence summary across forcing
    ax = axes[1]
    x_pos = np.arange(len(CONDITIONS))
    ax.plot(x_pos, [r["g14_m0_med_coh"] for r in s1_rows], "o-", lw=2, label=r"$G_1 \leftrightarrow G_4$ @ $m=0$ (med)")
    ax.plot(x_pos, [r["m0_vs_m2_max_coh"] for r in s1_rows], "s--", lw=1.6, label=r"$m=0 \leftrightarrow m=2$ max @ peaks")
    ax.plot(x_pos, [r["m0_vs_m1_max_coh"] for r in s1_rows], "^--", lw=1.6, label=r"$m=0 \leftrightarrow m=1$ max @ peaks")
    ax.plot(x_pos, [r["m1_vs_G7_10_max_coh"] for r in s1_rows], "d-", lw=1.6, label=r"$m=1 \leftrightarrow G_{7\text{--}10}$ max @ $m=1$")
    ax.plot(x_pos, [r["g23_m1_med_coh"] for r in s1_rows], "v:", lw=1.5, label=r"$G_2 \leftrightarrow G_3$ @ $m=1$ (med)")
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel=r"Ensemble coherence $|\mathrm{Coh}|^2$",
           title="(b) Linear Cross-Coordinate Coherence vs. Forcing", ylim=(0, 1.02))
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.2)

    # Panel C: 10x10 coherence matrix heatmap for 0p10 (50-1500 Hz mean)
    ax = axes[2]
    mat10 = s1["npz"]["coh50_1500_0p10"].copy()
    np.fill_diagonal(mat10, np.nan)
    im = ax.imshow(mat10, vmin=0.0, vmax=0.4, cmap="viridis")
    ax.set_xticks(range(10), [f"G{i+1}" for i in range(10)], fontsize=8)
    ax.set_yticks(range(10), [f"G{i+1}" for i in range(10)], fontsize=8)
    ax.set_title("(c) 0p10 Mean Coherence (50-1500 Hz)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, fig_dir, "fig1_linear_pod_projection_coherence")

    # --- Figure 2: Azimuthal Selection-Rule Cross-Bicoherence ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    s2_rows = s2["summary"]["channel_summary"]
    channels_plot = sorted(set(r["channel"] for r in s2_rows))
    ax = axes[0]
    for ch in channels_plot:
        sub = [next(r for r in s2_rows if r["condition"] == c and r["channel"] == ch) for c in CONDITIONS]
        ax.plot(x_pos, [r["max_b2_ens"] for r in sub], "o-", lw=1.5, ms=4, label=ch)
    ax.axhline(np.median([r["med_surr_ens_p95"] for r in s2_rows]), color="k", ls="--", lw=1.2, label="Median 95% null")
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel=r"Max ensemble $b^2$ (3x3 patch mean)",
           title=r"(a) Max Triadic Cross-Bicoherence ($m_3 = |m_1 \pm m_2|$)")
    ax.legend(fontsize=7.2, frameon=False, ncol=2)
    ax.grid(alpha=0.2)

    ax = axes[1]
    for cond, col in [("0p07", "#1f77b4"), ("0p10", "#2ca02c"), ("0p20", "#d62728"), ("0p25", "#9467bd")]:
        f_s = s2["npz"][f"{cond}_m1_701_into_m2_f"]
        b2_s = s2["npz"][f"{cond}_m1_701_into_m2_b2_ens"]
        ax.plot(f_s, b2_s, lw=1.2, color=col, label=f"{cond.replace('p','.')} Vpp")
    p95_s = s2["npz"]["0p10_m1_701_into_m2_p95_ens"]
    ax.plot(s2["npz"]["0p10_m1_701_into_m2_f"], p95_s, "k--", lw=1.1, label="0p10 95% null")
    ax.set(xlabel="Frequency $f$ [Hz]", ylabel=r"$b^2_{u_1,u_1\to u_2}(701\,\mathrm{Hz}, f)$",
           title=r"(b) Helical Slice $(+1, 701\,\mathrm{Hz}) + (+1, f) \to (+2)$", xlim=(50, 1500))
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    savefig(fig, fig_dir, "fig2_selection_rule_bicoherence")

    # --- Figure 3: 3-Family Envelope, Polarization & Timescale Decomposition ---
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), layout="constrained")
    s3_rows = s3["summary"]["category_rows"]

    def _get_cat(cat_name: str, key: str = "mean_r_full"):
        return [next(r[key] for r in s3_rows if r["condition"] == c and r["category"] == cat_name) for c in CONDITIONS]

    ax = axes[0]
    ax.plot(x_pos, _get_cat("intra_m0_G1_adj", "mean_r_hf600_full"), "o-", lw=2, label=r"$m=0$ ($G_1$) adj $\geq 600$ Hz")
    ax.plot(x_pos, _get_cat("intra_m1_G2_adj", "mean_r_hf600_full"), "s-", lw=2, label=r"$m=1$ ($G_2$) adj $\geq 600$ Hz")
    ax.plot(x_pos, _get_cat("intra_m2_G5_adj", "mean_r_hf600_full"), "^-", lw=2, label=r"$m=2$ ($G_5$) adj $\geq 600$ Hz")
    ax.plot(x_pos, _get_cat("cross_m0_m2_same_n", "mean_r_full"), "d--", lw=1.6, label=r"$m=0 \leftrightarrow m=2$ (same $n$)")
    ax.plot(x_pos, _get_cat("cross_m0_m1_near", "mean_r_full"), "v--", lw=1.6, label=r"$m=0 \leftrightarrow m=1$ (nearest)")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel="Mean envelope correlation $r$",
           title="(a) Intra- vs. Cross-Family Envelope Coupling")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(x_pos, _get_cat("pol_m1_G2_G3", "mean_r_full"), "o-", lw=2, label=r"$m=1$ ($G_2 \leftrightarrow G_3$) full")
    ax.plot(x_pos, _get_cat("pol_m1_lab_aligned", "mean_r_full"), "s--", lw=1.6, label=r"$m=1$ (lab $a_{1c} \leftrightarrow a_{1s}$)")
    ax.plot(x_pos, _get_cat("pol_m2_G5_G6", "mean_r_full"), "^-", lw=2, label=r"$m=2$ ($G_5 \leftrightarrow G_6$) full")
    ax.plot(x_pos, _get_cat("G1_vs_G4_m0", "mean_r_full"), "d-", lw=2, label=r"$G_1 \leftrightarrow G_4$ @ $m=0$ bands")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel="Mean envelope correlation $r$",
           title=r"(b) Doublet Polarization & $G_1 \leftrightarrow G_4$ Envelopes")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.2)

    ax = axes[2]
    ax.plot(x_pos, _get_cat("intra_m0_G1_adj", "mean_r_hf600_full"), "o-", lw=2, label=r"$m=0$ adj ($\geq 600$ Hz) full")
    ax.plot(x_pos, _get_cat("intra_m0_G1_adj", "mean_r_hf600_fast"), "o--", lw=1.8, label=r"$m=0$ adj fast ($>10$ Hz env)")
    ax.plot(x_pos, _get_cat("intra_m0_G1_adj", "mean_r_slow"), "o:", lw=1.8, label=r"$m=0$ adj slow ($\leq 10$ Hz env)")
    ax.plot(x_pos, _get_cat("pol_m1_G2_G3", "mean_r_fast"), "s--", lw=1.6, label=r"$m=1$ pol fast ($>10$ Hz env)")
    ax.plot(x_pos, _get_cat("pol_m1_G2_G3", "mean_r_slow"), "s:", lw=1.6, label=r"$m=1$ pol slow ($\leq 10$ Hz env)")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel="Mean envelope correlation $r$",
           title=r"(c) Timescale Separation (Fast $>10$ Hz vs. Slow $\leq 10$ Hz)")
    ax.legend(fontsize=7.3, frameon=False)
    ax.grid(alpha=0.2)
    savefig(fig, fig_dir, "fig3_bessel_envelope_timescales")

    # --- Figure 4: Oscillator <-> Remainder Quadrature Control & Envelope Flux ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    ax = axes[0]
    for cond, col in [("0p07", "#1f77b4"), ("0p10", "#2ca02c"), ("0p20", "#d62728")]:
        t_ms = s4["npz"][f"{cond}_lags_lin_ms"]
        obs_c = s4["npz"][f"{cond}_obs_lin_o_r"][0]
        sur_c = s4["npz"][f"{cond}_surr_lin_o_r"][0]
        ax.plot(t_ms, obs_c, "-", color=col, lw=1.8, label=f"{cond.replace('p','.')} obs $G_1$")
        ax.plot(t_ms, sur_c, "--", color=col, lw=1.3, label=f"{cond.replace('p','.')} $H_R/H_O$ null")
    ax.axvline(0, color="0.4", lw=0.8)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(xlabel="Lag $\\tau$ [ms] ($o_1$ leads $r_1$ for $\\tau>0$)", ylabel="Linear cross-correlation $R_{o_1,r_1}(\\tau)$",
           title=r"(a) Quadrature-Filter Null Control on $(o_1, r_1)$")
    ax.legend(fontsize=7.3, frameon=False, ncol=2)
    ax.grid(alpha=0.2)

    ax = axes[1]
    s4_rows = s4["summary"]["osc_rem_rows"]
    for o_grp, r_grp, lbl in [
        ("osc_m0_all", "rem_1k_5k_all", r"$o_{m=0} \leftrightarrow r_{1\text{--}5\mathrm{kHz}}$ (all)"),
        ("osc_m1_all", "rem_1k_5k_all", r"$o_{m=1} \leftrightarrow r_{1\text{--}5\mathrm{kHz}}$ (all)"),
        ("osc_m2_all", "rem_1k_5k_all", r"$o_{m=2} \leftrightarrow r_{1\text{--}5\mathrm{kHz}}$ (all)"),
        ("osc_m0_all", "rem_500_1500_G4", r"$o_{m=0} \leftrightarrow r_{G_4}$ (500--1500 Hz)"),
        ("osc_m1_all", "rem_1k_5k_G7_10", r"$o_{m=1} \leftrightarrow r_{G_{7\text{--}10}}$ (1--5 kHz)"),
    ]:
        vals = [next(r["r_full"] for r in s4_rows if r["condition"] == c and r["osc_group"] == o_grp and r["rem_group"] == r_grp) for c in CONDITIONS]
        ax.plot(x_pos, vals, "o-", lw=1.8, label=lbl)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
    ax.set(xlabel="Forcing [Vpp]", ylabel="Envelope correlation $r$",
           title=r"(b) Oscillator $\leftrightarrow$ Remainder Envelope Coupling")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(alpha=0.2)
    savefig(fig, fig_dir, "fig4_oscillator_remainder_coupling")

    # --- Figure 5: Observed vs Decoupled Hybrid Model Coupling Audit ---
    if s5 is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), layout="constrained")
        a_rows = s5["summary"]["audit_rows"]

        def _pair_series(key: str):
            obs_v = [next(r[key] for r in a_rows if r["condition"] == c and r["source"] == "observed_12x49k") for c in CONDITIONS]
            hyb_v = [next(r[key] for r in a_rows if r["condition"] == c and r["source"] == "hybrid_sde_12x49k") for c in CONDITIONS]
            return obs_v, hyb_v

        for ax, (key, title) in zip(axes, [
            ("g14_m0_med_coh", r"(a) $G_1 \leftrightarrow G_4$ Coherence @ $m=0$"),
            ("env_m0_adj_hf600", r"(b) $m=0$ Adjacent Envelope $r$ ($\geq 600$ Hz)"),
            ("osc_tot_vs_rem1k5k_corr", r"(c) Total Osc $\leftrightarrow$ $1\text{--}5$ kHz Rem $r$"),
        ]):
            ov, hv = _pair_series(key)
            ax.plot(x_pos, ov, "ko-", lw=2, label="Observed (12 x 49k)")
            ax.plot(x_pos, hv, "r^--", lw=2, label="Decoupled Hybrid SDE")
            ax.axhline(0, color="0.4", lw=0.8)
            ax.set_xticks(x_pos, [c.replace("p", ".") for c in CONDITIONS])
            ax.set(xlabel="Forcing [Vpp]", title=title)
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.2)
        axes[0].set_ylabel(r"Ensemble coherence $|\mathrm{Coh}_{14}|^2$")
        axes[1].set_ylabel("Mean envelope correlation $r$")
        axes[2].set_ylabel("Mean envelope correlation $r$")
        savefig(fig, fig_dir, "fig5_observed_vs_hybrid_audit")

    write_markdown_report(s1, s2, s3, s4, s5)


def write_markdown_report(
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    s4: dict[str, Any],
    s5: dict[str, Any] | None,
) -> Path:
    s1_rows = s1["summary"]["condition_rows"]
    s2_rows = s2["summary"]["channel_summary"]
    s2_top = s2["summary"]["top_triads"]
    s3_rows = s3["summary"]["category_rows"]
    s4_rem = s4["summary"]["remainder_coherence_rows"]
    s4_or = s4["summary"]["osc_rem_rows"]

    lines = [
        "# Bessel-Family and POD-Aware Coupling Analysis",
        "",
        "Re-evaluation of modal, triadic, envelope, and oscillator-remainder coupling across all 7 clean forcing conditions (`0p07`–`0p25`, 16 repetitions × 71,199 frames at 115.2 kHz) in the purified Global Shared POD basis ($G_1$–$G_{10}$) and 3-family Bessel decomposition ($m=0,1,2$).",
        "",
        "## Executive Summary: What Changes vs. the Earlier Coupling Analysis",
        "",
    ]

    # Compute crisp dynamic numbers for executive summary
    g14_med_0p07 = next(r["g14_m0_med_coh"] for r in s1_rows if r["condition"] == "0p07")
    g14_med_0p10 = next(r["g14_m0_med_coh"] for r in s1_rows if r["condition"] == "0p10")
    g14_med_0p20 = next(r["g14_m0_med_coh"] for r in s1_rows if r["condition"] == "0p20")
    g14_ge600_0p10 = next(r["g14_m0_ge600_mean_coh"] for r in s1_rows if r["condition"] == "0p10")
    m1_g710_max_0p10 = next(r["m1_vs_G7_10_max_coh"] for r in s1_rows if r["condition"] == "0p10")
    m0_m2_max_0p10 = next(r["m0_vs_m2_max_coh"] for r in s1_rows if r["condition"] == "0p10")

    n_sig_bico_ens = sum(r["n_fdr05_ens"] for r in s2_rows)
    n_sig_bico_rep = sum(r["n_fdr05_rep"] for r in s2_rows)
    max_bico_ens = max(r["max_b2_ens"] for r in s2_rows)

    def _s3(c, cat, key="mean_r_full"):
        return next(r[key] for r in s3_rows if r["condition"] == c and r["category"] == cat)

    def _s4(c, og, rg):
        item = next(r for r in s4_or if r["condition"] == c and r["osc_group"] == og and r["rem_group"] == rg)
        return item

    quad_surr_path = OUT_DIR / "cache" / "stage4_quad_surr_env.json"
    quad_surr = {}
    if quad_surr_path.exists():
        quad_surr = {row["cond"]: row for row in json.loads(quad_surr_path.read_text())}

    lines += [
        f"1. **Spatial separability & linear POD coupling (major revision):** Contrary to the earlier Mode-1-dominated conclusion that peaks cannot be separated spatially, $G_1$/$G_4$ ($m=0$), $G_2$/$G_3$ ($m=1$), and $G_5$/$G_6$ ($m=2$) cleanly isolate the three azimuthal families ($m=0 \\leftrightarrow m=2$ max coherence at `0p10` is only `{m0_m2_max_0p10:.3f}`). However, **$G_1$ and $G_4$ are linearly phase-locked ($\\cos\\Delta\\phi\\approx -0.99$, anti-phase) at the $m=0$ Bessel roots** (median ensemble coherence `{g14_med_0p07:.3f}` at `0p07`, `{g14_med_0p10:.3f}` at `0p10`, `{g14_ge600_0p10:.3f}` for $\\ge 600\\,\\mathrm{{Hz}}$ at `0p10`, dropping to `{g14_med_0p20:.3f}` at `0p20`) because both observe the same $J_0(k_{{0,n}}r)$ radial mode. Similarly, $m=1$ modes project linearly into the $m=3$/radial-dipole subspace $G_{{7\\text{{--}}10}}$ (max coherence `{m1_g710_max_0p10:.3f}` at `0p10`). Treating $G_4$ and $G_{{7\\text{{--}}10}}$ as uncoupled remainder therefore discards physical linear coherence.",
        f"2. **Triadic phase locking under azimuthal selection rules (strengthened & generalized):** Testing exact $m_3=|m_1\\pm m_2|$ real and helical channels across all 7 conditions using 224 pooled segments ($b^2_{{\\mathrm{{null}}}} \\sim 0.005$, 95% null $\\approx 0.02$) yields `{n_sig_bico_ens}` ensemble FDR $< 0.05$ triads and `{n_sig_bico_rep}` per-rep FDR $< 0.05$ triads out of $7 \\times 359$ triad-channels (max ensemble 3x3 patch $b^2 = {max_bico_ens:.4f}$). The earlier scalar/Mode-1 null result was not an artifact of azimuthal cancellation.",
        f"3. **Envelope & polarization coupling across families and timescales (replaces special-pair narrative):** At low forcing (`0p07`–`0p10`), the `651↔757` / `867↔982` Hz Mode-1 envelope correlation generalizes across **all** azimuthal families ($m=0$ adj $\\ge 600\\,$Hz: `{_s3('0p07','intra_m0_G1_adj','mean_r_hf600_full'):+.3f}` at `0p07`, `{_s3('0p10','intra_m0_G1_adj','mean_r_hf600_full'):+.3f}` at `0p10`; $m=1$: `{_s3('0p07','intra_m1_G2_adj','mean_r_hf600_full'):+.3f}` / `{_s3('0p10','intra_m1_G2_adj','mean_r_hf600_full'):+.3f}`; $m=2$: `{_s3('0p07','intra_m2_G5_adj','mean_r_hf600_full'):+.3f}` / `{_s3('0p10','intra_m2_G5_adj','mean_r_hf600_full'):+.3f}`), across orthogonal azimuthal families ($m=0\\leftrightarrow m=2$: `{_s3('0p07','cross_m0_m2_same_n'):+.3f}` at `0p07`), and between **same-frequency orthogonal doublet polarizations** ($G_2\\leftrightarrow G_3$: `{_s3('0p07','pol_m1_G2_G3'):+.3f}` at `0p07`, `{_s3('0p10','pol_m1_G2_G3'):+.3f}` at `0p10`, zero linear coherence). Importantly, fast $>10\\,$Hz bursts retain strong correlation (`{_s3('0p07','intra_m0_G1_adj','mean_r_hf600_fast'):+.3f}` at `0p07`, `{_s3('0p10','intra_m0_G1_adj','mean_r_hf600_fast'):+.3f}` at `0p10`) with lag peaks centered symmetrically at $\\tau = 0\\,\\mathrm{{ms}}$, so this is not merely drift across recordings; all modal envelope couplings collapse toward zero for $\\ge 0.15\\,\\mathrm{{Vpp}}$.",
        f"4. **Oscillator–remainder ($\\mathbf o \\leftrightarrow \\mathbf r$) coupling (disentangling filter artifact from cascade co-modulation):** Apparent `+0.39` to `+0.50` envelope correlation and `~0.4–0.6` antisymmetric lagged linear correlation between $\\mathbf o$ and `<500 Hz` remainder $\\mathbf r$ are quantitatively reproduced by independent phase-randomized Gaussian surrogates passed through the same $(H_R, H_O)$ quadrature filters. Once restricted to **disjoint high-frequency remainder bands** (where the quadrature surrogate null is `~0.00`), genuine synchronous zero-lag co-modulation emerges at low/moderate forcing: at `0p07`, `osc_m2 <-> 1-5 kHz` reaches `{_s4('0p07','osc_m2_all','rem_1k_5k_all')['r_full']:+.3f}` (fast `{_s4('0p07','osc_m2_all','rem_1k_5k_all')['r_fast']:+.3f}`), at `0p10` `{_s4('0p10','osc_m2_all','rem_1k_5k_all')['r_full']:+.3f}` (fast `{_s4('0p10','osc_m2_all','rem_1k_5k_all')['r_fast']:+.3f}`), and `osc_m0_hf <-> 5-20 kHz` reaches `{_s4('0p07','osc_m0_hf','rem_5k_20k_all')['r_full']:+.3f}` (`0p07`) to `{_s4('0p20','osc_m0_hf','rem_5k_20k_all')['r_full']:+.3f}` (`0p20`). Decoupled `PureNeuralSDE` hybrid rollouts miss `G1<->G4` coherence, modal envelope synchronization, and this oscillator–cascade correlation.",
        "",
        "---",
        "",
        "## 1. Linear POD Projection & 10×10 Coherence",
        "",
        "| Cond | $G_1\\leftrightarrow G_4$ @ $m=0$ med | $G_1\\leftrightarrow G_4$ ($\\ge 600\\,$Hz) | $G_1\\leftrightarrow G_4$ $\\cos\\Delta\\phi$ | $G_2\\leftrightarrow G_3$ med | $G_5\\leftrightarrow G_6$ med | $m=0\\leftrightarrow m=2$ max | $m=0\\leftrightarrow m=1$ max | $m=1\\leftrightarrow G_{7\\text{--}10}$ max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s1_rows:
        lines.append(
            f"| `{r['condition']}` | {r['g14_m0_med_coh']:.3f} | {r['g14_m0_ge600_mean_coh']:.3f} | {r['g14_m0_med_cos_phase']:+.3f} | "
            f"{r['g23_m1_med_coh']:.3f} | {r['g56_m2_med_coh']:.3f} | {r['m0_vs_m2_max_coh']:.3f} | "
            f"{r['m0_vs_m1_max_coh']:.3f} | {r['m1_vs_G7_10_max_coh']:.3f} |"
        )

    lines += [
        "",
        "![Linear POD Projection and Coherence](figures/fig1_linear_pod_projection_coherence.png)",
        "",
        "## 2. Azimuthal Selection-Rule Cross-Bicoherence ($m_3 = |m_1 \\pm m_2|$)",
        "",
        "| Cond | Channel | Triads | Max $b^2_{\\mathrm{ens}}$ | Med Null p95 | FDR<0.05 (ens) | Max $b^2_{\\mathrm{rep}}$ | FDR<0.05 (rep) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s2_rows:
        lines.append(
            f"| `{r['condition']}` | {r['channel']} | {r['n_triads']} | {r['max_b2_ens']:.4f} | {r['med_surr_ens_p95']:.4f} | "
            f"{r['n_fdr05_ens']} | {r['max_b2_rep']:.4f} | {r['n_fdr05_rep']} |"
        )

    if s2_top:
        lines += [
            "",
            "### Top Individual Triads ($b^2_{\\mathrm{ens}} > 0.06$ or FDR $< 0.10$)",
            "",
            "| Cond | Channel | Triad $(f_1 + f_2 \\to f_3)$ [Hz] | $\\Delta f$ [Hz] | $b^2_{\\mathrm{ens}}$ (3x3 mean / max) | Null p95 | FDR (ens) |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for t in s2_top[:20]:
            lines.append(
                f"| `{t['condition']}` | {t['channel']} | {t['f1_hz']:.1f} + {t['f2_hz']:.1f} -> {t['f3_hz']:.1f} | "
                f"{t['detuning_hz']:+.1f} | {t['b2_ens_patch_mean']:.4f} / {t['b2_ens_patch_max']:.4f} | "
                f"{t['surr_ens_p95']:.4f} | {t['fdr_ens']:.4f} |"
            )
    else:
        lines += [
            "",
            "> **Zero individual triads** across all 7 conditions × 359 triad-channels reached either `FDR < 0.10` or ensemble 3×3 patch-mean $b^2_{\\mathrm{ens}} > 0.06$.",
        ]

    lines += [
        "",
        "![Selection-Rule Cross-Bicoherence](figures/fig2_selection_rule_bicoherence.png)",
        "",
        "## 3. 3-Family Envelope, Polarization & Timescale Coupling",
        "",
        "| Cond | $G_1\\leftrightarrow G_4$ @ $m=0$ | Pol $m=1$ ($G_2\\leftrightarrow G_3$) | Pol $m=1$ (lab) | Pol $m=2$ ($G_5\\leftrightarrow G_6$) | $m=0$ adj ($\\ge 600$Hz) | $m=0$ adj fast / slow | $m=1$ adj ($\\ge 600$Hz) | $m=2$ adj ($\\ge 600$Hz) | $m=0\\leftrightarrow m=2$ | $m=0\\leftrightarrow m=1$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CONDITIONS:
        lines.append(
            f"| `{c}` | {_s3(c,'G1_vs_G4_m0'):+.3f} | {_s3(c,'pol_m1_G2_G3'):+.3f} | {_s3(c,'pol_m1_lab_aligned'):+.3f} | "
            f"{_s3(c,'pol_m2_G5_G6'):+.3f} | {_s3(c,'intra_m0_G1_adj','mean_r_hf600_full'):+.3f} | "
            f"{_s3(c,'intra_m0_G1_adj','mean_r_hf600_fast'):+.3f} / {_s3(c,'intra_m0_G1_adj','mean_r_slow'):+.3f} | "
            f"{_s3(c,'intra_m1_G2_adj','mean_r_hf600_full'):+.3f} | "
            f"{_s3(c,'intra_m2_G5_adj','mean_r_hf600_full'):+.3f} | {_s3(c,'cross_m0_m2_same_n'):+.3f} | {_s3(c,'cross_m0_m1_near'):+.3f} |"
        )

    # Multiple-testing summary + Train-vs-heldout reproducibility + Lag-symmetry check
    lines += [
        "",
        "### Multiple-Testing (FDR vs. Holm) & Out-of-Sample Consistency across Structured Categories",
        "",
        "| Cond | Total FDR<0.05 (full / fast) | Total Holm<0.05 (full) | $G_1\\leftrightarrow G_4$ train/held $r$ | $m=0$ adj train/held $r$ | $m=0\\leftrightarrow m=2$ train/held $r$ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in CONDITIONS:
        c_cats = [r for r in s3_rows if r["condition"] == c and r["category"] != "pol_m1_lab_aligned"]
        tot_fdr_full = sum(r["n_sig_fdr05_full"] for r in c_cats)
        tot_fdr_fast = sum(r["n_sig_fdr05_fast"] for r in c_cats)
        tot_holm_full = sum(r["n_sig_holm05_full"] for r in c_cats)
        tot_pairs = sum(r["n_pairs"] for r in c_cats)
        lines.append(
            f"| `{c}` | {tot_fdr_full}/{tot_pairs} ({tot_fdr_fast}) | {tot_holm_full}/{tot_pairs} | "
            f"{_s3(c,'G1_vs_G4_m0','train_vs_heldout_corr'):.3f} | {_s3(c,'intra_m0_G1_adj','train_vs_heldout_corr'):.3f} | "
            f"{_s3(c,'cross_m0_m2_same_n','train_vs_heldout_corr'):.3f} |"
        )

    lines += [
        "",
        "### Lag-Symmetry Check on Modal Envelope Pairs (`0p07`–`0p20`)",
        "",
        "| Cond | Pair | $R(0)$ | $\\tau_{\\mathrm{peak}}$ [ms] | $R(\\tau_{\\mathrm{peak}})$ | $\\max|R(+\\tau)-R(-\\tau)|$ |",
        "|---|---|---:|---:|---:|---:|",
    ]
    s3_npz = s3["npz"]
    for c in ("0p07", "0p10", "0p15", "0p20"):
        lags_ms = s3_npz[f"{c}_lags_ms"]
        mid = len(lags_ms) // 2
        for lname, desc in [
            ("m0_870_988", "$m=0$ ($G_1$) 870 <-> 988 Hz"),
            ("m1_812_928", "$m=1$ ($G_2$) 812 <-> 928 Hz"),
            ("m2_868_986", "$m=2$ ($G_5$) 868 <-> 986 Hz"),
            ("pol_m1_701", "Pol $m=1$ ($G_2\\leftrightarrow G_3$) 701 Hz"),
        ]:
            curve = s3_npz[f"{c}_lag_{lname}"]
            asym = float(np.max(np.abs(curve[mid + 1:] - curve[:mid][::-1])))
            pk_i = int(np.argmax(curve))
            lines.append(
                f"| `{c}` | {desc} | {curve[mid]:+.3f} | {lags_ms[pk_i]:+.1f} | {curve[pk_i]:+.3f} | {asym:.3f} |"
            )

    lines += [
        "",
        "![Bessel Envelope Coupling and Timescales](figures/fig3_bessel_envelope_timescales.png)",
        "",
        "## 4. Oscillator–Remainder ($\\mathbf o \\leftrightarrow \\mathbf r$) & Remainder Coherence",
        "",
        "### Remainder Cross-Coordinate Coherence",
        "",
        "| Cond | $G_1\\leftrightarrow G_4$ (<500Hz) | $G_1\\leftrightarrow G_4$ (500-1500) | $G_1\\leftrightarrow G_4$ (1.5-5k) | $G_2\\leftrightarrow G_3$ (500-1500) | $G_5\\leftrightarrow G_6$ (500-1500) | $G_{2,3}\\leftrightarrow G_{7\\text{--}10}$ max | Off-diag mean (1.5-5k) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in s4_rem:
        lines.append(
            f"| `{r['condition']}` | {r['rem_G1_G4_lt500']:.3f} | {r['rem_G1_G4_500_1500']:.3f} | {r['rem_G1_G4_1500_5k']:.3f} | "
            f"{r['rem_G2_G3_500_1500']:.3f} | {r['rem_G5_G6_500_1500']:.3f} | {r['rem_G23_vs_G7_10_max_500_1500']:.3f} | {r['rem_offdiag_mean_1500_5k']:.3f} |"
        )

    if quad_surr:
        lines += [
            "",
            "### Quadrature-Filter Surrogate Control (`Observed` vs. Independent Gaussian Surrogate through $(H_R, H_O)$)",
            "",
            "| Cond | $G_1$ lin $\\max|R_{\\mathrm{obs}}|$ / $\\max|R_{\\mathrm{surr}}|$ | $\\mathbf{o}_{\\mathrm{tot}}\\leftrightarrow\\mathbf{r}_{<500}$ Obs / Surr | $o_{m=0}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ Obs / Surr | $o_{m=1}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ Obs / Surr | $o_{m=2}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ Obs / Surr | $o_{m=0,\\mathrm{hf}}\\leftrightarrow r_{5\\text{--}20\\mathrm{k}}$ Obs / Surr |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        s4_npz = s4["npz"]
        for c in CONDITIONS:
            qs = quad_surr[c]
            max_lin_obs = float(np.max(np.abs(s4_npz[f"{c}_obs_lin_o_r"][0])))
            max_lin_sur = float(np.max(np.abs(s4_npz[f"{c}_surr_lin_o_r"][0])))
            lines.append(
                f"| `{c}` | {max_lin_obs:.3f} / {max_lin_sur:.3f} | "
                f"{_s4(c,'osc_total','rem_lt500_all')['r_full']:+.3f} / {qs['tot_lt500']:+.3f} | "
                f"{_s4(c,'osc_m0_all','rem_1k_5k_all')['r_full']:+.3f} / {qs['m0_1k5k']:+.3f} | "
                f"{_s4(c,'osc_m1_all','rem_1k_5k_all')['r_full']:+.3f} / {qs['m1_1k5k']:+.3f} | "
                f"{_s4(c,'osc_m2_all','rem_1k_5k_all')['r_full']:+.3f} / {qs['m2_1k5k']:+.3f} | "
                f"{_s4(c,'osc_m0_hf','rem_5k_20k_all')['r_full']:+.3f} / {qs['m0hf_5k20k']:+.3f} |"
            )

    lines += [
        "",
        "### Key Disjoint Oscillator–Remainder Envelope Correlations (Full vs. Fast $>10$ Hz) & Lag Peak",
        "",
        "| Cond | $o_{m=0}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ | $o_{m=1}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ | $o_{m=2}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ | $o_{m=0,\\mathrm{hf}}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ | $o_{m=0,\\mathrm{hf}}\\leftrightarrow r_{5\\text{--}20\\mathrm{k}}$ | $o_{m=2}\\leftrightarrow r_{G_{7\\text{--}10}}$ (500-1.5k) | $o_{m=2}\\leftrightarrow r_{1\\text{--}5\\mathrm{k}}$ $\\tau_{\\mathrm{pk}}$ [ms] / asym |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    def _s4_fmt(c, og, rg):
        item = _s4(c, og, rg)
        return f"{item['r_full']:+.3f} ({item['r_fast']:+.3f})"
    s4_npz = s4["npz"]
    for c in CONDITIONS:
        lags_e = s4_npz[f"{c}_lags_env_ms"]
        mid_e = len(lags_e) // 2
        crv_e = s4_npz[f"{c}_envlag_osc_m2_all_rem_1k_5k_all"]
        pk_e = int(np.argmax(crv_e))
        asym_e = float(np.max(np.abs(crv_e[mid_e + 1:] - crv_e[:mid_e][::-1])))
        lines.append(
            f"| `{c}` | {_s4_fmt(c,'osc_m0_all','rem_1k_5k_all')} | {_s4_fmt(c,'osc_m1_all','rem_1k_5k_all')} | "
            f"{_s4_fmt(c,'osc_m2_all','rem_1k_5k_all')} | {_s4_fmt(c,'osc_m0_hf','rem_1k_5k_all')} | "
            f"{_s4_fmt(c,'osc_m0_hf','rem_5k_20k_all')} | {_s4_fmt(c,'osc_m2_all','rem_500_1500_G7_10')} | "
            f"{lags_e[pk_e]:+.1f} / {asym_e:.3f} |"
        )

    lines += [
        "",
        "![Oscillator Remainder Coupling](figures/fig4_oscillator_remainder_coupling.png)",
        "",
    ]

    if s5 is not None:
        a_rows = s5["summary"]["audit_rows"]
        lines += [
            "## 5. Observed Data vs. Uncoupled PureNeuralSDE Hybrid Rollouts",
            "",
            "| Cond | Source | $G_1\\leftrightarrow G_4$ @ $m=0$ | $m=1\\leftrightarrow G_{7\\text{--}10}$ max | $m=0$ adj ($\\ge 600$Hz) | Pol $m=1$ | $\\mathrm{Corr}(E_{m=1},E_{m=2})$ | $\\mathrm{Corr}(E_{\\mathrm{osc}}, E_{1\\text{--}5\\mathrm{k}})$ |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in a_rows:
            lines.append(
                f"| `{r['condition']}` | `{r['source']}` | {r['g14_m0_med_coh']:.3f} | {r['m1_vs_G7_10_max_coh']:.3f} | {r['env_m0_adj_hf600']:+.3f} | "
                f"{r['env_pol_m1']:+.3f} | {r['fam_E1_E2_corr']:+.3f} | {r['osc_tot_vs_rem1k5k_corr']:+.3f} |"
            )
        lines += [
            "",
            "![Observed vs Hybrid Rollout Audit](figures/fig5_observed_vs_hybrid_audit.png)",
            "",
        ]

    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote Markdown report to {report_path}", flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-rollouts", action="store_true", help="Skip Stage 5 GPU model rollouts.")
    parser.add_argument("--only-stage", type=int, default=0, help="Run specific stage 1..5 (0 = all).")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    modes_3d, x_m, y_m = load_global_pod_grid()

    s1 = s2 = s3 = s4 = s5 = None
    if args.only_stage in (0, 1):
        s1 = run_stage1_linear_coherence(modes_3d, x_m, y_m, cache_dir)
    if args.only_stage in (0, 2):
        s2 = run_stage2_bicoherence(modes_3d, x_m, y_m, cache_dir)
    if args.only_stage in (0, 3):
        s3 = run_stage3_envelopes(modes_3d, x_m, y_m, cache_dir)
    if args.only_stage in (0, 4):
        s4 = run_stage4_osc_rem_coupling(cache_dir)
    if args.only_stage in (0, 5) and not args.skip_rollouts:
        s5 = run_stage5_hybrid_audit(cache_dir)

    if args.only_stage == 0:
        generate_figures_and_report(s1, s2, s3, s4, s5)


if __name__ == "__main__":
    main()
