"""Unit tests for scripts/diagnostics/bessel_pod_coupling_lib.py."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.diagnostics.bessel_pod_coupling_lib import (
    apply_aligned_frame,
    apply_quadrature_split,
    build_aligned_frame_transform,
    compute_bessel_pod_overlap,
    compute_cross_bicoherence_triples,
    ensemble_coherence_matrix,
    enumerate_bessel_triads,
    lag_cross_correlation,
    pairwise_corr_with_aggregate_null,
    phase_randomize_independent,
    segment_fft,
    split_envelope_timescales,
)


def _synthetic_pod_grid(nx: int = 40, ny: int = 40, length_m: float = 3.12e-4):
    x_m = np.linspace(0.0, length_m, nx)
    y_m = np.linspace(0.0, length_m, ny)
    xm = x_m - x_m.mean()
    ym = y_m - y_m.mean()
    xx, yy = np.meshgrid(xm, ym)
    rr2 = xx**2 + yy**2

    def unit(z):
        return z / np.linalg.norm(z)

    # Rotate dipole pair by 25 deg and saddle pair by 90 deg to mimic arbitrary POD axes
    th1 = np.deg2rad(-25.0)
    g1 = unit(np.ones_like(xx))
    # Gram-Schmidt g4 orthogonal to g1
    g4_raw = rr2 - np.mean(rr2)
    g4 = unit(g4_raw - np.sum(g4_raw * g1) * g1)
    g2 = unit(np.cos(th1) * xx + np.sin(th1) * yy)
    g3 = unit(-np.sin(th1) * xx + np.cos(th1) * yy)
    g5 = unit(-2.0 * xx * yy)
    g6 = unit(xx**2 - yy**2)
    # Remaining 4 orthogonalized higher-order modes
    c3 = unit(xx**3 - 3 * xx * yy**2)
    c3 = unit(c3 - np.sum(c3 * g2) * g2 - np.sum(c3 * g3) * g3)
    s3 = unit(3 * xx**2 * yy - yy**3)
    s3 = unit(s3 - np.sum(s3 * g2) * g2 - np.sum(s3 * g3) * g3 - np.sum(s3 * c3) * c3)
    g9 = unit((xx**2 + yy**2) ** 2)
    for prev in (g1, g4, g5, g6):
        g9 = unit(g9 - np.sum(g9 * prev) * prev)
    g10 = unit(xx * (xx**2 + yy**2) - 0.5 * (xx**3 - 3 * xx * yy**2))
    for prev in (g2, g3, c3, s3):
        g10 = unit(g10 - np.sum(g10 * prev) * prev)

    modes_3d = np.stack([g1, g2, g3, g4, g5, g6, c3, s3, g9, g10], axis=0)
    return modes_3d, x_m, y_m


def test_aligned_frame_and_bessel_overlap():
    modes_3d, x_m, y_m = _synthetic_pod_grid()
    align = build_aligned_frame_transform(modes_3d, x_m, y_m)
    assert np.allclose(align["q_m1"].T @ align["q_m1"], np.eye(2), atol=1e-12)
    assert np.allclose(align["q_m2"].T @ align["q_m2"], np.eye(2), atol=1e-12)
    assert abs(align["m1_overlap_after"][0, 0]) > 0.99
    assert abs(align["m2_overlap_after"][0, 0]) > 0.99

    ov = compute_bessel_pod_overlap(modes_3d, x_m, y_m, max_m=2, n_radial=6)
    p_win = ov["P_window"]
    # m=0 should project onto G1 and G4 only
    m0_cols = [i for i, c in enumerate(ov["catalog"]) if c["m"] == 0]
    assert np.all(np.abs(p_win[0, m0_cols]) > 0.9)
    assert np.all(np.abs(p_win[1, m0_cols]) < 1e-6)
    assert np.all(np.abs(p_win[4, m0_cols]) < 1e-6)
    # m=1 should project onto G2, G3 (and cubic tail in G7, G8)
    m1_cols = [i for i, c in enumerate(ov["catalog"]) if c["m"] == 1]
    assert np.all(p_win[1, m1_cols] ** 2 + p_win[2, m1_cols] ** 2 > 0.98)


def test_helical_cross_bicoherence_selection_rules():
    """Verify (m=+1)+(m=+1)->(m=+2) and (+1)+(-1)->0 are detected while uncoupled channels stay at null."""
    fs = 7200.0
    n_t = 4450
    rng = np.random.default_rng(123)
    modes_3d, x_m, y_m = _synthetic_pod_grid()
    align = build_aligned_frame_transform(modes_3d, x_m, y_m)

    f1, f2 = 210.9375, 351.5625  # exact FFT bins at nperseg=1024, fs=7200 (df = 7.03125 Hz)
    f3 = f1 + f2
    t = np.arange(n_t) / fs
    reps = []
    for _ in range(8):
        p1 = rng.uniform(0, 2 * np.pi)
        p2 = rng.uniform(0, 2 * np.pi)
        p1_cw = rng.uniform(0, 2 * np.pi)
        p2_cw = rng.uniform(0, 2 * np.pi)
        # CCW dipole waves at f1, f2 + CW dipole at f2 -> quadratic product creates CCW m=2 at f3 and m=0 at f3
        # Working directly in lab frame first, then mapping to POD coords
        a1c = np.cos(2 * np.pi * f1 * t + p1) + np.cos(2 * np.pi * f2 * t + p2) + np.cos(2 * np.pi * f2 * t + p2_cw)
        a1s = np.sin(2 * np.pi * f1 * t + p1) + np.sin(2 * np.pi * f2 * t + p2) - np.sin(2 * np.pi * f2 * t + p2_cw)
        # Product of (f1 CCW) and (f2 CCW) gives m=+2 at f1+f2 with phase p1+p2
        a2c = 0.5 * np.cos(2 * np.pi * f3 * t + p1 + p2) + 0.1 * rng.normal(size=n_t)
        a2s = 0.5 * np.sin(2 * np.pi * f3 * t + p1 + p2) + 0.1 * rng.normal(size=n_t)
        # Product of (f1 CCW) and (f2 CW) gives m=0 at f1+f2 with phase p1 - p2_cw? Note sign:
        # cos(th - w1 t - p1) * cos(th + w2 t + p2_cw) = 0.5 cos((w1+w2)t + p1 + p2_cw) + ...
        a0 = 0.5 * np.cos(2 * np.pi * f3 * t + p1 + p2_cw) + 0.1 * rng.normal(size=n_t)

        # Map lab frame back to POD coordinates using transpose of alignment
        m1_pod = np.column_stack([a1c, a1s]) @ align["q_m1"].T
        m2_pod = np.column_stack([a2c, a2s]) @ align["q_m2"].T
        arr = np.zeros((n_t, 10))
        arr[:, 0] = a0
        arr[:, [1, 2]] = m1_pod
        arr[:, [4, 5]] = m2_pod
        reps.append(arr)

    frames = [apply_aligned_frame(r, align) for r in reps]
    freqs, u1_s = segment_fft([f["u1"][:, None] for f in frames], fs, nperseg=1024, noverlap=768, complex_full=True)
    _, u1c_s = segment_fft([np.conj(f["u1"])[:, None] for f in frames], fs, nperseg=1024, noverlap=768, complex_full=True)
    _, u2_s = segment_fft([f["u2"][:, None] for f in frames], fs, nperseg=1024, noverlap=768, complex_full=True)
    _, a0_s = segment_fft([f["a0"][:, None] for f in frames], fs, nperseg=1024, noverlap=768, complex_full=True)

    k1 = int(round(f1 / (fs / 1024)))
    k2 = int(round(f2 / (fs / 1024)))
    k3 = k1 + k2
    res_112 = compute_cross_bicoherence_triples(
        u1_s[..., 0], u1_s[..., 0], u2_s[..., 0], np.array([k1]), np.array([k2]), np.array([k3]), n_surrogates=100
    )
    assert res_112["b2_ens"][0] > 0.85 and res_112["p_ens"][0] < 0.02

    res_110 = compute_cross_bicoherence_triples(
        u1_s[..., 0], u1c_s[..., 0], a0_s[..., 0], np.array([k1]), np.array([k2]), np.array([k3]), n_surrogates=100
    )
    assert res_110["b2_ens"][0] > 0.75 and res_110["p_ens"][0] < 0.02

    # Wrong chirality (+1 + +1 -> -2) should be at noise floor
    u2c_s = np.conj(u2_s)  # not needed, test a0*a0 -> a0 at uncorrelated frequencies
    res_null = compute_cross_bicoherence_triples(
        a0_s[..., 0], a0_s[..., 0], a0_s[..., 0], np.array([k1]), np.array([k2]), np.array([k3]), n_surrogates=100
    )
    assert res_null["b2_ens"][0] < 0.25


def test_quadrature_filter_zero_lag_vs_lagged_correlation():
    """Doubly complementary filter enforces zero lag-0 corr(r,o)=0 but nonzero lag != 0 even for pure noise."""
    fs = 115200.0
    n_t = 65536
    rng = np.random.default_rng(7)
    # Band-limited noise inside [50, 1500] Hz mimicking low-mode energy distribution
    from scipy.signal import butter, sosfiltfilt
    sos_bp = butter(4, [50.0, 1500.0], btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos_bp, rng.normal(size=(n_t, 2)), axis=0)
    f_w = np.linspace(0.0, fs / 2.0, 4000)
    p_x = np.ones((len(f_w), 2))
    p_x[:, 0] += 20.0 * np.exp(-0.5 * ((f_w - 200.0) / 40.0) ** 2)
    b_w = np.ones((len(f_w), 2)) * 0.2
    b_w[f_w > 500.0, :] = 1.0

    r_out, o_out = apply_quadrature_split(x, fs, f_w, p_x, b_w)
    assert np.allclose(r_out + o_out, x, atol=1e-10)
    zero_lag = np.corrcoef(r_out[:, 0], o_out[:, 0])[0, 1]
    assert abs(zero_lag) < 1e-10
    lags = np.array([-200, -100, -40, 0, 40, 100, 200])
    lag_c = lag_cross_correlation(o_out[:, 0], r_out[:, 0], lags)
    assert np.max(np.abs(lag_c)) > 0.15  # nonzero antisymmetric quadrature lag correlation purely from H_R, H_O!
    assert np.allclose(lag_c[:3], -lag_c[4:][::-1], atol=0.02)

    # Phase randomization preserves zero-lag orthogonality and spectrum
    x_surr = phase_randomize_independent(x, rng)
    r_s, o_s = apply_quadrature_split(x_surr, fs, f_w, p_x, b_w)
    assert abs(np.corrcoef(r_s[:, 0], o_s[:, 0])[0, 1]) < 1e-10


def test_ensemble_coherence_and_envelope_helpers():
    rng = np.random.default_rng(99)
    fs = 1000.0
    n_t = 4096
    t = np.arange(n_t) / fs
    reps = []
    for _ in range(6):
        s_common = np.sin(2 * np.pi * 120.0 * t + rng.uniform(0, 2 * np.pi))
        c0 = s_common + 0.1 * rng.normal(size=n_t)
        c1 = -0.5 * s_common + 0.1 * rng.normal(size=n_t)  # pi out of phase
        c2 = rng.normal(size=n_t)
        reps.append(np.column_stack([c0, c1, c2]))
    freqs, specs = segment_fft(reps, fs, nperseg=512, noverlap=256, complex_full=False)
    res = ensemble_coherence_matrix(specs, n_surrogates=50)
    idx120 = int(np.argmin(np.abs(freqs - 120.0)))
    assert res["coh_ens"][idx120, 0, 1] > 0.9
    assert np.cos(res["cross_phase_rad"][idx120, 0, 1]) < -0.95
    assert res["coh_ens"][idx120, 0, 2] < 0.25

    # Timescale split & aggregate null test
    env_reps = []
    for _ in range(6):
        slow = 1.0 + 0.5 * np.sin(2 * np.pi * 1.5 * np.arange(500) / 500.0)
        e0 = slow + 0.2 * rng.normal(size=500)
        e1 = slow + 0.2 * rng.normal(size=500)
        e2 = rng.normal(size=500)
        env_reps.append(np.column_stack([e0, e1, e2]))
    pairs = np.array([[0, 1], [0, 2]])
    out = pairwise_corr_with_aggregate_null(env_reps, pairs, fs_env=500.0, n_null_per_rep=50, n_agg_draws=200)
    assert out["mean_r"][0] > 0.6 and out["p_holm"][0] < 0.05
    assert abs(out["mean_r"][1]) < 0.2

    sl, fa = split_envelope_timescales(env_reps[0], fs_env=500.0, cutoff_hz=10.0)
    assert np.std(sl[:, 0]) > np.std(fa[:, 0]) * 0.5


def test_enumerate_triads_selection_rule():
    modes = [
        {"m": 0, "n_label": 2, "k_rad_per_m": 1400.0, "frequency_hz": 100.0},
        {"m": 1, "n_label": 3, "k_rad_per_m": 1400.0, "frequency_hz": 100.0},
        {"m": 2, "n_label": 2, "k_rad_per_m": 2200.0, "frequency_hz": 200.0},
        {"m": 3, "n_label": 1, "k_rad_per_m": 2200.0, "frequency_hz": 200.0},
    ]
    triads = enumerate_bessel_triads(modes, max_detuning_hz=5.0, f_min_hz=50.0, f_max_hz=300.0)
    # (m=0,100) + (m=1,100) -> m=1 at 200 (none); (m=1,100)+(m=1,100)->m=2 at 200 (valid!); m=3 at 200 (invalid for 1+1!)
    assert any((t["m1"], t["m2"], t["m3"]) == (1, 1, 2) for t in triads)
    assert not any((t["m1"], t["m2"], t["m3"]) == (1, 1, 3) for t in triads)
