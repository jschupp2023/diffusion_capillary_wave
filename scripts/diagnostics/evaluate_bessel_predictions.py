"""Rigorously evaluate the theoretical Bessel boundary-mode predictions against
the empirical peak frequencies detected in the median POD spectra for:
1. Mode 1 (m=0 Piston Family)
2. Modes 2 & 3 (m=1 Tilt Family)
3. Modes 5 & 6 (m=2 Saddle Family)
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.special import jn_zeros, jnp_zeros

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'runs/clean_production/0p10/remainder_data/data'
OUT_DIR = ROOT / 'thesis_notes/figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load data and compute median PSD across all 16 repetitions
rep_files = sorted(list(DATA_DIR.glob('*_full.npy')))
fs_native = 115200.004
down = 16
fs = fs_native / down  # 7200 Hz
nperseg = 4096

all_psd = []
for f in rep_files:
    full = np.load(f)[:, :10]
    c_dec = signal.decimate(full, down, ftype='fir', zero_phase=True, axis=0)
    freqs, p = signal.welch(c_dec, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=0)
    all_psd.append(p)

median_psd = np.median(all_psd, axis=0)  # (n_freqs, 10)

# Physical parameters of the droplet
sigma = 0.0728  # Surface tension [N/m]
rho = 998.0     # Density [kg/m^3]
g = 9.81        # Gravity [m/s^2]
R = 4.7588e-3   # Implied container/droplet radius [m] from audited basin analysis

def dispersion(k):
    omega = np.sqrt(g * k + (sigma / rho) * k**3)
    return omega / (2 * np.pi)

# Bessel roots for Neumann boundary conditions (free contact line / unpinned slope)
# m=0: zeros of J'_0 = zeros of J_1
z0 = jn_zeros(1, 15)
# m=1: zeros of J'_1
z1 = jnp_zeros(1, 15)
# m=2: zeros of J'_2
z2 = jnp_zeros(2, 15)

f0_th = dispersion(z0 / R)
f1_th = dispersion(z1 / R)
f2_th = dispersion(z2 / R)

# Median PSD curves
p1 = median_psd[:, 0]
p23 = 0.5 * (median_psd[:, 1] + median_psd[:, 2])
p56 = 0.5 * (median_psd[:, 4] + median_psd[:, 5])

# Peak detector
def detect_peaks(f, p, prom=0.35, dist_hz=35):
    dist_bins = int(dist_hz / (f[1] - f[0]))
    mask = (f >= 55) & (f <= 1050)
    f_sub = f[mask]
    p_sub = np.log10(p[mask])
    peaks, props = signal.find_peaks(p_sub, prominence=prom, distance=dist_bins)
    return f_sub[peaks], p[mask][peaks]

pk1, val1 = detect_peaks(freqs, p1, prom=0.35, dist_hz=45)
pk23, val23 = detect_peaks(freqs, p23, prom=0.35, dist_hz=45)
pk56, val56 = detect_peaks(freqs, p56, prom=0.30, dist_hz=45)

# Align detected peaks with nearest theoretical Bessel roots
def match_peaks(detected, theoretical, max_diff=30.0):
    matched = []
    for d in detected:
        diffs = np.abs(theoretical - d)
        idx = np.argmin(diffs)
        if diffs[idx] <= max_diff:
            matched.append((d, theoretical[idx], theoretical[idx] - d, (theoretical[idx] - d)/d * 100, idx))
        else:
            matched.append((d, np.nan, np.nan, np.nan, -1))
    return matched

match1 = match_peaks(pk1, f0_th)
match23 = match_peaks(pk23, f1_th)
match56 = match_peaks(pk56, f2_th)

# Print detailed tables
print("=" * 80)
print(f"THEORETICAL BESSEL EIGENMODE COMPARISON (R = {R*1e3:.3f} mm, sigma = {sigma} N/m)")
print("=" * 80)

def print_table(name, matches, f_th, m_order):
    print(f"\n--- {name} (Azimuthal Order m={m_order}) ---")
    print(f"{'Detected [Hz]':>14} | {'Theory [Hz]':>12} | {'Diff [Hz]':>10} | {'Rel Err [%]':>12} | {'Root Index':>10}")
    print("-" * 68)
    diffs, rel_errs = [], []
    for d, th, diff, rel, idx in matches:
        if not np.isnan(th):
            print(f"{d:14.1f} | {th:12.1f} | {diff:+10.1f} | {rel:+11.1f}% | n={idx+1:2d}")
            diffs.append(abs(diff))
            rel_errs.append(abs(rel))
        else:
            print(f"{d:14.1f} | {'[Unmatched]':>12} | {'-':>10} | {'-':>12} | -")
    if diffs:
        print("-" * 68)
        print(f"Mean Absolute Error: {np.mean(diffs):.2f} Hz | Mean Relative Error: {np.mean(rel_errs):.2f}%")

print_table("Family 1: Mode 1 (Piston)", match1, f0_th, 0)
print_table("Family 2: Modes 2 & 3 (Tilts)", match23, f1_th, 1)
print_table("Family 3: Modes 5 & 6 (Saddles)", match56, f2_th, 2)

# Plotting: 3-panel publication figure
fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True)

plt.rcParams.update({
    'font.size': 9.5,
    'axes.labelsize': 10.5,
    'axes.titlesize': 11.0,
    'xtick.labelsize': 9.0,
    'ytick.labelsize': 9.0,
})

# Panel 1: Mode 1 (m=0)
ax = axes[0]
ax.semilogy(freqs, p1, color='#1f77b4', lw=1.3, label='Mode 1 Median Spectrum')
ax.scatter(pk1, val1, color='black', s=35, zorder=5, marker='o', label='Detected Peaks')
for i, f_val in enumerate(f0_th):
    if 50 <= f_val <= 1050:
        ax.axvline(f_val, color='#d62728', ls='--', alpha=0.65, lw=1.2,
                   label=r'Bessel $m=0$ roots ($\alpha^{\prime}_{0,n}$)' if i == 1 else None)
ax.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
ax.set_title(r'(a) Mode 1 ($m=0$, Axisymmetric Piston Family) vs. Bessel Roots $J^{\prime}_0(kR)=0$')
ax.set_xlim(50, 1050)
ax.set_ylim(1e-1, 1e8)
ax.grid(True, which='both', alpha=0.25)
ax.legend(loc='upper right', frameon=True, fontsize=8.5)

# Panel 2: Modes 2 & 3 (m=1)
ax = axes[1]
ax.semilogy(freqs, p23, color='#2ca02c', lw=1.3, label='Modes 2 & 3 Median Spectrum')
ax.scatter(pk23, val23, color='black', s=35, zorder=5, marker='o', label='Detected Peaks')
for i, f_val in enumerate(f1_th):
    if 50 <= f_val <= 1050:
        ax.axvline(f_val, color='#d62728', ls='--', alpha=0.65, lw=1.2,
                   label=r'Bessel $m=1$ roots ($\alpha^{\prime}_{1,n}$)' if i == 2 else None)
ax.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
ax.set_title(r'(b) Modes 2 & 3 ($m=1$, Dipolar Tilt Family) vs. Bessel Roots $J^{\prime}_1(kR)=0$')
ax.set_xlim(50, 1050)
ax.set_ylim(1e-1, 1e8)
ax.grid(True, which='both', alpha=0.25)
ax.legend(loc='upper right', frameon=True, fontsize=8.5)

# Panel 3: Modes 5 & 6 (m=2)
ax = axes[2]
ax.semilogy(freqs, p56, color='#9467bd', lw=1.3, label='Modes 5 & 6 Median Spectrum')
ax.scatter(pk56, val56, color='black', s=35, zorder=5, marker='o', label='Detected Peaks')
for i, f_val in enumerate(f2_th):
    if 50 <= f_val <= 1050:
        ax.axvline(f_val, color='#d62728', ls='--', alpha=0.65, lw=1.2,
                   label=r'Bessel $m=2$ roots ($\alpha^{\prime}_{2,n}$)' if i == 1 else None)
ax.set_xlabel('Frequency [Hz]')
ax.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
ax.set_title(r'(c) Modes 5 & 6 ($m=2$, Quadrupolar Saddle Family) vs. Bessel Roots $J^{\prime}_2(kR)=0$')
ax.set_xlim(50, 1050)
ax.set_ylim(1e-1, 1e7)
ax.grid(True, which='both', alpha=0.25)
ax.legend(loc='upper right', frameon=True, fontsize=8.5)

plt.tight_layout()
pdf_path = OUT_DIR / 'bessel_predicted_vs_observed_peaks.pdf'
png_path = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee/bessel_predicted_vs_observed_peaks.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
print(f"\nSaved figures to:\n  {pdf_path}\n  {png_path}")
