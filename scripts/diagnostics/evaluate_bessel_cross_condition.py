"""Evaluate the theoretical Bessel boundary-mode predictions across three forcing conditions:
0p07 (weak forcing), 0p10 (nominal), and 0p25 (strong/turbulent forcing).
Examines:
1. Mode 1 (m=0 Piston)
2. Modes 2 & 3 (m=1 Tilts)
3. Modes 5 & 6 (m=2 Saddles)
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
OUT_DIR = ROOT / 'thesis_notes/figures'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Physical constants
sigma = 0.0728  # Surface tension [N/m]
rho = 998.0     # Density [kg/m^3]
g = 9.81        # Gravity [m/s^2]
R = 4.7588e-3   # Droplet boundary radius [m]

def dispersion(k):
    omega = np.sqrt(g * k + (sigma / rho) * k**3)
    return omega / (2 * np.pi)

# Theoretical Neumann roots (free contact line / dJ/dr = 0)
z0 = jn_zeros(1, 15)   # m=0
z1 = jnp_zeros(1, 15)  # m=1
z2 = jnp_zeros(2, 15)  # m=2

f0_th = dispersion(z0 / R)
f1_th = dispersion(z1 / R)
f2_th = dispersion(z2 / R)

conditions = ['0p07', '0p10', '0p25']
cond_labels = ['0.07 (Weak)', '0.10 (Moderate)', '0.25 (Strong)']

down = 16
fs = 115109.5 / down
nperseg = 4096

results = {}

for exp in conditions:
    data_dir = ROOT / f'runs/clean_production/{exp}/remainder_data/data'
    full_files = sorted(list(data_dir.glob('*_full.npy')))
    
    psd_list = []
    for ff in full_files:
        full = np.load(ff)[:, :10]
        c_dec = signal.decimate(full, down, ftype='fir', zero_phase=True, axis=0)
        freqs, psd = signal.welch(c_dec, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=0)
        psd_list.append(psd)
        
    med_psd = np.median(psd_list, axis=0)
    p1 = med_psd[:, 0]
    p23 = 0.5 * (med_psd[:, 1] + med_psd[:, 2])
    p56 = 0.5 * (med_psd[:, 4] + med_psd[:, 5])
    
    results[exp] = {
        'freqs': freqs,
        'p1': p1,
        'p23': p23,
        'p56': p56,
    }

# 3x3 Plot: Rows = Mode Families, Columns = Forcing Conditions
fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharex=True)

plt.rcParams.update({
    'font.size': 9.0,
    'axes.labelsize': 10.0,
    'axes.titlesize': 10.5,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
})

colors = {'0p07': '#1f77b4', '0p10': '#2ca02c', '0p25': '#d62728'}

for col_idx, (exp, label) in enumerate(zip(conditions, cond_labels)):
    f = results[exp]['freqs']
    p1 = results[exp]['p1']
    p23 = results[exp]['p23']
    p56 = results[exp]['p56']
    
    # Row 0: Mode 1 (m=0)
    ax0 = axes[0, col_idx]
    ax0.semilogy(f, p1, color='#1f77b4', lw=1.2, label=f'{exp} Mode 1')
    for i, f_val in enumerate(f0_th):
        if 50 <= f_val <= 1050:
            ax0.axvline(f_val, color='#d62728', ls='--', alpha=0.6, lw=1.1,
                        label=r'Bessel $m=0$' if i == 1 and col_idx == 0 else None)
    ax0.set_title(f'Mode 1 ($m=0$) | $a = {label}$')
    ax0.set_ylim(1e-1, 1e9 if exp == '0p25' else 1e8)
    ax0.set_xlim(50, 1050)
    ax0.grid(True, which='both', alpha=0.25)
    if col_idx == 0:
        ax0.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
        ax0.legend(loc='upper right', frameon=True, fontsize=8)
        
    # Row 1: Modes 2 & 3 (m=1)
    ax1 = axes[1, col_idx]
    ax1.semilogy(f, p23, color='#2ca02c', lw=1.2, label=f'{exp} Modes 2 & 3')
    for i, f_val in enumerate(f1_th):
        if 50 <= f_val <= 1050:
            ax1.axvline(f_val, color='#d62728', ls='--', alpha=0.6, lw=1.1,
                        label=r'Bessel $m=1$' if i == 2 and col_idx == 0 else None)
    ax1.set_title(f'Modes 2 & 3 ($m=1$) | $a = {label}$')
    ax1.set_ylim(1e-1, 1e8)
    ax1.set_xlim(50, 1050)
    ax1.grid(True, which='both', alpha=0.25)
    if col_idx == 0:
        ax1.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
        ax1.legend(loc='upper right', frameon=True, fontsize=8)
        
    # Row 2: Modes 5 & 6 (m=2)
    ax2 = axes[2, col_idx]
    ax2.semilogy(f, p56, color='#9467bd', lw=1.2, label=f'{exp} Modes 5 & 6')
    for i, f_val in enumerate(f2_th):
        if 50 <= f_val <= 1050:
            ax2.axvline(f_val, color='#d62728', ls='--', alpha=0.6, lw=1.1,
                        label=r'Bessel $m=2$' if i == 1 and col_idx == 0 else None)
    ax2.set_title(f'Modes 5 & 6 ($m=2$) | $a = {label}$')
    ax2.set_xlabel('Frequency [Hz]')
    ax2.set_ylim(1e-1, 1e7)
    ax2.set_xlim(50, 1050)
    ax2.grid(True, which='both', alpha=0.25)
    if col_idx == 0:
        ax2.set_ylabel(r'PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
        ax2.legend(loc='upper right', frameon=True, fontsize=8)

plt.tight_layout()
pdf_path = OUT_DIR / 'bessel_cross_condition_comparison.pdf'
png_path = Path("/home/jonas/.gemini/antigravity/brain/53e417c6-a5d6-4796-99de-dd55a8bf28ee/bessel_cross_condition_comparison.png")
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
print(f"Saved cross-condition figure to:\n  {pdf_path}\n  {png_path}")

# Quantitative peak matching across all 3 conditions
def match_condition(p, f_th, prom=0.35, dist_hz=40):
    dist_bins = int(dist_hz / (freqs[1] - freqs[0]))
    mask = (freqs >= 55) & (freqs <= 1050)
    f_sub = freqs[mask]
    p_sub = np.log10(p[mask])
    peaks, _ = signal.find_peaks(p_sub, prominence=prom, distance=dist_bins)
    pk = f_sub[peaks]
    
    diffs = []
    for d in pk:
        d_th = np.abs(f_th - d)
        idx = np.argmin(d_th)
        if d_th[idx] <= 35.0:
            diffs.append((d, f_th[idx], d_th[idx], d_th[idx]/d * 100))
    return pk, diffs

print("\n" + "="*80)
print("CROSS-CONDITION QUANTITATIVE EVALUATION")
print("="*80)

for exp in conditions:
    print(f"\n>>> FORCING a = {exp} <<<")
    pk1, m1 = match_condition(results[exp]['p1'], f0_th, prom=0.35)
    pk23, m23 = match_condition(results[exp]['p23'], f1_th, prom=0.35)
    pk56, m56 = match_condition(results[exp]['p56'], f2_th, prom=0.25)
    
    err1 = np.mean([x[3] for x in m1]) if m1 else np.nan
    err23 = np.mean([x[3] for x in m23]) if m23 else np.nan
    err56 = np.mean([x[3] for x in m56]) if m56 else np.nan
    
    mae1 = np.mean([x[2] for x in m1]) if m1 else np.nan
    mae23 = np.mean([x[2] for x in m23]) if m23 else np.nan
    mae56 = np.mean([x[2] for x in m56]) if m56 else np.nan
    
    print(f"  Mode 1 (m=0)   : {len(m1)}/{len(pk1)} peaks matched | MAE: {mae1:.2f} Hz | Rel Err: {err1:.2f}%")
    print(f"  Modes 2/3 (m=1): {len(m23)}/{len(pk23)} peaks matched | MAE: {mae23:.2f} Hz | Rel Err: {err23:.2f}%")
    print(f"  Modes 5/6 (m=2): {len(m56)}/{len(pk56)} peaks matched | MAE: {mae56:.2f} Hz | Rel Err: {err56:.2f}%")
