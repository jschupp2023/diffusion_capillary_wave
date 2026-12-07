"""Generate comprehensive diagnostic of POD Modes 1 to 10:
Spatial shapes, power spectral densities grouped by physical families (m=0, m=1, m=2),
and the pairwise spectral correlation matrix.
"""
from __future__ import annotations

from pathlib import Path
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
from scipy.special import jnp_zeros, jn_zeros

ROOT = Path(__file__).resolve().parents[2]


def main():
    data_root = ROOT.parent / 'reduced_data/clean_red_data'
    pod_path = data_root / '0p10/shared_pod/shared_pod_r200.h5'
    data_dir = ROOT / 'runs/clean_production/0p10/remainder_data/data'
    out_base = ROOT / 'thesis_notes/figures/all_10_modes_psd_families'

    with h5py.File(pod_path, 'r') as h5:
        modes = h5['pod']['modes'][:10]  # (10, 200, 200)
        sv = h5['pod']['singular_values'][:10]
        ev_pct = (sv**2) / np.sum(h5['pod']['singular_values'][:]**2) * 100
        x = h5['grid']['x'][:]
        y = h5['grid']['y'][:]

    fs_native = 115200.004
    down = 16
    fs = fs_native / down  # 7200 Hz
    nperseg = 2048

    rep_files = sorted(list(data_dir.glob('*_full.npy')))
    all_psd = []
    for f in rep_files:
        full = np.load(f)
        c_dec = signal.decimate(full[:, :10], down, ftype='fir', zero_phase=True, axis=0)
        freqs, p = signal.welch(c_dec, fs=fs, nperseg=nperseg, noverlap=nperseg//2, axis=0)
        all_psd.append(p)
    mean_psd = np.mean(all_psd, axis=0)  # (n_freqs, 10)

    # Theoretical Bessel frequencies for R = 4.75 mm
    R = 4.75e-3
    rho = 1000.0
    sigma = 0.072
    g = 9.81

    # m = 0: zeros of J'_0 = -J_1
    z0 = jn_zeros(1, 10)
    k0 = z0 / R
    f_th_m0 = np.sqrt(g * k0 + (sigma / rho) * k0**3) / (2 * np.pi)

    # m = 1: zeros of J'_1
    z1 = jnp_zeros(1, 10)
    k1 = z1 / R
    f_th_m1 = np.sqrt(g * k1 + (sigma / rho) * k1**3) / (2 * np.pi)

    # m = 2: zeros of J'_2
    z2 = jnp_zeros(2, 10)
    k2 = z2 / R
    f_th_m2 = np.sqrt(g * k2 + (sigma / rho) * k2**3) / (2 * np.pi)

    # Spectral correlation matrix
    v = (freqs >= 60) & (freqs <= 1100)
    log_psd = np.log10(mean_psd[v, :])
    corr_mat = np.corrcoef(log_psd, rowvar=False)

    # Plot styling
    plt.rcParams.update({
        'font.size': 8.5,
        'axes.labelsize': 9.0,
        'axes.titlesize': 9.5,
        'xtick.labelsize': 7.5,
        'ytick.labelsize': 7.5,
        'figure.titlesize': 11.0,
    })

    fig = plt.figure(figsize=(13.0, 9.5), layout='constrained')
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.45])

    extent = [x[0], x[-1], y[0], y[-1]]
    mode_descs = [
        r'M1 (74.6%): Piston ($m=0$)',
        r'M2 (11.5%): Tilt ($m=1, \mathrm{pol}_1$)',
        r'M3 (10.6%): Tilt ($m=1, \mathrm{pol}_2$)',
        r'M4 (1.30%): Curvature ($m=0, r^2$)',
        r'M5 (1.04%): Saddle ($m=2, 2xy$)',
        r'M6 (0.62%): Saddle ($m=2, x^2-y^2$)',
        r'M7 (0.11%): Residual Gradient',
        r'M8 (0.09%): Residual Gradient',
        r'M9 (0.05%): Higher Residual',
        r'M10 (0.05%): Higher Residual',
    ]

    # Top 2 rows: 10 Spatial Modes
    for idx in range(10):
        row = idx // 5
        col = idx % 5
        ax = fig.add_subplot(gs[row, col])
        m = modes[idx]
        if idx == 0:
            im = ax.imshow(m, origin='lower', extent=extent, cmap='Blues')
        else:
            vmax = max(abs(m.min()), abs(m.max()))
            im = ax.imshow(m, origin='lower', extent=extent, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax.set_title(mode_descs[idx], pad=4, fontsize=8.5)
        if row == 1:
            ax.set_xlabel(r'$x$ [$\mu\mathrm{m}$]')
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel(r'$y$ [$\mu\mathrm{m}$]')
        else:
            ax.set_yticklabels([])

    # Bottom Row: 3 Panels
    # Panel (a): Family 1 (m=0) vs Family 2 (m=1)
    ax_fam12 = fig.add_subplot(gs[2, :2])
    v_freq = (freqs >= 50) & (freqs <= 1100)
    ax_fam12.semilogy(freqs[v_freq], mean_psd[v_freq, 0], color='#2b5c8f', lw=1.5, label=r'Mode 1 ($m=0$, Piston)')
    ax_fam12.semilogy(freqs[v_freq], mean_psd[v_freq, 3], color='#6baed6', lw=1.2, ls='--', label=r'Mode 4 ($m=0$, Radial $r^2$)')
    ax_fam12.semilogy(freqs[v_freq], mean_psd[v_freq, 1], color='#d95f02', lw=1.5, label=r'Mode 2 ($m=1$, Tilt $x-y$)')
    ax_fam12.semilogy(freqs[v_freq], mean_psd[v_freq, 2], color='#7570b3', lw=1.2, ls=':', label=r'Mode 3 ($m=1$, Tilt $x+y$)')

    # Vertical markers for theory
    for f in f_th_m0[1:8]:
        ax_fam12.axvline(f, color='#2b5c8f', alpha=0.35, ls='-', lw=0.8)
    for f in f_th_m1[1:8]:
        ax_fam12.axvline(f, color='#d95f02', alpha=0.35, ls='--', lw=0.8)

    ax_fam12.set_xlabel('Frequency [Hz]')
    ax_fam12.set_ylabel(r'Modal PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
    ax_fam12.set_title(r'(a) Families 1 & 2: Axisymmetric ($m=0$) vs. Dipole Sloshing ($m=1$)', pad=6)
    ax_fam12.set_xlim(50, 1100)
    ax_fam12.legend(loc='lower left', fontsize=8, framealpha=0.92)
    ax_fam12.grid(alpha=0.3, which='both', linestyle=':')

    # Panel (b): Family 3 (m=2) and Residuals (Modes 7-10)
    ax_fam3 = fig.add_subplot(gs[2, 2:4])
    ax_fam3.semilogy(freqs[v_freq], mean_psd[v_freq, 4], color='#1b9e77', lw=1.4, label=r'Mode 5 ($m=2$, Saddle $2xy$)')
    ax_fam3.semilogy(freqs[v_freq], mean_psd[v_freq, 5], color='#e7298a', lw=1.4, ls='--', label=r'Mode 6 ($m=2$, Saddle $x^2-y^2$)')
    ax_fam3.semilogy(freqs[v_freq], mean_psd[v_freq, 6], color='#888888', lw=0.9, alpha=0.7, label=r'Mode 7')
    ax_fam3.semilogy(freqs[v_freq], mean_psd[v_freq, 7], color='#aaaaaa', lw=0.9, alpha=0.7, label=r'Mode 8')
    ax_fam3.semilogy(freqs[v_freq], mean_psd[v_freq, 8], color='#cccccc', lw=0.8, alpha=0.7, label=r'Modes 9–10')

    # Markers for theoretical m=2
    for f in f_th_m2[1:7]:
        ax_fam3.axvline(f, color='#1b9e77', alpha=0.35, ls='-', lw=0.8)

    ax_fam3.set_xlabel('Frequency [Hz]')
    ax_fam3.set_ylabel(r'Modal PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
    ax_fam3.set_title(r'(b) Family 3: Quadrupole ($m=2$) & Higher Residual Modes', pad=6)
    ax_fam3.set_xlim(50, 1100)
    ax_fam3.legend(loc='lower left', fontsize=8, framealpha=0.92)
    ax_fam3.grid(alpha=0.3, which='both', linestyle=':')

    # Panel (c): Pairwise Correlation Matrix
    ax_mat = fig.add_subplot(gs[2, 4])
    im_c = ax_mat.imshow(corr_mat, cmap='YlGnBu', vmin=0.3, vmax=1.0, origin='lower')
    ticks = np.arange(10)
    labels = [f'M{i+1}' for i in range(10)]
    ax_mat.set_xticks(ticks)
    ax_mat.set_yticks(ticks)
    ax_mat.set_xticklabels(labels, fontsize=7.5, rotation=45, ha='right')
    ax_mat.set_yticklabels(labels, fontsize=7.5)
    ax_mat.set_title(r'(c) Spectral Correlation Matrix', pad=6)

    # Highlight family blocks
    # M2-M3
    ax_mat.plot([0.5, 2.5, 2.5, 0.5, 0.5], [0.5, 0.5, 2.5, 2.5, 0.5], color='#d95f02', lw=1.5)
    # M5-M6
    ax_mat.plot([3.5, 5.5, 5.5, 3.5, 3.5], [3.5, 3.5, 5.5, 5.5, 3.5], color='#1b9e77', lw=1.5)
    # M7-M10
    ax_mat.plot([5.5, 9.5, 9.5, 5.5, 5.5], [5.5, 5.5, 9.5, 9.5, 5.5], color='#666666', lw=1.5, ls='--')

    cbar = fig.colorbar(im_c, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label(r'Spectral Correlation $r$')

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out_base.with_suffix('.' + ext), dpi=240, facecolor='white')
    plt.close(fig)
    print(f'Successfully wrote {out_base}.pdf and .png')


if __name__ == '__main__':
    main()
