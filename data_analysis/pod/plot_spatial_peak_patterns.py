"""Generate publication-ready figure showing spatial structure of peak frequencies.

Demonstrates that discrete frequency peaks excite the same low-wavenumber spatial patterns
(Mode 1: uniform offset, Modes 2-3: linear surface tilts) across the 312 um FOV,
explaining why no global spatial basis can separate the frequencies.
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal

ROOT = Path(__file__).resolve().parents[2]


def main():
    data_root = ROOT.parent / 'reduced_data/clean_red_data'
    pod_path = data_root / '0p10/shared_pod/shared_pod_r200.h5'
    data_dir = ROOT / 'runs/clean_production/0p10/remainder_data/data'
    out_base = ROOT / 'thesis_notes/figures/spatial_peak_patterns'

    with h5py.File(pod_path, 'r') as h5:
        modes = h5['pod']['modes'][:6]  # (6, 200, 200)
        x = h5['grid']['x'][:]
        y = h5['grid']['y'][:]

    fs_native = 115200.004
    down = 16
    fs = fs_native / down  # 7200 Hz

    rep_files = sorted(list(data_dir.glob('*_full.npy')))
    all_psd = []
    for f in rep_files:
        full = np.load(f)
        c_dec = signal.decimate(full[:, :6], down, ftype='fir', zero_phase=True, axis=0)
        freqs, p = signal.welch(c_dec, fs=fs, nperseg=1024, noverlap=512, axis=0)
        all_psd.append(p)
    mean_psd = np.mean(all_psd, axis=0)  # (n_freqs, 6)

    peaks = [206.9, 282.5, 364.2, 455.7, 547.0, 650.8, 757.0, 867.1, 982.1]
    peak_labels = [f'{p:.0f}' for p in peaks]
    peak_fracs = []
    for pk in peaks:
        idx = np.argmin(np.abs(freqs - pk))
        p_m = mean_psd[idx, :]
        peak_fracs.append(p_m / np.sum(p_m))
    peak_fracs = np.array(peak_fracs)  # (n_peaks, 6)

    # Plot styling
    plt.rcParams.update({
        'font.size': 9.5,
        'axes.labelsize': 10,
        'axes.titlesize': 10.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'figure.titlesize': 11.5,
    })

    fig = plt.figure(figsize=(10.5, 6.2), layout='constrained')
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    # Top row: 3 POD modes
    extent = [x[0], x[-1], y[0], y[-1]]
    mode_titles = [
        r'(a) POD Mode 1 $\phi_1(x,y)$ (Uniform Piston, $\bar{\phi}_1 \approx 5.0\times 10^{-3}$)',
        r'(b) POD Mode 2 $\phi_2(x,y)$ (Linear Tilt $x+y$)',
        r'(c) POD Mode 3 $\phi_3(x,y)$ (Linear Tilt $x-y$)',
    ]
    cmaps = ['Blues', 'RdBu_r', 'RdBu_r']

    for i in range(3):
        ax = fig.add_subplot(gs[0, i])
        m = modes[i]
        if i == 0:
            im = ax.imshow(m, origin='lower', extent=extent, cmap=cmaps[i])
        else:
            vmax = max(abs(m.min()), abs(m.max()))
            im = ax.imshow(m, origin='lower', extent=extent, cmap=cmaps[i], vmin=-vmax, vmax=vmax)
        ax.set_title(mode_titles[i], pad=6)
        ax.set_xlabel(r'$x$ [$\mu\mathrm{m}$]')
        if i == 0:
            ax.set_ylabel(r'$y$ [$\mu\mathrm{m}$]')
        else:
            ax.set_yticklabels([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    # Bottom left: Stacked bar chart of modal fractions
    ax_bar = fig.add_subplot(gs[1, :2])
    n_p = len(peaks)
    bar_width = 0.55
    indices = np.arange(n_p)

    m1_pct = peak_fracs[:, 0] * 100
    m2_pct = peak_fracs[:, 1] * 100
    m3_pct = peak_fracs[:, 2] * 100
    m_other_pct = np.sum(peak_fracs[:, 3:], axis=1) * 100

    p1 = ax_bar.bar(indices, m1_pct, bar_width, label='Mode 1 (Piston)', color='#2b5c8f', alpha=0.9)
    p2 = ax_bar.bar(indices, m2_pct, bar_width, bottom=m1_pct, label='Mode 2 (Tilt 1)', color='#d95f02', alpha=0.9)
    p3 = ax_bar.bar(indices, m3_pct, bar_width, bottom=m1_pct + m2_pct, label='Mode 3 (Tilt 2)', color='#7570b3', alpha=0.9)
    p4 = ax_bar.bar(indices, m_other_pct, bar_width, bottom=m1_pct + m2_pct + m3_pct, label='Modes 4–6 (Curvature/Residual)', color='#a6cee3', alpha=0.9)

    ax_bar.set_xticks(indices)
    ax_bar.set_xticklabels([f'{p}\nHz' for p in peak_labels])
    ax_bar.set_ylabel('Energy Fraction [%]')
    ax_bar.set_ylim(0, 105)
    ax_bar.set_title(r'(d) Energy Distribution Across Spatial POD Modes for Peak Frequencies', pad=6)
    ax_bar.legend(loc='upper right', ncol=2, framealpha=0.9, fontsize=8.5)
    ax_bar.grid(axis='y', linestyle='--', alpha=0.4)

    # Add cumulative percentage annotation on top of bars
    for idx in range(n_p):
        top_123 = m1_pct[idx] + m2_pct[idx] + m3_pct[idx]
        ax_bar.text(idx, top_123 + 1.5, f'{top_123:.0f}%', ha='center', va='bottom', fontsize=8, fontweight='bold', color='#333333')

    # Bottom right: Modal PSD spectra
    ax_psd = fig.add_subplot(gs[1, 2])
    v_mask = (freqs >= 100) & (freqs <= 1100)
    ax_psd.semilogy(freqs[v_mask], mean_psd[v_mask, 0], label='Mode 1', color='#2b5c8f', lw=1.3)
    ax_psd.semilogy(freqs[v_mask], mean_psd[v_mask, 1], label='Mode 2', color='#d95f02', lw=1.3)
    ax_psd.semilogy(freqs[v_mask], mean_psd[v_mask, 2], label='Mode 3', color='#7570b3', lw=1.3)
    for pk in [207, 364, 547, 651, 757, 867, 982]:
        ax_psd.axvline(pk, color='.6', lw=0.6, ls=':', zorder=0)

    ax_psd.set_xlabel('Frequency [Hz]')
    ax_psd.set_ylabel(r'Modal PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]')
    ax_psd.set_title(r'(e) Leading Modal Spectra', pad=6)
    ax_psd.set_xlim(100, 1100)
    ax_psd.legend(loc='lower left', framealpha=0.9, fontsize=8)
    ax_psd.grid(alpha=0.3, which='both', linestyle=':')

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out_base.with_suffix('.' + ext), dpi=240, facecolor='white')
    plt.close(fig)
    print(f'Successfully wrote {out_base}.pdf and .png')


if __name__ == '__main__':
    main()
