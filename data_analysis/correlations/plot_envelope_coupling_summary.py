"""Generate publication-ready figure summarizing envelope and phase coupling.

Plots:
(a) Pairwise envelope correlation matrix across all 11 peak bands at 0p10.
(b) Cross-forcing dependence of 867 <-> 982 Hz envelope correlation across 0p07, 0p10, 0p20.
(c) Background activity envelope correlation C_k(f) vs frequency f.
(d) Envelope cross-correlation lag curves and complex phase correlation.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    audited_dir = ROOT / 'runs/diagnostics/comprehensive_peak_coupling_v3_audited'
    bico_npz_path = ROOT / 'runs/diagnostics/bicoherence_and_coupling/bicoherence_and_coupling_diagnostic.npz'
    out_base = ROOT / 'thesis_notes/figures/envelope_coupling_summary'

    z_audit = np.load(audited_dir / 'statistics.npz')
    with open(audited_dir / 'summary.json') as f:
        s = json.load(f)
    z_bico = np.load(bico_npz_path)

    plt.rcParams.update({
        'font.size': 9.0,
        'axes.labelsize': 9.5,
        'axes.titlesize': 10.0,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'figure.titlesize': 11.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), layout='constrained')

    # Panel (a): Envelope correlation matrix
    ax_mat = axes[0, 0]
    data_corr = z_audit['data_corr']  # (16, 55)
    pairs = z_audit['pairs']  # (55, 2)
    freqs = z_audit['frequencies']  # (11,)
    n_freqs = len(freqs)

    med_corr = np.median(data_corr, axis=0)
    corr_mat = np.eye(n_freqs)
    for idx, (p_i, p_j) in enumerate(pairs):
        corr_mat[p_i, p_j] = med_corr[idx]
        corr_mat[p_j, p_i] = med_corr[idx]

    im = ax_mat.imshow(corr_mat, cmap='Blues', vmin=0, vmax=0.25, origin='lower')
    freq_labels = [f'{f:.0f}' for f in freqs]
    ax_mat.set_xticks(np.arange(n_freqs))
    ax_mat.set_yticks(np.arange(n_freqs))
    ax_mat.set_xticklabels(freq_labels, rotation=45, ha='right')
    ax_mat.set_yticklabels(freq_labels)
    ax_mat.set_xlabel('Peak Frequency [Hz]')
    ax_mat.set_ylabel('Peak Frequency [Hz]')
    ax_mat.set_title(r'(a) Pairwise Envelope Correlation Matrix $r_{ij}$ (0p10)', pad=6)

    # Annotate the two significant adjacent pairs
    # Pair (7, 8): 651 & 757 Hz; Pair (9, 10): 867 & 982 Hz
    ax_mat.plot([8, 7], [7, 8], 'rs', fillstyle='none', markersize=9, mew=1.5)
    ax_mat.plot([10, 9], [9, 10], 'ro', fillstyle='none', markersize=9, mew=1.5)

    cbar = fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    cbar.set_label(r'Envelope Correlation $r$')

    # Panel (b): Cross-forcing comparison
    ax_cf = axes[0, 1]
    cf_data = s['cross_forcing_16reps']
    forcings = ['0p07', '0p10', '0p20']
    forcing_labels = [r'$a_0 = 0.07$', r'$a_0 = 0.10$', r'$a_0 = 0.20$']
    colors_cf = ['#ff7f0e', '#d62728', '#8c564b']

    for i, cond in enumerate(forcings):
        vals = cf_data[cond]['all_values']
        mean_v = cf_data[cond]['mean_r']
        se_v = cf_data[cond]['se_r']
        x_jitter = np.random.RandomState(42 + i).normal(i, 0.05, size=len(vals))
        ax_cf.scatter(x_jitter, vals, color=colors_cf[i], alpha=0.55, s=28, edgecolors='none', label=cond if i == 0 else "")
        ax_cf.errorbar(i, mean_v, yerr=se_v, fmt='o', color='black', capsize=4, elinewidth=1.5, ms=6, zorder=5)

    ax_cf.axhline(0, color='.7', ls='--', lw=0.8)
    ax_cf.set_xticks(np.arange(len(forcings)))
    ax_cf.set_xticklabels(forcing_labels)
    ax_cf.set_ylabel(r'Envelope Correlation $r$')
    ax_cf.set_title(r'(b) Forcing Dependence of Adjacent Pair ($867 \leftrightarrow 982$ Hz)', pad=6)
    ax_cf.set_ylim(-0.2, 0.95)
    ax_cf.grid(axis='y', alpha=0.3, linestyle=':')

    # Panel (c): Background activity correlation
    ax_bg = axes[1, 0]
    peak_modes = ['mode_7', 'mode_8', 'mode_9', 'mode_10']
    peak_labels_bg = ['651 Hz', '757 Hz', '867 Hz', '982 Hz']
    colors_bg = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    for i, (m, col, lbl) in enumerate(zip(peak_modes, colors_bg, peak_labels_bg)):
        f_scan = z_bico[f'{m}_f_scan']
        corr_rem = z_bico[f'{m}_corr_rem_mean']
        null_p95 = z_bico[f'{m}_corr_null_p95']
        ax_bg.plot(f_scan, corr_rem, color=col, lw=1.2, label=f'$f_k = {lbl}$')
        if i == 3:
            ax_bg.plot(f_scan, null_p95, color='.4', ls='--', lw=1.0, label='Surrogate 95% Null')

    ax_bg.set_xlabel('Background Band Center $f$ [Hz]')
    ax_bg.set_ylabel(r'Correlation $C_k(f) = \mathrm{Corr}(|z_k|^2, P_f)$')
    ax_bg.set_title(r'(c) Peak Envelope vs. Background Activity (Remainder Bands)', pad=6)
    ax_bg.set_xlim(100, 1400)
    ax_bg.set_ylim(-0.02, 0.16)
    ax_bg.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax_bg.grid(alpha=0.3, linestyle=':')

    # Panel (d): Envelope lag cross-correlation
    ax_lag = axes[1, 1]
    lag_ms = z_audit['lag_times_ms']  # (37,)
    pair_idx_868_982 = 54  # pair [9, 10]
    data_lags = z_audit['data_lag_curves'][:, pair_idx_868_982, :]  # (16, 37)
    mean_lag = np.mean(data_lags, axis=0)
    se_lag = np.std(data_lags, axis=0) / np.sqrt(16)

    # Plot individual reps
    for r in range(16):
        ax_lag.plot(lag_ms, data_lags[r], color='#315cb4', alpha=0.18, lw=0.8)
    ax_lag.plot(lag_ms, mean_lag, color='#315cb4', lw=2.0, label=r'Observed Mean ($867 \leftrightarrow 982$ Hz)')
    ax_lag.fill_between(lag_ms, mean_lag - se_lag, mean_lag + se_lag, color='#315cb4', alpha=0.25)

    ax_lag.axvline(0, color='.7', ls=':', lw=0.8)
    ax_lag.axhline(0, color='.7', ls='--', lw=0.8)
    ax_lag.set_xlabel(r'Lag $\tau$ [ms]')
    ax_lag.set_ylabel(r'Cross-Correlation $R(\tau)$')
    ax_lag.set_title(r'(d) Envelope Cross-Correlation Lag Curve', pad=6)
    ax_lag.set_xlim(-25, 25)
    ax_lag.set_ylim(-0.08, 0.35)
    ax_lag.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax_lag.grid(alpha=0.3, linestyle=':')

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out_base.with_suffix('.' + ext), dpi=240, facecolor='white')
    plt.close(fig)
    print(f'Successfully wrote {out_base}.pdf and .png')


if __name__ == '__main__':
    main()
