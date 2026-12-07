"""Generate publication-ready figure for bicoherence and triadic interaction analysis.

Plots:
(a) Fixed-input bicoherence b^2(f_k, f) vs f for prominent peaks with surrogate null envelopes.
(b) Fixed-output bicoherence b^2(f, f_k - f) vs f for sum triads.
(c) Comparison of candidate triad (115 + 867 -> 982 Hz) across spatial representations vs surrogate nulls.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    npz_path = ROOT / 'runs/diagnostics/bicoherence_and_coupling/bicoherence_and_coupling_diagnostic.npz'
    out_base = ROOT / 'thesis_notes/figures/bicoherence_diagnostic'

    z = np.load(npz_path)

    plt.rcParams.update({
        'font.size': 9.5,
        'axes.labelsize': 10,
        'axes.titlesize': 10.5,
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'figure.titlesize': 11.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout='constrained')

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    peak_names = ['651 Hz', '757 Hz', '867 Hz', '982 Hz']
    modes = ['mode_7', 'mode_8', 'mode_9', 'mode_10']

    # Panel (a): Fixed-input bicoherence
    ax0 = axes[0]
    for i, (m, col, name) in enumerate(zip(modes, colors, peak_names)):
        f1 = z[f'{m}_f1']
        b2_in = z[f'{m}_b2_in_mean']
        null_p95 = z[f'{m}_b2_in_null_p95']
        ax0.plot(f1, b2_in, color=col, lw=1.2, label=f'$f_k = {name}$')
        if i == 3:
            ax0.plot(f1, null_p95, color='.4', ls='--', lw=1.1, label='Surrogate 95% Null')

    ax0.set_xlabel('Frequency $f$ [Hz]')
    ax0.set_ylabel(r'Bicoherence $b^2(f_k, f)$')
    ax0.set_title(r'(a) Fixed-Input: Triads $(f_k, f, f_k+f)$', pad=6)
    ax0.set_xlim(20, 1500)
    ax0.set_ylim(0, 0.25)
    ax0.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax0.grid(alpha=0.3, linestyle=':')

    # Panel (b): Fixed-output bicoherence
    ax1 = axes[1]
    for i, (m, col, name) in enumerate(zip(modes, colors, peak_names)):
        f2 = z[f'{m}_f2']
        b2_out = z[f'{m}_b2_out_mean']
        null_p95 = z[f'{m}_b2_out_null_p95']
        ax1.plot(f2, b2_out, color=col, lw=1.2, label=f'$f_k = {name}$')
        if i == 3:
            ax1.plot(f2, null_p95, color='.4', ls='--', lw=1.1, label='Surrogate 95% Null')

    ax1.set_xlabel('Frequency $f$ [Hz]')
    ax1.set_ylabel(r'Bicoherence $b^2(f, f_k-f)$')
    ax1.set_title(r'(b) Fixed-Output: Triads $(f, f_k-f, f_k)$', pad=6)
    ax1.set_xlim(0, 500)
    ax1.set_ylim(0, 0.25)
    ax1.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax1.grid(alpha=0.3, linestyle=':')

    # Panel (c): Candidate triad across spatial representations
    ax2 = axes[2]
    # Data from 14-repetition clean spatial audit:
    representations = [
        'Center\nProbe',
        'Spatial\nMean $\\bar{\\eta}$',
        'Mean-Sub.\nAntinode',
        'Mode 2\n($c_2$)',
        'Mode 3\n($c_3$)',
    ]
    b2_vals = [0.1195, 0.1202, 0.1393, 0.1045, 0.0812]
    b2_errs = [0.0159, 0.0159, 0.0288, 0.0258, 0.0176]  # SEM across reps
    null_vals = [0.1121, 0.1118, 0.1114, 0.1061, 0.0977]

    x_pos = np.arange(len(representations))
    width = 0.38

    ax2.bar(x_pos - width/2, b2_vals, width, yerr=b2_errs, capsize=3,
            label='Measured $b^2$', color='#315cb4', alpha=0.85, edgecolor='none')
    ax2.bar(x_pos + width/2, null_vals, width,
            label='Surrogate Null', color='#999999', alpha=0.6, edgecolor='none')

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(representations, fontsize=8)
    ax2.set_ylabel(r'Triad Bicoherence $b^2$')
    ax2.set_title(r'(c) Candidate Triad ($115 + 867 \to 982$ Hz)', pad=6)
    ax2.set_ylim(0, 0.25)
    ax2.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax2.grid(axis='y', alpha=0.3, linestyle=':')

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(out_base.with_suffix('.' + ext), dpi=240, facecolor='white')
    plt.close(fig)
    print(f'Successfully wrote {out_base}.pdf and .png')


if __name__ == '__main__':
    main()
