"""Two-panel peak-spacing figure from saved cleaned full-field center spectra.

Adapted from harmonic_dynamics_audit/plot_peak_spacing_comparison.py. Preserve
its peak-selection rule and two-parameter fits in frequency space; omit the
endpoint-anchored construction, residual panel, and separate overlay figure.
No spectra or input data are modified. No POD reconstruction enters this plot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks


ROOT = Path(__file__).resolve().parents[2]


def fit_locations(observed):
    observed = np.asarray(observed, dtype=float)
    if len(observed) < 4 or not np.isfinite(observed).all() or np.any(np.diff(observed) <= 0):
        raise ValueError('Need at least four finite increasing peak frequencies.')
    n = np.arange(len(observed), dtype=float)
    linear = np.polyfit(n, observed, 1)
    initial = np.polyfit(n, observed**(2/3), 1)
    power = least_squares(lambda p: (p[0]*n+p[1])**1.5-observed, initial,
                          bounds=(1e-10, np.inf), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if not power.success:
        raise RuntimeError(power.message)
    predictions = {'power_law': (power.x[0]*n+power.x[1])**1.5,
                   'equal_spacing': np.polyval(linear, n)}
    return dict(observed_hz=observed.tolist(), ordered_index=n.astype(int).tolist(),
                parameters={'power_law_a_b': power.x.tolist(),
                            'equal_spacing_c_d': linear.tolist()},
                predictions_hz={k:v.tolist() for k,v in predictions.items()},
                rmse_hz={k:float(np.sqrt(np.mean((v-observed)**2))) for k,v in predictions.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spectra', type=Path, default=ROOT.parent/'reduced_data/pod_input_diagnostics_r200/pod_input_diagnostics.h5')
    parser.add_argument('--output', type=Path, default=ROOT/'thesis_notes/figures/cleaned_peak_spacing')
    args = parser.parse_args()
    spectra, populations, per_repetition = {}, {}, {}
    frequency = None
    with h5py.File(args.spectra, 'r') as saved:
        metadata = json.loads(saved.attrs['analysis_configuration'])
        matched = metadata['matched_preprocessing']
        if (matched['cutoff_hz'] != 50 or not matched['temporal_mean_field_removed']
                or not matched['instantaneous_spatial_mean_retained']):
            raise ValueError('Unexpected production preprocessing.')
        conditions = sorted((c for c in saved['recordings'] if c != '0p04'
                             and float(c.replace('p','.')) < .30), key=lambda c:float(c.replace('p','.')))
        for condition in conditions:
            group = saved['recordings'][condition]
            names = sorted(group, key=lambda name:int(name.rsplit('rep',1)[-1]))
            if len(names) != 16:
                raise ValueError(f'Expected all 16 repetitions for {condition}.')
            densities, sources = [], []
            for name in names:
                recording = group[name]
                if not recording.attrs['complete']:
                    raise ValueError(f'Incomplete recording: {recording.name}')
                psd = recording['center_psd']
                summary = json.loads(recording.attrs['summary_json'])
                preprocessing = json.loads(recording.attrs['preprocessing_json'])
                if (psd.attrs['signal_units'] != 'microns' or psd.attrs['nperseg'] != 8192
                        or psd.attrs['noverlap'] != 4096 or psd.attrs['window'] != 'hann'
                        or psd.attrs['detrend'] != 'constant' or psd.attrs['scaling'] != 'density'
                        or preprocessing['cutoff_hz'] != 50 or preprocessing['filter_order'] != 4
                        or not summary['temporal_mean_removed'] or summary['instantaneous_spatial_mean_removed']):
                    raise ValueError(f'Inconsistent metadata: {recording.name}')
                f = psd['frequency_hz'][:]; density = psd['power_spectral_density'][:]
                if frequency is None:
                    frequency = f
                elif not np.allclose(frequency, f, rtol=0, atol=1e-10):
                    raise ValueError('Frequency grid mismatch.')
                if density.shape != frequency.shape or not np.isfinite(density).all() or np.any(density < 0):
                    raise ValueError(f'Invalid PSD: {recording.name}')
                densities.append(density)
                sources.append(dict(recording=name, archive_group=recording.name,
                                    source=summary['source_file'], preprocessing=preprocessing))
            per_repetition[condition] = np.stack(densities)
            spectra[condition] = np.median(densities, axis=0)
            populations[condition] = sources
    df = float(frequency[1]-frequency[0])
    if not np.allclose(np.diff(frequency), df):
        raise ValueError('Expected a uniform frequency grid.')
    peaks, _ = find_peaks(10*np.log10(np.maximum(spectra['0p10'], np.finfo(float).tiny)),
                          prominence=1.5, distance=4)
    selected = frequency[peaks]
    selected = selected[(selected >= 180) & (selected <= 1100)]
    fit = fit_locations(selected)
    # Same numerical controls as the original fitter; both optimize in Hz.
    n = np.arange(10)
    assert fit_locations(200+90*n)['rmse_hz']['equal_spacing'] < 1e-8
    assert fit_locations((8*n+35.)**1.5)['rmse_hz']['power_law'] < 1e-7

    colors = {'0p0':'#1f77b4','0p07':'#ff7f0e','0p08':'#2ca02c','0p10':'#d62728',
              '0p15':'#9467bd','0p18':'#17a6a6','0p20':'#8c564b','0p25':'#e377c2'}
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.5, 7), sharex=True,
                                      gridspec_kw={'height_ratios':[3.6, 1.2]}, layout='constrained')
    view = (frequency >= 95) & (frequency <= 1140)
    for condition, density in spectra.items():
        top.semilogy(frequency[view], density[view], label=condition,
                     color=colors.get(condition), lw=1.5)
    for f in selected:
        top.axvline(f, color='.2', lw=.7, alpha=.3)
        top.text(f, .985, f'{f:.0f}', transform=top.get_xaxis_transform(),
                 ha='center', va='top', fontsize=9,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1))
        bottom.axvline(f, color='.83', lw=.6, zorder=0)
    top.set(ylabel=r'Center PSD [$\mu\mathrm{m}^2/\mathrm{Hz}$]',
            title=f'Observed peak locations across forcing amplitudes\n'
                  'Cleaned full-field data, 50 Hz high-pass; median of 16 repetitions')
    top.legend(ncol=4, loc='lower left', fontsize=9, framealpha=.95)
    labels = ['Observed (0p10)', r'Best power law: $f_n=(a n+b)^{3/2}$',
              r'Best equal spacing: $f_n=c n+d$']
    for row, (positions, color) in enumerate([(selected,'.15'),
            (fit['predictions_hz']['power_law'],'#15956a'),
            (fit['predictions_hz']['equal_spacing'],'#315cb4')]):
        bottom.vlines(positions, -row-.24, -row+.24, color=color, lw=2)
    bottom.set(yticks=[0,-1,-2], yticklabels=labels, ylim=(-2.55,.55), xlabel='Frequency [Hz]')
    for axis in (top,bottom):
        axis.set_xlim(95,1140); axis.grid(alpha=.15)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png','pdf'):
        fig.savefig(args.output.with_suffix('.'+extension), dpi=240, facecolor='white')
    plt.close(fig)
    report = dict(spectra_path=str(args.spectra.resolve()),
                  spectra_sha256=hashlib.sha256(args.spectra.read_bytes()).hexdigest(),
                  populations=populations,
                  signal='Measured center point of cleaned production full-field data; no POD reconstruction',
                  preprocessing='50 Hz full-field high-pass; temporal mean removed; instantaneous spatial mean retained',
                  aggregation='Pointwise median of separately computed Welch PSDs, all 16 repetitions per condition',
                  selection='0p10 median; 180–1100 Hz; log-PSD prominence >=1.5 dB; separation >=4 bins',
                  frequency_spacing_hz=df, welch=metadata['psd'], fit=fit,
                  caveat='Fixed exponent 3/2, not an estimated exponent. Both models fit two parameters in Hz. '
                         'Ordered peaks assumed consecutive; n is not an identified physical mode number. '
                         'Descriptive fits to the same data, not evidence of physical mechanism or heldout prediction.')
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(args.output.with_suffix('.npz'), frequency_hz=frequency,
                        conditions=np.asarray(conditions),
                        psd_per_repetition=np.stack([per_repetition[c] for c in conditions]),
                        median_psd=np.stack([spectra[c] for c in conditions]))
    with args.output.with_suffix('.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['ordered_index','observed_hz','power_law_hz','equal_spacing_hz'])
        writer.writerows(zip(fit['ordered_index'],selected,fit['predictions_hz']['power_law'],
                             fit['predictions_hz']['equal_spacing']))
    print(json.dumps({'conditions':list(spectra),'observed_hz':fit['observed_hz'],'rmse_hz':fit['rmse_hz']},indent=2))
    print(args.output.with_suffix('.png'))


if __name__ == '__main__':
    main()
