"""Compare exact measured Bessel decompositions before any oscillator/SDE refit.

Shrink saved band edges toward their fixed Bessel frequency; preserve spatial
vectors, Butterworth orders, full-record Hilbert extraction and repetition splits.
All candidates use the same conservative edge guard. Outputs contain PSDs and
per-repetition power ratios, not a new training cache or fitted model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, csd, welch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modelling.data_preparation.frequency_components import settling_samples, sha256
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import projected_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(out, f, psds, scales, names, splits):
    # psds: variant, repetition, component(full/remainder/extracted), frequency, coordinate
    labels = ['Current (100%)' if s == 1 else f'{s:.0%} band width' for s in scales]
    colors = ['#777777', '#0072B2', '#D55E00', '#009E73']
    use = (f >= 40) & (f <= 2200)
    for split in ['train', 'validation']:
        ix = np.flatnonzero(np.array(splits) == split)
        data = psds[:, ix]
        mean = data.mean(axis=1)
        rep_label = '1–12' if split == 'train' else '13–14'
        for kind in ['remainder_psd', 'remainder_to_peak_ratio']:
            fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout='constrained')
            for j, ax in enumerate(axes.flat):
                if kind == 'remainder_psd':
                    ax.semilogy(f[use], mean[0, 0, use, j], color='black', lw=1.2, label='Measured full')
                else:
                    ax.axhline(1, color='black', ls=':', lw=1, label='Equal remainder / peak power')
                for k, label in enumerate(labels):
                    if kind == 'remainder_psd':
                        y = mean[k, 1, :, j]
                        rep_y = data[k, :, 1, :, j]
                    else:
                        y = mean[k, 1, :, j]/np.maximum(mean[k, 2, :, j], 1e-30)
                        rep_y = data[k, :, 1, :, j]/np.maximum(data[k, :, 2, :, j], 1e-30)
                    ax.semilogy(f[use], y[use], color=colors[k], lw=1, label=label)
                    if split == 'validation':
                        ax.fill_between(f[use], rep_y.min(axis=0)[use], rep_y.max(axis=0)[use], color=colors[k], alpha=.09)
                if kind == 'remainder_to_peak_ratio':
                    ax.set_ylim(1e-5, 1e3)
                    ax.set_ylabel('PSD remainder / PSD extracted bank')
                else:
                    ax.set_ylabel('PSD [POD coefficient units² / Hz]')
                ax.set_title(f'Global POD G{j+1}')
                ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=8)
            for ax in axes[-1]: ax.set_xlabel('Frequency [Hz]')
            title = 'Neural training target: remainder PSD' if kind == 'remainder_psd' else 'Remainder / extracted-peak power (ratio of mean PSDs)'
            fig.suptitle(f'0p10 — {title}\n{split.capitalize()} repetitions {rep_label}; equal-repetition mean' + ('; shading = repetition range' if split == 'validation' else ''))
            for ext in ['png', 'pdf']:
                fig.savefig(out/f'{kind}_{split}.{ext}', dpi=160)
            plt.close(fig)

    # Explicit candidate decomposition, without implying additive PSDs.
    val = psds[:, np.array(splits) == 'validation'].mean(axis=1)
    for k, scale in enumerate(scales):
        fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True, layout='constrained')
        for j, ax in enumerate(axes.flat):
            for c, label, color in [(0,'Measured full','black'), (1,'Remainder','#0072B2'), (2,'Extracted peak bank','#D55E00')]:
                ax.semilogy(f[use], val[k,c,use,j], label=label, color=color, lw=1)
            ax.set_title(f'Global POD G{j+1}')
            ax.set_ylabel('PSD [POD coefficient units² / Hz]')
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        for ax in axes[-1]: ax.set_xlabel('Frequency [Hz]')
        fig.suptitle(f'0p10 — {scale:.0%} band width; validation repetitions 13–14, equal-repetition mean\nFull PSD also includes remainder–bank cross-spectrum')
        for ext in ['png','pdf']:
            fig.savefig(out/f'components_width_{scale:g}_validation.{ext}', dpi=160)
        plt.close(fig)

    # All coordinates, including unchanged G7–G10, over a wider frequency range.
    fig, axes = plt.subplots(5,2,figsize=(12,14),sharex=True,layout='constrained')
    wide = (f >= 40) & (f <= 10000)
    for j, ax in enumerate(axes.flat):
        ax.loglog(f[wide], val[0,0,wide,j], color='black', label='Measured full')
        for k,label in enumerate(labels):
            ax.loglog(f[wide], val[k,1,wide,j], color=colors[k], label=label, lw=1)
        ax.set_title(f'G{j+1}')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]: ax.set_xlabel('Frequency [Hz]')
    fig.suptitle('0p10 — all-coordinate remainder PSD; validation mean, matched intervals')
    fig.savefig(out/'remainder_all_coordinates_validation.png',dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,default=ROOT/'runs/experiments/bessel_3family_global_r47625/0p10/bessel_3family_v2')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/diagnostics/bessel_remainder_bandwidth_0p10')
    parser.add_argument('--width-scales',nargs='+',type=float,default=[1.,.75,.5])
    args = parser.parse_args()
    if not 1 <= len(args.width_scales) <= 4 or args.width_scales[0] != 1 or any(not 0 < s <= 1 for s in args.width_scales):
        parser.error('Use 1–4 positive width scales <= 1, with baseline 1 first')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    args.output.mkdir(parents=True,exist_ok=True)
    mp = args.model_dir/'remainder_data/data/manifest.json'
    manifest = json.loads(mp.read_text())
    data = SharedPODTrainingData(**manifest['parent_config'],output_dtype='float64')
    if data.signature() != manifest['parent_signature']:
        raise ValueError('Source identity differs from saved decomposition')
    artifacts, models = load_bank(args.model_dir/'oscillators')
    if [sha256(p) for p in artifacts] != manifest['local_excess']['artifact_sha256']:
        raise ValueError('Bank differs from saved decomposition')
    fs = float(manifest['fs'])
    filters, filter_rows, guards = [], [], []
    for scale in args.width_scales:
        bank = []
        for i, model in enumerate(models):
            fc = float(model['frequency_hz'])
            edges = fc+scale*(np.asarray(model['edges_hz'])-fc)
            sos = butter(int(model['filter_order']), edges, btype='bandpass', fs=fs, output='sos')
            bank.append(sos)
            guard = settling_samples(sos,fs)
            guards.append(guard)
            filter_rows.append(dict(width_scale=scale,index=i,frequency_hz=fc,low_hz=float(edges[0]),high_hz=float(edges[1]),guard_samples=guard))
        filters.append(bank)
    edge = max(int(manifest['edge_samples']),*guards)
    names = data.train_repetitions+data.validation_repetitions
    splits = ['train']*len(data.train_repetitions)+['validation']*len(data.validation_repetitions)
    nperseg = 32768
    if min(data.frame_counts[n] for n in names)-2*edge < nperseg:
        raise ValueError('Common guard leaves insufficient samples for PSD')
    print(f'Common edge {edge}, retained {data.frame_counts[names[0]]-2*edge}; 14 repetitions, {len(filters)} widths',flush=True)
    by_rep, cross_by_rep, rows, peak_rows, checks = [], [], [], [], []
    for name, split in zip(names,splits):
        _, raw = data.read_coordinates(name,0,data.frame_counts[name])
        full = raw[edge:-edge]
        kwargs = dict(fs=fs,nperseg=nperseg,noverlap=nperseg//2,axis=0)
        f, full_psd = welch(full,**kwargs)
        variants, crosses = [], []
        for scale, bank in zip(args.width_scales,filters):
            extracted = np.zeros_like(full)
            for model, sos in zip(models,bank):
                # Equivalent to full-vector projection; skip structurally zero coordinates.
                active = np.flatnonzero(np.any(np.abs(model['modes']) > 0,axis=1))
                comp,_ = projected_band(raw[:,active],sos,model['modes'][active],edge)
                extracted[:,active] += comp
            remainder = full-extracted
            err = float(np.linalg.norm(full-remainder-extracted)/np.linalg.norm(full))
            if err > 1e-12: raise RuntimeError('Reconstruction failed')
            _, pr = welch(remainder,**kwargs)
            _, pc = welch(extracted,**kwargs)
            _, cross = csd(remainder,extracted,**kwargs)
            cross = 2*cross.real
            closure = float(np.max(np.abs(full_psd-pr-pc-cross))/np.max(full_psd))
            if closure > 1e-10: raise RuntimeError('Spectral closure failed')
            check = dict(repetition=name,width_scale=scale,reconstruction_relative_error=err,spectral_closure_max_relative_error=closure)
            if scale == 1:
                old = np.load(mp.parent/manifest['records'][name]['files']['remainder']['path'])
                delta = edge-int(manifest['edge_samples'])
                old = old[delta:delta+len(full)]
                check['baseline_padding_difference_relative_to_full'] = float(np.linalg.norm(old-remainder)/np.linalg.norm(full))
            checks.append(check)
            variants.append(np.stack([full_psd,pr,pc]))
            crosses.append(cross)
            for lo,hi in [(50,1600),(150,1300),(1600,5000)]:
                mask = (f >= lo)&(f <= hi)
                power = np.sum(np.stack([full_psd,pr,pc])[:,mask],axis=1)*(f[1]-f[0])
                for j in range(data.n_coordinates):
                    a,r,c = power[:,j]
                    rows.append(dict(repetition=name,split=split,width_scale=scale,coordinate=f'G{j+1}',low_hz=lo,high_hz=hi,
                        full_power=float(a),remainder_power=float(r),peak_bank_power=float(c),
                        remainder_over_full=float(r/a),peak_bank_over_full=float(c/a),
                        remainder_over_peak=(float(r/c) if c > 0 else ''),
                        omitted_cross_over_full=float((a-r-c)/a)))
            # Local power ratios at each nominal peak; same three frequency bins across widths.
            for i,model in enumerate(models):
                center = float(model['frequency_hz'])
                q = int(np.argmin(abs(f-center)))
                active = np.flatnonzero(np.any(abs(model['modes']) > 0,axis=1))
                rr = float(pr[q-1:q+2,active].sum())
                cc = float(pc[q-1:q+2,active].sum())
                peak_rows.append(dict(repetition=name,split=split,width_scale=scale,oscillator_index=i,
                    frequency_hz=center,coordinates='+'.join(f'G{j+1}' for j in active),
                    remainder_over_peak_bank=rr/max(cc,1e-30)))
        by_rep.append(np.stack(variants))
        cross_by_rep.append(np.stack(crosses))
        print(f'Completed {name} ({split})',flush=True)
    psds = np.stack(by_rep,axis=1)
    cross = np.stack(cross_by_rep,axis=1)
    np.savez_compressed(args.output/'spectra.npz',frequency_hz=f,psd=psds,cross_remainder_bank=cross,
        width_scales=args.width_scales,repetitions=names,splits=splits,components=['full','remainder','extracted_bank'])
    write_csv(args.output/'power_ratios.csv',rows)
    write_csv(args.output/'peak_center_ratios.csv',peak_rows)
    write_csv(args.output/'filter_bands.csv',filter_rows)
    summary = dict(experiment=data.experiment if hasattr(data,'experiment') else manifest['parent_config']['experiment'],
        source_manifest=str(mp),source_config=manifest['parent_config'],source_signature=manifest['parent_signature'],
        bank_sha256=manifest['local_excess']['artifact_sha256'],width_scales=args.width_scales,
        definition='edges_new = Bessel_frequency + width_scale * (edges_saved - Bessel_frequency); same saved spatial vectors and filter orders',
        common_edge_samples=edge,retained_samples={n:data.frame_counts[n]-2*edge for n in names},fs=fs,
        nperseg=nperseg,noverlap=nperseg//2,frequency_spacing_hz=fs/nperseg,
        psd_axis_order=['width','repetition','component','frequency','coordinate'],
        peak_power_definition='PSD of the sum of observed extracted components; no stochastic oscillator simulation or excess-power subtraction',
        ratio_definition='CSV: integrated powers within each repetition. Frequency plot: ratio of equal-repetition mean PSDs. Components can have cross-spectra, so powers need not sum to full.',
        checks=checks,trained=False,test_repetitions_used=False)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    figures(args.output,f,psds,args.width_scales,names,splits)
    report = ['# Bessel extraction bandwidth comparison — 0p10','',
        'No oscillator fitting or neural training. Train repetitions 1–12 and validation 13–14 are processed separately; test 15–16 unused.',
        f'Common guard: {edge} samples at each end. Retained duration: {(data.frame_counts[names[0]]-2*edge)/fs:.4f} s. Welch Hann length {nperseg}, 50% overlap, {fs/nperseg:.4f} Hz bins.',
        '', 'Widths are 100%, 75%, and 50% of the original distance from each locked Bessel frequency to each edge (or the CLI-selected widths). Spatial vectors and filter orders are unchanged.',
        '', 'Peak power is the PSD of the measured extracted bank, not simulated oscillator power or spectral excess. Remainder + bank reconstructs the trajectory, but their PSDs require the cross term.',
        '', '| Width | Coordinate | Remainder / full (%) | Remainder / peak bank |', '|---|---|---:|---:|']
    for scale in args.width_scales:
        for j in range(6):
            sel=[r for r in rows if r['split']=='validation' and r['width_scale']==scale and r['coordinate']==f'G{j+1}' and r['low_hz']==150]
            rf=[100*r['remainder_over_full'] for r in sel]
            rp=[r['remainder_over_peak'] for r in sel]
            report.append(f'| {scale:.0%} | G{j+1} | {min(rf):.3g}–{max(rf):.3g} | {min(rp):.3g}–{max(rp):.3g} |')
    report += ['', 'Table: 150–1300 Hz; ranges are the two separate validation repetitions, not confidence intervals.',
        '', f'Maximum exact reconstruction relative error: {max(c["reconstruction_relative_error"] for c in checks):.3g}.',
        f'Maximum spectral closure error (full = remainder + bank + cross): {max(c["spectral_closure_max_relative_error"] for c in checks):.3g}.',
        '', 'Inspect remainder_psd_validation.png, remainder_to_peak_ratio_validation.png, and components_width_0.5_validation.png. Training counterparts and all-coordinate spectra are also saved.',
        '', 'PSD shape alone cannot establish neural learnability. No candidate is selected automatically.']
    (args.output/'summary.md').write_text('\n'.join(report)+'\n')
    print(f'Finished: {args.output}',flush=True)


if __name__ == '__main__':
    main()
