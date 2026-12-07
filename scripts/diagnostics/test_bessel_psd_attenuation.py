"""Train-only PSD-dependent attenuation diagnostic; no oscillator or SDE fit.

This tests scalar, coordinate-wise gains on G1-G6, not a 73-state Bessel-bank
extraction. The extracted trajectory is full minus filtered remainder, exactly.
"""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.signal import welch, csd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData

BASE = ROOT/'runs/diagnostics/bessel_remainder_bandwidth_0p10'
OUT = ROOT/'runs/diagnostics/bessel_psd_attenuation_0p10'


def apply_gain(raw, frequency, gain, fs, padding):
    length = next_fast_len(len(raw)+2*padding)
    extended = np.pad(raw, ((padding,length-len(raw)-padding),(0,0)), mode='reflect')
    ff = rfftfreq(length,1/fs)
    gg = np.stack([np.interp(ff,frequency,gain[:,j]) for j in range(raw.shape[1])],axis=1)
    result = irfft(rfft(extended,axis=0)*gg,n=length,axis=0)
    return result[padding:padding+len(raw)]


def main():
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {OUT}')
    OUT.mkdir(parents=True,exist_ok=True)
    metadata = json.loads((BASE/'summary.json').read_text())
    with np.load(BASE/'spectra.npz') as z:
        frequency = z['frequency_hz'].copy()
        old = z['psd'].copy()
        names = z['repetitions'].astype(str)
        splits = z['splits'].astype(str)
    train = splits == 'train'
    fs = metadata['fs']
    edge = metadata['common_edge_samples']
    nperseg = metadata['nperseg']
    df = frequency[1]-frequency[0]
    full_train = old[0,train,0].mean(axis=0)
    # Fixed heuristic: broad lower spectral envelope, not a physical-background estimate.
    log_psd = np.log(np.maximum(full_train,1e-30))
    smooth_log = gaussian_filter1d(log_psd, sigma=.8, axis=0, mode='nearest')
    window = int(round(150/df)) | 1
    floor_log = percentile_filter(smooth_log,percentile=25,size=(window,1),mode='nearest')
    floor_log = gaussian_filter1d(floor_log,sigma=30/df,axis=0,mode='nearest')
    background = np.exp(floor_log)
    estimated_psd = np.exp(smooth_log)
    weight = np.ones_like(frequency)
    weight[frequency <= 40] = 0
    lo = (frequency > 40)&(frequency < 70)
    weight[lo] = .5*(1-np.cos(np.pi*(frequency[lo]-40)/30))
    hi = (frequency > 1450)&(frequency < 1700)
    weight[hi] = .5*(1+np.cos(np.pi*(frequency[hi]-1450)/250))
    weight[frequency >= 1700] = 0
    levels = [.75,1.,1.25]
    gains = []
    for level in levels:
        g = np.minimum(1,np.sqrt(level*background/estimated_psd))
        g = 1-weight[:,None]*(1-g)
        g[:,6:] = 1
        gains.append(g)
    gains = np.stack(gains)
    data = SharedPODTrainingData(**metadata['source_config'],output_dtype='float64')
    if data.signature() != metadata['source_signature']:
        raise ValueError('Current sources differ from matched bandwidth diagnostic')
    kwargs = dict(fs=fs,nperseg=nperseg,noverlap=nperseg//2,axis=0)
    per_rep, crosses, rows, checks = [], [], [], []
    for rep,name in enumerate(names):
        _,raw = data.read_coordinates(name,0,data.frame_counts[name])
        full = raw[edge:-edge]
        f,pfull = welch(full,**kwargs)
        np.testing.assert_allclose(pfull,old[0,rep,0],rtol=1e-10,atol=1e-12)
        outputs, cross_outputs = [], []
        for level,gain in zip(levels,gains):
            remainder = apply_gain(raw,frequency,gain,fs,nperseg)[edge:-edge]
            extracted = full-remainder
            _,pr = welch(remainder,**kwargs)
            _,pc = welch(extracted,**kwargs)
            _,cross = csd(remainder,extracted,**kwargs)
            cross = 2*cross.real
            reconstruction = np.linalg.norm(full-remainder-extracted)/np.linalg.norm(full)
            closure = np.max(abs(pfull-pr-pc-cross))/np.max(pfull)
            if reconstruction > 1e-12 or closure > 1e-10:
                raise RuntimeError('Failed reconstruction or spectral closure')
            check = dict(repetition=name,background_multiplier=level,
                reconstruction_relative_error=float(reconstruction),spectral_closure_relative_error=float(closure))
            if splits[rep] == 'validation' and level == 1:
                other = apply_gain(raw,frequency,gain,fs,2*nperseg)[edge:-edge]
                check['double_padding_relative_difference'] = float(np.linalg.norm(other-remainder)/np.linalg.norm(remainder))
            checks.append(check)
            outputs.append(np.stack([pfull,pr,pc]))
            cross_outputs.append(cross)
            band = (f >= 150)&(f <= 1300)
            power = np.sum(np.stack([pfull,pr,pc])[:,band],axis=1)*df
            # Contrast/roughness descriptive only; no neural learnability claim.
            for j in range(6):
                a,r,c = power[:,j]
                smooth = gaussian_filter1d(np.log(np.maximum(pr[:,j],1e-30)),sigma=30/df)
                ripple = np.std((np.log(np.maximum(pr[:,j],1e-30))-smooth)[band])*10/np.log(10)
                rows.append(dict(repetition=name,split=splits[rep],background_multiplier=level,coordinate=f'G{j+1}',
                    remainder_over_full=float(r/a),extracted_over_full=float(c/a),remainder_over_extracted=float(r/max(c,1e-30)),
                    independent_sum_over_full=float((r+c)/a),omitted_cross_over_full=float((a-r-c)/a),
                    log_psd_ripple_std_db=float(ripple)))
        per_rep.append(np.stack(outputs))
        crosses.append(np.stack(cross_outputs))
        print(f'Completed {name} ({splits[rep]})',flush=True)
    psd = np.stack(per_rep,axis=1)
    np.savez_compressed(OUT/'spectra.npz',frequency_hz=f,psd=psd,cross_remainder_extracted=np.stack(crosses,axis=1),
        gains=gains,background=background,training_psd_estimate=estimated_psd,background_multipliers=levels,
        repetitions=names,splits=splits,components=['full','remainder','extracted'])
    with (OUT/'power_ratios.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary = dict(source_diagnostic=str(BASE),source_config=metadata['source_config'],
        source_signature=metadata['source_signature'],trained=False,test_repetitions_used=False,
        gain_fitting_repetitions=names[train].tolist(),validation_repetitions=names[~train].tolist(),
        caveat='Coordinate-wise G1-G6 attenuation: not the original complex rank-one Bessel extraction; no oscillator fit or proof of physical background separation.',
        gain='min(1, sqrt(level * background / smoothed_training_mean_PSD)); cosine blend to identity at frequency boundaries',
        background_estimator=dict(log_psd_smoothing_bins=.8,percentile=25,window_hz=150,window_bins=window,gaussian_smoothing_sigma_hz=30),
        filter_region_hz=[40,1700],full_strength_region_hz=[70,1450],background_multipliers=levels,
        common_edge_samples=edge,fs=fs,nperseg=nperseg,checks=checks)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    use = (f >= 40)&(f <= 2200)
    for split in ['train','validation']:
        indices = splits == split
        mean = psd[:,indices].mean(axis=1)
        previous = old[:,indices].mean(axis=1)
        fig,axes = plt.subplots(3,2,figsize=(12,10),sharex=True,layout='constrained')
        for j,ax in enumerate(axes.flat):
            for y,label,color,style in [
                (mean[1,0,:,j],'Measured full','black','-'),
                (previous[0,1,:,j],'Current remainder','#999999','-'),
                (previous[2,1,:,j],'50% band-width remainder','#0072B2','-'),
                (mean[1,1,:,j],'PSD-attenuated remainder','#D55E00','-'),
                (background[:,j],'Train-estimated background','#009E73','--')]:
                ax.semilogy(f[use],y[use],label=label,color=color,ls=style,lw=1.1)
            lo = mean[:,1,:,j].min(axis=0); hi = mean[:,1,:,j].max(axis=0)
            ax.fill_between(f[use],lo[use],hi[use],color='#D55E00',alpha=.15,label='Background level ×0.75–1.25')
            ax.set_title(f'Global POD G{j+1}')
            ax.set_ylabel('PSD [POD coefficient units² / Hz]')
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7)
        for ax in axes[-1]: ax.set_xlabel('Frequency [Hz]')
        fig.suptitle(f'0p10 — PSD-dependent attenuation; {split} equal-repetition mean\nGain estimated on train 1–12 and frozen; shaded region is background-level sensitivity')
        for ext in ['png','pdf']: fig.savefig(OUT/f'remainder_comparison_{split}.{ext}',dpi=155)
        plt.close(fig)
    val = psd[1,splits=='validation'].mean(axis=0)
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True,layout='constrained')
    for j,ax in enumerate(axes.flat):
        for y,label,color in [(val[0,:,j],'Full','black'),(val[1,:,j],'Remainder','#D55E00'),(val[2,:,j],'Extracted','#0072B2'),(val[1,:,j]+val[2,:,j],'Sum if generated independently','#CC79A7')]:
            ax.semilogy(f[use],y[use],label=label,color=color,lw=1.1)
        ax.set_ylim(np.min(val[0,use,j])*.03,np.max(val[0,use,j])*2)
        ax.set_title(f'G{j+1}');ax.set_ylabel('PSD [POD coefficient units² / Hz]');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('Frequency [Hz]')
    fig.suptitle('0p10 — measured component spectra; validation mean\nIndependent sum omits measured cross-spectrum; not a fitted model rollout')
    for ext in ['png','pdf']:fig.savefig(OUT/f'component_power_validation.{ext}',dpi=155)
    plt.close(fig)
    report=['# PSD-dependent attenuation test — 0p10','',
        'No training or oscillator fitting. Coordinate-wise G1–G6 attenuation, G7–G10 unchanged. This is not yet a 73-state Bessel decomposition.',
        'A lower-envelope background is estimated only from training repetitions 1–12: log PSD smoothed by 0.8 bins, 25th percentile in 150 Hz windows, then Gaussian smoothing with sigma 30 Hz. The gain is frozen for validation 13–14; test 15–16 is unused.',
        'The square-root attenuation is blended to identity over 40–70 Hz and 1450–1700 Hz. Source recordings and scoring intervals match the narrower-band diagnostic. Orange shading in comparison figures is background multiplier 0.75–1.25, not a confidence interval.',
        '', '| Coordinate | Remainder / full | Remainder / extracted | Independent sum / full |', '|---|---:|---:|---:|']
    for j in range(6):
        sel=[r for r in rows if r['coordinate']==f'G{j+1}' and r['split']=='validation' and r['background_multiplier']==1]
        cells=[]
        for key in ['remainder_over_full','remainder_over_extracted','independent_sum_over_full']:
            vals=[r[key] for r in sel];cells.append(f'{min(vals):.3f}–{max(vals):.3f}')
        report.append('| G'+str(j+1)+' | '+' | '.join(cells)+' |')
    report += ['', 'Ratios integrate 150–1300 Hz separately within repetitions. Ranges cover validation repetitions 13 and 14. Independent sum is a second-order diagnostic, not a generated model.',
        f'Maximum exact reconstruction error: {max(c["reconstruction_relative_error"] for c in checks):.3g}.',
        f'Maximum spectral closure error: {max(c["spectral_closure_relative_error"] for c in checks):.3g}.',
        f'Maximum validation padding sensitivity: {max(c.get("double_padding_relative_difference",0) for c in checks):.3g}.',
        '', 'This tests spectral flattening and held-out transfer of the fixed filter. It does not establish neural learnability, an identified physical background, or oscillator representability of the extracted component.']
    (OUT/'summary.md').write_text('\n'.join(report)+'\n')
    print('\n'.join(report),flush=True)


if __name__=='__main__':main()
