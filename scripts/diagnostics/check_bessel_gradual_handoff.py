"""Training-only, no-fit comparison of current and gradual Bessel extraction."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, welch, csd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.data_preparation.frequency_components import settling_samples, sha256
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from scripts.diagnostics.test_bessel_psd_attenuation import apply_gain


def main():
    source=ROOT/'runs/experiments/forcing_specific_0p08_benchmark_target'
    out=ROOT/'runs/diagnostics/bessel_gradual_handoff_0p08_train'
    if out.exists(): raise FileExistsError(out)
    manifest=json.loads((source/'remainder_data/data/manifest.json').read_text())
    data=SharedPODTrainingData(**manifest['parent_config'],output_dtype='float64')
    if data.signature()!=manifest['parent_signature']: raise ValueError('Source signature changed')
    artifacts,models=load_bank(source/'oscillators')
    if [sha256(p) for p in artifacts]!=manifest['local_excess']['artifact_sha256']:
        raise ValueError('Bank signature changed')
    fs=float(manifest['fs']); n=32768
    banks=[]; guards=[int(manifest['edge_samples'])]; scales=[]
    for candidate in [False,True]:
        bank=[]
        for m in models:
            fc=float(m['frequency_hz'])
            # Smooth endpoints; width 1 at 500, .75 at 1000, .5 at 1500 Hz.
            t=np.clip((fc-500)/1000,0,1)
            scale=1-.5*(.5-.5*np.cos(np.pi*t)) if candidate else 1.
            edges=fc+scale*(m['edges_hz']-fc)
            sos=butter(int(m['filter_order']),edges,fs=fs,btype='bandpass',output='sos')
            bank.append(sos); guards.append(settling_samples(sos,fs))
            if candidate: scales.append(float(scale))
        banks.append(bank)
    edge=max(guards)
    frequencies=np.fft.rfftfreq(n,1/fs)
    fade=np.ones_like(frequencies)
    t=np.clip((frequencies-1200)/500,0,1)
    fade=.5*(1+np.cos(np.pi*t))
    all_psd=[]; crosses=[]; checks=[]
    names=data.train_repetitions
    for name in names:
        _,raw=data.read_coordinates(name,0,data.frame_counts[name])
        full=raw[edge:-edge]
        if len(full)<n: raise ValueError('Insufficient retained samples')
        kwargs=dict(fs=fs,nperseg=n,noverlap=n//2,axis=0)
        f,pa=welch(full,**kwargs)
        outputs=[]; cx=[]
        for variant,bank in enumerate(banks):
            component=np.zeros_like(raw)
            for m,sos in zip(models,bank):
                active=np.flatnonzero(np.any(abs(m['modes'])>0,axis=1))
                u=m['modes'][active]
                analytic=hilbert(sosfiltfilt(sos,raw[:,active],axis=0,padlen=edge),axis=0)
                component[:,active]+=(analytic@u.conj()@u.T).real
            if variant:
                filtered=apply_gain(component,frequencies,np.broadcast_to(fade[:,None],(len(fade),10)),fs,n)
                # Padding sensitivity on the first training repetition only.
                if name==names[0]:
                    other=apply_gain(component,frequencies,np.broadcast_to(fade[:,None],(len(fade),10)),fs,2*n)
                    checks.append({'padding_difference_over_full':float(np.linalg.norm((filtered-other)[edge:-edge])/np.linalg.norm(full))})
                component=filtered
            c=component[edge:-edge]; r=full-c
            _,pr=welch(r,**kwargs); _,pc=welch(c,**kwargs); _,cross=csd(r,c,**kwargs)
            cross=2*cross.real
            reconstruction=np.linalg.norm(full-r-c)/np.linalg.norm(full)
            closure=np.max(abs(pa-pr-pc-cross))/np.max(pa)
            assert reconstruction<1e-12 and closure<1e-10
            if variant==0:
                old=np.load(source/'remainder_data/data'/manifest['records'][name]['files']['remainder']['path'])
                delta=edge-int(manifest['edge_samples'])
                checks.append({'repetition':name,'baseline_difference_over_full':float(np.linalg.norm(r-old[delta:delta+len(r)])/np.linalg.norm(full))})
            checks.append({'repetition':name,'variant':variant,'reconstruction':float(reconstruction),'spectral_closure':float(closure)})
            outputs.append(np.stack([pa,pr,pc]));cx.append(cross)
        all_psd.append(outputs);crosses.append(cx)
        print(f'Completed {name}',flush=True)
    p=np.asarray(all_psd); cross=np.asarray(crosses); mean=p.mean(axis=0)
    out.mkdir(parents=True)
    use=f<=5000
    np.savez_compressed(out/'spectra.npz',frequency_hz=f[use],psd=p[:,:,:,use],cross=cross[:,:,use],repetitions=names,variants=['current','scheduled'],components=['full','remainder','extracted'])
    fig,axes=plt.subplots(3,2,figsize=(11,9),sharex=True,layout='constrained')
    plot=(f>=50)&(f<=2500)
    for j,ax in enumerate(axes.flat):
        for values,label,color in [(mean[0,0,:,j],'Full','black'),(mean[0,1,:,j],'Current remainder','gray'),(mean[1,1,:,j],'Scheduled remainder','#D55E00'),(mean[1,2,:,j],'Scheduled extracted bank','#0072B2')]:
            ax.semilogy(f[plot],values[plot],label=label,color=color,lw=1)
        ax.set_ylim(mean[0,0,plot,j].min()*.001,mean[0,0,plot,j].max()*2)
        ax.set_title(f'G{j+1}');ax.set_ylabel('PSD [coefficient units²/Hz]');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Frequency [Hz]')
    fig.suptitle('0p08 training 1–12: equal-repetition mean; no model fitting\nBandwidth 100→50% over 500–1500 Hz; bank amplitude taper 1200–1700 Hz')
    fig.savefig(out/'remainder_psd.png',dpi=160);fig.savefig(out/'remainder_psd.pdf');plt.close(fig)
    rows=[]
    for lo,hi in [(100,500),(500,1000),(1000,1500),(1500,2000)]:
        mask=(f>=lo)&(f<hi)
        for j in range(6):
            a=p[:,:,0,mask,j].sum(axis=-1);r=p[:,:,1,mask,j].sum(axis=-1);c=p[:,:,2,mask,j].sum(axis=-1)
            rows.append(dict(low_hz=lo,high_hz=hi,coordinate=f'G{j+1}',current_remainder_fraction=float((r[:,0]/a[:,0]).mean()),scheduled_remainder_fraction=float((r[:,1]/a[:,1]).mean()),scheduled_remainder_min=float((r[:,1]/a[:,1]).min()),scheduled_remainder_max=float((r[:,1]/a[:,1]).max()),scheduled_cross_fraction=float(((a[:,1]-r[:,1]-c[:,1])/a[:,1]).mean())))
    report=['# Gradual handoff — 0p08, training only','',
        'No oscillator fitting or neural training. Saved frequencies/modes/orders retained. Width scales smoothly from 1 at 500 Hz to .5 at 1500 Hz (cosine interpolation); extracted bank additionally receives a cosine amplitude fade from 1200 to 1700 Hz. G7–G10 unchanged.',
        f'Common edge {edge} samples; Welch {n} samples, 50% overlap. Ratios below are equal-repetition means of within-record band-power ratios; train repetitions 1–12 only.',
        '', '| Hz | Coordinate | Current remainder/full | Scheduled remainder/full | Scheduled cross/full |','|---|---|---:|---:|---:|']
    for row in rows:
        report.append(f"| {row['low_hz']}–{row['high_hz']} | {row['coordinate']} | {row['current_remainder_fraction']:.1%} | {row['scheduled_remainder_fraction']:.1%} | {row['scheduled_cross_fraction']:.1%} |")
    report+=['','The schedule increases neural responsibility gradually in band-integrated power, but the remainder retains strong alternating peaks and notches around 800–1400 Hz. The transition cross term is approximately 18–21% of full power for G1/G2/G3/G5/G6 in 1000–1500 Hz. This is an allocation candidate, not evidence that the target is easier to learn.', '', 'Extracted-bank PSD is measured, not a fitted oscillator prediction. Remainder and bank require the cross term for spectral closure. No neural learnability claim.']
    (out/'summary.md').write_text('\n'.join(report)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(source_manifest=str(source/'remainder_data/data/manifest.json'),source_signature=manifest['parent_signature'],bank_sha256=manifest['local_excess']['artifact_sha256'],train_repetitions=names,edge=edge,width_scales=scales,bank_amplitude_fade_hz=[1200,1700],checks=checks,ratios=rows),indent=2)+'\n')
    print('\n'.join(report),flush=True)


if __name__=='__main__':main()
