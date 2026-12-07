"""Oracle test: refilter the exact scheduled remainder, training recordings only."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, welch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.data_preparation.frequency_components import sha256
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from scripts.diagnostics.test_bessel_psd_attenuation import apply_gain


def main():
    base=ROOT/'runs/diagnostics/bessel_gradual_handoff_0p08_train'
    out=base/'output_refilter'
    if out.exists(): raise FileExistsError(out)
    config=json.loads((base/'summary.json').read_text())
    mp=Path(config['source_manifest']);manifest=json.loads(mp.read_text())
    data=SharedPODTrainingData(**manifest['parent_config'],output_dtype='float64')
    assert data.signature()==config['source_signature']
    artifacts,models=load_bank(mp.parents[2]/'oscillators')
    assert [sha256(p) for p in artifacts]==config['bank_sha256']
    fs=float(manifest['fs']);edge=config['edge'];n=32768
    f=np.fft.rfftfreq(n,1/fs)
    lo,hi=config['bank_amplitude_fade_hz']
    fade=.5*(1+np.cos(np.pi*np.clip((f-lo)/(hi-lo),0,1)))
    gain=np.broadcast_to(fade[:,None],(len(fade),10))
    bank=[butter(int(m['filter_order']),float(m['frequency_hz'])+s*(m['edges_hz']-float(m['frequency_hz'])),fs=fs,btype='bandpass',output='sos') for m,s in zip(models,config['width_scales'])]
    def extract(raw,guard=edge,padding=n):
        component=np.zeros_like(raw)
        for m,sos in zip(models,bank):
            active=np.flatnonzero(np.any(abs(m['modes'])>0,axis=1));u=m['modes'][active]
            analytic=hilbert(sosfiltfilt(sos,raw[:,active],axis=0,padlen=guard),axis=0)
            component[:,active]+=(analytic@u.conj()@u.T).real
        return apply_gain(component,f,gain,fs,padding)
    with np.load(base/'spectra.npz') as z:
        previous=z['psd'][:,1].copy();prev_f=z['frequency_hz'];names=z['repetitions'].astype(str)
    assert names.tolist()==list(data.train_repetitions)
    spectra=[];rows=[];checks=[]
    for index,name in enumerate(names):
        _,a=data.read_coordinates(name,0,data.frame_counts[name])
        c=extract(a);r=a-c
        r2=r-extract(r)
        scored=[v[edge:-edge] for v in [a,r,c,r2,c+r2]]
        kwargs=dict(fs=fs,nperseg=n,noverlap=n//2,axis=0)
        powers=np.stack([welch(v,**kwargs)[1] for v in scored])
        mask=f<=prev_f[-1]
        np.testing.assert_allclose(powers[:3,mask],previous[index],rtol=1e-9,atol=1e-9)
        # Repeat with larger boundary padding on one record, keeping score interval fixed.
        if index==0:
            other_c=extract(a,guard=2*edge,padding=2*n)
            other_r=a-other_c
            other_r2=other_r-extract(other_r,guard=2*edge,padding=2*n)
            checks.append(dict(double_padding_difference_over_full=float(np.linalg.norm((other_r2-r2)[edge:-edge])/np.linalg.norm(scored[0]))))
        np.testing.assert_array_equal(scored[1][:,6:],scored[3][:,6:])
        checks.append(dict(repetition=name,reassembled_signal_relative_error=float(np.linalg.norm(scored[4]-scored[0])/np.linalg.norm(scored[0]))))
        spectra.append(powers[:,mask])
        for low,high in [(100,500),(500,1000),(1000,1500),(1500,2000),(100,2000)]:
            use=(f>=low)&(f<high)
            integrated=powers[:,use].sum(axis=1)
            for j in range(6):
                full,rem,comp,refiltered,reassembled=integrated[:,j]
                rows.append(dict(repetition=name,coordinate=f'G{j+1}',low_hz=low,high_hz=high,remainder_retained=refiltered/rem,remainder_power_loss_over_full=(rem-refiltered)/full,reassembled_over_full=reassembled/full,independent_before_over_full=(comp+rem)/full,independent_after_over_full=(comp+refiltered)/full))
        print(f'Completed {name}',flush=True)
    spectra=np.asarray(spectra);mean=spectra.mean(axis=0);f=prev_f
    out.mkdir()
    np.savez_compressed(out/'spectra.npz',frequency_hz=f,psd=spectra,repetitions=names,components=['full','remainder','extracted','refiltered_remainder','extracted_plus_refiltered_remainder'])
    report=['# Perfect-remainder output-filter test — training 0p08','',
        'Apply the scheduled complement R to the exact measured remainder r=Ra. Compare Rr with r and c+Rr with the original a=c+r. All 12 training recordings; no fitting. Same full-record operators and scored interval as the preceding schedule test. G7–G10 unchanged.',
        'Reassembled spectra retain the original component dependence. Independent sums are sums of marginal PSDs, not fitted-bank predictions. Their before/after difference isolates the effect of output filtering on the remainder power with any fixed independent oscillator bank.',
        '', '| Hz | Coordinate | Remainder retained | Lost remainder power / full | Reassembled / full | Independent before / full | Independent after / full |','|---|---|---:|---:|---:|---:|---:|']
    averages=[]
    for low,high in [(100,500),(500,1000),(1000,1500),(1500,2000),(100,2000)]:
        for j in range(6):
            sel=[r for r in rows if r['coordinate']==f'G{j+1}' and r['low_hz']==low and r['high_hz']==high]
            avg={k:float(np.mean([r[k] for r in sel])) for k in ['remainder_retained','remainder_power_loss_over_full','reassembled_over_full','independent_before_over_full','independent_after_over_full']}
            averages.append(dict(low_hz=low,high_hz=high,coordinate=f'G{j+1}',**avg))
            report.append(f'| {low}–{high} | G{j+1} | '+' | '.join(f'{v:.1%}' for v in avg.values())+' |')
    report+=['','All table entries are equal-repetition averages of within-record power ratios. Spectra use Hann Welch nperseg=32768 with 50% overlap. Ratios above 100% are possible because overlapping extraction filters are not orthogonal projections.',f"Boundary sensitivity (double padding, first training recording): {checks[0]['double_padding_difference_over_full']:.3g} relative to full signal."]
    (out/'summary.md').write_text('\n'.join(report)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(source=str(base),repetitions=names.tolist(),fs=fs,nperseg=n,edge=edge,ratios=rows,averages=averages,checks=checks),indent=2)+'\n')
    fig,axes=plt.subplots(3,2,figsize=(11,9),sharex=True,layout='constrained');use=(f>=50)&(f<=2500)
    for j,ax in enumerate(axes.flat):
        for k,label,color in [(0,'Full reference','black'),(4,'Original extracted + refiltered remainder','#009E73'),(1,'Exact scheduled remainder','#D55E00'),(3,'Remainder after output filter','#0072B2')]:
            ax.semilogy(f[use],mean[k,use,j],label=label,color=color,lw=1)
        ax.set_ylim(mean[0,use,j].min()*.001,mean[0,use,j].max()*2);ax.set_title(f'G{j+1}');ax.grid(alpha=.2);ax.set_ylabel('PSD [coefficient units²/Hz]')
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Frequency [Hz]')
    fig.suptitle('0p08: perfect measured remainder passed through output filter\nTraining 1–12 equal-repetition mean; original measured component added back')
    for ext in ['png','pdf']:fig.savefig(out/f'psd.{ext}',dpi=160)
    plt.close(fig)
    print('\n'.join(report),flush=True)


if __name__=='__main__':main()
