"""One scheduled-remainder fit, then paired raw/filtered validation rollouts.

No oscillator refit, no diffusion post-calibration, and no test-record access.
Uses the exact schedule already inspected in the training-only diagnostics.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert, welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.data_preparation.frequency_components import sha256, FrequencyComponentData
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from scripts.diagnostics.test_bessel_psd_attenuation import apply_gain
from modelling.neural_sde.train import main as train_main, load_model

DIAG=ROOT/'runs/diagnostics/bessel_gradual_handoff_0p08_train'
OUT=ROOT/'runs/experiments/bessel_scheduled_remainder_pilot_0p08'


class ScheduledOperator:
    def __init__(self):
        self.spec=json.loads((DIAG/'summary.json').read_text())
        self.parent=json.loads(Path(self.spec['source_manifest']).read_text())
        artifacts,self.models=load_bank(Path(self.spec['source_manifest']).parents[2]/'oscillators')
        assert [sha256(p) for p in artifacts]==self.spec['bank_sha256']
        self.fs=float(self.parent['fs']);self.edge=self.spec['edge'];self.n=32768
        self.f=np.fft.rfftfreq(self.n,1/self.fs)
        lo,hi=self.spec['bank_amplitude_fade_hz']
        fade=.5*(1+np.cos(np.pi*np.clip((self.f-lo)/(hi-lo),0,1)))
        self.gain=np.broadcast_to(fade[:,None],(len(fade),10))
        self.edges=[float(m['frequency_hz'])+s*(m['edges_hz']-float(m['frequency_hz'])) for m,s in zip(self.models,self.spec['width_scales'])]
        self.filters=[butter(int(m['filter_order']),b,fs=self.fs,btype='bandpass',output='sos') for m,b in zip(self.models,self.edges)]

    def remainder(self,raw):
        comp=np.zeros_like(raw,dtype=np.float64)
        for m,sos in zip(self.models,self.filters):
            active=np.flatnonzero(np.any(abs(m['modes'])>0,axis=1));u=m['modes'][active]
            analytic=hilbert(sosfiltfilt(sos,raw[:,active],axis=0,padlen=self.edge),axis=0)
            comp[:,active]+=(analytic@u.conj()@u.T).real
        return raw-apply_gain(comp,self.f,self.gain,self.fs,self.n)


def prepare(op):
    data=SharedPODTrainingData(**op.parent['parent_config'],output_dtype='float64')
    assert data.signature()==op.spec['source_signature']
    dest=OUT/'remainder_data/data';mp=dest/'manifest.json'
    if mp.exists():
        saved=json.loads(mp.read_text())
        assert saved['schedule']==op.spec and saved['parent_signature']==data.signature()
        return mp
    if dest.exists():raise FileExistsError(f'Incomplete cache: {dest}')
    dest.mkdir(parents=True)
    manifest=dict(version=1,parent_config=data.source_config,parent_signature=data.signature(),
        bands_hz=[b.tolist() for b in op.edges],edge_samples=op.edge,fs=op.fs,
        filter_method='zero-phase band filters + Hilbert complex projections + cosine bank fade 1200–1700 Hz',
        initialization='offline decomposition; not causal',schedule=op.spec,records={})
    with np.load(DIAG/'spectra.npz') as z: original=z['psd'][:,1,1].copy();original_f=z['frequency_hz']
    for k,name in enumerate(data.train_repetitions+data.validation_repetitions):
        time,raw=data.read_coordinates(name,0,data.frame_counts[name])
        r=op.remainder(raw)[op.edge:-op.edge]
        if name in data.train_repetitions:
            f,p=welch(r,fs=op.fs,nperseg=op.n,noverlap=op.n//2,axis=0)
            np.testing.assert_allclose(p[f<=original_f[-1]],original[k],rtol=1e-9,atol=1e-9)
        files={}
        for label,array in [('time',time[op.edge:-op.edge]),('full',raw[op.edge:-op.edge]),('remainder',r)]:
            path=dest/f'{name}_{label}.npy';np.save(path,array,allow_pickle=False)
            files[label]=dict(path=path.name,sha256=sha256(path))
        manifest['records'][name]=dict(frames=len(r),files=files)
        print(f'Prepared {name}',flush=True)
    mp.write_text(json.dumps(manifest,indent=2)+'\n')
    # Exercise the actual training-cache loader before launching training.
    check=FrequencyComponentData(**data.source_config,temporal_component_manifest=str(mp),temporal_component='remainder',output_dtype='float64')
    assert len(check.train_repetitions)==12 and len(check.validation_repetitions)==2
    return mp


def train(mp,op):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for this bounded pilot; refusing CPU fallback')
    checkpoint=OUT/'checkpoint/best.pt'
    if checkpoint.exists():
        saved=json.loads((checkpoint.parent/'config.json').read_text())
        assert saved['data']['temporal_component_manifest']==str(mp)
        return checkpoint
    parent=op.parent['parent_config']
    args=['train','--experiment','0p08','--rank','10','--data-root',parent['data_root'],
        '--shared-basis',parent['shared_basis'],'--temporal-component-manifest',str(mp),
        '--temporal-component','remainder','--validation-reps','13','14','--test-reps','15','16',
        '--state-variable','velocity','--lag','1','--history','15','--drift-type','damped_residual',
        '--damped-operator','spsd','--residual-architecture','tcn','--tcn-context-frames','15',
        '--tcn-channels','32','--tcn-kernel-size','3','--tcn-dilations','1','2','4',
        '--diffusion-type','diagonal','--train-mode','joint','--train-trim-percent','0.0',
        '--diffusion-trim-percent','0.0','--multistep-objective','energy_score',
        '--multistep-target','velocity','--multistep-weight','0.03','--multistep-horizons','2','5','10','20',
        '--multistep-particle-counts','4','4','4','4','--multistep-window-fraction','0.005',
        '--multistep-window-sampling','batches','--multistep-gradient-groups','drift','diffusion',
        '--tcn-rollout-cache','--learning-rate','0.0002','--batch-size','256','--epochs','5',
        '--seed','0','--device','cuda','--output',str(checkpoint.parent)]
    (OUT/'training_command.json').write_text(json.dumps(args,indent=2)+'\n')
    train_main(args)
    return checkpoint


def evaluate(mp,checkpoint,op):
    out=OUT/'validation';out.mkdir(exist_ok=True)
    if (out/'summary.json').exists():return
    manifest=json.loads(mp.read_text());names=[f'Ca_ac_0p000664_rep{i}' for i in [13,14]]
    model,_=load_model(checkpoint,'cuda');h=model.config.history_steps;start=max(32,h)
    length=49152;total=length+2*op.edge
    arrays=[np.load(mp.parent/manifest['records'][name]['files']['remainder']['path']) for name in names]
    refs=np.stack([a[start+op.edge:start+op.edge+length] for a in arrays])
    assert refs.shape==(2,length,10)
    initial=torch.tensor(np.stack([a[start] for a in arrays]),dtype=torch.float32,device='cuda')
    history=torch.tensor(np.stack([a[start-h:start][::-1].copy() for a in arrays]),dtype=torch.float32,device='cuda')
    print('Validation: two independent paths per repetition, identical draws for raw/filtered comparison',flush=True)
    with torch.inference_mode():
        generated=model.rollout(initial,horizon=total-1,num_trajectories=2,history_states=history,seed=20261117).cpu().numpy()
    if not np.isfinite(generated).all():raise RuntimeError('Nonfinite validation rollout')
    raw=generated[:,:,op.edge:-op.edge].copy()
    filtered=np.stack([np.stack([op.remainder(path)[op.edge:-op.edge] for path in condition]) for condition in generated])
    kw=dict(fs=op.fs,nperseg=op.n,noverlap=op.n//2,axis=-2)
    f,pref=welch(refs,**kw);_,praw=welch(raw,**kw);_,pfilt=welch(filtered,**kw)
    np.savez_compressed(out/'rollouts.npz',raw=raw,filtered=filtered,reference=refs,repetitions=names,seed=20261117,fs=op.fs)
    np.savez_compressed(out/'spectra.npz',frequency_hz=f,reference=pref,raw=praw,filtered=pfilt,repetitions=names)
    rows=[]
    for low,high in [(100,500),(500,1000),(1000,1500),(1500,2500),(2500,10000)]:
        mask=(f>=low)&(f<high)
        for i,name in enumerate(names):
            for j in range(10):
                target=pref[i,mask,j];before=praw[i].mean(axis=0)[mask,j];after=pfilt[i].mean(axis=0)[mask,j]
                rows.append(dict(repetition=name,coordinate=f'G{j+1}',low_hz=low,high_hz=high,
                    raw_power_over_target=float(before.sum()/target.sum()),filtered_power_over_target=float(after.sum()/target.sum()),
                    raw_psd_rmse_db=float(np.sqrt(np.mean((10*np.log10(np.maximum(before,1e-30)/np.maximum(target,1e-30)))**2))),
                    filtered_psd_rmse_db=float(np.sqrt(np.mean((10*np.log10(np.maximum(after,1e-30)/np.maximum(target,1e-30)))**2)))))
    fig,axes=plt.subplots(5,2,figsize=(11,14),sharex=True,layout='constrained');use=(f>=50)&(f<=5000)
    for j,ax in enumerate(axes.flat):
        for p,label,color in [(pref.mean(0),'Measured scheduled remainder','black'),(praw.mean((0,1)),'Neural raw','#0072B2'),(pfilt.mean((0,1)),'Neural output-filtered','#D55E00')]:ax.loglog(f[use],p[use,j],label=label,color=color,lw=1)
        ax.set_title(f'G{j+1}');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Frequency [Hz]')
    fig.suptitle('Scheduled-remainder pilot: validation 13–14, two paths each\nSame neural draws before/after filtering; no oscillator bank or diffusion post-calibration')
    for ext in ['png','pdf']:fig.savefig(out/f'remainder_psd.{ext}',dpi=150)
    plt.close(fig)
    (out/'summary.json').write_text(json.dumps(dict(checkpoint=str(checkpoint),repetitions=names,paths_per_repetition=2,score_length=length,seed=20261117,test_used=False,oscillator_refitted=False,diffusion_postcalibration=False,metrics=rows),indent=2)+'\n')
    report=['# Scheduled remainder: paired output-filter pilot','', 'Fresh five-epoch TCN-15 fit; existing benchmark architecture and losses. No diffusion post-calibration. Validation repetitions 13–14, two generated paths each, identical trajectories before/after output filtering. No oscillator refit or full-hybrid comparison; test data unused.', '', '| Hz | Raw PSD RMSE (dB) | Filtered PSD RMSE (dB) |','|---|---:|---:|']
    for low,high in [(100,500),(500,1000),(1000,1500),(1500,2500),(2500,10000)]:
        selected=[r for r in rows if r['low_hz']==low and int(r['coordinate'][1:])<=6]
        report.append(f"| {low}–{high} | {np.mean([r['raw_psd_rmse_db'] for r in selected]):.2f} | {np.mean([r['filtered_psd_rmse_db'] for r in selected]):.2f} |")
    report+=['','Table averages coordinate-level spectral RMSE equally across G1–G6 and the two validation recordings. Narrow near-zero targets can dominate log errors.', '', '| Hz | Raw power / remainder target | Filtered power / remainder target |', '|---|---:|---:|']
    for low,high in [(100,500),(500,1000),(1000,1500),(1500,2500),(2500,10000)]:
        selected=[r for r in rows if r['low_hz']==low and int(r['coordinate'][1:])<=6]
        report.append(f"| {low}–{high} | {np.median([r['raw_power_over_target'] for r in selected]):.2f} | {np.median([r['filtered_power_over_target'] for r in selected]):.2f} |")
    report+=['', 'Power table reports medians across the 12 coordinate/recording pairs (G1–G6, validation 13–14); it is not a pooled power ratio. This is a small pilot, not an established improvement over the calibrated benchmark.']
    (out/'summary.md').write_text('\n'.join(report)+'\n');print('\n'.join(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    operator=ScheduledOperator();manifest_path=prepare(operator)
    if not args.prepare_only:evaluate(manifest_path,train(manifest_path,operator),operator)
