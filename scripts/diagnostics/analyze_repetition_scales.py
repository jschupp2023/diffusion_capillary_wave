"""Read-only repetition energy/history audit; write figures and tables to --output.

Uses archived exact geometric energies (sampled frames, not continuous traces),
and the actual shared-basis remainder supplied to the condition-specific SDE.
Training repetitions 1--12 and validation 13--14 stay separate; no test data.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from html import escape
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/repetition-scale-matplotlib")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr
import torch

CONDITIONS = ["0p07", "0p08", "0p10", "0p15", "0p18", "0p20", "0p25"]
EXP = ROOT / "runs/adaptive/cross_condition_pure_sde_simplified"
COLORS = plt.get_cmap("tab20")(np.arange(14))
HISTORIES = [15, 32, 1152, 5760]


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def savefig(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=180)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def rho(x, y):
    return float(spearmanr(x, y).statistic)


def energy_data():
    sources = {
        "clean_r200": ROOT / "runs/clean_reduced_r200_capillary_energy/all_conditions/capillary_energy.h5",
        "clean_r10": ROOT / "runs/clean_reduced_r10_capillary_energy/all_conditions/capillary_energy.h5",
        "raw": ROOT.parent / "reduced_data/capillary_energy/raw_capillary_energy_2000frames/raw_capillary_energy.h5",
    }
    result, provenance = {}, {}
    for source, path in sources.items():
        result[source] = {}
        provenance[source] = {"path": str(path), "size": path.stat().st_size,
                              "mtime_ns": path.stat().st_mtime_ns}
        with h5py.File(path, "r") as f:
            provenance[source]["root_attributes"] = {k: str(v) for k, v in f.attrs.items()
                                                      if k != "projection_configuration"}
            for cond in CONDITIONS:
                manifest = json.loads((EXP / cond / "remainder_data/data/manifest.json").read_text())
                edge_t = manifest["edge_samples"] / manifest["fs"]
                result[source][cond] = []
                for rep in range(1, 15):
                    if source == "raw":
                        if cond not in f["recordings"]:
                            continue
                        names = [k for k in f[f"recordings/{cond}"] if k.endswith(f"_rep{rep}")]
                        assert len(names) == 1
                        g = f[f"recordings/{cond}/{names[0]}"]
                        duration = json.loads(g.attrs["summary"])["duration_seconds"]
                        t, e = g["time_seconds"][:], g["E_exact"][:]
                        frame = g["frame_indices"][:]
                    else:
                        g = f[f"recordings/{cond}_rep{rep}"]
                        fingerprint=json.loads(g.attrs['source_fingerprint'])
                        stat=Path(fingerprint['path']).stat()
                        assert stat.st_size==fingerprint['size'] and stat.st_mtime_ns==fingerprint['mtime_ns'], 'Stale energy archive'
                        duration = float(g.attrs["duration_seconds"])
                        names = [k for k in g if k.startswith("sampled_trajectories_")]
                        assert len(names) == 1
                        sg = g[names[0]]
                        t, e = sg["time_seconds"][:], sg["E_exact"][0, 0]
                        frame = sg["frame_indices"][:]
                    use = (t >= edge_t) & (t <= duration - edge_t)
                    assert np.all(np.diff(t) > 0) and np.all(e >= 0)
                    result[source][cond].append(dict(rep=rep, t=t[use], e=e[use], frame=frame[use],
                        start=edge_t, end=duration-edge_t, split="train" if rep <= 12 else "validation"))
    return result, provenance


def binned(rec, width=.025):
    edges = np.arange(rec["start"], rec["end"] + width, width)
    centers, means = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        use = (rec["t"] >= a) & (rec["t"] < b)
        if np.count_nonzero(use) >= 2:
            centers.append((a + min(b, rec["end"]))/2)
            means.append(rec["e"][use].mean())
    return np.array(centers), np.array(means)


def energy_summary(data, out):
    summary, reps, samples = [], [], []
    for source, conditions in data.items():
        for cond, records in conditions.items():
            for split in ["train", "validation"]:
                selected = [r for r in records if r["split"] == split]
                if not selected:
                    continue
                means = np.array([r["e"].mean() for r in selected])
                within = np.mean([np.var(r["e"]) for r in selected])
                between = np.var(means)
                # Equal probability for each repetition, then each sampled frame.
                pooled_second = np.mean([np.mean(r["e"]**2) for r in selected])
                assert np.isclose(within + between, pooled_second - means.mean()**2, rtol=1e-10, atol=1e-40)
                first, second = [], []
                bw, bm = [], []
                for rec in selected:
                    t, e = rec["t"], rec["e"]
                    mid = (rec["start"] + rec["end"])/2
                    first.append(e[t < mid].mean()); second.append(e[t >= mid].mean())
                    _, win = binned(rec)
                    bw.append(np.var(win)); bm.append(win.mean())
                    reps.append(dict(source=source, condition=cond, split=split, repetition=rec["rep"],
                        sampled_frames=len(e), mean_J=e.mean(), std_J=e.std(), within_cv=e.std()/e.mean(),
                        first_half_mean_J=first[-1], second_half_mean_J=second[-1],
                        window25ms_mean_J=bm[-1], window25ms_std_J=np.std(win)))
                    samples.extend(dict(source=source, condition=cond, split=split, repetition=rec["rep"],
                        frame=int(f), time_s=float(ti), exact_energy_J=float(ei)) for f,ti,ei in zip(rec["frame"],t,e))
                summary.append(dict(source=source, condition=cond, split=split, repetitions=len(selected),
                    mean_J=means.mean(), between_cv=np.std(means)/means.mean(),
                    within_rms_cv=np.sqrt(within)/means.mean(), between_variance_fraction=between/(within+between),
                    window25ms_between_fraction=np.var(bm)/(np.var(bm)+np.mean(bw)),
                    half_mean_spearman=rho(first, second), max_min_mean_ratio=means.max()/means.min()))
    write_csv(out / "energy_summary.csv", summary)
    write_csv(out / "energy_by_repetition.csv", reps)
    write_csv(out / "exact_energy_samples.csv", samples)
    return summary


def energy_figures(data, out):
    for source in ["clean_r200", "raw"]:
        fig, axes = plt.subplots(4, 2, figsize=(14, 12), constrained_layout=True)
        for ax, cond in zip(axes.flat, CONDITIONS):
            records = [r for r in data[source][cond] if r["split"] == "train"]
            if not records:
                ax.text(.5, .5, "No raw cache for 0.07", transform=ax.transAxes, ha="center")
                ax.set_title("Forcing 0.07"); continue
            for rec in records:
                color = COLORS[rec["rep"]-1]
                ax.scatter(rec["t"]-rec["start"], rec["e"]*1e12, s=3, alpha=.17, color=color, rasterized=True)
                t, e = binned(rec)
                ax.plot(t-rec["start"], e*1e12, lw=1.2, color=color)
            ax.set_title(f"Forcing {cond.replace('p', '.')}")
            ax.set(xlabel="Time after edge exclusion [s]", ylabel="Capillary energy [pJ]", ylim=(0, None))
            ax.grid(alpha=.15)
        axes.flat[-1].axis("off")
        axes.flat[-1].legend([Line2D([],[],color=COLORS[i]) for i in range(12)],
                            [f"Rep {i+1}" for i in range(12)], loc="center", ncol=3, frameon=False)
        label = "Cleaned / retained field, own POD rank 200, temporal mean removed" if source == "clean_r200" else "Original measured field, mean retained, no POD truncation"
        fig.suptitle(f"Exact geometric capillary energy: repetition scales\n{label}\nDots: archived frame evaluations; lines: 25 ms bin means; training reps 1–12", fontsize=13)
        savefig(fig, out, f"exact_energy_{source}_all_forcings")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, source in zip(axes.flat[:3], ["raw", "clean_r200", "clean_r10"]):
        for r in data[source]["0p08"]:
            if r["split"] != "train": continue
            t,e=binned(r)
            ax.plot(t-r["start"],e*1e12,color=COLORS[r["rep"]-1],label=f"Rep {r['rep']}")
        ax.set(title=source.replace('_',' '),xlabel="Time after edge exclusion [s]",ylabel="25 ms mean exact energy [pJ]")
        ax.grid(alpha=.2)
    ax=axes.flat[3]
    for r in data["clean_r200"]["0p08"]:
        mid=(r['start']+r['end'])/2
        a=r['e'][r['t']<mid].mean()*1e12;b=r['e'][r['t']>=mid].mean()*1e12
        ax.scatter(a,b,c=[COLORS[r['rep']-1]],marker='o' if r['split']=='train' else 's')
        ax.annotate(str(r['rep']),(a,b),xytext=(3,3),textcoords='offset points',fontsize=8)
    lim=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([0,lim],[0,lim],'k--',lw=.8)
    ax.set(title="Clean rank 200: persistence across halves",xlabel="First-half mean energy [pJ]",ylabel="Second-half mean energy [pJ]")
    fig.suptitle("0.08: scale differences and preprocessing sensitivity\nTraining reps 1–12; squares in persistence panel: validation reps 13–14",fontsize=13)
    savefig(fig,out,"energy_0p08_detail")


def load_arrays(cond):
    folder=EXP/cond/'remainder_data/data'
    manifest=json.loads((folder/'manifest.json').read_text())
    records={int(k.rsplit('rep',1)[1]):v for k,v in manifest['records'].items()}
    arrays={rep:{kind:np.load(folder/records[rep]['files'][kind]['path'])
                 for kind in ['full','remainder']} for rep in range(1,15)}
    return arrays,manifest


def ridge_predict(train_x, train_y, test_x, alpha=10.):
    mean=train_x.mean(0);std=np.maximum(train_x.std(0),1e-8)
    x=(train_x-mean)/std;z=(test_x-mean)/std
    coef=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@(train_y-train_y.mean()))
    return train_y.mean()+z@coef


def history_analysis(arrays, fs, cond, exact_records):
    # Common endpoints across histories; only first half used as input. The
    # target is the disjoint final half. No windows cross repetition boundaries.
    n=min(len(v['remainder']) for v in arrays.values())
    ends=np.linspace(max(HISTORIES),n//2-1,24,dtype=int)
    results, examples, duplicates=[],[],[]
    for i in range(1,15):
        for j in range(i+1,15):
            a,b=arrays[i]['full'],arrays[j]['full']
            rel=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b)))
            if rel<1e-4:duplicates.append(dict(condition=cond,rep1=i,rep2=j,relative_difference=rel))
    targets={kind:np.array([np.log(np.mean(np.sum(arrays[r][kind][n//2:]**2,axis=1)))
                           for r in range(1,15)]) for kind in ['remainder','full']}
    targets['exact_energy_r200']=np.array([np.log(rec['e'][rec['t'] >= (rec['start']+rec['end'])/2].mean())
                                          for rec in sorted(exact_records,key=lambda r:r['rep'])])
    for h in HISTORIES:
        features=[]
        for rep in range(1,15):
            seq=arrays[rep]['remainder']
            feats=[]
            for end in ends:
                window=seq[end-h:end+1]
                pos=np.mean(window[1:]**2,axis=0)
                vel=np.mean(np.diff(window,axis=0)**2,axis=0)
                feats.append(np.log(np.maximum(np.r_[pos,vel],1e-30)))
            features.append(feats)
        x=np.array(features)
        for target in targets:
            y=targets[target]
            for feature_set in ['total_position_velocity','modal_position_velocity']:
                xx=x if feature_set.startswith('modal') else np.stack([
                    np.log(np.exp(x[:,:,:10]).sum(-1)),np.log(np.exp(x[:,:,10:]).sum(-1))],axis=-1)
                predictions=np.empty((14,len(ends)))
                baseline=np.empty_like(predictions)
                for rep in range(14):
                    train=[j for j in range(12) if j!=rep]
                    tx=xx[train].reshape(-1,xx.shape[-1]);ty=np.repeat(y[train],len(ends))
                    predictions[rep]=ridge_predict(tx,ty,xx[rep])
                    baseline[rep]=ty.mean()
                for split,idx in [('train_loro',np.arange(12)),('validation',np.arange(12,14))]:
                    err=(predictions[idx]-y[idx,None])**2
                    base=(baseline[idx]-y[idx,None])**2
                    r2=1-float(err.mean()/base.mean())
                    results.append(dict(condition=cond,history_steps=h,history_ms=h/fs*1000,
                        target=target,feature_set=feature_set,split=split,repetitions=len(idx),starts_per_rep=len(ends),
                        skill_vs_training_mean=r2,log_rmse=float(np.sqrt(err.mean())),
                        median_factor_error=float(np.exp(np.median(np.abs(predictions[idx]-y[idx,None])))),
                        repetition_mean_prediction_spearman=rho(predictions[idx].mean(1),y[idx])))
                if feature_set=='modal_position_velocity':
                    for rep in range(14):
                        examples.append(dict(condition=cond,repetition=rep+1,split='train_loro' if rep<12 else 'validation',
                            history_steps=h,target=target,target_log_power=y[rep],
                            prediction_log_power_mean=predictions[rep].mean(),
                            prediction_log_power_q10=np.quantile(predictions[rep],.1),
                            prediction_log_power_q90=np.quantile(predictions[rep],.9)))
    return results,examples,duplicates


def sde_residuals(arrays, cond, model_class):
    # Exactly the condition-specific standardizer: pooled training std, no
    # centering of individual recordings. No fitting or checkpoint modification.
    sx=np.std(np.concatenate([arrays[r]['remainder'] for r in range(1,13)]),axis=0)
    sv=np.std(np.concatenate([np.diff(arrays[r]['remainder'],axis=0) for r in range(1,13)]),axis=0)
    eta=torch.as_tensor(sv/sx,dtype=torch.float32)
    rows=[]
    for stage in ['A_nll','B_refined']:
        checkpoint=EXP/cond/f'checkpoints/checkpoint_{stage}/best.pt'
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=model_class().eval();model.load_state_dict(ckpt['model_state'])
        with torch.no_grad():
            sigma=model.diffusion().numpy()
            for rep in range(1,15):
                seq=arrays[rep]['remainder']/sx
                ids=np.sort(np.random.default_rng(20261130+rep).choice(np.arange(15,len(seq)-1),4096,replace=False))
                current=torch.tensor(seq[ids],dtype=torch.float32)
                history=torch.tensor(seq[ids[:,None]-np.arange(1,16)[None,:]],dtype=torch.float32)
                vel=(current-history[:,0])/eta
                target=torch.tensor((seq[ids+1]-seq[ids])/(sv/sx),dtype=torch.float32)
                drift=model.drift(current,history,vel,eta)
                residual=(target-vel-drift).numpy()
                for mode in range(10):
                    rr=residual[:,mode]
                    robust_sigma=np.median(np.abs(rr-np.median(rr)))/.6744897501960817
                    rows.append(dict(condition=cond,stage=stage,repetition=rep,split='train' if rep<=12 else 'validation',
                        mode=mode+1,samples=len(ids),sigma=float(sigma[mode]),
                        residual_mean=float(rr.mean()),residual_std=float(rr.std()),
                        residual_rms=float(np.sqrt(np.mean(rr**2))),
                        rms_over_sigma=float(np.sqrt(np.mean(rr**2))/sigma[mode]),
                        mad_sigma=float(robust_sigma),mad_sigma_over_sigma=float(robust_sigma/sigma[mode]),
                        q99_abs_over_sigma=float(np.quantile(np.abs(rr),.99)/sigma[mode]),
                        fraction_over_5sigma=float(np.mean(np.abs(rr)>5*sigma[mode])),
                        largest_abs_residual_frame=int(ids[np.argmax(np.abs(rr))]),
                        checkpoint=str(checkpoint)))
    return rows


def diagnostic_figures(history, examples, residuals, energy, out):
    fig,axes=plt.subplots(1,3,figsize=(15,4.7),constrained_layout=True)
    for cond in CONDITIONS:
        for ax,target in zip(axes,['remainder','full','exact_energy_r200']):
            rows=[r for r in history if r['condition']==cond and r['target']==target
                  and r['split']=='train_loro' and r['feature_set']=='modal_position_velocity']
            ax.plot([r['history_ms'] for r in rows],[r['skill_vs_training_mean'] for r in rows],'o-',label=cond.replace('p','.'))
            ax.set(xscale='log',xlabel='History span [ms]',ylabel='Prediction skill vs training-mean baseline',
                   title='Later exact geometric energy' if target=='exact_energy_r200' else f'Later {target} coordinate power')
            ax.axhline(0,color='black',lw=.8);ax.grid(alpha=.2)
    axes[-1].legend(title='Forcing',fontsize=8)
    fig.suptitle('Is persistent scale visible in the remainder history?\nFixed ridge probe; leave one training repetition out; disjoint future-half targets',fontsize=12)
    savefig(fig,out,'history_scale_predictability')
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    for ax,source in zip(axes,['raw','clean_r200']):
        rows=[r for r in energy if r['source']==source and r['split']=='train']
        x=[float(r['condition'].replace('p','.')) for r in rows]
        ax.plot(x,[r['between_cv'] for r in rows],'o-',label='Between repetition means')
        ax.plot(x,[r['within_rms_cv'] for r in rows],'s-',label='Within repetition, instantaneous')
        ax.set(title=source.replace('_',' '),xlabel='Nominal forcing',ylabel='SD / ensemble mean energy')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Energy variability depends on the timescale being measured')
    savefig(fig,out,'energy_variability_decomposition')
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    for ax,cond in zip(axes,['0p08','0p15','0p25']):
        vals=np.array([[next(r['mad_sigma_over_sigma'] for r in residuals if r['condition']==cond and r['stage']=='A_nll' and r['repetition']==rep and r['mode']==mode)
                        for mode in range(1,11)] for rep in range(1,15)])
        im=ax.imshow(np.log2(vals),aspect='auto',cmap='RdBu_r',vmin=-2,vmax=2)
        ax.axhline(11.5,color='black',lw=1);ax.set(xticks=np.arange(10),xticklabels=np.arange(1,11),
            yticks=np.arange(14),yticklabels=np.arange(1,15),xlabel='Mode',ylabel='Repetition',title=cond.replace('p','.'))
    cb=fig.colorbar(im,ax=axes,shrink=.8);cb.set_label('log2(centered MAD / 0.67449 / shared sigma)')
    fig.suptitle('NLL checkpoint: typical residual scale by repetition\nRows 1–12 training; rows 13–14 validation; 4,096 sampled transitions per recording',fontsize=12)
    savefig(fig,out,'sde_innovation_scale_by_repetition')


def write_report(out, energy, history, residuals):
    def table(headers, rows):
        return '<table><thead><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
            '<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
    clean=[r for r in energy if r['source']=='clean_r200' and r['split']=='train']
    energy_table=table(['Forcing','Mean [pJ]','CV of repetition means','Within-recording RMS SD / mean','First/second-half rank correlation'],
        [[r['condition'].replace('p','.'),f"{r['mean_J']*1e12:.1f}",f"{100*r['between_cv']:.1f}%",
          f"{100*r['within_rms_cv']:.1f}%",f"{r['half_mean_spearman']:.2f}"] for r in clean])
    histrows=[r for r in history if r['condition']=='0p08' and r['target']=='exact_energy_r200' and r['feature_set']=='modal_position_velocity']
    history_table=table(['History','Span [ms]','Training leave-one-repetition-out skill','Validation skill (2 reps)'],
        [[h,f"{next(r['history_ms'] for r in histrows if r['history_steps']==h):.3f}",
          f"{next(r['skill_vs_training_mean'] for r in histrows if r['history_steps']==h and r['split']=='train_loro'):.3f}",
          f"{next(r['skill_vs_training_mean'] for r in histrows if r['history_steps']==h and r['split']=='validation'):.3f}"] for h in HISTORIES])
    residual_table=[]
    for c in CONDITIONS:
        values=np.array([[next(r['mad_sigma_over_sigma'] for r in residuals if r['condition']==c and r['stage']=='A_nll' and r['repetition']==rep and r['mode']==mode)
                          for mode in range(1,11)] for rep in range(1,13)])
        residual_table.append([c.replace('p','.'),f"{np.median(values.max(0)/values.min(0)):.2f}"])
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Repetition scales, initial history, and the Neural SDE</title><style>
body{font:17px/1.55 system-ui,sans-serif;max-width:1120px;margin:45px auto;padding:0 24px;color:#182532;background:#fafbfc}
h1,h2{line-height:1.2}h2{margin-top:40px}img{width:100%;height:auto;background:white}table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:9px 11px;border-bottom:1px solid #d6dce1;text-align:left}th{background:#eaf0f4}a{color:#005f91}.note{padding:14px 18px;background:#edf3f7;border-left:4px solid #3c7d9e}code{font-size:14px}figure{margin:25px 0}figcaption{font-size:14px;color:#465666}</style>
<h1>Persistent repetition scales and the history available to the model</h1>
<p>Seven forcing conditions, training repetitions 1–12; validation 13–14 reported separately. Test repetitions 15–16 were not read. No model was retrained or modified.</p>
<p class="note"><strong>Finding:</strong> Low-forcing recordings have persistent differences in average capillary energy, especially 0.07 and 0.08. The difference survives temporal mean removal and rank reduction. However, instantaneous geometric energy fluctuates substantially within recordings. Short remainder histories contain some information about the scale at 0.08; much longer histories give more reliable estimates. These observations do not identify an external cause or establish physical validity.</p>
<h2>1. Energy over time</h2>
<p>The observable is capillary excess-area energy, E = γ ∫[√(1 + |∇η|²) − 1] dA, with γ = 0.0728 N/m. It is not total mechanical energy and is not an integral of a median spectrum. “Exact” refers to the finite-slope geometric formula for the stated field; gradients and area integration are discretized.</p>
<p>The main figure uses own-recording rank-200 reconstructions of the processed fields with their temporal mean removed. It reuses 256 randomly sampled frames per full recording; fewer remain after excluding the same end regions as the model data. Dots show actual archived energy evaluations, and lines are 25 ms bin means. They are not continuous full-frame traces. The raw comparison uses 2,000 archived frames and retains the mean surface and possible measurement artifacts. Different sample densities mean the apparent smoothness of the two plots cannot be interpreted as a processing effect.</p>
<figure><img src="exact_energy_clean_r200_all_forcings.png"><figcaption><a href="exact_energy_clean_r200_all_forcings.pdf">Vector PDF</a>. Colors identify repetitions consistently across panels. Time starts after the model's filter-edge exclusion.</figcaption></figure>
'''+energy_table+'''
<p>CV uses the population standard deviation of repetition means divided by their mean. The within-recording column is the square root of the mean within-recording variance divided by the ensemble mean. The energy-variance decomposition weights repetitions equally. The table is descriptive: archived temporal samples are correlated and do not provide hundreds of independent experiments.</p>
<p>At 0.08, rank-200 repetition means span 5.56-fold and preserve their ordering across halves (Spearman ρ = 0.94). Raw means have CV ≈ 62%, versus ≈ 49% after processing and rank-200 reconstruction. At 0.20–0.25, processed repetition-mean CV is about 7%. The raw trend is less monotonic, so the clean-data trend cannot be attributed solely to forcing without considering preprocessing.</p>
<figure><img src="energy_0p08_detail.png"><figcaption><a href="energy_0p08_detail.pdf">PDF</a>. Rank-10 and rank-200 curves use the same sampled frames and preserve much of the same repetition ordering. Raw and processed curves represent different fields. Squares in the final panel are validation repetitions.</figcaption></figure>
<p>Persistent mean differences coexist with rapid fluctuations. In the processed 0.08 samples, between-repetition differences contribute only about 16% of instantaneous energy variance, but roughly 48% of variance in the sampled 25 ms bin means. In raw 0.08 the corresponding fractions are about 35% and 86%. These percentages depend on temporal averaging and sampling density; “within-repetition fluctuations are minor” is therefore too broad a statement.</p>
<p><a href="exact_energy_raw_all_forcings.pdf">Raw energy over time, all available forcings</a> · <a href="energy_variability_decomposition.pdf">Variability decomposition</a></p>
<h2>2. Is the scale visible in an initial history?</h2>
<p>The actual SDE uses 15 previous states plus the current state, spanning approximately 0.130 ms at 115.2 kHz. Its drift sees 15 position/velocity pairs. Block EDM uses 32 increments derived from 33 states, spanning approximately 0.278 ms. Both see the extracted remainder rather than the full measured surface.</p>
<p>A deliberately simple diagnostic predicts later scale from log mean-square position and increment features in each mode. Each recording supplies 24 matched history endpoints in its first half; targets come from the disjoint second half. A fixed ridge regression (α = 10) is trained on other repetitions, with feature scaling fit inside each fold. The reported score is 1 − MSE(probe)/MSE(training-mean baseline), in log target units. It is a prediction diagnostic, not a bound on what a neural network could learn and not a causal test.</p>
<p>For 0.08, predicting the second-half mean geometric energy gives:</p>
'''+history_table+'''
<p>Short histories contain useful but incomplete scale information. Longer histories improve the estimate considerably at 0.07–0.08. Results vary by condition, and at 0.15 this particular probe fails to improve over the mean even with longer history. There are only 12 training repetitions and two validation repetitions; overlapping history windows do not increase that independent sample count. Higher-forcing targets also have less between-repetition variation to predict.</p>
<figure><img src="history_scale_predictability.png"><figcaption><a href="history_scale_predictability.pdf">PDF</a>. Coordinate squared amplitude and geometric capillary energy are evaluated separately. Negative scores mean worse than the training-mean baseline.</figcaption></figure>
<p>This does not evaluate the first microseconds of experimental startup. It evaluates histories at possible rollout starts within an established, preprocessed recording. The full-field high-pass and offline component extraction must also be considered before assigning a physical causal meaning to predictability from those histories.</p>
<h2>3. What the actual Neural SDE can represent</h2>
<p>The condition-specific implementation updates standardized velocity and position as:</p>
<p><code>v[n+1] = v[n] + TCN(position/velocity history) + sigma * epsilon[n]</code><br>
<code>x[n+1] = x[n] + eta * v[n+1]</code></p>
<p>The ten-component sigma is constant within a condition and shared by all repetitions. State and increment standard deviations are also pooled over training repetitions; there is no per-recording normalization, repetition identifier, stored scale estimate, or repetition-specific random parameter. The independent oscillator bank is not initialized from the measured oscillator history.</p>
<p><strong>Structural conclusion:</strong> For the same supplied history, conditional innovation covariance is fixed at diag(sigma²) in standardized velocity units. The model cannot assign two different innovation scales to identical observed histories based on an unobserved repetition label. Its nonlinear drift can nevertheless respond to amplitude, support slow modes or multiple regimes, and thereby produce different trajectory energies. Constant diffusion alone does not mathematically force every realization to have the same finite-time energy. This audit does not establish whether autonomous rollouts retain a scale indefinitely.</p>
<p>Teacher-forced residuals were checked against the saved NLL and refined checkpoints using the actual pooled training standardizer and 4,096 random transitions per repetition. Ordinary RMS is sensitive to rare events, so a robust scale, centered MAD / 0.67449, is reported separately. The division makes it comparable to Gaussian σ; it does not establish Gaussian residuals.</p>
'''+table(['Forcing','Median across modes of largest/smallest repetition robust residual scale'],residual_table)+'''
<figure><img src="sde_innovation_scale_by_repetition.png"><figcaption><a href="sde_innovation_scale_by_repetition.pdf">PDF</a>. NLL checkpoint. The robust residual scale is not a measurement of purely physical turbulence; it includes drift error and measurement effects.</figcaption></figure>
<p>For example, the 0.08 repetition-4 residual RMS reaches roughly 6–18 times the shared sigma in several modes, while its robust scales are only about 0.7–0.9 times sigma. The apparent mismatch is strongly tail-sensitive. It would be misleading to infer a uniformly larger physical diffusion coefficient from RMS alone. Variation in observed energy and variation in one-step innovations are distinct questions.</p>
<h2>4. Interpretation and limits</h2>
<p>The data support persistent low-forcing scale heterogeneity. They do not tell us whether it comes from uncontrolled forcing, another experimental condition, long-lived physical states, optical calibration, or reconstruction artifacts. Persistence after mean removal and reduction makes a purely static mean-surface explanation insufficient, but it does not rule out measurement effects retained in low modes.</p>
<p>A defensible model scope is reproduction of typical conditional dynamics and within-recording fluctuation statistics, with persistent between-recording scale variability reported separately. Increasing a shared diffusion coefficient to reproduce all pooled variance risks increasing fluctuations within every realization. A repetition-specific latent parameter could address a different level of variability, but no such extension was fitted here.</p>
<p>The plots and model checks are exploratory diagnostics. They do not justify labeling any repetition unphysical, dropping recordings, claiming external causation, or declaring the model incapable of all scale persistence.</p>
<h2>Reproducibility</h2>
<p><a href="provenance.json">Sources and definitions</a> · <a href="energy_by_repetition.csv">Per-repetition energy</a> · <a href="energy_summary.csv">Energy summaries</a> · <a href="history_predictability.csv">All history probes</a> · <a href="sde_residuals_by_repetition_mode.csv">Residual statistics</a></p>
<p>Run from the repository root:<br><code>/home/jonas/miniforge3/envs/diff-model-mit/bin/python scripts/diagnostics/analyze_repetition_scales.py</code></p>
<p>Validation: energy archive fingerprints match current POD files; geometric energies are nonnegative; timestamps are increasing; equal-repetition variance decomposition is checked numerically; checkpoints load without missing or unexpected weights. No near-identical full coordinate trajectories were found among training/validation repetitions under the stated relative-difference threshold. Original data, checkpoints, and thesis notes were not edited.</p>
</html>'''
    (out/'report.html').write_text(html)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'runs/diagnostics/repetition_scale_analysis')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    data,provenance=energy_data()
    energy=energy_summary(data,out);energy_figures(data,out)
    model_path=EXP/'run_pure_sde_simplified_pipeline.py'
    spec=importlib.util.spec_from_file_location('repetition_audit_sde',model_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    history,examples,duplicates,residuals=[],[],[],[]
    for cond in CONDITIONS:
        print(f'Analyzing {cond}',flush=True)
        arrays,manifest=load_arrays(cond)
        h,e,d=history_analysis(arrays,manifest['fs'],cond,data['clean_r200'][cond])
        history+=h;examples+=e;duplicates+=d
        residuals+=sde_residuals(arrays,cond,module.PureNeuralSDE)
    write_csv(out/'history_predictability.csv',history)
    write_csv(out/'history_predictions_by_repetition.csv',examples)
    write_csv(out/'sde_residuals_by_repetition_mode.csv',residuals)
    (out/'near_duplicate_train_validation_trajectories.json').write_text(json.dumps(duplicates,indent=2)+'\n')
    (out/'near_duplicate_training_trajectories.json').unlink(missing_ok=True)
    diagnostic_figures(history,examples,residuals,energy,out)
    metadata=dict(energy_sources=provenance,conditions=CONDITIONS,train_repetitions=list(range(1,13)),
        validation_repetitions=[13,14],test_repetitions_accessed=False,energy_formula='gamma integral(sqrt(1+|grad eta|^2)-1) dA',
        gamma_N_per_m=.0728,energy_caveats='Geometrically exact at archived frames for the stated field; finite-difference spatial gradients. Clean fields are own POD rank 200 or 10 with temporal mean removed. Raw fields retain the mean and measurement artifacts. Samples are random, not continuous.',
        energy_window='Per-condition remainder filter edge excluded from both ends of original recording',
        energy_aggregation='Equal repetition weights; population SD for variance decomposition; uniform archived frame samples; 25 ms bin means are descriptive, not a continuous reconstruction.',
        history_probe='Fixed ridge alpha=10, 20 log modal position/increment mean-square features or 2 total features; normalization fit within each fold. 24 matched endpoints in first half; future half is disjoint. Leave-one-repetition-out for train; validation uses all train. Negative skill means worse than training-mean baseline. No significance claim; windows are not independent repetitions.',
        residual_probe='Actual condition-specific checkpoint drift and pooled training normalizer; 4096 randomly sampled native transitions without replacement per repetition. Report ordinary RMS and robust centered MAD/0.67449 separately. Residual spread includes drift errors and measurement effects; it is not a measurement of pure physical diffusion.',
        model_source=str(model_path),near_duplicates=duplicates)
    (out/'provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    write_report(out,energy,history,residuals)
    print('Finished:',out,flush=True)


if __name__=='__main__':
    main()
