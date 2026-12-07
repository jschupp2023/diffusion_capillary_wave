"""Bounded 0p08 Bessel/neural handoff study with full-hybrid scoring."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import butter, csd, hilbert, sosfiltfilt, welch
import torch

from .adaptive_controller import read_json, write_json, run_logged
from modelling.data_preparation.frequency_components import FrequencyComponentData, sha256
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.local_excess import simulate_complex_band
from modelling.frequency_hybrid.local_excess_remainder import load_bank
from modelling.frequency_hybrid.study import center_weights
from modelling.neural_sde.train import load_model, main as neural_main
from data_analysis.energy.capillary_energy import capillary_stiffness, energy_series, length_scale
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"scripts/experiments"))
from scripts.experiments.train_and_eval_0p08_benchmark_target import finetune_diffusion_target_calibrated


def _names(data, split):
    return list(getattr(data, f"{split}_repetitions"))


def frequency_gain(values, frequency, gain, fs, padding):
    """Zero-phase real FFT gain along the penultimate (time) axis."""
    values=np.asarray(values,float);n=values.shape[-2]
    length=next_fast_len(n+2*padding)
    pad=[(0,0)]*values.ndim;pad[-2]=(padding,length-n-padding)
    extended=np.pad(values,pad,mode="reflect")
    ff=rfftfreq(length,1/fs)
    response=np.stack([np.interp(ff,frequency,gain[:,j]) for j in range(values.shape[-1])],axis=-1)
    shape=(1,)*(values.ndim-2)+response.shape
    result=irfft(rfft(extended,axis=-2)*response.reshape(shape),n=length,axis=-2)
    take=[slice(None)]*values.ndim;take[-2]=slice(padding,padding+n)
    return result[tuple(take)]


class Handoff:
    """One fixed linear decomposition/output operator."""
    def __init__(self, study, arm):
        self.study, self.arm = study, arm
        self.source = Path(study["source_model"]).resolve()
        self.parent = read_json(self.source/"remainder_data/data/manifest.json")
        self.artifacts, self.models = load_bank(self.source/"oscillators")
        self.fs = float(self.parent["fs"])
        self.edge = int(study["edge_samples"])
        self.nfft = int(study["operator_fft"])
        self.frequency = np.fft.rfftfreq(self.nfft, 1/self.fs)
        self.scales = []
        for model in self.models:
            fc = float(model["frequency_hz"])
            if arm["schedule"] == "broad": scale = 1.
            elif arm["schedule"] == "half": scale = .5
            elif arm["schedule"] == "gradual":
                low, high = arm.get("transition_hz", (500., 1500.))
                end_scale = float(arm.get("end_scale", .5))
                if not 0 < end_scale <= 1 or not float(low) < float(high):
                    raise ValueError("Gradual schedule needs 0 < end_scale <= 1 and low < high")
                t = np.clip((fc-float(low))/(float(high)-float(low)), 0., 1.)
                scale = 1-(1-end_scale)*(.5-.5*np.cos(np.pi*t))
            else: raise ValueError(f"Unknown schedule {arm['schedule']}")
            self.scales.append(float(scale))
        self.edges = [float(m["frequency_hz"])+s*(np.asarray(m["edges_hz"],float)-float(m["frequency_hz"]))
                      for m,s in zip(self.models,self.scales)]
        self.filters = [butter(int(m["filter_order"]), b, fs=self.fs,
                               btype="bandpass", output="sos") for m,b in zip(self.models,self.edges)]
        self.fade = np.ones_like(self.frequency)
        if arm.get("bank_fade_hz"):
            low, high = arm["bank_fade_hz"]
            self.fade = .5*(1+np.cos(np.pi*np.clip((self.frequency-low)/(high-low),0,1)))
        self.gain = np.broadcast_to(self.fade[:,None], (len(self.fade),10))

    def project(self, values, padding=None):
        values=np.asarray(values,float); component=np.zeros_like(values)
        for model,sos in zip(self.models,self.filters):
            active=np.flatnonzero(np.any(abs(model["modes"])>0,axis=1));u=model["modes"][active]
            analytic=hilbert(sosfiltfilt(sos,values[...,active],axis=-2,padlen=self.edge),axis=-2)
            component[...,active]+=(analytic@u.conj()@u.T).real
        if np.any(self.fade != 1):
            component=frequency_gain(component,self.frequency,self.gain,self.fs,padding or self.nfft)
        return component

    def remainder(self, values): return np.asarray(values)-self.project(values)


def prepare(study, arm, root, op):
    target=root/arm["id"]/"remainder_data/data";manifest_path=target/"manifest.json"
    data=SharedPODTrainingData(**op.parent["parent_config"],output_dtype="float64")
    if data.signature()!=op.parent["parent_signature"]: raise ValueError("Source signature changed")
    if manifest_path.exists():
        saved=read_json(manifest_path)
        if saved["handoff_arm"]!=arm or saved["parent_signature"]!=data.signature():
            raise ValueError("Existing handoff cache differs from study")
        return manifest_path
    target.mkdir(parents=True,exist_ok=False)
    manifest=dict(version=1,parent_config=data.source_config,parent_signature=data.signature(),
        bands_hz=[x.tolist() for x in op.edges],edge_samples=op.edge,fs=op.fs,
        filter_method="fixed zero-phase Bessel projections and optional train-declared bank fade",
        initialization="offline decomposition; not causal",handoff_arm=arm,
        source_oscillators=[sha256(p) for p in op.artifacts],records={})
    for name in _names(data,"train")+_names(data,"validation"):
        time_axis,full=data.read_coordinates(name,0,data.frame_counts[name])
        component=op.project(full);remainder=full-component
        score=slice(op.edge,-op.edge)
        err=np.linalg.norm(full[score]-remainder[score]-component[score])/np.linalg.norm(full[score])
        files={}
        for label,array in [("time",time_axis[score]),("full",full[score]),("remainder",remainder[score])]:
            path=target/f"{name}_{label}.npy";np.save(path,array,allow_pickle=False)
            files[label]=dict(path=path.name,sha256=sha256(path))
        manifest["records"][name]=dict(frames=len(remainder[score]),files=files,
            reconstruction_relative_error=float(err))
        print(f"{arm['id']}: prepared {name}",flush=True)
    write_json(manifest_path,manifest)
    check=FrequencyComponentData(**data.source_config,temporal_component_manifest=str(manifest_path),
        temporal_component="remainder",output_dtype="float64")
    if len(check.train_repetitions)!=12 or len(check.validation_repetitions)!=2:
        raise RuntimeError("Unexpected split")
    return manifest_path


def refit_bank(study, arm, root, op, manifest_path):
    """Refit positive oscillator amplitudes to each arm's measured components.

    Frequencies, spatial vectors and damping remain physics/source locked. Each
    state's amplitude is recalibrated by filtered stationary simulation against
    the matching measured projected-component variance on train repetitions.
    """
    destination=root/arm["id"]/"oscillators"
    if (destination/"summary.json").exists(): return destination
    destination.mkdir(parents=True,exist_ok=False)
    data=SharedPODTrainingData(**op.parent["parent_config"],output_dtype="float64")
    train=[]
    for name in _names(data,"train"):
        _,full=data.read_coordinates(name,0,data.frame_counts[name]);train.append(full)
    rows=[]
    for index,(model,sos,edges) in enumerate(zip(op.models,op.filters,op.edges)):
        active=np.flatnonzero(np.any(abs(model["modes"])>0,axis=1));u=model["modes"][active]
        measured=[]
        for full in train:
            analytic=hilbert(sosfiltfilt(sos,full[:,active],axis=0,padlen=op.edge),axis=0)
            comp=np.zeros_like(full);comp[:,active]=(analytic@u.conj()@u.T).real
            if np.any(op.fade!=1):comp=frequency_gain(comp,op.frequency,op.gain,op.fs,op.nfft)
            measured.append(np.sum(np.var(comp[op.edge:-op.edge],axis=0)))
        target=float(np.mean(measured))
        base={k:np.asarray(v) for k,v in model.items()}
        base["edges_hz"]=np.asarray(edges);base["fs"]=np.asarray(op.fs)
        raw=simulate_complex_band(base,32768+2*op.edge,paths=4,seed=8100+index)
        filt=sosfiltfilt(sos,raw,axis=1,padlen=op.edge)
        if np.any(op.fade!=1):filt=frequency_gain(filt,op.frequency,op.gain,op.fs,op.nfft)
        actual=float(np.mean(np.sum(np.var(filt[:,op.edge:-op.edge],axis=1),axis=-1)))
        correction=np.sqrt(max(target,1e-30)/max(actual,1e-30))
        base["coefficient_factor"]=base["coefficient_factor"]*correction
        base["coefficient_covariance"]=base["coefficient_covariance"]*correction**2
        base["power_correction"]=np.asarray(float(base.get("power_correction",1.))*correction)
        np.savez_compressed(destination/f"band_{index:02d}.npz",**base)
        rows.append(dict(index=index,frequency_hz=float(model["frequency_hz"]),
            target_variance=target,simulation_variance_before=actual,amplitude_correction=float(correction)))
    write_json(destination/"summary.json",dict(arm=arm,fit_repetitions=_names(data,"train"),
        fit="per-state filtered stationary variance; frequencies, modes and damping frozen",bands=rows))
    return destination


def train_arm(study, arm, root, manifest_path):
    run=root/arm["id"];checkpoint=run/"checkpoint/best.pt"
    if checkpoint.exists(): return checkpoint
    parent=read_json(manifest_path)["parent_config"]
    horizons=[int(x) for x in arm.get("multistep_horizons", study.get(
        "multistep_horizons", (2, 5, 10, 20)))]
    particle_counts=[int(x) for x in arm.get("multistep_particle_counts", study.get(
        "multistep_particle_counts", (4,)*len(horizons)))]
    if len(particle_counts) != len(horizons):
        raise ValueError("multistep_particle_counts must match multistep_horizons")
    args=["train","--experiment","0p08","--rank","10","--data-root",parent["data_root"],
        "--shared-basis",parent["shared_basis"],"--temporal-component-manifest",str(manifest_path),
        "--temporal-component","remainder","--validation-reps","13","14","--test-reps","15","16",
        "--state-variable","velocity","--lag","1","--history","15","--drift-type","damped_residual",
        "--damped-operator","spsd","--residual-architecture","tcn","--tcn-context-frames","15",
        "--tcn-channels","32","--tcn-kernel-size","3","--tcn-dilations","1","2","4",
        "--diffusion-type","diagonal","--train-mode","joint","--train-trim-percent","0",
        "--diffusion-trim-percent","0","--multistep-objective","energy_score","--multistep-target","velocity",
        "--multistep-weight",str(arm.get("multistep_weight", study.get("multistep_weight", .03))),
        "--multistep-horizons",*[str(x) for x in horizons],
        "--multistep-particle-counts",*[str(x) for x in particle_counts],
        "--multistep-window-fraction",str(arm.get(
            "multistep_window_fraction", study.get("multistep_window_fraction", .005))),
        "--multistep-window-sampling","batches","--multistep-gradient-groups","drift","diffusion",
        "--tcn-rollout-cache","--learning-rate","0.0002","--batch-size","256",
        "--epochs",str(arm.get("epochs", study["epochs"])),
        "--seed",str(study["training_seed"]),"--device","cuda",
        "--output",str(checkpoint.parent)]
    horizon_weights=arm.get("multistep_horizon_weights", study.get("multistep_horizon_weights"))
    if horizon_weights is not None:
        if len(horizon_weights) != len(horizons):
            raise ValueError("multistep_horizon_weights must match multistep_horizons")
        args.extend(("--multistep-horizon-weights", *[str(x) for x in horizon_weights]))
    write_json(run/"training_command.json",args);neural_main(args)
    return checkpoint


def simulate_bank(op, bank_dir, paths, length, seed):
    _,models=load_bank(bank_dir);total=np.zeros((paths,length,10))
    for index,(model,sos) in enumerate(zip(models,op.filters)):
        raw=simulate_complex_band(model,length+2*op.edge,paths=paths,seed=seed+index)
        total+=sosfiltfilt(sos,raw,axis=1,padlen=op.edge)[:,op.edge:-op.edge]
    if np.any(op.fade!=1):total=frequency_gain(total,op.frequency,op.gain,op.fs,op.nfft)
    return total


def metrics_for(reference,generated,fs,weights,mean_weights,stiffness):
    kw=dict(fs=fs,nperseg=8192,noverlap=4096,axis=1)
    f,pref=welch(reference,**kw);_,pgen=welch(generated,**kw)
    pref_mean,pgen_mean=pref.mean(0),pgen.mean(0)
    bands=[(50,500),(500,1000),(1000,1500),(1500,2000),(2000,5000)]
    rows=[]
    for lo,hi in bands:
        mask=(f>=lo)&(f<hi)
        for j in range(10):
            a=np.maximum(pref_mean[mask,j],1e-30);b=np.maximum(pgen_mean[mask,j],1e-30)
            rows.append(dict(low_hz=lo,high_hz=hi,coordinate=f"G{j+1}",
                power_ratio=float(b.sum()/a.sum()),rmse_db=float(np.sqrt(np.mean((10*np.log10(b/a))**2)))))
    def projected_psd(array,w):return welch(array@w,fs=fs,nperseg=8192,noverlap=4096,axis=1)[1].mean(0)
    globals_={}
    for label,w in [("center",weights),("spatial_mean",mean_weights)]:
        a=np.maximum(projected_psd(reference,w),1e-30);b=np.maximum(projected_psd(generated,w),1e-30)
        mask=(f>=50)&(f<5000);globals_[label]=dict(power_ratio=float(b[mask].sum()/a[mask].sum()),
            rmse_db=float(np.sqrt(np.mean((10*np.log10(b[mask]/a[mask]))**2))))
    variance=np.var(generated,axis=1).mean(0)/np.maximum(np.var(reference,axis=1).mean(0),1e-30)
    covariance=np.cov(generated.reshape(-1,10),rowvar=False);target=np.cov(reference.reshape(-1,10),rowvar=False)
    generated_energy=float(np.mean(energy_series(generated.reshape(-1,10)*length_scale("microns"),stiffness)))
    reference_energy=float(np.mean(energy_series(reference.reshape(-1,10)*length_scale("microns"),stiffness)))
    return f,pref_mean,pgen_mean,dict(modal=rows,global_psd=globals_,variance_ratio=variance.tolist(),
        covariance_relative_frobenius=float(np.linalg.norm(covariance-target)/np.linalg.norm(target)),
        capillary_energy_generated_J=generated_energy,capillary_energy_reference_J=reference_energy,
        capillary_energy_ratio=generated_energy/reference_energy)


def training_median_metrics(train_reference, generated, fs, weights, mean_weights,
                            generated_energy, train_energy):
    """Score one generated ensemble against repetition-wise training medians."""
    kw=dict(fs=fs,nperseg=8192,noverlap=4096,axis=1)
    frequency,repetition_psd=welch(train_reference,**kw)
    _,generated_psd=welch(generated,**kw)
    reference_psd=np.median(repetition_psd,axis=0)
    generated_psd=generated_psd.mean(0)
    bands=[(50,500),(500,1000),(1000,1500),(1500,2000),(2000,5000)]
    rows=[]
    for low,high in bands:
        use=(frequency>=low)&(frequency<high)
        for coordinate in range(10):
            target=np.maximum(reference_psd[use,coordinate],1e-30)
            model=np.maximum(generated_psd[use,coordinate],1e-30)
            rows.append(dict(low_hz=low,high_hz=high,coordinate=f"G{coordinate+1}",
                power_ratio=float(model.sum()/target.sum()),
                rmse_db=float(np.sqrt(np.mean((10*np.log10(model/target))**2)))))
    global_psd={}
    for label,projection in (("center",weights),("spatial_mean",mean_weights)):
        _,reference_global=welch(train_reference@projection,**kw)
        _,generated_global=welch(generated@projection,**kw)
        target=np.maximum(np.median(reference_global,axis=0),1e-30)
        model=np.maximum(generated_global.mean(0),1e-30)
        use=(frequency>=50)&(frequency<5000)
        global_psd[label]=dict(
            power_ratio=float(model[use].sum()/target[use].sum()),
            rmse_db=float(np.sqrt(np.mean((10*np.log10(model[use]/target[use]))**2))))
    generated_variance=np.var(generated,axis=1).mean(0)
    median_variance=np.median(np.var(train_reference,axis=1),axis=0)
    return dict(
        reference="pointwise median Welch PSD over training repetitions 1-12",
        modal=rows,
        mean_modal_rmse_db=float(np.mean([row["rmse_db"] for row in rows])),
        median_modal_band_power_ratio=float(np.median([row["power_ratio"] for row in rows])),
        handoff_1000_2000_mean_rmse_db=float(np.mean([
            row["rmse_db"] for row in rows if 1000 <= row["low_hz"] < 2000])),
        handoff_1000_2000_median_power_ratio=float(np.median([
            row["power_ratio"] for row in rows if 1000 <= row["low_hz"] < 2000])),
        global_psd=global_psd,
        variance_ratio_to_training_median=(
            generated_variance/np.maximum(median_variance,1e-30)).tolist(),
        capillary_energy_ratio_to_training_median=float(
            generated_energy/np.median(train_energy)))


def evaluate(study,arm,root,op,manifest_path,bank_dir,checkpoint):
    output=root/arm["id"]/"evaluation";summary_path=output/"summary.json"
    if summary_path.exists():return read_json(summary_path)
    output.mkdir(exist_ok=True)
    manifest=read_json(manifest_path);names=list(manifest["records"])[-2:]
    if names != ["Ca_ac_0p000664_rep13","Ca_ac_0p000664_rep14"]:raise ValueError("Validation split mismatch")
    arrays=[np.load(manifest_path.parent/manifest["records"][n]["files"]["remainder"]["path"]) for n in names]
    data=SharedPODTrainingData(**manifest["parent_config"],output_dtype="float64")
    length=int(study["evaluation_length"]);start=int(study["evaluation_start"]);paths=int(study["paths_per_repetition"])
    references=np.stack([data.read_coordinates(n,op.edge+start,op.edge+start+length)[1] for n in names])
    train_reference=np.stack([data.read_coordinates(n,op.edge+start,op.edge+start+length)[1]
                              for n in _names(data,"train")])
    model,_=load_model(checkpoint,"cuda");h=model.config.history_steps;total=length+2*op.edge
    initial=torch.tensor(np.stack([a[start] for a in arrays]),dtype=torch.float32,device="cuda")
    history=torch.tensor(np.stack([a[start-h:start][::-1].copy() for a in arrays]),dtype=torch.float32,device="cuda")
    with torch.inference_mode(): neural=model.rollout(initial,horizon=total-1,num_trajectories=paths,
        history_states=history,seed=study["rollout_seed"]).cpu().numpy()
    raw=neural[:,:,op.edge:-op.edge]
    bank=simulate_bank(op,bank_dir,len(names)*paths,length,study["oscillator_seed"]).reshape(len(names),paths,length,10)
    variants={"unfiltered":raw+bank}
    if study.get("evaluate_output_filter", True):
        filtered=np.stack([[op.remainder(path)[op.edge:-op.edge]
                            for path in condition] for condition in neural])
        variants["filtered"]=filtered+bank
    with h5py.File(data.basis_path) as handle:
        modes=handle["pod/modes"][:10];x_m=handle["grid/x"][:]*length_scale("mm");y_m=handle["grid/y"][:]*length_scale("mm")
    stiffness,_=capillary_stiffness(modes,x_m,y_m,gamma=.0728)
    weights=center_weights(data);mean_weights=modes.reshape(10,-1).mean(axis=1)
    train_variance=np.var(train_reference,axis=1)
    validation_variance=np.var(references,axis=1)
    train_energy=np.mean(energy_series(train_reference.reshape(-1,10)*length_scale("microns"),stiffness).reshape(len(train_reference),-1),axis=1)
    validation_energy=np.mean(energy_series(references.reshape(-1,10)*length_scale("microns"),stiffness).reshape(len(references),-1),axis=1)
    result=dict(arm=arm,checkpoint=str(checkpoint),validation_repetitions=names,test_used=False,
        paths_per_repetition=paths,post_training_scaling=False,
        reference_distribution=dict(train_repetitions=_names(data,"train"),
            train_modal_variance_mean=train_variance.mean(0).tolist(),
            train_modal_variance_min=train_variance.min(0).tolist(),train_modal_variance_max=train_variance.max(0).tolist(),
            validation_modal_variance=validation_variance.tolist(),train_capillary_energy_J=train_energy.tolist(),
            validation_capillary_energy_J=validation_energy.tolist()),variants={})
    figure_data={}
    repeated_reference=np.repeat(references[:,None],paths,axis=1).reshape(-1,length,10)
    for label,values in variants.items():
        flat=values.reshape(-1,length,10)
        f,pref,pgen,score=metrics_for(repeated_reference,flat,op.fs,weights,mean_weights,stiffness)
        generated_variance=np.var(flat,axis=1).mean(0)
        score["variance_ratio_to_train_mean"]=(generated_variance/np.maximum(train_variance.mean(0),1e-30)).tolist()
        score["capillary_energy_ratio_to_train_mean"]=score["capillary_energy_generated_J"]/float(train_energy.mean())
        score["stationarity_second_over_first"]=float(np.mean(np.var(flat[:,length//2:],axis=1))/np.mean(np.var(flat[:,:length//2],axis=1)))
        score["training_median"]=training_median_metrics(
            train_reference,flat,op.fs,weights,mean_weights,
            score["capillary_energy_generated_J"],train_energy)
        result["variants"][label]=score;figure_data[label]=pgen
    write_json(summary_path,result)
    np.savez_compressed(output/"spectra.npz",frequency_hz=f,reference_psd=pref,**{f"{k}_psd":v for k,v in figure_data.items()})
    fig,axes=plt.subplots(5,2,figsize=(11,14),sharex=True,layout="constrained");use=(f>=50)&(f<=5000)
    for j,ax in enumerate(axes.flat):
        ax.loglog(f[use],pref[use,j],color="black",label="Validation reference")
        ax.loglog(f[use],figure_data["unfiltered"][use,j],color="#0072B2",label="Hybrid, neural unfiltered")
        if "filtered" in figure_data:
            ax.loglog(f[use],figure_data["filtered"][use,j],color="#D55E00",label="Hybrid, neural filtered")
        ax.set_title(f"G{j+1}");ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel("Frequency [Hz]")
    fig.suptitle(f"0p08 hybrid handoff: {arm['id']}\nValidation 13–14; paired neural/oscillator draws")
    fig.savefig(output/"modal_psd.png",dpi=150);plt.close(fig)
    return result


def arm_command(study_path,arm_id):
    study=read_json(study_path)
    return [study["python"],"-m","modelling.neural_sde.experiments.hybrid_handoff_study",
        "--study",str(study_path.resolve()),"--arm",arm_id]


def run_arm(study_path,arm_id):
    study=read_json(study_path);root=Path(study["output_root"]).resolve();root.mkdir(parents=True,exist_ok=True)
    arm=next(x for x in study["arms"] if x["id"]==arm_id);op=Handoff(study,arm)
    manifest=prepare(study,arm,root,op);bank=refit_bank(study,arm,root,op,manifest)
    checkpoint=train_arm(study,arm,root,manifest)
    intrinsic=finetune_diffusion_target_calibrated(
        checkpoint,manifest,
        iterations=arm.get("variance_finetune_iterations",
                           study["variance_finetune_iterations"]),batch_size=128)
    result=evaluate(study,arm,root,op,manifest,bank,intrinsic)
    write_json(root/arm_id/"complete.json",result)


def run_study(study_path,dry_run=False):
    study_path=Path(study_path).resolve();study=read_json(study_path);root=Path(study["output_root"]).resolve()
    root.mkdir(parents=True,exist_ok=True);state_path=root/"state.json"
    state=read_json(state_path) if state_path.exists() else dict(status="active",started=time.time(),arms={})
    if state["status"] not in {"active","stopped","failed"}:raise ValueError(f"Study is {state['status']}")
    state["status"]="active";write_json(state_path,state)
    if dry_run:
        for arm in study["arms"]:print("DRY RUN",json.dumps(arm_command(study_path,arm["id"])))
        return
    env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
        MPLCONFIGDIR=str(root/".mplconfig"),PYTHONUNBUFFERED="1")
    try:
        for arm in study["arms"]:
            record=state["arms"].setdefault(arm["id"],dict(status="planned",configuration=arm))
            if (root/arm["id"]/"complete.json").exists():record.update(status="completed",result=read_json(root/arm["id"]/"complete.json"));continue
            record["status"]="running";write_json(state_path,state)
            try:
                run_logged(arm_command(study_path,arm["id"]),root/"logs"/f"{arm['id']}.log",
                    Path(study["repository"]),env,timeout_seconds=study["arm_timeout_seconds"])
                record.update(status="completed",result=read_json(root/arm["id"]/"complete.json"))
            except subprocess.CalledProcessError as error:record.update(status="failed",returncode=error.returncode)
            write_json(state_path,state)
        state["status"]="completed" if all(x["status"]=="completed" for x in state["arms"].values()) else "completed_with_failures"
    except KeyboardInterrupt:state["status"]="stopped";raise
    finally:
        state["elapsed_seconds"]=time.time()-state["started"];write_json(state_path,state);write_json(root/"summary.json",state)
        lines=["# 0p08 Bessel/neural handoff study","",f"Status: {state['status']}","",
            "Fresh matched TCN-15 energy-score training and declared variance fine-tuning. Test repetitions 15–16 remain locked. No post-training parameter scaling.","",
            "Primary scores use the unfiltered neural remainder and the pointwise median Welch PSD over training repetitions 1–12.","",
            "| Arm | Status | Modal RMSE [dB] | 1–2 kHz RMSE [dB] | 1–2 kHz power | Center RMSE [dB] | Energy / train median |",
            "|---|---|---:|---:|---:|---:|---:|"]
        for arm in study["arms"]:
            record=state["arms"].get(arm["id"],{});status=record.get("status","")
            score=(record.get("result",{}).get("variants",{}).get("unfiltered",{})
                   .get("training_median"))
            if score is None:
                lines.append(f"| {arm['id']} | {status} |  |  |  |  |  |")
            else:
                lines.append(
                    f"| {arm['id']} | {status} | {score['mean_modal_rmse_db']:.2f} | "
                    f"{score['handoff_1000_2000_mean_rmse_db']:.2f} | "
                    f"{score['handoff_1000_2000_median_power_ratio']:.2f} | "
                    f"{score['global_psd']['center']['rmse_db']:.2f} | "
                    f"{score['capillary_energy_ratio_to_training_median']:.2f} |")
        (root/"RESULTS.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--study",type=Path,required=True);parser.add_argument("--arm",required=True)
    args=parser.parse_args();run_arm(args.study,args.arm)


if __name__=="__main__":main()
