"""Staged optimization study for 0p08 Bessel/neural handoff.

Three stages:
  Stage A: Joint one-step NLL convergence starting from half_long_dense checkpoint (multistep disabled).
  Stage B: Dedicated drift-only long-horizon energy-score fine-tuning (diffusion frozen, horizons [20, 48, 72, 96], 4 particles).
  Stage C: 200-step stationary constrained diagonal-diffusion calibration starting from Stage B best checkpoint.
Followed by standardized full-hybrid evaluation and multi-checkpoint comparison against the training-median Welch PSD reference.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse
import json
import math
import os
import shutil
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, csd, hilbert, sosfiltfilt, welch
import torch

from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.acdm.conditional_edm.data import checkpoint_data
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.frequency_hybrid.study import center_weights
from modelling.neural_sde.experiments.adaptive_controller import read_json, write_json
from modelling.neural_sde.experiments.hybrid_handoff_study import (
    Handoff, _names, metrics_for, simulate_bank, training_median_metrics
)
from modelling.neural_sde.losses import EulerMaruyamaNLL, MultistepVelocityEnergyScore
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import (
    _retained_multistep_batches, load_model, main as neural_main, set_trainable_components
)
from data_analysis.energy.capillary_energy import capillary_stiffness, energy_series, length_scale

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/experiments"))
from scripts.experiments.train_and_eval_0p08_benchmark_target import finetune_diffusion_target_calibrated


DEFAULT_BASE_CKPT = Path(
    "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/checkpoint/best.pt"
)
DEFAULT_MANIFEST = Path(
    "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
)
DEFAULT_BANK = Path(
    "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"
)
DEFAULT_BASELINE_EVAL = Path(
    "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/evaluation/summary.json"
)
DEFAULT_OUTPUT_ROOT = Path(
    "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/adaptive/neural_sde_0p08_staged_energy_v1"
)

STUDY_SPEC = {
    "version": 1,
    "kind": "hybrid_handoff",
    "repository": "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence",
    "python": "/home/jonas/miniforge3/envs/diff-model-mit/bin/python",
    "source_model": "/home/jonas/ucsd_thesis/CapillaryWaveTurbulence/runs/experiments/forcing_specific_0p08_benchmark_target",
    "edge_samples": 14401,
    "operator_fft": 32768,
    "evaluation_start": 32,
    "evaluation_length": 49152,
    "paths_per_repetition": 4,
    "evaluate_output_filter": False,
    "rollout_seed": 20261118,
    "oscillator_seed": 20262118,
    "variance_finetune_iterations": 200,
}

ARM_SPEC = {
    "id": "half_long_dense",
    "schedule": "gradual",
    "transition_hz": [500.0, 1500.0],
    "end_scale": 0.5,
    "bank_fade_hz": None,
    "multistep_horizons": [20, 48, 72, 96],
    "multistep_particle_counts": [4, 4, 4, 4],
}


def run_stage_a(base_ckpt: Path, output_ckpt_dir: Path, epochs: int = 5, lr: float = 0.0002,
                device: str = "cuda") -> Path:
    """Stage A: Train one-step Neural SDE until one-step NLL is approximately converged."""
    best_pt = output_ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"[Stage A] Found existing Stage A checkpoint: {best_pt}", flush=True)
        return best_pt

    output_ckpt_dir.mkdir(parents=True, exist_ok=True)
    training_args = [
        "train",
        "--checkpoint", str(base_ckpt.resolve()),
        "--output", str(output_ckpt_dir.resolve()),
        "--learning-rate", str(lr),
        "--batch-size", "256",
        "--epochs", str(epochs),
        "--seed", "0",
        "--device", device,
        "--train-mode", "joint",
        "--multistep-weight", "0",
        "--tcn-rollout-cache",
    ]
    write_json(output_ckpt_dir.parent / "training_command.json", training_args)
    print(f"\n=======================================================", flush=True)
    print(f"[Stage A] Launching NLL convergence training ({epochs} epochs)...", flush=True)
    print(f"Command: {' '.join(training_args)}", flush=True)
    print(f"=======================================================\n", flush=True)
    neural_main(training_args)
    if not best_pt.exists():
        raise RuntimeError(f"[Stage A] Training completed but {best_pt} was not created!")
    return best_pt


def evaluate_val_population(model: NeuralSDE, val_batches: list[dict[str, torch.Tensor]],
                            es_fn: MultistepVelocityEnergyScore, nll_fn: EulerMaruyamaNLL,
                            device: str = "cuda", seed: int = 0) -> dict:
    """Evaluate fixed validation population with fixed seed generator."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    total_es = 0.0
    per_h_totals = {h: 0.0 for h in es_fn.horizons}
    total_nll = 0.0
    total_windows = 0
    with torch.no_grad():
        for b in val_batches:
            n = len(b["current_state"])
            losses = es_fn.per_horizon(
                model, b["current_state"], b["target_velocities"],
                history_states=b["history_states"], generator=gen
            )
            es = float(es_fn.aggregate(losses).detach())
            nll = float(nll_fn(
                model, b["current_state"], b["next_state"],
                history_states=b["history_states"]
            ).detach())
            total_es += es * n
            for h in es_fn.horizons:
                per_h_totals[h] += float(losses[h].detach()) * n
            total_nll += nll * n
            total_windows += n
    model.train()
    return {
        "energy_score": total_es / total_windows,
        "horizons": {h: per_h_totals[h] / total_windows for h in es_fn.horizons},
        "one_step_nll": total_nll / total_windows,
        "window_count": total_windows,
    }


def run_stage_b(stage_a_ckpt: Path, output_ckpt_dir: Path, num_updates: int = 200,
                lr: float = 5e-5, batch_size: int = 128, eval_every: int = 20,
                device: str = "cuda") -> Path:
    """Stage B: Dedicated drift-only long-horizon energy-score fine-tuning."""
    best_pt = output_ckpt_dir / "best.pt"
    if best_pt.exists():
        print(f"[Stage B] Found existing Stage B checkpoint: {best_pt}", flush=True)
        return best_pt

    output_ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=======================================================", flush=True)
    print(f"[Stage B] Launching drift-only energy score fine-tuning ({num_updates} updates, lr={lr})...", flush=True)
    print(f"=======================================================\n", flush=True)

    ckpt = load_checkpoint(stage_a_ckpt, "cpu")
    data = checkpoint_data(ckpt)
    config = SDEConfig.from_dict(ckpt["model_config"])
    model = NeuralSDE(config)
    model.load_state_dict(ckpt["model_state"])
    model.tcn_rollout_cache = True
    model.to(device)

    # Freeze diffusion, enable drift
    set_trainable_components(model, "drift")
    assert not model.diffusion_model.raw_diagonal.requires_grad, "Diffusion must be frozen in Stage B!"
    trainable = [p for p in model.drift_model.parameters() if p.requires_grad]
    print(f"[Stage B] Trainable drift parameters: {sum(p.numel() for p in trainable)}", flush=True)
    print(f"[Stage B] Diffusion parameters: {sum(p.numel() for p in model.diffusion_model.parameters())} (frozen)", flush=True)

    horizons = (20, 48, 72, 96)
    es_fn = MultistepVelocityEnergyScore(
        horizons=horizons, particles=4, particle_counts=(4, 4, 4, 4),
        target="velocity", horizon_weights=(0.25, 0.25, 0.25, 0.25)
    )
    nll_fn = EulerMaruyamaNLL()

    # Cache fixed validation population (12 batches = 1536 windows)
    print("[Stage B] Caching fixed validation population...", flush=True)
    val_iter = _retained_multistep_batches(data, model, "validation", batch_size=batch_size, horizons=horizons, seed=0)
    val_batches = []
    for b in val_iter:
        val_batches.append({
            "current_state": b["current_state"].to(device),
            "history_states": b["history_states"].to(device),
            "target_velocities": b["target_velocities"].to(device),
            "next_state": b["next_state"].to(device),
        })
        if len(val_batches) == 12:
            break
    val_windows = sum(len(b["current_state"]) for b in val_batches)
    print(f"[Stage B] Cached {len(val_batches)} validation batches ({val_windows} windows).", flush=True)

    # Initial validation evaluation at step 0
    init_val = evaluate_val_population(model, val_batches, es_fn, nll_fn, device=device, seed=0)
    stage_a_val_nll = init_val["one_step_nll"]
    best_val_es = init_val["energy_score"]
    best_step = 0
    best_weights = {k: v.clone() for k, v in model.state_dict().items()}
    best_val_metrics = dict(init_val)

    print(f"  Step 000/{num_updates} [Init Stage A]: Val ES = {init_val['energy_score']:.4f} "
          f"(h20={init_val['horizons'][20]:.4f}, h48={init_val['horizons'][48]:.4f}, "
          f"h72={init_val['horizons'][72]:.4f}, h96={init_val['horizons'][96]:.4f}) | "
          f"Val NLL = {init_val['one_step_nll']:.4f}", flush=True)

    optimizer = torch.optim.Adam(trainable, lr=lr)

    # Fresh training stream
    train_iter = iter(_retained_multistep_batches(data, model, "train", batch_size=batch_size, horizons=horizons, seed=1))
    history_records = []
    step_0_rec = {
        "step": 0, "val_energy_score": init_val["energy_score"],
        "val_horizons": init_val["horizons"], "val_nll": init_val["one_step_nll"],
        "nll_degradation_pct": 0.0, "is_best": True
    }
    history_records.append(step_0_rec)

    metrics_file = output_ckpt_dir / "metrics.jsonl"
    with open(metrics_file, "w") as f:
        f.write(json.dumps(step_0_rec) + "\n")

    t_start = time.time()
    for step in range(1, num_updates + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(_retained_multistep_batches(data, model, "train", batch_size=batch_size, horizons=horizons, seed=step))
            batch = next(train_iter)

        current = batch["current_state"].to(device)
        history = batch["history_states"].to(device)
        target_vel = batch["target_velocities"].to(device)
        next_st = batch["next_state"].to(device)

        model.train()
        losses = es_fn.per_horizon(model, current, target_vel, history_states=history)
        loss = es_fn.aggregate(losses)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        with torch.no_grad():
            train_nll = float(nll_fn(model, current, next_st, history_states=history).detach())

        if step % eval_every == 0 or step == num_updates:
            val_metrics = evaluate_val_population(model, val_batches, es_fn, nll_fn, device=device, seed=0)
            val_es = val_metrics["energy_score"]
            val_nll = val_metrics["one_step_nll"]
            nll_deg_pct = ((val_nll - stage_a_val_nll) / abs(stage_a_val_nll)) * 100.0

            is_best = False
            # Accept if energy score improved and NLL degradation is <= 5%
            if nll_deg_pct <= 5.0 and val_es < best_val_es:
                best_val_es = val_es
                best_step = step
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
                best_val_metrics = dict(val_metrics)
                is_best = True

            rec = {
                "step": step,
                "train_energy_score": float(loss.detach()),
                "train_nll": train_nll,
                "val_energy_score": val_es,
                "val_horizons": val_metrics["horizons"],
                "val_nll": val_nll,
                "nll_degradation_pct": nll_deg_pct,
                "is_best": is_best,
            }
            history_records.append(rec)
            with open(metrics_file, "a") as f:
                f.write(json.dumps(rec) + "\n")

            flag = " [NEW BEST]" if is_best else (" [NLL REJECTED]" if nll_deg_pct > 5.0 else "")
            print(f"  Step {step:03d}/{num_updates}: Train ES = {loss.item():.4f} | "
                  f"Val ES = {val_es:.4f} (h20={val_metrics['horizons'][20]:.4f}, h48={val_metrics['horizons'][48]:.4f}, "
                  f"h72={val_metrics['horizons'][72]:.4f}, h96={val_metrics['horizons'][96]:.4f}) | "
                  f"Val NLL = {val_nll:.4f} (d={nll_deg_pct:+.2f}%){flag}", flush=True)

    elapsed = time.time() - t_start
    print(f"[Stage B] Fine-tuning finished in {elapsed:.1f}s. Best step: {best_step} (Val ES = {best_val_es:.4f})", flush=True)

    # Save latest checkpoint
    latest_payload = dict(
        model_config=config.to_dict(),
        data_config=data.source_config,
        data_signature=data.signature(),
        model_state=model.state_dict(),
        epoch=num_updates,
        training=dict(
            stage="B_latest", step=num_updates, learning_rate=lr,
            num_updates=num_updates, batch_size=batch_size, horizons=list(horizons),
        )
    )
    save_checkpoint(output_ckpt_dir / "latest.pt", latest_payload)

    # Save best checkpoint
    best_payload = dict(
        model_config=config.to_dict(),
        data_config=data.source_config,
        data_signature=data.signature(),
        model_state=best_weights,
        epoch=best_step,
        training=dict(
            stage="B_best", best_step=best_step, best_val_energy_score=best_val_es,
            best_val_metrics=best_val_metrics, stage_a_val_nll=stage_a_val_nll,
            learning_rate=lr, num_updates=num_updates, batch_size=batch_size,
            horizons=list(horizons),
        )
    )
    save_checkpoint(best_pt, best_payload)
    write_json(output_ckpt_dir / "history.json", {
        "best_step": best_step,
        "best_val_energy_score": best_val_es,
        "stage_a_val_nll": stage_a_val_nll,
        "records": history_records,
    })
    print(f"[Stage B] Saved best checkpoint to {best_pt}", flush=True)
    return best_pt


def run_stage_c(stage_b_ckpt: Path, output_ckpt_dir: Path, manifest_path: Path,
                iterations: int = 200, batch_size: int = 128) -> Path:
    """Stage C: 200-step stationary constrained diagonal-diffusion calibration."""
    output_ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_best_pt = output_ckpt_dir / "best.pt"
    intrinsic_pt = output_ckpt_dir / "best_intrinsic.pt"
    if intrinsic_pt.exists():
        print(f"[Stage C] Found existing Stage C calibrated checkpoint: {intrinsic_pt}", flush=True)
        return intrinsic_pt

    print(f"\n=======================================================", flush=True)
    print(f"[Stage C] Launching stationary constrained diagonal diffusion calibration ({iterations} steps)...", flush=True)
    print(f"=======================================================\n", flush=True)

    # Copy Stage B checkpoint as base
    shutil.copy2(stage_b_ckpt, target_best_pt)
    calibrated_pt = finetune_diffusion_target_calibrated(
        target_best_pt, manifest_path, iterations=iterations, batch_size=batch_size, overwrite=True
    )
    return calibrated_pt


def evaluate_checkpoint(study: dict, arm: dict, eval_dir: Path, op: Handoff,
                        manifest_path: Path, bank_dir: Path, checkpoint: Path) -> dict:
    """Standardized full-hybrid rollout evaluation against training median Welch PSD."""
    eval_dir = Path(eval_dir)
    summary_path = eval_dir / "summary.json"
    if summary_path.exists():
        print(f"[Evaluation] Found existing summary at {summary_path}", flush=True)
        return read_json(summary_path)

    eval_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Evaluation] Evaluating {checkpoint.name} in {eval_dir.parent.name}...", flush=True)

    manifest = read_json(manifest_path)
    names = list(manifest["records"])[-2:]
    if names != ["Ca_ac_0p000664_rep13", "Ca_ac_0p000664_rep14"]:
        raise ValueError(f"Validation split mismatch: {names}")

    arrays = [np.load(manifest_path.parent / manifest["records"][n]["files"]["remainder"]["path"]) for n in names]
    data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")
    length = int(study["evaluation_length"])
    start = int(study["evaluation_start"])
    paths = int(study["paths_per_repetition"])

    references = np.stack([data.read_coordinates(n, op.edge + start, op.edge + start + length)[1] for n in names])
    train_reference = np.stack([data.read_coordinates(n, op.edge + start, op.edge + start + length)[1]
                                for n in _names(data, "train")])

    model, _ = load_model(checkpoint, "cuda")
    h = model.config.history_steps
    total = length + 2 * op.edge
    initial = torch.tensor(np.stack([a[start] for a in arrays]), dtype=torch.float32, device="cuda")
    history = torch.tensor(np.stack([a[start - h:start][::-1].copy() for a in arrays]), dtype=torch.float32, device="cuda")

    with torch.inference_mode():
        neural = model.rollout(
            initial, horizon=total - 1, num_trajectories=paths,
            history_states=history, seed=study["rollout_seed"]
        ).cpu().numpy()

    raw = neural[:, :, op.edge:-op.edge]
    bank = simulate_bank(op, bank_dir, len(names) * paths, length, study["oscillator_seed"]).reshape(
        len(names), paths, length, 10
    )
    variants = {"unfiltered": raw + bank}

    with h5py.File(data.basis_path) as handle:
        modes = handle["pod/modes"][:10]
        x_m = handle["grid/x"][:] * length_scale("mm")
        y_m = handle["grid/y"][:] * length_scale("mm")
    stiffness, _ = capillary_stiffness(modes, x_m, y_m, gamma=0.0728)
    weights = center_weights(data)
    mean_weights = modes.reshape(10, -1).mean(axis=1)

    train_variance = np.var(train_reference, axis=1)
    validation_variance = np.var(references, axis=1)
    train_energy = np.mean(
        energy_series(train_reference.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(train_reference), -1),
        axis=1
    )
    validation_energy = np.mean(
        energy_series(references.reshape(-1, 10) * length_scale("microns"), stiffness).reshape(len(references), -1),
        axis=1
    )

    result = dict(
        arm=arm, checkpoint=str(checkpoint), validation_repetitions=names, test_used=False,
        paths_per_repetition=paths, post_training_scaling=False,
        reference_distribution=dict(
            train_repetitions=_names(data, "train"),
            train_modal_variance_mean=train_variance.mean(0).tolist(),
            train_modal_variance_min=train_variance.min(0).tolist(),
            train_modal_variance_max=train_variance.max(0).tolist(),
            validation_modal_variance=validation_variance.tolist(),
            train_capillary_energy_J=train_energy.tolist(),
            validation_capillary_energy_J=validation_energy.tolist(),
        ),
        variants={},
    )

    figure_data = {}
    repeated_reference = np.repeat(references[:, None], paths, axis=1).reshape(-1, length, 10)
    for label, values in variants.items():
        flat = values.reshape(-1, length, 10)
        f, pref, pgen, score = metrics_for(repeated_reference, flat, op.fs, weights, mean_weights, stiffness)
        generated_variance = np.var(flat, axis=1).mean(0)
        score["variance_ratio_to_train_mean"] = (generated_variance / np.maximum(train_variance.mean(0), 1e-30)).tolist()
        score["capillary_energy_ratio_to_train_mean"] = score["capillary_energy_generated_J"] / float(train_energy.mean())
        score["stationarity_second_over_first"] = float(
            np.mean(np.var(flat[:, length // 2:], axis=1)) / np.mean(np.var(flat[:, :length // 2], axis=1))
        )
        score["training_median"] = training_median_metrics(
            train_reference, flat, op.fs, weights, mean_weights,
            score["capillary_energy_generated_J"], train_energy
        )
        result["variants"][label] = score
        figure_data[label] = pgen

    write_json(summary_path, result)
    np.savez_compressed(eval_dir / "spectra.npz", frequency_hz=f, reference_psd=pref, **{f"{k}_psd": v for k, v in figure_data.items()})

    fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharex=True, layout="constrained")
    use = (f >= 50) & (f <= 5000)
    for j, ax in enumerate(axes.flat):
        ax.loglog(f[use], pref[use, j], color="black", label="Validation reference")
        ax.loglog(f[use], figure_data["unfiltered"][use, j], color="#0072B2", label="Hybrid, neural unfiltered")
        ax.set_title(f"G{j+1}")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Frequency [Hz]")
    fig.suptitle(f"0p08 hybrid handoff: {arm['id']} ({checkpoint.parent.parent.name})\nValidation 13–14; paired neural/oscillator draws")
    fig.savefig(eval_dir / "modal_psd.png", dpi=150)
    plt.close(fig)
    print(f"[Evaluation] Completed evaluation for {checkpoint.name} -> {summary_path}", flush=True)
    return result


def extract_arm_metrics(summary: dict) -> dict:
    """Extract structured comparison metrics from an evaluation summary."""
    unfilt = summary["variants"]["unfiltered"]
    tm = unfilt["training_median"]
    modal_rows = tm["modal"]

    bands = [(50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000)]
    band_metrics = {}
    for lo, hi in bands:
        rows = [r for r in modal_rows if r["low_hz"] == lo and r["high_hz"] == hi]
        mean_rmse = float(np.mean([r["rmse_db"] for r in rows]))
        med_power = float(np.median([r["power_ratio"] for r in rows]))
        band_metrics[f"{lo}_{hi}"] = {
            "low_hz": lo, "high_hz": hi, "rmse_db": mean_rmse, "median_power_ratio": med_power
        }

    # Per-mode power ratios in 1000-1500 and 1500-2000
    modes_1000_1500 = {
        r["coordinate"]: r["power_ratio"] for r in modal_rows if r["low_hz"] == 1000 and r["high_hz"] == 1500
    }
    modes_1500_2000 = {
        r["coordinate"]: r["power_ratio"] for r in modal_rows if r["low_hz"] == 1500 and r["high_hz"] == 2000
    }

    return {
        "mean_modal_rmse_db": tm["mean_modal_rmse_db"],
        "handoff_1000_2000_mean_rmse_db": tm["handoff_1000_2000_mean_rmse_db"],
        "handoff_1000_2000_median_power_ratio": tm["handoff_1000_2000_median_power_ratio"],
        "bands": band_metrics,
        "per_mode_power_ratio_1000_1500": modes_1000_1500,
        "per_mode_power_ratio_1500_2000": modes_1500_2000,
        "center_psd": tm["global_psd"]["center"],
        "spatial_mean_psd": tm["global_psd"]["spatial_mean"],
        "variance_ratio_to_training_median": tm["variance_ratio_to_training_median"],
        "capillary_energy_ratio_to_training_median": tm["capillary_energy_ratio_to_training_median"],
        "stationarity_second_over_first": unfilt["stationarity_second_over_first"],
    }


def main():
    parser = argparse.ArgumentParser(description="Staged 0p08 Neural SDE optimization study")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE_CKPT)
    parser.add_argument("--remainder-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--oscillator-bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--baseline-eval", type=Path, default=DEFAULT_BASELINE_EVAL)
    parser.add_argument("--stage-a-epochs", type=int, default=5)
    parser.add_argument("--stage-a-lr", type=float, default=0.0002)
    parser.add_argument("--stage-b-updates", type=int, default=200)
    parser.add_argument("--stage-b-lr", type=float, default=5e-5)
    parser.add_argument("--stage-b-batch-size", type=int, default=128)
    parser.add_argument("--stage-b-eval-every", type=int, default=20)
    parser.add_argument("--stage-c-steps", type=int, default=200)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke-test", action="store_true", help="Quick run with minimal steps to verify pipeline")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    study = dict(STUDY_SPEC)
    arm = dict(ARM_SPEC)
    op = Handoff(study, arm)

    if args.smoke_test:
        print("[SMOKE TEST MODE ENABLED]", flush=True)
        args.stage_a_epochs = 1
        args.stage_b_updates = 2
        args.stage_b_eval_every = 1
        args.stage_c_steps = 2
        study["evaluation_length"] = 8192
        study["paths_per_repetition"] = 1

    # Stage A: NLL convergence
    stage_a_ckpt_dir = output_root / "stage_a" / "checkpoint"
    stage_a_best_pt = run_stage_a(
        args.base_checkpoint, stage_a_ckpt_dir, epochs=args.stage_a_epochs,
        lr=args.stage_a_lr, device=args.device
    )

    # Evaluate Stage A
    stage_a_eval_dir = output_root / "stage_a" / "evaluation"
    stage_a_summary = evaluate_checkpoint(
        study, arm, stage_a_eval_dir, op, args.remainder_manifest, args.oscillator_bank, stage_a_best_pt
    )

    # Stage B: Dedicated Drift-Only Energy Score Fine-Tuning
    stage_b_ckpt_dir = output_root / "stage_b" / "checkpoint"
    stage_b_best_pt = run_stage_b(
        stage_a_best_pt, stage_b_ckpt_dir, num_updates=args.stage_b_updates,
        lr=args.stage_b_lr, batch_size=args.stage_b_batch_size,
        eval_every=args.stage_b_eval_every, device=args.device
    )

    # Stage C: Variance Calibration
    stage_c_ckpt_dir = output_root / "stage_c" / "checkpoint"
    stage_c_intrinsic_pt = run_stage_c(
        stage_b_best_pt, stage_c_ckpt_dir, args.remainder_manifest,
        iterations=args.stage_c_steps, batch_size=args.stage_b_batch_size
    )

    # Evaluate Stage B+C
    stage_c_eval_dir = output_root / "stage_c" / "evaluation"
    stage_c_summary = evaluate_checkpoint(
        study, arm, stage_c_eval_dir, op, args.remainder_manifest, args.oscillator_bank, stage_c_intrinsic_pt
    )

    # Load Baseline evaluation
    baseline_summary = read_json(args.baseline_eval)

    # Extract metrics for all three
    metrics_baseline = extract_arm_metrics(baseline_summary)
    metrics_stage_a = extract_arm_metrics(stage_a_summary)
    metrics_stage_bc = extract_arm_metrics(stage_c_summary)

    # Load Stage A metrics trajectory
    stage_a_metrics_file = stage_a_ckpt_dir / "metrics.jsonl"
    stage_a_records = []
    if stage_a_metrics_file.exists():
        with open(stage_a_metrics_file) as f:
            for line in f:
                if line.strip():
                    stage_a_records.append(json.loads(line.strip()))

    # Load Stage B history
    stage_b_history_file = stage_b_ckpt_dir / "history.json"
    stage_b_history = read_json(stage_b_history_file) if stage_b_history_file.exists() else {}

    comparison = {
        "study": "0p08 Bessel / neural-remainder staged optimization study",
        "baseline_half_long_dense": metrics_baseline,
        "stage_a_nll_converged": metrics_stage_a,
        "stage_bc_staged_energy_calibrated": metrics_stage_bc,
        "stage_a_records": stage_a_records,
        "stage_b_history": stage_b_history,
    }
    write_json(output_root / "comparison_summary.json", comparison)

    # Print summary comparison table
    print("\n" + "=" * 80)
    print("STAGED OPTIMIZATION STUDY: COMPREHENSIVE COMPARISON")
    print("=" * 80)
    header = f"{'Metric':<35} | {'half_long_dense':<16} | {'Stage A (NLL conv)':<18} | {'Stage B+C (Staged)':<18}"
    print(header)
    print("-" * len(header))

    def row_fmt(name, v_base, v_a, v_bc, fmt=".3f", unit=""):
        return f"{name:<35} | {v_base:{fmt}}{unit:<6} | {v_a:{fmt}}{unit:<6} | {v_bc:{fmt}}{unit:<6}"

    print(row_fmt("Mean modal RMSE (G1-G10)", metrics_baseline["mean_modal_rmse_db"], metrics_stage_a["mean_modal_rmse_db"], metrics_stage_bc["mean_modal_rmse_db"], unit=" dB"))
    print(row_fmt("1-2 kHz Mean modal RMSE", metrics_baseline["handoff_1000_2000_mean_rmse_db"], metrics_stage_a["handoff_1000_2000_mean_rmse_db"], metrics_stage_bc["handoff_1000_2000_mean_rmse_db"], unit=" dB"))
    print(row_fmt("1-2 kHz Median power ratio", metrics_baseline["handoff_1000_2000_median_power_ratio"], metrics_stage_a["handoff_1000_2000_median_power_ratio"], metrics_stage_bc["handoff_1000_2000_median_power_ratio"]))
    print(row_fmt("Center PSD RMSE", metrics_baseline["center_psd"]["rmse_db"], metrics_stage_a["center_psd"]["rmse_db"], metrics_stage_bc["center_psd"]["rmse_db"], unit=" dB"))
    print(row_fmt("Center Power ratio", metrics_baseline["center_psd"]["power_ratio"], metrics_stage_a["center_psd"]["power_ratio"], metrics_stage_bc["center_psd"]["power_ratio"]))
    print(row_fmt("Spatial-mean PSD RMSE", metrics_baseline["spatial_mean_psd"]["rmse_db"], metrics_stage_a["spatial_mean_psd"]["rmse_db"], metrics_stage_bc["spatial_mean_psd"]["rmse_db"], unit=" dB"))
    print(row_fmt("Spatial-mean Power ratio", metrics_baseline["spatial_mean_psd"]["power_ratio"], metrics_stage_a["spatial_mean_psd"]["power_ratio"], metrics_stage_bc["spatial_mean_psd"]["power_ratio"]))
    print(row_fmt("Capillary Energy / Train median", metrics_baseline["capillary_energy_ratio_to_training_median"], metrics_stage_a["capillary_energy_ratio_to_training_median"], metrics_stage_bc["capillary_energy_ratio_to_training_median"]))
    print(row_fmt("Rollout Stationarity (2nd/1st)", metrics_baseline["stationarity_second_over_first"], metrics_stage_a["stationarity_second_over_first"], metrics_stage_bc["stationarity_second_over_first"]))

    print("\n--- Per-band Modal PSD RMSE [dB] ---")
    for band_key in ["50_500", "500_1000", "1000_1500", "1500_2000", "2000_5000"]:
        lo = metrics_baseline["bands"][band_key]["low_hz"]
        hi = metrics_baseline["bands"][band_key]["high_hz"]
        print(row_fmt(f"  {lo}-{hi} Hz RMSE", metrics_baseline["bands"][band_key]["rmse_db"], metrics_stage_a["bands"][band_key]["rmse_db"], metrics_stage_bc["bands"][band_key]["rmse_db"], unit=" dB"))

    print("\n--- Per-band Modal Power Ratio ---")
    for band_key in ["50_500", "500_1000", "1000_1500", "1500_2000", "2000_5000"]:
        lo = metrics_baseline["bands"][band_key]["low_hz"]
        hi = metrics_baseline["bands"][band_key]["high_hz"]
        print(row_fmt(f"  {lo}-{hi} Hz Power Ratio", metrics_baseline["bands"][band_key]["median_power_ratio"], metrics_stage_a["bands"][band_key]["median_power_ratio"], metrics_stage_bc["bands"][band_key]["median_power_ratio"]))

    print("\n" + "=" * 80)
    print(f"Results saved to: {output_root / 'comparison_summary.json'}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
