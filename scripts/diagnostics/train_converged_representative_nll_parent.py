#!/usr/bin/env python3
"""Train converged representative 1-step NLL parent Neural SDE.

Phase 2 of the universal Neural-SDE objective development.
Trains a clean parent from scratch on the representative validation split
(val: [6, 9], test: [15, 16], train: [1..5, 7, 8, 10..14]) with:
- Formal early stopping: stop when validation NLL improves by <0.1% for 3 consecutive epochs (cap 30 epochs).
- Full epoch tracking:
  * train NLL and validation NLL
  * physical diffusion scales for all 10 modes
  * one-step conditional innovation RMS across all repetitions 1..14
  * rollout stability verification (128 steps)
  * diffusion parameter gradients.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import sys
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.acdm.conditional_edm.checkpoint import save_checkpoint
from modelling.acdm.conditional_edm.data import SharedPODTrainingData, fit_normalization, transition_batches
from modelling.data_preparation.frequency_components import FrequencyComponentData
from modelling.neural_sde.config import SDEConfig
from modelling.neural_sde.losses import EulerMaruyamaNLL
from modelling.neural_sde.model import NeuralSDE
from modelling.neural_sde.train import _epoch, _fit_sde_normalization, set_trainable_components

DEFAULT_MANIFEST = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/data/manifest.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/converged_representative_nll_parent"


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def compute_innovation_rms(
    model: NeuralSDE,
    manifest_path: Path,
    reps: list[int],
    device: torch.device,
) -> dict[int, list[float]]:
    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent
    history_steps = model.config.history_steps
    res = {}
    model.eval()

    with torch.inference_mode():
        for rep in reps:
            name = repetition_name(manifest, rep)
            seq = np.load(dd / manifest["records"][name]["files"]["remainder"]["path"]).astype(np.float32)
            squared = torch.zeros(10, dtype=torch.float64, device=device)
            count = 0
            batch_size = 8192
            for start in range(history_steps, len(seq) - 1, batch_size):
                idx = np.arange(start, min(start + batch_size, len(seq) - 1))
                state = torch.as_tensor(seq[idx], device=device)
                following = torch.as_tensor(seq[idx + 1], device=device)
                hist = torch.as_tensor(np.stack([seq[idx - o] for o in range(1, history_steps + 1)], axis=1), device=device)
                vel = model._frame_velocity(state, hist)
                mean, _ = model.velocity_step_distribution(state, hist, vel)
                innov = (following - state - mean).double()
                squared += innov.square().sum(dim=0)
                count += len(idx)
            rms = torch.sqrt(squared / count).cpu().numpy().tolist()
            res[rep] = rms
    return res


def test_rollout_stability(
    model: NeuralSDE,
    manifest_path: Path,
    val_reps: list[int],
    horizon: int,
    device: torch.device,
) -> dict:
    manifest = json.loads(manifest_path.read_text())
    dd = manifest_path.parent
    h = model.config.history_steps
    arrays = [np.load(dd / manifest["records"][repetition_name(manifest, r)]["files"]["remainder"]["path"]) for r in val_reps]

    start_idx = 32
    initial = torch.tensor(np.stack([a[start_idx] for a in arrays]), dtype=torch.float32, device=device)
    history = torch.tensor(np.stack([a[start_idx - h:start_idx][::-1].copy() for a in arrays]), dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        state = initial
        history_state = history
        velocity = model._frame_velocity(state, history_state)
        cache = model.new_tcn_cache()
        max_amplitude = 0.0
        is_finite = True
        for _ in range(horizon):
            mean, factor = model.velocity_base_step_distribution(
                state, history_state, velocity,
                **({"tcn_cache": cache} if cache is not None else {}),
            )
            draw = torch.randn_like(state)
            stochastic = (
                torch.matmul(draw, factor.T)
                if factor.ndim == 2
                else torch.matmul(factor, draw.unsqueeze(-1)).squeeze(-1)
            )
            velocity = mean + stochastic
            following = state + model.config.lag_steps * velocity
            history_state = torch.cat((state.unsqueeze(-2), history_state[..., :-1, :]), dim=-2)
            state = following

            amp = float(torch.max(torch.abs(state)))
            if amp > max_amplitude:
                max_amplitude = amp
            if not torch.isfinite(state).all():
                is_finite = False
                break

    return {
        "stable": is_finite and max_amplitude < 1e5,
        "max_amplitude": max_amplitude,
        "is_finite": is_finite,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta-pct", type=float, default=0.1, help="Min percent relative improvement (default 0.1%)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print(f"=== Phase 2: Converged Representative 1-Step NLL Parent ===")
    print(f"Output directory: {args.output}")
    print(f"Device: {device}")
    print(f"Manifest: {args.manifest}")

    manifest_data = json.loads(args.manifest.resolve().read_text())
    parent_cfg = copy.deepcopy(manifest_data["parent_config"])
    parent_cfg["temporal_component_manifest"] = str(args.manifest.resolve())
    parent_cfg["temporal_component"] = "remainder"
    parent_cfg["validation_reps"] = [6, 9]
    parent_cfg["test_reps"] = [15, 16]

    print("Loading FrequencyComponentData...")
    fc_data = FrequencyComponentData(**parent_cfg)
    signature = fc_data.signature()

    # Model configuration exactly matching half_long_dense architecture
    config = SDEConfig(
        reduced_dim=10,
        dt=fc_data.native_dt,
        hidden_layers=(64, 64),
        activation="silu",
        diffusion_init=0.1,
        diffusion_type="diagonal",
        diffusion_log_range=2.0,
        lag_steps=1,
        history_steps=15,
        history_offsets=tuple(range(1, 16)),
        state_variable="velocity",
        drift_type="damped_residual",
        stiffness_init=0.01,
        damping_init=0.01,
        damped_operator="spsd",
        surface_tension=0.0728,
        residual_architecture="tcn",
        tcn_context_frames=15,
        tcn_channels=32,
        tcn_kernel_size=3,
        tcn_dilations=(1, 2, 4),
        residual_input="state",
    )

    torch.manual_seed(args.seed)
    model = NeuralSDE(config)
    stats = _fit_sde_normalization(fc_data, config)
    model.set_normalization(stats)
    model.tcn_rollout_cache = True
    model.to(device)

    trainable = set_trainable_components(model, "joint")
    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    objective = EulerMaruyamaNLL()

    metadata = {
        "model": config.to_dict(),
        "data": fc_data.source_config,
        "training": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "seed": args.seed,
            "train_mode": "joint",
            "early_stopping": {
                "patience": args.patience,
                "min_delta_pct": args.min_delta_pct,
            },
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(metadata, indent=2))

    best_val_nll = float("inf")
    patience_counter = 0
    history = []

    print(f"\nStarting training from scratch for up to {args.epochs} epochs...")
    print(f"Early stopping rule: stop if validation NLL fails to improve by >={args.min_delta_pct}% for {args.patience} epochs.")
    print("-" * 115)
    print(f"{'Epoch':<6} | {'Train NLL':<10} | {'Val NLL':<10} | {'Rel Imp (%)':<12} | {'Patience':<8} | {'G1 Diff':<8} | {'Train G1 RMS':<12} | {'Val G1 RMS':<10} | {'Stable':<6}")
    print("-" * 115)

    all_reps = list(range(1, 15))
    train_reps = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14]
    val_reps = [6, 9]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_metrics = {}
        validation_metrics = {}

        _epoch(
            model, fc_data, "train", args.batch_size, device, objective, optimizer,
            seed=args.seed + epoch, train_mode="joint",
            metric_output=train_metrics,
        )
        _epoch(
            model, fc_data, "validation", args.batch_size, device, objective, optimizer=None,
            seed=args.seed, train_mode="joint",
            metric_output=validation_metrics,
        )

        train_nll = float(train_metrics["one_step_nll"])
        val_nll = float(validation_metrics["one_step_nll"])

        # Check relative improvement against best_val_nll
        if best_val_nll == float("inf"):
            rel_imp_pct = 100.0
            is_best = True
        else:
            rel_imp_pct = 100.0 * (best_val_nll - val_nll) / abs(best_val_nll)
            is_best = rel_imp_pct >= args.min_delta_pct

        if is_best:
            best_val_nll = val_nll
            patience_counter = 0
        else:
            patience_counter += 1

        # Physical diffusion scales
        phys_diff = model.diffusion_diagonal().detach().cpu().numpy().tolist()
        g1_phys = phys_diff[0]

        # Innovation RMS
        rep_rms = compute_innovation_rms(model, args.manifest, all_reps, device)
        train_g1_rms = float(np.median([rep_rms[r][0] for r in train_reps]))
        val_g1_rms = float(np.median([rep_rms[r][0] for r in val_reps]))

        # Rollout stability
        stability = test_rollout_stability(model, args.manifest, val_reps, horizon=128, device=device)

        rec = {
            "epoch": epoch,
            "train_nll": train_nll,
            "validation_nll": val_nll,
            "relative_improvement_pct": rel_imp_pct,
            "patience_counter": patience_counter,
            "g1_physical_diffusion": g1_phys,
            "physical_diffusion_diagonal": phys_diff,
            "train_g1_innovation_rms_median": train_g1_rms,
            "val_g1_innovation_rms_median": val_g1_rms,
            "innovation_rms_by_repetition": rep_rms,
            "stability": stability,
            "epoch_duration_seconds": time.time() - t0,
        }
        history.append(rec)

        print(
            f"{epoch:<6d} | {train_nll:<10.4f} | {val_nll:<10.4f} | {rel_imp_pct:<12.3f} | {patience_counter:<8d} | "
            f"{g1_phys:<8.3f} | {train_g1_rms:<12.3f} | {val_g1_rms:<10.3f} | {str(stability['stable']):<6}"
        )

        payload = {
            "model_config": config.to_dict(),
            "data_config": fc_data.source_config,
            "data_signature": signature,
            "model_state": model.state_dict(),
            "epoch": epoch,
            "val_nll": val_nll,
            "training": metadata["training"],
        }
        save_checkpoint(ckpt_dir / f"epoch_{epoch}.pt", payload)
        save_checkpoint(ckpt_dir / "latest.pt", payload)
        if is_best:
            save_checkpoint(ckpt_dir / "best.pt", payload)

        with (ckpt_dir / "metrics.jsonl").open("a") as h_out:
            h_out.write(json.dumps(rec) + "\n")

        if patience_counter >= args.patience:
            print(f"\nFormal early stopping triggered at epoch {epoch} (no >={args.min_delta_pct}% improvement for {args.patience} epochs).")
            break

    summary = {
        "best_epoch": next(r["epoch"] for r in history if r["validation_nll"] == best_val_nll),
        "best_validation_nll": best_val_nll,
        "epochs_trained": len(history),
        "history": history,
    }
    (args.output / "convergence_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nTraining complete. Best checkpoint saved to {ckpt_dir / 'best.pt'} with val NLL = {best_val_nll:.4f}")


if __name__ == "__main__":
    main()
