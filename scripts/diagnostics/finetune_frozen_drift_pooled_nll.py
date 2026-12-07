#!/usr/bin/env python3
"""Fit constant diagonal diffusion by pooled one-step NLL with frozen drift.

This is a coordinate-optimization diagnostic: the parent Neural-SDE drift and
all normalization buffers remain fixed while Adam optimizes only the ten raw
diagonal diffusion parameters.  Frozen-drift innovations are accumulated over
complete training repetitions, so the optimized objective is the exact pooled
one-step Gaussian likelihood rather than a stochastic minibatch surrogate.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.neural_sde.train import load_model


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARENT = ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/checkpoint/best.pt"
DEFAULT_MANIFEST = ROOT / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/data/manifest.json"
DEFAULT_OUTPUT = ROOT / "runs/diagnostics/arm2_frozen_drift_pooled_nll"
DEFAULT_BANK = ROOT / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def pooled_innovation_energy(model, manifest_path: Path, repetitions: list[int],
                             batch_size: int, device: torch.device) -> tuple[torch.Tensor, dict]:
    manifest = json.loads(manifest_path.read_text())
    directory = manifest_path.parent
    history_steps = model.config.history_steps
    total_squared = torch.zeros(model.config.reduced_dim, dtype=torch.float64, device=device)
    total_count = 0
    per_repetition = {}
    model.eval()

    with torch.inference_mode():
        for repetition in repetitions:
            name = repetition_name(manifest, repetition)
            sequence = np.load(
                directory / manifest["records"][name]["files"]["remainder"]["path"]
            ).astype(np.float32, copy=False)
            squared = torch.zeros_like(total_squared)
            count = 0
            for start in range(history_steps, len(sequence) - 1, batch_size):
                indices = np.arange(start, min(start + batch_size, len(sequence) - 1))
                state = torch.as_tensor(sequence[indices], device=device)
                following = torch.as_tensor(sequence[indices + 1], device=device)
                history = torch.as_tensor(
                    np.stack(
                        [sequence[indices - offset]
                         for offset in range(1, history_steps + 1)],
                        axis=1,
                    ),
                    device=device,
                )
                velocity = model._frame_velocity(state, history)
                mean, _ = model.velocity_step_distribution(state, history, velocity)
                innovation = (following - state - mean).double()
                squared += innovation.square().sum(dim=0)
                count += len(indices)
            total_squared += squared
            total_count += count
            per_repetition[str(repetition)] = {
                "count": count,
                "physical_innovation_rms": torch.sqrt(squared / count).cpu().tolist(),
            }

    return total_squared / total_count, {
        "count": total_count,
        "per_repetition": per_repetition,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--repetitions", type=int, nargs="+", default=list(range(1, 13)))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--max-updates", type=int, default=5000)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_checkpoint = checkpoint_dir / "best.pt"
    device = torch.device(args.device)

    model, _ = load_model(args.parent.resolve(), device=device)
    if model.config.diffusion_type != "diagonal":
        raise ValueError("Frozen-drift pooled NLL requires constant diagonal diffusion")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    raw_diagonal = model.diffusion_model.raw_diagonal
    raw_diagonal.requires_grad_(True)

    pooled_energy, innovation_report = pooled_innovation_energy(
        model, args.manifest.resolve(), args.repetitions, args.batch_size, device
    )
    pooled_target = torch.sqrt(pooled_energy).to(dtype=raw_diagonal.dtype)
    initial_physical = model.diffusion_diagonal().detach().clone()

    optimizer = torch.optim.Adam([raw_diagonal], lr=args.learning_rate)
    history = []
    stable_updates = 0
    previous_loss = None
    previous_physical = initial_physical

    for update in range(1, args.max_updates + 1):
        physical = model.diffusion_diagonal()
        loss = torch.sum(torch.log(physical) + 0.5 * pooled_energy / physical.square())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            current_physical = model.diffusion_diagonal().detach().clone()
            current_loss = float(loss.detach())
            parameter_change = float(torch.max(
                torch.abs(current_physical - previous_physical)
                / previous_physical.abs().clamp_min(1e-12)
            ))
            loss_change = (
                math.inf if previous_loss is None
                else abs(current_loss - previous_loss) / max(abs(previous_loss), 1.0)
            )
            optimum_error = float(torch.max(
                torch.abs(current_physical - pooled_target)
                / pooled_target.abs().clamp_min(1e-12)
            ))

        if update == 1 or update % 50 == 0:
            history.append({
                "update": update,
                "loss": current_loss,
                "relative_loss_change": loss_change,
                "max_relative_parameter_change": parameter_change,
                "max_relative_error_to_pooled_optimum": optimum_error,
                "physical_diffusion": current_physical.cpu().tolist(),
            })
            print(
                f"update={update:4d} loss={current_loss:.9g} "
                f"parameter_change={parameter_change:.3g} "
                f"optimum_error={optimum_error:.3g}",
                flush=True,
            )

        if optimum_error < args.tolerance and loss_change < args.tolerance:
            stable_updates += 1
        else:
            stable_updates = 0
        previous_loss = current_loss
        previous_physical = current_physical
        if stable_updates >= args.patience:
            break

    final_physical = model.diffusion_diagonal().detach().clone()
    final_optimum_error = float(torch.max(
        torch.abs(final_physical - pooled_target)
        / pooled_target.abs().clamp_min(1e-12)
    ))
    converged = stable_updates >= args.patience and final_optimum_error < 1e-4

    checkpoint = load_checkpoint(args.parent.resolve(), "cpu")
    checkpoint["model_state"] = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    checkpoint.setdefault("training", {}).update({
        "frozen_drift_pooled_one_step_nll": True,
        "frozen_drift_parent": str(args.parent.resolve()),
        "frozen_drift_training_repetitions": args.repetitions,
        "frozen_drift_optimizer": "Adam",
        "frozen_drift_learning_rate": args.learning_rate,
        "frozen_drift_updates": update,
        "frozen_drift_converged": converged,
        "frozen_drift_pooled_target_physical": pooled_target.cpu().tolist(),
    })
    save_checkpoint(output_checkpoint, checkpoint)

    summary = {
        "parent": str(args.parent.resolve()),
        "manifest": str(args.manifest.resolve()),
        "training_repetitions": args.repetitions,
        "drift_frozen": True,
        "objective": "ordinary pooled one-step Gaussian NLL",
        "initial_physical_diffusion": initial_physical.cpu().tolist(),
        "closed_form_pooled_physical_diffusion": pooled_target.cpu().tolist(),
        "trained_physical_diffusion": final_physical.cpu().tolist(),
        "ratio_to_initial": (final_physical / initial_physical).cpu().tolist(),
        "updates": update,
        "converged": converged,
        "max_relative_error_to_pooled_optimum": final_optimum_error,
        "innovation_report": innovation_report,
        "history": history,
        "checkpoint": str(output_checkpoint.resolve()),
    }
    (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("initial", np.round(initial_physical.cpu().numpy(), 5), flush=True)
    print("pooled ", np.round(pooled_target.cpu().numpy(), 5), flush=True)
    print("trained", np.round(final_physical.cpu().numpy(), 5), flush=True)
    print(f"saved {output_checkpoint}", flush=True)

    if not args.skip_evaluation:
        from scripts.diagnostics.train_and_evaluate_phase3_controls import evaluate_arm_full

        evaluate_arm_full(
            output_checkpoint,
            args.manifest.resolve(),
            args.bank.resolve(),
            args.output,
            "pooled_nll",
            device,
        )


if __name__ == "__main__":
    main()
