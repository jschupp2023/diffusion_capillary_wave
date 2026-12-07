"""Robust closed-form calibration of constant diagonal Neural-SDE diffusion.

For each training repetition and coordinate, compute the RMS one-step velocity
innovation under the frozen learned drift.  Set the physical constant diffusion
to the repetition median.  The same rule is applied to every coordinate.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.neural_sde.train import load_model


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO / "runs/adaptive/neural_sde_0p08_universal_acf_study_v1/arm2_acf_multistep_joint/checkpoint/best.pt"
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/arm2_repetition_median_diffusion/checkpoint/best.pt"


def inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    model, _ = load_model(args.checkpoint.resolve(), args.device)
    if model.config.diffusion_type != "diagonal":
        raise ValueError("This calibration requires constant diagonal diffusion")
    model.eval()
    manifest = json.loads(args.manifest.read_text())
    directory = args.manifest.parent
    history_steps = model.config.history_steps
    estimates = []

    with torch.inference_mode():
        for repetition in range(1, 13):
            name = repetition_name(manifest, repetition)
            sequence = np.load(
                directory / manifest["records"][name]["files"]["remainder"]["path"]
            ).astype(np.float32, copy=False)
            squared = torch.zeros(
                model.config.reduced_dim, dtype=torch.float64, device=args.device
            )
            count = 0
            for start in range(history_steps, len(sequence) - 1, args.batch_size):
                indices = np.arange(start, min(start + args.batch_size, len(sequence) - 1))
                state = torch.as_tensor(sequence[indices], device=args.device)
                following = torch.as_tensor(sequence[indices + 1], device=args.device)
                history = torch.as_tensor(
                    np.stack(
                        [sequence[indices - offset] for offset in range(1, history_steps + 1)],
                        axis=1,
                    ),
                    device=args.device,
                )
                velocity = model._frame_velocity(state, history)
                mean, _ = model.velocity_step_distribution(state, history, velocity)
                innovation = (following - state - mean).double()
                squared += innovation.square().sum(dim=0)
                count += len(indices)
            estimates.append(torch.sqrt(squared / count).cpu())

    estimates_tensor = torch.stack(estimates)
    # torch.median chooses the lower middle sample for an even population;
    # quantile(0.5) gives the conventional midpoint median used by NumPy and
    # by the repetition-median evaluation elsewhere in this study.
    target_physical = torch.quantile(estimates_tensor, 0.5, dim=0)
    current_physical = model.diffusion_diagonal().detach().cpu()
    normalized_target = target_physical / model.target_std.detach().cpu()
    raw_target = inverse_softplus((normalized_target - 1e-6).clamp_min(1e-12))

    checkpoint = load_checkpoint(args.checkpoint.resolve(), "cpu")
    checkpoint["model_state"]["diffusion_model.raw_diagonal"] = raw_target
    checkpoint.setdefault("training", {}).update({
        "repetition_median_diffusion_calibration": True,
        "repetition_median_diffusion_parent": str(args.checkpoint.resolve()),
        "repetition_median_diffusion_repetitions": list(range(1, 13)),
        "repetition_median_diffusion_rule": (
            "coordinate-wise median across training repetitions of RMS one-step "
            "conditional velocity innovations under frozen drift"
        ),
        "repetition_median_diffusion_physical": target_physical.tolist(),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.output, checkpoint)
    summary = {
        "parent": str(args.checkpoint.resolve()),
        "manifest": str(args.manifest.resolve()),
        "training_repetitions": list(range(1, 13)),
        "per_repetition_physical_diffusion_mle": estimates_tensor.tolist(),
        "current_physical_diffusion": current_physical.tolist(),
        "calibrated_physical_diffusion": target_physical.tolist(),
        "calibration_ratio": (target_physical / current_physical).tolist(),
        "universal_rule": True,
        "mode_specific_weights_or_masks": False,
    }
    (args.output.parent.parent / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("current   ", np.round(current_physical.numpy(), 4), flush=True)
    print("calibrated", np.round(target_physical.numpy(), 4), flush=True)
    print("ratio     ", np.round((target_physical / current_physical).numpy(), 4), flush=True)
    print(f"saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
