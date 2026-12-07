"""Paired diagnostic sweep of the Stage-A G1 diagonal diffusion amplitude."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from modelling.acdm.conditional_edm.checkpoint import load_checkpoint, save_checkpoint
from modelling.neural_sde.experiments.staged_energy_study import (
    ARM_SPEC,
    STUDY_SPEC,
    Handoff,
    evaluate_checkpoint,
)


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt"
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_BANK = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep"


def inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    return value + torch.log(-torch.expm1(-value))


def scaled_checkpoint(source: Path, destination: Path, scale: float) -> Path:
    checkpoint = load_checkpoint(source, "cpu")
    state = checkpoint["model_state"]
    key = "diffusion_model.raw_diagonal"
    raw = state[key].clone()
    original = torch.nn.functional.softplus(raw[0]) + 1e-6
    requested = original * scale
    raw[0] = inverse_softplus(requested - 1e-6)
    state[key] = raw
    checkpoint["model_state"] = state
    checkpoint.setdefault("training", {})["diagnostic_g1_diffusion_scale"] = scale
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(destination, checkpoint)
    return destination


def g1_metrics(summary: dict) -> dict:
    training_median = summary["variants"]["unfiltered"]["training_median"]
    rows = [row for row in training_median["modal"] if row["coordinate"] == "G1"]
    return {
        "bands": {
            f"{row['low_hz']}_{row['high_hz']}": {
                "power_ratio": row["power_ratio"],
                "rmse_db": row["rmse_db"],
            }
            for row in rows
        },
        "mean_modal_rmse_db": training_median["mean_modal_rmse_db"],
        "center": training_median["global_psd"]["center"],
        "spatial_mean": training_median["global_psd"]["spatial_mean"],
        "energy_ratio": training_median["capillary_energy_ratio_to_training_median"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.25, 1.5, 1.75, 2.0])
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--paths", type=int, default=2)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    study = dict(STUDY_SPEC)
    study["evaluation_length"] = args.length
    study["paths_per_repetition"] = args.paths
    arm = dict(ARM_SPEC)
    operator = Handoff(study, arm)

    results = {}
    for scale in args.scales:
        label = f"g1_{scale:.2f}x".replace(".", "p")
        checkpoint = scaled_checkpoint(
            args.checkpoint.resolve(), output / label / "checkpoint" / "best.pt", scale
        )
        summary = evaluate_checkpoint(
            study,
            arm,
            output / label / "evaluation",
            operator,
            args.manifest.resolve(),
            args.bank.resolve(),
            checkpoint,
        )
        results[label] = {"scale": scale, **g1_metrics(summary)}

    (output / "summary.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()),
        "paired_rollout_seed": study["rollout_seed"],
        "paired_oscillator_seed": study["oscillator_seed"],
        "evaluation_length": args.length,
        "paths_per_repetition": args.paths,
        "results": results,
    }, indent=2) + "\n")

    print("\nG1 diffusion sweep against training-median PSD")
    print("scale  0.5-1k P  1-1.5k P  1.5-2k P  2-5k P  modal RMSE")
    for result in results.values():
        bands = result["bands"]
        print(
            f"{result['scale']:4.2f}  "
            f"{bands['500_1000']['power_ratio']:9.3f}  "
            f"{bands['1000_1500']['power_ratio']:9.3f}  "
            f"{bands['1500_2000']['power_ratio']:8.3f}  "
            f"{bands['2000_5000']['power_ratio']:6.3f}  "
            f"{result['mean_modal_rmse_db']:10.3f}"
        )


if __name__ == "__main__":
    main()
