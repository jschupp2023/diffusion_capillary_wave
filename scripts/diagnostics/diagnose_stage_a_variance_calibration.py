"""Resolve what the existing diffusion-variance calibration sees per mode and lag."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from modelling.neural_sde.train import load_model


REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/variance_objective"
DEFAULT_CHECKPOINTS = [
    REPO / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt",
    REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/full/g1_2p00x/checkpoint/best.pt",
    REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/full/g1_2p25x/checkpoint/best.pt",
]
HORIZONS = (20, 50, 100, 200, 500)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--labels", nargs="+", default=["stage_a", "g1_2p00x", "g1_2p25x"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(args.checkpoints) != len(args.labels):
        raise ValueError("--checkpoints and --labels must have equal length")

    manifest = json.loads(args.manifest.read_text())
    directory = args.manifest.parent
    sequences = []
    for repetition in range(1, 13):
        name = next(
            key for key in manifest["records"]
            if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", key)
        )
        sequences.append(torch.tensor(
            np.load(directory / manifest["records"][name]["files"]["remainder"]["path"]),
            dtype=torch.float32,
        ))

    device = torch.device(args.device)
    targets = {
        horizon: torch.cat([s[horizon:] - s[:-horizon] for s in sequences], dim=0)
        .var(dim=0).to(device)
        for horizon in HORIZONS
    }
    stationary = torch.cat(sequences, dim=0).var(dim=0).to(device)

    # Reproduce the fixed evaluation population and noise in the calibration.
    rng = np.random.default_rng(42)
    first_model, _ = load_model(args.checkpoints[0], device=args.device)
    history_steps = first_model.config.history_steps
    starts, histories = [], []
    for _ in range(256):
        sequence = sequences[int(rng.integers(len(sequences)))]
        index = int(rng.integers(history_steps, len(sequence) - max(HORIZONS) - 1))
        starts.append(sequence[index])
        histories.append(sequence[index - history_steps:index].flip(0))
    initial = torch.stack(starts).unsqueeze(1).to(device)
    initial_history = torch.stack(histories).unsqueeze(1).to(device)
    generator = torch.Generator(device=device).manual_seed(777)
    fixed_noise = torch.randn(
        (max(HORIZONS),) + initial.shape,
        device=device,
        dtype=initial.dtype,
        generator=generator,
    )

    results = {}
    for label, checkpoint in zip(args.labels, args.checkpoints):
        model, _ = load_model(checkpoint, device=args.device)
        model.eval()
        state = initial.clone()
        history = initial_history.clone()
        velocity = model._frame_velocity(state, history)
        cache = model.new_tcn_cache()
        ratios, losses = {}, {}
        with torch.no_grad():
            for step in range(1, max(HORIZONS) + 1):
                base_mean, noise_factor = model.velocity_base_step_distribution(
                    state, history, velocity, tcn_cache=cache
                )
                velocity = base_mean + torch.matmul(fixed_noise[step - 1], noise_factor.T)
                state = state + velocity
                history = torch.cat((state.unsqueeze(-2), history[..., :-1, :]), dim=-2)
                if step in HORIZONS:
                    generated = (state - initial).squeeze(1).var(dim=0)
                    ratio = generated / targets[step]
                    ratios[str(step)] = ratio.cpu().tolist()
                    losses[str(step)] = torch.log(ratio).square().cpu().tolist()

            endpoint_ratio = state.squeeze(1).var(dim=0) / stationary
            horizon_loss = float(np.mean([np.mean(value) for value in losses.values()]))
            stationary_loss = float(torch.log(endpoint_ratio[6:]).square().mean())
            objective = horizon_loss + 0.5 * stationary_loss

        results[label] = {
            "checkpoint": str(checkpoint.resolve()),
            "physical_diffusion_diagonal": model.diffusion_diagonal().detach().cpu().tolist(),
            "displacement_variance_ratio": ratios,
            "displacement_log_squared_error": losses,
            "endpoint_variance_ratio_to_stationary_target": endpoint_ratio.cpu().tolist(),
            "horizon_loss": horizon_loss,
            "stationary_g7_g10_loss": stationary_loss,
            "implemented_objective": objective,
            "g1_horizon_loss": float(np.mean([value[0] for value in losses.values()])),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {
        "horizons": list(HORIZONS),
        "dt_seconds": first_model.config.dt,
        "fixed_start_windows": 256,
        "fixed_noise_seed": 777,
        "stationary_penalty_coordinates": ["G7", "G8", "G9", "G10"],
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("label       objective  horizon  stat7-10  G1-loss  G1 ratios H20/H50/H100/H200/H500")
    for label, result in results.items():
        g1 = [result["displacement_variance_ratio"][str(h)][0] for h in HORIZONS]
        print(
            f"{label:<11} {result['implemented_objective']:9.4f} "
            f"{result['horizon_loss']:8.4f} {result['stationary_g7_g10_loss']:9.4f} "
            f"{result['g1_horizon_loss']:8.4f} " + " ".join(f"{value:6.3f}" for value in g1)
        )


if __name__ == "__main__":
    main()
