"""Fine-tune Stage A with time-domain velocity variance and ACF moments.

This is a compact diagnostic experiment.  It optimizes the exact neural
remainder target and leaves the oscillator bank unchanged.  Checkpoint
selection uses a fixed training-moment population and rejects candidates whose
fixed validation one-step NLL degrades by more than the configured tolerance.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from modelling.acdm.conditional_edm.checkpoint import (
    load_checkpoint,
    save_checkpoint,
)
from modelling.acdm.conditional_edm.data import checkpoint_data
from modelling.neural_sde.losses import EulerMaruyamaNLL
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from modelling.neural_sde.train import (
    _retained_multistep_batches,
    set_trainable_components,
)


REPO = Path(__file__).resolve().parents[2]
DEFAULT_PARENT = REPO / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt"
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/stage_a_velocity_acf_finetune/checkpoint"


def repetition_name(manifest: dict, repetition: int) -> str:
    return next(
        name for name in manifest["records"]
        if re.search(r"(?:_rep|^rep)" + str(repetition) + r"$", name)
    )


def load_sequences(manifest_path: Path, repetitions: range) -> list[np.ndarray]:
    manifest = json.loads(manifest_path.read_text())
    return [
        np.load(
            manifest_path.parent
            / manifest["records"][repetition_name(manifest, repetition)]["files"]["remainder"]["path"]
        ).astype(np.float32, copy=False)
        for repetition in repetitions
    ]


def target_velocity_moments(
    sequences: list[np.ndarray], max_lag: int
) -> tuple[np.ndarray, np.ndarray]:
    variances, correlations = [], []
    for sequence in sequences:
        velocity = np.diff(sequence.astype(np.float64), axis=0)
        velocity -= velocity.mean(axis=0, keepdims=True)
        variance = np.mean(velocity * velocity, axis=0)
        correlation = [
            np.mean(velocity[:-lag] * velocity[lag:], axis=0) / variance
            for lag in range(1, max_lag + 1)
        ]
        variances.append(variance)
        correlations.append(np.stack(correlation))
    return np.median(variances, axis=0), np.median(correlations, axis=0)


def sample_starts(
    sequences: list[np.ndarray], count: int, history_steps: int,
    horizon: int, rng: np.random.Generator, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    states, histories = [], []
    for _ in range(count):
        sequence = sequences[int(rng.integers(len(sequences)))]
        index = int(rng.integers(history_steps, len(sequence) - horizon - 1))
        states.append(sequence[index])
        histories.append(sequence[index - history_steps:index][::-1].copy())
    return (
        torch.as_tensor(np.stack(states), device=device),
        torch.as_tensor(np.stack(histories), device=device),
    )


def differentiable_velocity_rollout(
    model: NeuralSDE, initial: torch.Tensor, history: torch.Tensor,
    horizon: int, noise: torch.Tensor | None = None,
) -> torch.Tensor:
    state = initial
    history_state = history
    velocity = model._frame_velocity(state, history_state)
    cache = model.new_tcn_cache()
    generated = []
    for step in range(horizon):
        mean, factor = model.velocity_base_step_distribution(
            state, history_state, velocity,
            **({"tcn_cache": cache} if cache is not None else {}),
        )
        draw = noise[step] if noise is not None else torch.randn_like(state)
        stochastic = (
            torch.matmul(draw, factor.T)
            if factor.ndim == 2
            else torch.matmul(factor, draw.unsqueeze(-1)).squeeze(-1)
        )
        velocity = mean + stochastic
        following = state + model.config.lag_steps * velocity
        history_state = torch.cat(
            (state.unsqueeze(-2), history_state[..., :-1, :]), dim=-2
        )
        state = following
        generated.append(velocity)
    return torch.stack(generated, dim=1)


def velocity_moments(
    velocity: torch.Tensor, max_lag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    centered = velocity - velocity.mean(dim=(0, 1), keepdim=True)
    variance = torch.mean(centered.square(), dim=(0, 1))
    correlations = torch.stack([
        torch.mean(centered[:, :-lag] * centered[:, lag:], dim=(0, 1))
        / variance.clamp_min(1e-12)
        for lag in range(1, max_lag + 1)
    ])
    return variance, correlations


def moment_losses(
    velocity: torch.Tensor, target_variance: torch.Tensor,
    target_acf: torch.Tensor, max_lag: int,
    variance_modes: tuple[int, ...], acf_modes: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    variance, acf = velocity_moments(velocity, max_lag)
    variance_indices = [mode - 1 for mode in variance_modes]
    acf_indices = [mode - 1 for mode in acf_modes]
    variance_loss = torch.log(
        variance[variance_indices].clamp_min(1e-12)
        / target_variance[variance_indices].clamp_min(1e-12)
    ).square().mean()
    acf_loss = (
        acf[:, acf_indices] - target_acf[:, acf_indices]
    ).square().mean()
    return variance_loss, acf_loss


def fixed_validation_nll(
    model: NeuralSDE, batches: list[dict[str, torch.Tensor]],
    loss_function: EulerMaruyamaNLL, device: torch.device,
) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in batches:
            current = batch["current_state"].to(device)
            following = batch["next_state"].to(device)
            history = batch["history_states"].to(device)
            size = len(current)
            total += float(loss_function(
                model, current, following, history_states=history
            )) * size
            count += size
    model.train()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--max-lag", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--variance-weight", type=float, default=1.0)
    parser.add_argument("--acf-weight", type=float, default=1.0)
    parser.add_argument(
        "--variance-modes", type=int, nargs="+", default=list(range(1, 11))
    )
    parser.add_argument(
        "--acf-modes", type=int, nargs="+", default=[5, 6, 7, 8, 9]
    )
    parser.add_argument("--separate-gradient-routing", action="store_true")
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--nll-tolerance-percent", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.max_lag >= args.horizon:
        raise ValueError("--max-lag must be smaller than --horizon")
    if any(mode < 1 or mode > 10 for mode in args.variance_modes + args.acf_modes):
        raise ValueError("moment mode indices must lie in 1..10")

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(4208)
    rng = np.random.default_rng(4208)

    checkpoint = load_checkpoint(args.parent.resolve(), "cpu")
    data = checkpoint_data(checkpoint)
    config = SDEConfig.from_dict(checkpoint["model_config"])
    model = NeuralSDE(config)
    model.load_state_dict(checkpoint["model_state"])
    model.tcn_rollout_cache = True
    model.to(device)
    trainable = set_trainable_components(model, "joint")
    drift_parameters = [
        parameter for parameter in model.drift_model.parameters()
        if parameter.requires_grad
    ]
    diffusion_parameters = [
        parameter for parameter in model.diffusion_model.parameters()
        if parameter.requires_grad
    ]

    training_sequences = load_sequences(args.manifest.resolve(), range(1, 13))
    target_variance_np, target_acf_np = target_velocity_moments(
        training_sequences, args.max_lag
    )
    target_variance = torch.as_tensor(
        target_variance_np, dtype=torch.float32, device=device
    )
    target_acf = torch.as_tensor(target_acf_np, dtype=torch.float32, device=device)

    fixed_rng = np.random.default_rng(777)
    eval_initial, eval_history = sample_starts(
        training_sequences, 256, config.history_steps, args.horizon,
        fixed_rng, device,
    )
    eval_generator = torch.Generator(device=device).manual_seed(777)
    eval_noise = torch.randn(
        args.horizon, len(eval_initial), config.reduced_dim,
        dtype=eval_initial.dtype, device=device, generator=eval_generator,
    )

    validation_batches = []
    for batch in _retained_multistep_batches(
        data, model, "validation", batch_size=256, horizons=(1,), seed=0
    ):
        validation_batches.append(batch)
        if len(validation_batches) == 8:
            break
    nll_function = EulerMaruyamaNLL()

    def evaluate() -> tuple[float, float, float]:
        model.eval()
        with torch.no_grad():
            velocity = differentiable_velocity_rollout(
                model, eval_initial, eval_history, args.horizon, eval_noise
            )
            variance_loss, acf_loss = moment_losses(
                velocity, target_variance, target_acf, args.max_lag,
                tuple(args.variance_modes), tuple(args.acf_modes),
            )
        model.train()
        return float(variance_loss), float(acf_loss), fixed_validation_nll(
            model, validation_batches, nll_function, device
        )

    initial_variance, initial_acf, initial_nll = evaluate()
    variance_scale = max(initial_variance, 1e-8)
    acf_scale = max(initial_acf, 1e-8)
    best_score = args.variance_weight + args.acf_weight
    best_step = 0
    best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history_records = [{
        "step": 0, "variance_loss": initial_variance, "acf_loss": initial_acf,
        "normalized_score": best_score, "validation_nll": initial_nll,
        "nll_degradation_percent": 0.0, "accepted_best": True,
    }]
    print(
        f"step 000: variance={initial_variance:.6g} acf={initial_acf:.6g} "
        f"score={best_score:.4f} val_nll={initial_nll:.5f}", flush=True
    )

    optimizer = torch.optim.Adam(trainable, lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.updates, eta_min=args.learning_rate * 0.1
    )
    for step in range(1, args.updates + 1):
        initial, history = sample_starts(
            training_sequences, args.batch_size, config.history_steps,
            args.horizon, rng, device,
        )
        model.train()
        velocity = differentiable_velocity_rollout(
            model, initial, history, args.horizon
        )
        variance_loss, acf_loss = moment_losses(
            velocity, target_variance, target_acf, args.max_lag,
            tuple(args.variance_modes), tuple(args.acf_modes),
        )
        loss = (
            args.variance_weight * variance_loss / variance_scale
            + args.acf_weight * acf_loss / acf_scale
        )
        optimizer.zero_grad()
        if args.separate_gradient_routing:
            variance_objective = (
                args.variance_weight * variance_loss / variance_scale
            )
            acf_objective = args.acf_weight * acf_loss / acf_scale
            variance_gradients = torch.autograd.grad(
                variance_objective, diffusion_parameters,
                retain_graph=bool(args.acf_weight), allow_unused=True,
            ) if args.variance_weight else [None] * len(diffusion_parameters)
            acf_gradients = torch.autograd.grad(
                acf_objective, drift_parameters, allow_unused=True,
            ) if args.acf_weight else [None] * len(drift_parameters)
            for parameter, gradient in zip(diffusion_parameters, variance_gradients):
                parameter.grad = gradient
            for parameter, gradient in zip(drift_parameters, acf_gradients):
                parameter.grad = gradient
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if step % args.eval_every == 0 or step == args.updates:
            eval_variance, eval_acf, eval_nll = evaluate()
            score = (
                args.variance_weight * eval_variance / variance_scale
                + args.acf_weight * eval_acf / acf_scale
            )
            degradation = 100.0 * (eval_nll - initial_nll) / abs(initial_nll)
            accepted = degradation <= args.nll_tolerance_percent and score < best_score
            if accepted:
                best_score = score
                best_step = step
                best_weights = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            record = {
                "step": step,
                "train_normalized_score": float(loss.detach()),
                "variance_loss": eval_variance,
                "acf_loss": eval_acf,
                "normalized_score": score,
                "validation_nll": eval_nll,
                "nll_degradation_percent": degradation,
                "accepted_best": accepted,
            }
            history_records.append(record)
            print(
                f"step {step:03d}: variance={eval_variance:.6g} "
                f"acf={eval_acf:.6g} score={score:.4f} "
                f"val_nll={eval_nll:.5f} ({degradation:+.2f}%)"
                f"{' [BEST]' if accepted else ''}", flush=True
            )

    payload = dict(checkpoint)
    payload["model_state"] = best_weights
    payload["epoch"] = int(checkpoint.get("epoch", 0))
    payload["training"] = dict(checkpoint.get("training", {}))
    payload["training"].update({
        "velocity_acf_finetune": True,
        "velocity_acf_parent": str(args.parent.resolve()),
        "velocity_acf_best_step": best_step,
        "velocity_acf_best_score": best_score,
        "velocity_acf_initial_validation_nll": initial_nll,
        "velocity_acf_horizon": args.horizon,
        "velocity_acf_max_lag": args.max_lag,
        "velocity_variance_modes": list(args.variance_modes),
        "velocity_acf_modes": list(args.acf_modes),
        "velocity_moment_separate_gradient_routing": args.separate_gradient_routing,
    })
    save_checkpoint(args.output / "best.pt", payload)
    (args.output.parent / "history.json").write_text(json.dumps({
        "parent": str(args.parent.resolve()),
        "manifest": str(args.manifest.resolve()),
        "best_step": best_step,
        "best_normalized_score": best_score,
        "target_velocity_variance": target_variance_np.tolist(),
        "target_normalized_velocity_acf": target_acf_np.tolist(),
        "configuration": vars(args) | {
            "parent": str(args.parent.resolve()),
            "manifest": str(args.manifest.resolve()),
            "output": str(args.output.resolve()),
        },
        "records": history_records,
    }, indent=2) + "\n")
    print(f"saved best step {best_step} to {args.output / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
