"""Test whether a dense hybrid variogram exposes the Stage-A PSD failures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.neural_sde.experiments.staged_energy_study import (
    ARM_SPEC,
    STUDY_SPEC,
    Handoff,
    _names,
    simulate_bank,
)
from modelling.neural_sde.train import load_model


REPO = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_BANK = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/oscillators"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/hybrid_variogram"
DEFAULT_CHECKPOINTS = [
    REPO / "runs/adaptive/neural_sde_0p08_staged_energy_v1/stage_a/checkpoint/best.pt",
    REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/full/g1_2p25x/checkpoint/best.pt",
]
SPARSE_LAGS = np.array([20, 50, 100, 200, 500])
VELOCITY_ACOV_MAX_LAG = 150


def variogram(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Exact time-averaged squared increments using FFT autocorrelations.

    Input shape is [paths, time, modes]; output is [paths, lag, modes] for
    lags 1..max_lag.
    """
    values = np.asarray(values, dtype=np.float64)
    paths, frames, modes = values.shape
    transform = np.fft.rfft(values, n=2 * frames, axis=1)
    autocorrelation = np.fft.irfft(transform * transform.conj(), n=2 * frames, axis=1).real
    square_prefix = np.concatenate(
        [np.zeros((paths, 1, modes)), np.cumsum(values * values, axis=1)], axis=1
    )
    result = np.empty((paths, max_lag, modes), dtype=np.float64)
    total_square = square_prefix[:, -1]
    for lag in range(1, max_lag + 1):
        left_square = square_prefix[:, frames - lag]
        right_square = total_square - square_prefix[:, lag]
        result[:, lag - 1] = (
            left_square + right_square - 2 * autocorrelation[:, lag]
        ) / (frames - lag)
    return np.maximum(result, 1e-30)


def velocity_autocovariance(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Unbiased autocovariance of first differences for each path and mode."""
    velocity = np.diff(np.asarray(values, dtype=np.float64), axis=1)
    velocity -= velocity.mean(axis=1, keepdims=True)
    paths, frames, modes = velocity.shape
    transform = np.fft.rfft(velocity, n=2 * frames, axis=1)
    correlation = np.fft.irfft(
        transform * transform.conj(), n=2 * frames, axis=1
    ).real
    normalizer = np.arange(frames, frames - max_lag, -1, dtype=np.float64)
    return correlation[:, :max_lag] / normalizer[None, :, None]


def rollout_hybrid(
    checkpoint: Path,
    arrays: list[np.ndarray],
    operator: Handoff,
    bank_dir: Path,
    length: int,
    paths: int,
    start: int,
    device: str,
) -> np.ndarray:
    model, _ = load_model(checkpoint, device)
    history_steps = model.config.history_steps
    total = length + 2 * operator.edge
    initial = torch.tensor(np.stack([a[start] for a in arrays]), dtype=torch.float32, device=device)
    history = torch.tensor(
        np.stack([a[start - history_steps:start][::-1].copy() for a in arrays]),
        dtype=torch.float32,
        device=device,
    )
    with torch.inference_mode():
        neural = model.rollout(
            initial,
            horizon=total - 1,
            num_trajectories=paths,
            history_states=history,
            seed=operator.study["rollout_seed"],
        ).cpu().numpy()[:, :, operator.edge:-operator.edge]
    bank = simulate_bank(
        operator,
        bank_dir,
        len(arrays) * paths,
        length,
        operator.study["oscillator_seed"],
    ).reshape(len(arrays), paths, length, 10)
    return (neural + bank).reshape(-1, length, 10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoints", type=Path, nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--labels", nargs="+", default=["stage_a", "g1_2p25x"])
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--paths", type=int, default=2)
    parser.add_argument("--max-lag", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if len(args.checkpoints) != len(args.labels):
        raise ValueError("--checkpoints and --labels must have equal length")
    args.output.mkdir(parents=True, exist_ok=True)

    study = dict(STUDY_SPEC)
    study["evaluation_length"] = args.length
    study["paths_per_repetition"] = args.paths
    arm = dict(ARM_SPEC)
    operator = Handoff(study, arm)
    manifest = json.loads(args.manifest.read_text())
    validation_names = list(manifest["records"])[-2:]
    validation_remainders = [
        np.load(args.manifest.parent / manifest["records"][name]["files"]["remainder"]["path"])
        for name in validation_names
    ]

    data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")
    start = int(study["evaluation_start"])
    training_full = []
    for name in _names(data, "train"):
        record = manifest["records"][name]["files"]["full"]["path"]
        training_full.append(np.load(args.manifest.parent / record)[start:start + args.length])
    training_full = np.stack(training_full)
    reference_curves = variogram(training_full, args.max_lag)
    reference_median = np.median(reference_curves, axis=0)
    reference_p10 = np.percentile(reference_curves, 10, axis=0)
    reference_p90 = np.percentile(reference_curves, 90, axis=0)
    reference_velocity_curves = velocity_autocovariance(
        training_full, VELOCITY_ACOV_MAX_LAG
    )
    reference_velocity_median = np.median(reference_velocity_curves, axis=0)
    reference_velocity_p10 = np.percentile(reference_velocity_curves, 10, axis=0)
    reference_velocity_p90 = np.percentile(reference_velocity_curves, 90, axis=0)

    lags = np.arange(1, args.max_lag + 1)
    sparse_indices = SPARSE_LAGS - 1
    results, generated_curves, generated_velocity_curves = {}, {}, {}
    for label, checkpoint in zip(args.labels, args.checkpoints):
        hybrid = rollout_hybrid(
            checkpoint.resolve(), validation_remainders, operator, args.bank.resolve(),
            args.length, args.paths, start, args.device,
        )
        curves = variogram(hybrid, args.max_lag)
        generated = np.median(curves, axis=0)
        generated_curves[label] = generated
        velocity_curves = velocity_autocovariance(hybrid, VELOCITY_ACOV_MAX_LAG)
        generated_velocity = np.median(velocity_curves, axis=0)
        generated_velocity_curves[label] = generated_velocity
        error_db = 10 * np.log10(generated / reference_median)
        normalized_reference = reference_median / reference_median[-1:]
        normalized_generated = generated / generated[-1:]
        shape_error_db = 10 * np.log10(normalized_generated / normalized_reference)
        reference_velocity_shape = (
            reference_velocity_median / reference_velocity_median[0]
        )
        generated_velocity_shape = generated_velocity / generated_velocity[0]
        results[label] = {
            "checkpoint": str(checkpoint.resolve()),
            "dense_rmse_db_by_mode": np.sqrt(np.mean(error_db * error_db, axis=0)).tolist(),
            "sparse_rmse_db_by_mode": np.sqrt(
                np.mean(error_db[sparse_indices] * error_db[sparse_indices], axis=0)
            ).tolist(),
            "dense_shape_rmse_db_by_mode": np.sqrt(
                np.mean(shape_error_db * shape_error_db, axis=0)
            ).tolist(),
            "ratio_at_sparse_lags": {
                str(lag): (generated[lag - 1] / reference_median[lag - 1]).tolist()
                for lag in SPARSE_LAGS
            },
            "velocity_variance_ratio_by_mode": (
                generated_velocity[0] / reference_velocity_median[0]
            ).tolist(),
            "velocity_acf_shape_rmse_by_mode": np.sqrt(
                np.mean(
                    (generated_velocity_shape - reference_velocity_shape) ** 2,
                    axis=0,
                )
            ).tolist(),
            "velocity_acov_scaled_rmse_by_mode": np.sqrt(
                np.mean(
                    (
                        (generated_velocity - reference_velocity_median)
                        / reference_velocity_median[0]
                    )
                    ** 2,
                    axis=0,
                )
            ).tolist(),
        }

    payload = {
        "definition": "D_i(H) = mean_t (z_i(t+H)-z_i(t))^2 on the complete unfiltered hybrid",
        "reference": "pointwise median curve over training repetitions 1-12",
        "generated": "pointwise median curve over paired validation-initialized hybrid rollouts",
        "lags": [1, args.max_lag],
        "sparse_lags": SPARSE_LAGS.tolist(),
        "results": results,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    np.savez_compressed(
        args.output / "curves.npz",
        lag_frames=lags,
        reference_median=reference_median,
        reference_p10=reference_p10,
        reference_p90=reference_p90,
        reference_velocity_median=reference_velocity_median,
        reference_velocity_p10=reference_velocity_p10,
        reference_velocity_p90=reference_velocity_p90,
        **generated_curves,
        **{f"{key}_velocity": value for key, value in generated_velocity_curves.items()},
    )

    selected = (0, 4, 5, 6, 7, 8, 9)
    colors = {"stage_a": "#009E73", "g1_2p25x": "#D55E00"}
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, layout="constrained")
    for axis, mode in zip(axes.flat, selected):
        axis.fill_between(lags, reference_p10[:, mode], reference_p90[:, mode], color="0.82", alpha=0.6)
        axis.plot(lags, reference_median[:, mode], color="black", label="Training median" if mode == 0 else None)
        for label, generated in generated_curves.items():
            axis.plot(lags, generated[:, mode], color=colors.get(label), label=label if mode == 0 else None)
        axis.set_title(f"G{mode + 1}")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Lag [frames]")
    for axis in axes[:, 0]:
        axis.set_ylabel("Squared-increment variance")
    fig.suptitle("Dense time-domain variogram of the complete hybrid")
    fig.savefig(args.output / "variogram.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, sharey=True, layout="constrained")
    for axis, mode in zip(axes.flat, selected):
        for label, generated in generated_curves.items():
            ratio_db = 10 * np.log10(generated[:, mode] / reference_median[:, mode])
            axis.plot(lags, ratio_db, color=colors.get(label), label=label if mode == 0 else None)
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(f"G{mode + 1}")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Lag [frames]")
    for axis in axes[:, 0]:
        axis.set_ylabel("Generated / target [dB]")
    fig.suptitle("Dense hybrid variogram error")
    fig.savefig(args.output / "variogram_error_db.png", dpi=180)
    plt.close(fig)

    velocity_lags = np.arange(VELOCITY_ACOV_MAX_LAG)
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, layout="constrained")
    for axis, mode in zip(axes.flat, selected):
        target_scale = reference_velocity_median[0, mode]
        axis.fill_between(
            velocity_lags,
            reference_velocity_p10[:, mode] / target_scale,
            reference_velocity_p90[:, mode] / target_scale,
            color="0.82",
            alpha=0.6,
        )
        axis.plot(
            velocity_lags,
            reference_velocity_median[:, mode] / target_scale,
            color="black",
            label="Training median" if mode == 0 else None,
        )
        for label, generated in generated_velocity_curves.items():
            axis.plot(
                velocity_lags,
                generated[:, mode] / generated[0, mode],
                color=colors.get(label),
                label=label if mode == 0 else None,
            )
        axis.axhline(0, color="0.5", linewidth=0.8)
        axis.set_title(f"G{mode + 1}")
        axis.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Velocity lag [frames]")
    for axis in axes[:, 0]:
        axis.set_ylabel("Normalized autocovariance")
    fig.suptitle("Direct time-domain velocity autocovariance")
    fig.savefig(args.output / "velocity_acf_direct.png", dpi=180)
    plt.close(fig)

    print("label      " + " ".join(f"G{i} dense/sparse" for i in (1, 5, 6, 7, 8, 9, 10)))
    for label, result in results.items():
        print(label, " ".join(
            f"{result['dense_rmse_db_by_mode'][mode-1]:.2f}/{result['sparse_rmse_db_by_mode'][mode-1]:.2f}"
            for mode in (1, 5, 6, 7, 8, 9, 10)
        ))
    print("velocity: variance ratio / ACF-shape RMSE")
    for label, result in results.items():
        print(label, " ".join(
            f"G{mode} {result['velocity_variance_ratio_by_mode'][mode-1]:.2f}/"
            f"{result['velocity_acf_shape_rmse_by_mode'][mode-1]:.3f}"
            for mode in (1, 5, 6, 7, 8, 9, 10)
        ))


if __name__ == "__main__":
    main()
