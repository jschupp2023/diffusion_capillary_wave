"""Compare a Stage-A generated neural remainder to the training-median target remainder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.signal import welch

from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.neural_sde.experiments.staged_energy_study import (
    ARM_SPEC,
    STUDY_SPEC,
    Handoff,
    _names,
)
from modelling.neural_sde.train import load_model


REPO = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/full/g1_2p25x/checkpoint/best.pt"
DEFAULT_MANIFEST = REPO / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data/manifest.json"
DEFAULT_OUTPUT = REPO / "runs/diagnostics/stage_a_g1_diffusion_sweep/remainder_psd"
BANDS = ((500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))


def median_welch(values: list[np.ndarray], fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    spectra = []
    for value in values:
        frequency, psd = welch(value, fs=fs, nperseg=8192, noverlap=4096, axis=0)
        spectra.append(psd)
    stacked = np.stack(spectra)
    return frequency, np.median(stacked, axis=0), np.percentile(stacked, 10, axis=0), np.percentile(stacked, 90, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    study, arm = dict(STUDY_SPEC), dict(ARM_SPEC)
    operator = Handoff(study, arm)
    manifest = json.loads(args.manifest.read_text())
    validation_names = list(manifest["records"])[-2:]
    arrays = [
        np.load(args.manifest.parent / manifest["records"][name]["files"]["remainder"]["path"])
        for name in validation_names
    ]
    data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")
    start = int(study["evaluation_start"])
    length = int(study["evaluation_length"])
    paths = int(study["paths_per_repetition"])

    model, _ = load_model(args.checkpoint, args.device)
    history_steps = model.config.history_steps
    total = length + 2 * operator.edge
    initial = torch.tensor(np.stack([a[start] for a in arrays]), dtype=torch.float32, device=args.device)
    history = torch.tensor(
        np.stack([a[start - history_steps:start][::-1].copy() for a in arrays]),
        dtype=torch.float32,
        device=args.device,
    )
    with torch.inference_mode():
        rollout = model.rollout(
            initial,
            horizon=total - 1,
            num_trajectories=paths,
            history_states=history,
            seed=study["rollout_seed"],
        ).cpu().numpy()
    generated = rollout[:, :, operator.edge:-operator.edge].reshape(-1, length, 10)

    target_remainders, target_full = [], []
    for name in _names(data, "train"):
        record = manifest["records"][name]["files"]
        target_remainders.append(
            np.load(args.manifest.parent / record["remainder"]["path"])[start:start + length]
        )
        target_full.append(
            np.load(args.manifest.parent / record["full"]["path"])[start:start + length]
        )

    frequency, target_psd, target_p10, target_p90 = median_welch(target_remainders, operator.fs)
    _, generated_psd, _, _ = median_welch(list(generated), operator.fs)
    _, full_psd, _, _ = median_welch(target_full, operator.fs)

    rows = []
    for low, high in BANDS:
        use = (frequency >= low) & (frequency < high)
        for mode in range(10):
            target = np.maximum(target_psd[use, mode], 1e-30)
            prediction = np.maximum(generated_psd[use, mode], 1e-30)
            rows.append({
                "coordinate": f"G{mode + 1}",
                "low_hz": low,
                "high_hz": high,
                "power_ratio": float(prediction.sum() / target.sum()),
                "rmse_db": float(np.sqrt(np.mean((10 * np.log10(prediction / target)) ** 2))),
            })

    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "target": "pointwise training median of prepared half_long_dense neural remainder, repetitions 1-12",
        "generated": "median over paired validation-initialized neural rollouts before oscillator addition",
        "modal_bands": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        args.output / "spectra.npz",
        frequency_hz=frequency,
        target_remainder_median_psd=target_psd,
        target_remainder_p10_psd=target_p10,
        target_remainder_p90_psd=target_p90,
        generated_remainder_median_psd=generated_psd,
        target_full_median_psd=full_psd,
    )

    selected = (0, 4, 5, 6, 7, 8, 9)
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, layout="constrained")
    use = (frequency >= 300) & (frequency <= 3000)
    for axis, mode in zip(axes.flat, selected):
        axis.fill_between(
            frequency[use], target_p10[use, mode], target_p90[use, mode],
            color="0.82", alpha=0.6, label="Target remainder 10-90%" if mode == 0 else None,
        )
        axis.loglog(frequency[use], target_psd[use, mode], color="black", label="Target remainder median" if mode == 0 else None)
        axis.loglog(frequency[use], generated_psd[use, mode], color="#0072B2", label="Generated neural remainder" if mode == 0 else None)
        axis.set_title(f"G{mode + 1}")
        axis.grid(alpha=0.2, which="both")
    axes.flat[-1].axis("off")
    axes[0, 0].legend(fontsize=8)
    for axis in axes[-1]:
        axis.set_xlabel("Frequency [Hz]")
    for axis in axes[:, 0]:
        axis.set_ylabel("PSD [a.u.]")
    fig.suptitle("Stage A 2.25x G1 diffusion: generated versus target neural remainder")
    fig.savefig(args.output / "remainder_psd.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
