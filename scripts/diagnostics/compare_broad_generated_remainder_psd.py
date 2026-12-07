#!/usr/bin/env python3
"""Compare a handoff-arm Neural-SDE remainder rollout with its data target."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.neural_sde.experiments.hybrid_handoff_study import Handoff
from modelling.neural_sde.train import load_model


BANDS = ((50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def score(frequency: np.ndarray, reference: np.ndarray, generated: np.ndarray) -> dict:
    rows = []
    for low, high in BANDS:
        use = (frequency >= low) & (frequency < high)
        for coordinate in range(10):
            target = np.maximum(reference[use, coordinate], 1e-30)
            model = np.maximum(generated[use, coordinate], 1e-30)
            rows.append(
                {
                    "low_hz": low,
                    "high_hz": high,
                    "coordinate": f"G{coordinate + 1}",
                    "power_ratio": float(model.sum() / target.sum()),
                    "rmse_db": float(np.sqrt(np.mean((10 * np.log10(model / target)) ** 2))),
                }
            )
    return {
        "modal": rows,
        "mean_modal_rmse_db": float(np.mean([row["rmse_db"] for row in rows])),
        "median_modal_band_power_ratio": float(np.median([row["power_ratio"] for row in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study",
        type=Path,
        default=PROJECT_ROOT / "modelling/neural_sde/experiments/0p08_hybrid_handoff_study.json",
    )
    parser.add_argument("--arm", choices=("broad", "half_width", "gradual"), default="broad")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    study = load_json(args.study.resolve())
    root = Path(study["output_root"]).resolve()
    arm = next(item for item in study["arms"] if item["id"] == args.arm)
    operator = Handoff(study, arm)
    run = root / args.arm
    manifest_path = run / "remainder_data/data/manifest.json"
    manifest = load_json(manifest_path)
    data_dir = manifest_path.parent

    start = int(study["evaluation_start"])
    length = int(study["evaluation_length"])
    paths = int(study["paths_per_repetition"])
    edge = operator.edge

    def remainder(name: str) -> np.ndarray:
        path = data_dir / manifest["records"][name]["files"]["remainder"]["path"]
        return np.load(path, mmap_mode="r")

    train_names = [f"Ca_ac_0p000664_rep{index}" for index in range(1, 13)]
    validation_names = ["Ca_ac_0p000664_rep13", "Ca_ac_0p000664_rep14"]
    train_reference = np.stack([remainder(name)[start : start + length] for name in train_names])
    validation_reference = np.stack([remainder(name)[start : start + length] for name in validation_names])

    checkpoint = run / "checkpoint/best_intrinsic.pt"
    model, _ = load_model(checkpoint, args.device)
    history_steps = model.config.history_steps
    total = length + 2 * edge
    initial = torch.tensor(
        np.stack([remainder(name)[start] for name in validation_names]),
        dtype=torch.float32,
        device=args.device,
    )
    history = torch.tensor(
        np.stack(
            [remainder(name)[start - history_steps : start][::-1].copy() for name in validation_names]
        ),
        dtype=torch.float32,
        device=args.device,
    )
    with torch.inference_mode():
        neural = model.rollout(
            initial,
            horizon=total - 1,
            num_trajectories=paths,
            history_states=history,
            seed=int(study["rollout_seed"]),
        ).cpu().numpy()

    generated_raw = neural[:, :, edge:-edge].reshape(-1, length, 10)
    generated_filtered = np.stack(
        [operator.remainder(path)[edge:-edge] for path in neural.reshape(-1, total, 10)]
    )

    welch_kwargs = dict(fs=operator.fs, nperseg=8192, noverlap=4096, axis=1)
    frequency, train_psd = welch(train_reference, **welch_kwargs)
    _, validation_psd = welch(validation_reference, **welch_kwargs)
    _, raw_psd = welch(generated_raw, **welch_kwargs)
    _, filtered_psd = welch(generated_filtered, **welch_kwargs)

    train_median = np.median(train_psd, axis=0)
    train_mean = np.mean(train_psd, axis=0)
    train_p10 = np.percentile(train_psd, 10, axis=0)
    train_p90 = np.percentile(train_psd, 90, axis=0)
    validation_mean = np.mean(validation_psd, axis=0)
    raw_mean = np.mean(raw_psd, axis=0)
    filtered_mean = np.mean(filtered_psd, axis=0)

    result = {
        "arm": arm,
        "checkpoint": str(checkpoint),
        "reference": {
            "primary": "pointwise median PSD over training repetitions 1-12",
            "validation_repetitions": validation_names,
            "test_used": False,
        },
        "generated_paths": int(len(generated_raw)),
        "raw_vs_training_median": score(frequency, train_median, raw_mean),
        "filtered_vs_training_median": score(frequency, train_median, filtered_mean),
        "raw_vs_training_mean": score(frequency, train_mean, raw_mean),
        "filtered_vs_training_mean": score(frequency, train_mean, filtered_mean),
    }

    output = run / "evaluation/remainder_psd"
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        output / "spectra.npz",
        frequency_hz=frequency,
        training_psd=train_psd,
        validation_psd=validation_psd,
        generated_raw_psd=raw_psd,
        generated_filtered_psd=filtered_psd,
    )

    use = (frequency >= 50) & (frequency <= 5000)
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharex=True, layout="constrained")
    for coordinate, ax in enumerate(axes.flat):
        ax.fill_between(
            frequency[use],
            train_p10[use, coordinate],
            train_p90[use, coordinate],
            color="0.75",
            alpha=0.5,
            label="Training remainder 10--90%" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            train_median[use, coordinate],
            color="black",
            linewidth=1.5,
            label="Training remainder median" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            validation_mean[use, coordinate],
            color="0.4",
            linestyle=":",
            label="Validation remainder mean" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            raw_mean[use, coordinate],
            color="#0072B2",
            label="Generated neural remainder" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            filtered_mean[use, coordinate],
            color="#D55E00",
            label="Generated after output filter" if coordinate == 0 else None,
        )
        ax.set_title(f"G{coordinate + 1}")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Frequency [Hz]")
    fig.suptitle(f"{args.arm} arm: measured versus generated neural remainder PSD")
    fig.savefig(output / "modal_psd.png", dpi=150)
    plt.close(fig)

    lines = [
        f"# {args.arm} generated-remainder PSD",
        "",
        "Primary reference: pointwise median PSD over training repetitions 1--12.",
        "The generated ensemble uses the saved intrinsic checkpoint and the original paired rollout seeds.",
        "",
        "| Generated remainder | Modal PSD RMSE [dB] | Median modal-band power ratio |",
        "|---|---:|---:|",
    ]
    for label, key in (
        ("Raw Neural SDE", "raw_vs_training_median"),
        ("After matching output filter", "filtered_vs_training_median"),
    ):
        item = result[key]
        lines.append(
            f"| {label} | {item['mean_modal_rmse_db']:.2f} | "
            f"{item['median_modal_band_power_ratio']:.2f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
