#!/usr/bin/env python3
"""Compare saved 0p08 hybrid spectra with the training-repetition median PSD."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch


BANDS = ((50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))
ARMS = ("broad", "half_width", "gradual")
VARIANTS = ("unfiltered", "filtered")


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def repetition_number(path: Path) -> int:
    return int(path.stem.split("_rep", 1)[1].split("_", 1)[0])


def modal_scores(frequency: np.ndarray, reference: np.ndarray, generated: np.ndarray) -> list[dict]:
    rows = []
    for low, high in BANDS:
        use = (frequency >= low) & (frequency < high)
        for coordinate in range(reference.shape[1]):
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
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--study-root",
        type=Path,
        default=Path("runs/adaptive/neural_sde_0p08_hybrid_handoff_v1"),
    )
    parser.add_argument("--reference-arm", default="half_width")
    parser.add_argument("--start", type=int, default=32)
    parser.add_argument("--length", type=int, default=49152)
    args = parser.parse_args()

    root = args.study_root.resolve()
    output = root / "median_reference"
    output.mkdir(parents=True, exist_ok=True)

    data_dir = root / args.reference_arm / "remainder_data" / "data"
    files = sorted(data_dir.glob("Ca_ac_0p000664_rep*_full.npy"), key=repetition_number)
    train_files = [path for path in files if repetition_number(path) <= 12]
    if [repetition_number(path) for path in train_files] != list(range(1, 13)):
        raise RuntimeError("Expected exactly training repetitions 1--12")

    spectra = []
    variances = []
    frequency = None
    for path in train_files:
        values = np.load(path, mmap_mode="r")[args.start : args.start + args.length]
        if len(values) != args.length:
            raise RuntimeError(f"Insufficient samples in {path}")
        frequency, psd = welch(values, fs=115200.0, nperseg=8192, noverlap=4096, axis=0)
        spectra.append(psd)
        variances.append(np.var(values, axis=0))
    repetition_psd = np.stack(spectra)
    median_psd = np.median(repetition_psd, axis=0)
    p10_psd = np.percentile(repetition_psd, 10, axis=0)
    p90_psd = np.percentile(repetition_psd, 90, axis=0)
    median_variance = np.median(np.stack(variances), axis=0)

    distribution = json.loads((root / "half_width" / "evaluation" / "summary.json").read_text())[
        "reference_distribution"
    ]
    median_energy = float(np.median(distribution["train_capillary_energy_J"]))
    result = {
        "reference": {
            "definition": "pointwise median Welch PSD over each training repetition",
            "repetitions": [path.stem.split("_full", 1)[0] for path in train_files],
            "validation_used": False,
            "test_used": False,
            "start": args.start,
            "length": args.length,
            "fs_hz": 115200.0,
            "nperseg": 8192,
            "median_modal_variance": median_variance.tolist(),
            "median_capillary_energy_J": median_energy,
        },
        "arms": {},
    }

    use = (frequency >= 50) & (frequency <= 5000)
    for arm in ARMS:
        saved = np.load(root / arm / "evaluation" / "spectra.npz")
        if not np.allclose(saved["frequency_hz"], frequency):
            raise RuntimeError(f"Frequency grid mismatch for {arm}")
        old_summary = json.loads((root / arm / "evaluation" / "summary.json").read_text())
        arm_result = {}
        figure_data = {}
        for variant in VARIANTS:
            generated = saved[f"{variant}_psd"]
            rows = modal_scores(frequency, median_psd, generated)
            generated_power = np.trapezoid(generated, frequency, axis=0)
            score = old_summary["variants"][variant]
            arm_result[variant] = {
                "modal": rows,
                "mean_modal_rmse_db": float(np.mean([row["rmse_db"] for row in rows])),
                "median_modal_band_power_ratio": float(np.median([row["power_ratio"] for row in rows])),
                "psd_integrated_modal_power_ratio": (generated_power / median_variance).tolist(),
                "capillary_energy_generated_J": score["capillary_energy_generated_J"],
                "capillary_energy_ratio_to_training_median": score["capillary_energy_generated_J"]
                / median_energy,
            }
            figure_data[variant] = generated
        result["arms"][arm] = arm_result

        fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharex=True, layout="constrained")
        for coordinate, ax in enumerate(axes.flat):
            ax.fill_between(
                frequency[use],
                p10_psd[use, coordinate],
                p90_psd[use, coordinate],
                color="0.75",
                alpha=0.5,
                label="Training repetition 10--90%" if coordinate == 0 else None,
            )
            ax.loglog(
                frequency[use],
                median_psd[use, coordinate],
                color="black",
                linewidth=1.5,
                label="Training median" if coordinate == 0 else None,
            )
            ax.loglog(
                frequency[use],
                figure_data["unfiltered"][use, coordinate],
                color="#0072B2",
                label="Hybrid, neural unfiltered" if coordinate == 0 else None,
            )
            ax.loglog(
                frequency[use],
                figure_data["filtered"][use, coordinate],
                color="#D55E00",
                label="Hybrid, neural filtered" if coordinate == 0 else None,
            )
            ax.set_title(f"G{coordinate + 1}")
            ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=7)
        for ax in axes[-1]:
            ax.set_xlabel("Frequency [Hz]")
        fig.suptitle(f"0p08 hybrid handoff: {arm}\nReference: pointwise median of training repetitions 1--12")
        fig.savefig(output / f"{arm}_modal_psd.png", dpi=150)
        plt.close(fig)

    np.savez_compressed(
        output / "spectra.npz",
        frequency_hz=frequency,
        training_repetition_psd=repetition_psd,
        median_psd=median_psd,
        p10_psd=p10_psd,
        p90_psd=p90_psd,
    )
    write_json(output / "summary.json", result)

    lines = [
        "# Median-reference comparison",
        "",
        "Reference: pointwise median Welch PSD across training repetitions 1--12.",
        "Validation 13--14 and test 15--16 are excluded from this robust reference.",
        "",
        "| Arm | Output | Modal PSD RMSE [dB] | Median band-power ratio | Energy / training median |",
        "|---|---|---:|---:|---:|",
    ]
    for arm in ARMS:
        for variant in VARIANTS:
            score = result["arms"][arm][variant]
            lines.append(
                f"| {arm} | {variant} | {score['mean_modal_rmse_db']:.2f} | "
                f"{score['median_modal_band_power_ratio']:.2f} | "
                f"{score['capillary_energy_ratio_to_training_median']:.2f} |"
            )
    (output / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
