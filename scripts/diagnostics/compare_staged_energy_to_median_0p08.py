#!/usr/bin/env python3
"""Compare 0p08 staged optimization models to the training-repetition median PSD reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BANDS = ((50, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 5000))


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
        "--study-dir",
        type=Path,
        default=Path("runs/adaptive/neural_sde_0p08_staged_energy_v1"),
    )
    parser.add_argument(
        "--baseline-eval",
        type=Path,
        default=Path("runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/evaluation"),
    )
    parser.add_argument("--start", type=int, default=32)
    parser.add_argument("--length", type=int, default=49152)
    args = parser.parse_args()

    study_dir = args.study_dir.resolve()
    output_dir = study_dir / "median_reference"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reference training files
    data_dir = Path("runs/adaptive/neural_sde_0p08_progressive_handoff_v2/half_long_dense/remainder_data/data")
    train_files = sorted(data_dir.glob("Ca_ac_0p000664_rep*_full.npy"), key=repetition_number)[:12]

    spectra = []
    variances = []
    frequency = None
    for path in train_files:
        vals = np.load(path, mmap_mode="r")[args.start : args.start + args.length]
        frequency, psd = welch(vals, fs=115200.0, nperseg=8192, noverlap=4096, axis=0)
        spectra.append(psd)
        variances.append(np.var(vals, axis=0))

    repetition_psd = np.stack(spectra)
    median_psd = np.median(repetition_psd, axis=0)
    p10_psd = np.percentile(repetition_psd, 10, axis=0)
    p90_psd = np.percentile(repetition_psd, 90, axis=0)
    median_variance = np.median(np.stack(variances), axis=0)

    # Models to compare
    models = {
        "half_long_dense": {
            "name": "half_long_dense (Baseline)",
            "spectra": args.baseline_eval / "spectra.npz",
            "summary": args.baseline_eval / "summary.json",
            "color": "#0072B2",
            "linestyle": "--",
        },
        "stage_a": {
            "name": "Stage A: NLL Converged (1-step)",
            "spectra": study_dir / "stage_a/evaluation/spectra.npz",
            "summary": study_dir / "stage_a/evaluation/summary.json",
            "color": "#009E73",
            "linestyle": "-",
        },
        "stage_c": {
            "name": "Stage B+C: Energy-Score + Calib",
            "spectra": study_dir / "stage_c/evaluation/spectra.npz",
            "summary": study_dir / "stage_c/evaluation/summary.json",
            "color": "#D55E00",
            "linestyle": "-.",
        },
    }

    eval_summary = json.loads((args.baseline_eval / "summary.json").read_text())
    median_energy = float(np.median(eval_summary["reference_distribution"]["train_capillary_energy_J"]))

    results = {}
    use = (frequency >= 50) & (frequency <= 5000)

    # Generate combined plot
    fig, axes = plt.subplots(5, 2, figsize=(12, 15), sharex=True, layout="constrained")
    for j, ax in enumerate(axes.flat):
        ax.fill_between(
            frequency[use],
            p10_psd[use, j],
            p90_psd[use, j],
            color="0.78",
            alpha=0.6,
            label="Training repetition 10–90% envelope" if j == 0 else None,
        )
        ax.loglog(
            frequency[use],
            median_psd[use, j],
            color="black",
            linewidth=1.6,
            label="Training median (reps 1–12)" if j == 0 else None,
        )

    for m_key, m_info in models.items():
        saved = np.load(m_info["spectra"])
        gen_psd = saved["unfiltered_psd"]
        old_sum = json.loads(m_info["summary"].read_text())
        unfilt_score = old_sum["variants"]["unfiltered"]
        rows = modal_scores(frequency, median_psd, gen_psd)
        gen_pow = np.trapezoid(gen_psd, frequency, axis=0)

        # 1-2 kHz band metrics
        h_rows = [r for r in rows if r["low_hz"] in (1000, 1500)]
        h_rmse = float(np.mean([r["rmse_db"] for r in h_rows]))
        h_pow = float(np.median([r["power_ratio"] for r in h_rows]))

        results[m_key] = {
            "name": m_info["name"],
            "modal": rows,
            "mean_modal_rmse_db": float(np.mean([r["rmse_db"] for r in rows])),
            "handoff_1000_2000_mean_rmse_db": h_rmse,
            "handoff_1000_2000_median_power_ratio": h_pow,
            "median_modal_band_power_ratio": float(np.median([r["power_ratio"] for r in rows])),
            "psd_integrated_modal_power_ratio": (gen_pow / median_variance).tolist(),
            "capillary_energy_generated_J": unfilt_score["capillary_energy_generated_J"],
            "capillary_energy_ratio_to_training_median": unfilt_score["capillary_energy_generated_J"] / median_energy,
        }

        for j, ax in enumerate(axes.flat):
            ax.loglog(
                frequency[use],
                gen_psd[use, j],
                color=m_info["color"],
                linewidth=1.4,
                linestyle=m_info["linestyle"],
                label=m_info["name"] if j == 0 else None,
            )

    for j, ax in enumerate(axes.flat):
        ax.set_title(f"G{j + 1}", fontsize=11, fontweight="bold")
        ax.grid(True, which="both", alpha=0.2)
        ax.tick_params(labelsize=9)

    axes[0, 0].legend(fontsize=8, loc="upper right", framealpha=0.9)
    for ax in axes[-1]:
        ax.set_xlabel("Frequency [Hz]", fontsize=10)
    for ax in axes[:, 0]:
        ax.set_ylabel("PSD [a.u.]", fontsize=10)

    fig.suptitle(
        "0p08 Modal PSD: Staged Optimization Comparison against Training Median Reference\n"
        "Reference: Pointwise median Welch PSD across training repetitions 1–12",
        fontsize=12,
        fontweight="bold",
    )
    comb_png = output_dir / "modal_psd_median_comparison.png"
    fig.savefig(comb_png, dpi=180)
    plt.close(fig)

    # Save data & summary
    np.savez_compressed(
        output_dir / "spectra.npz",
        frequency_hz=frequency,
        training_repetition_psd=repetition_psd,
        median_psd=median_psd,
        p10_psd=p10_psd,
        p90_psd=p90_psd,
    )
    write_json(output_dir / "summary.json", results)

    # Write summary table markdown
    md_lines = [
        "# Median-Reference Comparison: 0p08 Staged Optimization Study",
        "",
        "Reference: Pointwise median Welch PSD across training repetitions 1–12 (reps 13–16 locked/excluded).",
        "",
        "| Arm | Modal RMSE [dB] | 1–2 kHz RMSE [dB] | 1–2 kHz power | Energy / train median |",
        "|---|---:|---:|---:|---:|",
    ]
    for m_key, res in results.items():
        md_lines.append(
            f"| {res['name']} | {res['mean_modal_rmse_db']:.2f} | "
            f"{res['handoff_1000_2000_mean_rmse_db']:.2f} | "
            f"{res['handoff_1000_2000_median_power_ratio']:.2f} | "
            f"{res['capillary_energy_ratio_to_training_median']:.2f} |"
        )
    (output_dir / "summary.md").write_text("\n".join(md_lines) + "\n")
    print(f"Generated median comparison in {output_dir}")


if __name__ == "__main__":
    main()
