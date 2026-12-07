#!/usr/bin/env python3
"""Final PSD overview for the calibrated 0p08 Arm-2 hybrid model.

Uses only saved reference trajectories and saved three-seed rollout spectra.
The central reference is the pointwise training median (repetitions 1--12),
while the shaded empirical envelope includes training and validation
repetitions 1--14.  The bottom panel is the sum of the ten modal PSDs, i.e.
the total PSD of the retained orthonormal POD-coordinate energy.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch


REPO = Path(__file__).resolve().parents[2]
DATA = (
    REPO
    / "runs/adaptive/neural_sde_0p08_progressive_handoff_v2"
    / "half_long_dense/remainder_data/data"
)
RUN = REPO / "runs/diagnostics/arm2_repetition_median_diffusion"
OUTPUT = RUN / "final_psd_overview"
SEEDS = (20261117, 20261118, 20261119)
START = 32
LENGTH = 49152
FS = 115200.0


def reference_spectra() -> tuple[np.ndarray, np.ndarray]:
    spectra = []
    frequency = None
    for repetition in range(1, 15):
        path = DATA / f"Ca_ac_0p000664_rep{repetition}_full.npy"
        values = np.load(path, mmap_mode="r")[START : START + LENGTH]
        if len(values) != LENGTH:
            raise RuntimeError(f"Insufficient samples in {path}")
        frequency, psd = welch(
            values, fs=FS, nperseg=8192, noverlap=4096, axis=0
        )
        spectra.append(psd)
    return frequency, np.stack(spectra)


def generated_spectra(frequency: np.ndarray) -> np.ndarray:
    spectra = []
    for seed in SEEDS:
        path = RUN / f"evaluation_full_seed{seed}/spectra.npz"
        with np.load(path) as saved:
            if not np.allclose(saved["frequency_hz"], frequency):
                raise RuntimeError(f"Frequency grid mismatch in {path}")
            spectra.append(saved["unfiltered_psd"])
    return np.stack(spectra)


def score(frequency: np.ndarray, target: np.ndarray, model: np.ndarray) -> dict:
    use = (frequency >= 50.0) & (frequency <= 5000.0)
    target_use = np.maximum(target[use], 1e-30)
    model_use = np.maximum(model[use], 1e-30)
    return {
        "rmse_db_50_5000_hz": float(
            np.sqrt(np.mean((10.0 * np.log10(model_use / target_use)) ** 2))
        ),
        "power_ratio_50_5000_hz": float(model_use.sum() / target_use.sum()),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frequency, reference = reference_spectra()
    generated = generated_spectra(frequency)

    train = reference[:12]
    train_validation = reference[:14]
    train_median = np.median(train, axis=0)
    empirical_p10 = np.percentile(train_validation, 10, axis=0)
    empirical_p90 = np.percentile(train_validation, 90, axis=0)
    generated_median = np.median(generated, axis=0)
    generated_min = np.min(generated, axis=0)
    generated_max = np.max(generated, axis=0)

    use = (frequency >= 50.0) & (frequency <= 5000.0)
    fig = plt.figure(figsize=(13, 19), layout="constrained")
    grid = fig.add_gridspec(6, 2, height_ratios=(1, 1, 1, 1, 1, 1.15))
    axes = [fig.add_subplot(grid[row, col]) for row in range(5) for col in range(2)]

    for coordinate, ax in enumerate(axes):
        ax.fill_between(
            frequency[use],
            empirical_p10[use, coordinate],
            empirical_p90[use, coordinate],
            color="0.80",
            alpha=0.65,
            label="Reference 10--90% (reps 1--14)" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            train_median[use, coordinate],
            color="black",
            linewidth=1.6,
            label="Training median (reps 1--12)" if coordinate == 0 else None,
        )
        ax.fill_between(
            frequency[use],
            generated_min[use, coordinate],
            generated_max[use, coordinate],
            color="#D55E00",
            alpha=0.16,
            label="Generated seed range" if coordinate == 0 else None,
        )
        ax.loglog(
            frequency[use],
            generated_median[use, coordinate],
            color="#D55E00",
            linewidth=1.5,
            label="Generated median (3 seeds)" if coordinate == 0 else None,
        )
        ax.axvspan(1000.0, 2000.0, color="#0072B2", alpha=0.06)
        ax.set_title(f"G{coordinate + 1}", fontweight="bold")
        ax.grid(True, which="both", alpha=0.2)
        if coordinate >= 8:
            ax.set_xlabel("Frequency [Hz]")
        if coordinate % 2 == 0:
            ax.set_ylabel("PSD [coordinate$^2$/Hz]")
    axes[0].legend(fontsize=8, loc="upper right", framealpha=0.95)

    total_ax = fig.add_subplot(grid[5, :])
    reference_total = train_validation.sum(axis=2)
    train_total_median = np.median(train.sum(axis=2), axis=0)
    generated_total = generated.sum(axis=2)
    generated_total_median = np.median(generated_total, axis=0)
    total_ax.fill_between(
        frequency[use],
        np.percentile(reference_total, 10, axis=0)[use],
        np.percentile(reference_total, 90, axis=0)[use],
        color="0.80",
        alpha=0.65,
        label="Reference 10--90% (reps 1--14)",
    )
    total_ax.loglog(
        frequency[use], train_total_median[use], color="black", linewidth=1.8,
        label="Training median (reps 1--12)",
    )
    total_ax.fill_between(
        frequency[use],
        generated_total.min(axis=0)[use],
        generated_total.max(axis=0)[use],
        color="#D55E00",
        alpha=0.16,
        label="Generated seed range",
    )
    total_ax.loglog(
        frequency[use], generated_total_median[use], color="#D55E00", linewidth=1.7,
        label="Generated median (3 seeds)",
    )
    total_ax.axvspan(1000.0, 2000.0, color="#0072B2", alpha=0.06)
    total_ax.set_title("Total retained modal PSD: sum of G1--G10", fontweight="bold")
    total_ax.set_xlabel("Frequency [Hz]")
    total_ax.set_ylabel("Summed PSD [coordinate$^2$/Hz]")
    total_ax.grid(True, which="both", alpha=0.2)
    total_ax.legend(fontsize=8, loc="upper right", framealpha=0.95)

    fig.suptitle(
        "0p08 final hybrid model: repetition-median diffusion calibration\n"
        "Unfiltered autonomous rollouts, 49,152 samples, four paths per validation initialization",
        fontsize=14,
        fontweight="bold",
    )
    figure_path = OUTPUT / "modal_and_total_psd.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    modal_scores = [
        score(frequency, train_median[:, coordinate], generated_median[:, coordinate])
        for coordinate in range(10)
    ]
    total_score = score(frequency, train_total_median, generated_total_median)
    summary = {
        "checkpoint": str((RUN / "checkpoint/best.pt").resolve()),
        "reference_center": "pointwise median PSD over training repetitions 1-12",
        "reference_envelope": "pointwise 10-90 percentiles over train+validation repetitions 1-14",
        "test_used": False,
        "generated_center": "pointwise median of three saved ensemble-mean rollout PSDs",
        "rollout_seeds": list(SEEDS),
        "modal_scores": {f"G{i + 1}": value for i, value in enumerate(modal_scores)},
        "total_modal_psd_score": total_score,
        "total_modal_psd_definition": "sum of G1-G10 auto-PSDs",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(
        OUTPUT / "spectra.npz",
        frequency_hz=frequency,
        reference_repetition_psd=reference,
        training_median_psd=train_median,
        reference_p10_psd=empirical_p10,
        reference_p90_psd=empirical_p90,
        generated_seed_psd=generated,
        generated_median_psd=generated_median,
    )
    print(f"Saved {figure_path}")
    print(json.dumps(total_score, indent=2))


if __name__ == "__main__":
    main()
