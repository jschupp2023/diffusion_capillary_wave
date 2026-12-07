"""Compare segment-to-segment band-power spread for the archived hybrid benchmark."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import periodogram
import torch

import analyze_model_variability as benchmark


BANDS = [(50, 500), (500, 1000), (1000, 1500), (1500, 2000),
         (2000, 5000), (5000, 20000), (20000, 50000)]


def measure(trajectories, fs, condition, source, count):
    length = trajectories.shape[1] // count
    rows = []
    for rep, trajectory in enumerate(trajectories, 1):
        segments = trajectory[:count * length].reshape(count, length, -1)
        freq, psd = periodogram(segments, fs, window="hann", axis=1)
        for low, high in BANDS:
            selected = (freq >= low) & (freq < high)
            powers = psd[:, selected].sum(axis=1) * (fs / length)
            powers = np.column_stack((powers.sum(axis=1), powers))
            low_q, high_q = np.percentile(powers, [25, 75], axis=0)
            for mode, spread in enumerate(10 * np.log10(high_q / low_q)):
                rows.append(dict(condition=condition, source=source, trajectory=rep,
                                 segments=count, segment_length=length, low_hz=low,
                                 high_hz=high, mode=f"G{mode}" if mode else "Global",
                                 iqr_db=spread))
    return rows


def plot_global(rows):
    fig, axes = plt.subplots(2, 1, figsize=(7.4, 4.6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, cond in zip(axes, ("0p08", "0p20")):
        for source, label, color, offset in [
            ("observed", "Measured", "#262626", -0.19),
            ("neural_sde", "Neural SDE", "#286998", 0),
            ("acdm_16", "BlockEDM", "#bb5528", 0.19)
        ]:
            widths = [[r["iqr_db"] for r in rows if r["condition"] == cond
                       and r["segments"] == 10 and r["mode"] == "Global"
                       and r["source"] == source and r["low_hz"] == low] for low, _ in BANDS]
            lower, med, upper = np.percentile(widths, [25, 50, 75], axis=1)
            ax.errorbar(np.arange(len(BANDS)) + offset, med, yerr=[med-lower, upper-med],
                        fmt="o", color=color, ms=4, capsize=2, label=label)
        ax.set_title(cond, loc="left", fontsize=10)
        ax.set_ylabel("Power IQR (dB)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend(ncol=3, frameon=False, fontsize=9)
    axes[-1].set_xticks(range(len(BANDS)), [f"{lo/1000:g}–{hi/1000:g}" for lo, hi in BANDS])
    axes[-1].set_xlabel("Frequency band (kHz)")
    fig.savefig(benchmark.ROOT / "thesis_notes/figures/within_recording_spectral_spread.pdf")
    plt.close(fig)


def main():
    out = benchmark.ROOT / "runs/diagnostics/model_variability_analysis"
    device = torch.device("cuda")
    rows = []
    for cond in ("0p08", "0p20"):
        observed, _, manifest = benchmark.load_observed_trajectories(cond)
        fs = float(manifest["fs"])
        osc = benchmark.simulate_condition_oscillators(cond, fs, int(manifest["edge_samples"]))
        for source in ("observed", "neural_sde", "acdm_16"):
            if source == "observed":
                trajectories = observed["full"]
            else:
                if source == "neural_sde":
                    remainder, _ = benchmark.rollout_neural_sde(cond, device)
                else:
                    remainder, _ = benchmark.rollout_block_acdm(cond, 16, device)
                trajectories = osc + remainder
                freq, psd = benchmark.compute_psd_bundle(trajectories, fs)
                error = benchmark.verify_against_saved_spectra(cond, source, freq, psd)
                print(f"{cond} {source} full-window PSD maximum relative difference {error:.6g}", flush=True)
            for count in (5, 10):
                rows.extend(measure(trajectories, fs, cond, source, count))
    benchmark.write_csv(out / "within_recording_spectral_spread.csv", rows)
    plot_global(rows)


if __name__ == "__main__":
    main()
