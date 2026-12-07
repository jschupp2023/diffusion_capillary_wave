"""Compare ideal circular-mode frequencies with measured global-mode peaks.

The input cache contains Welch PSDs of the balanced global coordinates for all
16 repetitions of seven forcing conditions. For each tentative spatial family,
the member-coordinate PSDs are summed within each repetition before taking the
median across repetitions. Peak detection is independent of either theoretical
model. Predicted and observed ladders are matched one-to-one in frequency order.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigh, null_space
from scipy.signal import find_peaks
from scipy.special import jn_zeros, jnp_zeros, jv


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs/diagnostics/cleaned_notes_review/global_spectra_subspaces.npz"
OUT = ROOT / "runs/diagnostics/bessel_peak_ladders"
FIG = ROOT / "thesis_notes/figures"

CONDITIONS = ["0p07", "0p08", "0p10", "0p15", "0p18", "0p20", "0p25"]
MATCH_MODELS = ("gravity_capillary", "capillary_only", "pinned")
MODEL_LABELS = {
    "gravity_capillary": "sliding, gravity-capillary",
    "capillary_only": "sliding, capillary only",
    "pinned": "pinned, capillary only",
}
FAMILIES = {
    "m0": {"m": 0, "modes_zero_based": [0, 3], "label": r"$m=0$: Modes 1 + 4"},
    "m1": {"m": 1, "modes_zero_based": [1, 2], "label": r"$m=1$: Modes 2 + 3"},
    "m2": {"m": 2, "modes_zero_based": [4, 5], "label": r"$m=2$: Modes 5 + 6"},
}

RADIUS_M = 4.7625e-3
SIGMA_N_M = 0.0728
RHO_KG_M3 = 998.0
GRAVITY_M_S2 = 9.81
FMIN_HZ = 60.0
FMAX_HZ = 1100.0
PROMINENCE_DECADES = 0.12
MIN_DISTANCE_BINS = 4
MATCH_TOLERANCE_HZ = 25.0
PREVALENCE_TOLERANCE_HZ = 15.0
BOOTSTRAP_SAMPLES = 500
BOOTSTRAP_SEED = 20261116
MIN_BOOTSTRAP_SUPPORT = 0.70
PINNED_TRIAL_TERMS = 60
PINNED_NEUMANN_TERMS = 800
PINNED_QUADRATURE_POINTS = 2600


def refine_log_peak(frequency: np.ndarray, log_psd: np.ndarray, index: int) -> float:
    """Quadratic sub-bin refinement around a log-PSD maximum."""
    if index == 0 or index == len(log_psd) - 1:
        return float(frequency[index])
    denominator = log_psd[index - 1] - 2.0 * log_psd[index] + log_psd[index + 1]
    if not np.isfinite(denominator) or abs(denominator) < 1e-14:
        return float(frequency[index])
    offset = 0.5 * (log_psd[index - 1] - log_psd[index + 1]) / denominator
    offset = float(np.clip(offset, -0.5, 0.5))
    return float(frequency[index] + offset * (frequency[1] - frequency[0]))


def detect_peaks(
    frequency: np.ndarray,
    psd: np.ndarray,
    prominence_decades: float = PROMINENCE_DECADES,
) -> tuple[np.ndarray, np.ndarray]:
    use = (frequency >= FMIN_HZ) & (frequency <= FMAX_HZ)
    f = frequency[use]
    y = np.log10(np.maximum(np.asarray(psd)[use], np.finfo(float).tiny))
    indices, properties = find_peaks(
        y, prominence=prominence_decades, distance=MIN_DISTANCE_BINS
    )
    refined = np.array([refine_log_peak(f, y, int(i)) for i in indices], dtype=float)
    return refined, np.asarray(properties["prominences"], dtype=float)


def ordered_match(
    predicted: np.ndarray, detected: np.ndarray, tolerance_hz: float
) -> list[tuple[int, int]]:
    """Maximum-cardinality, minimum-error, order-preserving peak matching."""
    p = np.asarray(predicted, dtype=float)
    d = np.asarray(detected, dtype=float)
    # Each state stores (number matched, total absolute error). Prefer more
    # matches, then smaller error. Backtracking records the chosen operation.
    count = np.zeros((len(p) + 1, len(d) + 1), dtype=np.int16)
    cost = np.zeros((len(p) + 1, len(d) + 1), dtype=float)
    step = np.zeros((len(p) + 1, len(d) + 1), dtype=np.int8)

    def better(a_count: int, a_cost: float, b_count: int, b_cost: float) -> bool:
        return a_count > b_count or (a_count == b_count and a_cost < b_cost - 1e-12)

    for i in range(1, len(p) + 1):
        for j in range(1, len(d) + 1):
            best_count, best_cost, best_step = count[i - 1, j], cost[i - 1, j], 1
            if better(count[i, j - 1], cost[i, j - 1], best_count, best_cost):
                best_count, best_cost, best_step = count[i, j - 1], cost[i, j - 1], 2
            error = abs(p[i - 1] - d[j - 1])
            if error <= tolerance_hz:
                match_count = int(count[i - 1, j - 1]) + 1
                match_cost = float(cost[i - 1, j - 1]) + error
                if better(match_count, match_cost, int(best_count), float(best_cost)):
                    best_count, best_cost, best_step = match_count, match_cost, 3
            count[i, j], cost[i, j], step[i, j] = best_count, best_cost, best_step

    pairs: list[tuple[int, int]] = []
    i, j = len(p), len(d)
    while i and j:
        if step[i, j] == 3:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def predictions(m: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    roots = jnp_zeros(m, 24)
    k = roots / RADIUS_M
    capillary = np.sqrt((SIGMA_N_M / RHO_KG_M3) * k**3) / (2.0 * np.pi)
    gravity_capillary = np.sqrt(
        GRAVITY_M_S2 * k + (SIGMA_N_M / RHO_KG_M3) * k**3
    ) / (2.0 * np.pi)
    # Use identical radial indices for both variants and exclude the 50 Hz
    # high-pass transition. This keeps model comparisons population-matched.
    common = (
        (gravity_capillary >= FMIN_HZ)
        & (gravity_capillary <= FMAX_HZ)
        & (capillary >= FMIN_HZ)
        & (capillary <= FMAX_HZ)
    )
    radial_indices = np.arange(1, len(roots) + 1, dtype=int)[common]
    return {
        "gravity_capillary": (radial_indices, gravity_capillary[common]),
        "capillary_only": (radial_indices, capillary[common]),
    }


def pinned_capillary_predictions() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Pinned-line frequencies from the converged anchored-surface problem."""
    nodes, weights = leggauss(PINNED_QUADRATURE_POINTS)
    radius = 0.5 * (nodes + 1.0)
    radial_weights = 0.5 * weights * radius
    output: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for family, info in FAMILIES.items():
        m = int(info["m"])
        dirichlet_roots = jn_zeros(m, PINNED_TRIAL_TERMS)
        neumann_roots = jnp_zeros(m, PINNED_NEUMANN_TERMS)
        trial = jv(m, np.outer(dirichlet_roots, radius))
        neumann = jv(m, np.outer(neumann_roots, radius))
        trial_norm = (trial * trial) @ radial_weights
        neumann_norm = (neumann * neumann) @ radial_weights
        overlap = (trial * radial_weights) @ neumann.T

        dt_n_eigenvalues = neumann_roots / RADIUS_M
        mass = RHO_KG_M3 * RADIUS_M**2 * (
            (overlap / neumann_norm[None, :] / dt_n_eigenvalues[None, :])
            @ overlap.T
        )
        stiffness = np.diag(SIGMA_N_M * dirichlet_roots**2 * trial_norm)
        if m == 0:
            zero_mean_basis = null_space((trial @ radial_weights)[None, :])
            mass = zero_mean_basis.T @ mass @ zero_mean_basis
            stiffness = zero_mean_basis.T @ stiffness @ zero_mean_basis

        eigenvalues = eigh(stiffness, mass, check_finite=False)[0]
        frequencies = np.sqrt(eigenvalues) / (2.0 * np.pi)
        use = (frequencies >= FMIN_HZ) & (frequencies <= FMAX_HZ)
        radial_indices = np.arange(1, len(frequencies) + 1, dtype=int)
        output[family] = (radial_indices[use], frequencies[use])
    return output


def summarize_group(
    model: str,
    family: str,
    condition: str,
    predicted: np.ndarray,
    detected: np.ndarray,
    pairs: list[tuple[int, int]],
) -> dict[str, object]:
    errors = np.array([detected[j] - predicted[i] for i, j in pairs], dtype=float)
    return {
        "model": model,
        "family": family,
        "condition": condition,
        "n_predicted": int(len(predicted)),
        "n_detected": int(len(detected)),
        "n_matched": int(len(pairs)),
        "prediction_coverage": float(len(pairs) / len(predicted)) if len(predicted) else None,
        "detection_coverage": float(len(pairs) / len(detected)) if len(detected) else None,
        "mae_hz": float(np.mean(abs(errors))) if len(errors) else None,
        "median_abs_error_hz": float(np.median(abs(errors))) if len(errors) else None,
        "rmse_hz": float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        "mean_signed_error_hz": float(np.mean(errors)) if len(errors) else None,
    }


def aggregate(rows: list[dict[str, object]], match_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MATCH_MODELS:
        for family in ["m0", "m1", "m2", "all"]:
            selected = [r for r in rows if r["model"] == model and (family == "all" or r["family"] == family)]
            matches = [r for r in match_rows if r["model"] == model and (family == "all" or r["family"] == family)]
            errors = np.array([float(r["signed_error_hz"]) for r in matches])
            output.append({
                "model": model,
                "family": family,
                "groups": len(selected),
                "n_predicted": sum(int(r["n_predicted"]) for r in selected),
                "n_detected": sum(int(r["n_detected"]) for r in selected),
                "n_matched": len(matches),
                "prediction_coverage": len(matches) / sum(int(r["n_predicted"]) for r in selected),
                "detection_coverage": len(matches) / sum(int(r["n_detected"]) for r in selected),
                "pooled_mae_hz": float(np.mean(abs(errors))),
                "pooled_rmse_hz": float(np.sqrt(np.mean(errors**2))),
                "pooled_mean_signed_error_hz": float(np.mean(errors)),
                "macro_mae_hz": float(np.mean([float(r["mae_hz"]) for r in selected if r["mae_hz"] is not None])),
            })
    return output


def aggregate_by_condition(
    rows: list[dict[str, object]], match_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MATCH_MODELS:
        for condition in CONDITIONS:
            selected = [
                row for row in rows
                if row["model"] == model and row["condition"] == condition
            ]
            matches = [
                row for row in match_rows
                if row["model"] == model and row["condition"] == condition
            ]
            errors = np.asarray([float(row["signed_error_hz"]) for row in matches])
            n_predicted = sum(int(row["n_predicted"]) for row in selected)
            n_detected = sum(int(row["n_detected"]) for row in selected)
            output.append({
                "model": model,
                "condition": condition,
                "n_predicted": n_predicted,
                "n_detected": n_detected,
                "n_matched": len(matches),
                "prediction_coverage": len(matches) / n_predicted,
                "detection_coverage": len(matches) / n_detected,
                "pooled_mae_hz": float(np.mean(abs(errors))),
                "pooled_rmse_hz": float(np.sqrt(np.mean(errors**2))),
                "pooled_mean_signed_error_hz": float(np.mean(errors)),
            })
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    with np.load(CACHE) as cache:
        frequency = cache["frequency_hz"].astype(float)
        psd = cache["psd"].astype(float)
        conditions = cache["conditions"].astype(str).tolist()
        source_signature = str(cache["source_signature"])
    if conditions != CONDITIONS or psd.shape[:2] != (7, 16):
        raise ValueError(f"Unexpected cache population: conditions={conditions}, shape={psd.shape}")
    resolution_hz = float(np.median(np.diff(frequency)))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    detected_by_group: dict[tuple[str, str], np.ndarray] = {}
    median_psd_by_group: dict[tuple[str, str], np.ndarray] = {}
    detection_rows: list[dict[str, object]] = []
    theory: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}

    for family, info in FAMILIES.items():
        modes = info["modes_zero_based"]
        theory[family] = predictions(int(info["m"]))
        for condition_index, condition in enumerate(CONDITIONS):
            repetition_psd = psd[condition_index][:, :, modes].sum(axis=2)
            median_psd = np.median(repetition_psd, axis=0)
            median_psd_by_group[(family, condition)] = median_psd
            detected, prominences = detect_peaks(frequency, median_psd)

            individual_peaks = [detect_peaks(frequency, curve)[0] for curve in repetition_psd]
            bootstrap_hits: list[list[float]] = [[] for _ in detected]
            for _ in range(BOOTSTRAP_SAMPLES):
                sample = rng.integers(0, repetition_psd.shape[0], repetition_psd.shape[0])
                boot_peaks, _ = detect_peaks(frequency, np.median(repetition_psd[sample], axis=0))
                for base_index, boot_index in ordered_match(detected, boot_peaks, PREVALENCE_TOLERANCE_HZ):
                    bootstrap_hits[base_index].append(float(boot_peaks[boot_index]))

            group_detection_rows: list[dict[str, object]] = []
            for peak_index, (peak, prominence) in enumerate(zip(detected, prominences), start=1):
                individual_fraction = np.mean([
                    np.any(abs(rep_peaks - peak) <= PREVALENCE_TOLERANCE_HZ)
                    for rep_peaks in individual_peaks
                ])
                hits = np.asarray(bootstrap_hits[peak_index - 1], dtype=float)
                row = {
                    "family": family,
                    "condition": condition,
                    "peak_index": peak_index,
                    "detected_hz": float(peak),
                    "prominence_decades": float(prominence),
                    "individual_repetition_fraction": float(individual_fraction),
                    "bootstrap_detection_fraction": float(len(hits) / BOOTSTRAP_SAMPLES),
                    "bootstrap_q10_hz": float(np.quantile(hits, 0.1)) if len(hits) else None,
                    "bootstrap_q90_hz": float(np.quantile(hits, 0.9)) if len(hits) else None,
                    "passes_bootstrap_filter": len(hits) / BOOTSTRAP_SAMPLES >= MIN_BOOTSTRAP_SUPPORT,
                }
                group_detection_rows.append(row)
                detection_rows.append(row)
            accepted = np.asarray(
                [bool(row["passes_bootstrap_filter"]) for row in group_detection_rows]
            )
            detected_by_group[(family, condition)] = detected[accepted]

    pinned_theory = pinned_capillary_predictions()
    for family, prediction in pinned_theory.items():
        theory[family]["pinned"] = prediction

    group_rows: list[dict[str, object]] = []
    match_rows: list[dict[str, object]] = []
    for family in FAMILIES:
        for model, (radial_indices, predicted) in theory[family].items():
            for condition in CONDITIONS:
                detected = detected_by_group[(family, condition)]
                pairs = ordered_match(predicted, detected, MATCH_TOLERANCE_HZ)
                group_rows.append(summarize_group(model, family, condition, predicted, detected, pairs))
                detection_lookup = {
                    i: min(
                        (
                            r for r in detection_rows
                            if r["family"] == family
                            and r["condition"] == condition
                            and bool(r["passes_bootstrap_filter"])
                        ),
                        key=lambda r: abs(float(r["detected_hz"]) - float(value)),
                    )
                    for i, value in enumerate(detected)
                }
                for predicted_index, detected_index in pairs:
                    observed = float(detected[detected_index])
                    expected = float(predicted[predicted_index])
                    match_rows.append({
                        "model": model,
                        "family": family,
                        "condition": condition,
                        "radial_index": int(radial_indices[predicted_index]),
                        "predicted_hz": expected,
                        "detected_hz": observed,
                        "signed_error_hz": observed - expected,
                        "absolute_error_hz": abs(observed - expected),
                        "bootstrap_detection_fraction": detection_lookup[detected_index]["bootstrap_detection_fraction"],
                    })

    aggregate_rows = aggregate(group_rows, match_rows)
    condition_rows = aggregate_by_condition(group_rows, match_rows)
    prediction_rows = [
        {
            "model": model,
            "family": family,
            "radial_index": int(radial_index),
            "predicted_hz": float(predicted_hz),
        }
        for family in FAMILIES
        for model, (radial_indices, predicted) in theory[family].items()
        for radial_index, predicted_hz in zip(radial_indices, predicted)
    ]
    write_csv(OUT / "predicted_frequencies.csv", prediction_rows)
    write_csv(OUT / "detected_peaks.csv", detection_rows)
    write_csv(OUT / "matched_peaks.csv", match_rows)
    write_csv(OUT / "condition_family_metrics.csv", group_rows)
    write_csv(OUT / "condition_model_metrics.csv", condition_rows)
    write_csv(OUT / "aggregate_model_metrics.csv", aggregate_rows)

    boundary_tolerance_rows: list[dict[str, object]] = []
    for tolerance in [15.0, 20.0, 25.0, 30.0]:
        for model in ["capillary_only", "pinned"]:
            errors: list[float] = []
            n_predicted = 0
            n_detected = 0
            for family in FAMILIES:
                predicted = theory[family][model][1]
                for condition in CONDITIONS:
                    detected = detected_by_group[(family, condition)]
                    pairs = ordered_match(predicted, detected, tolerance)
                    errors.extend(
                        float(detected[j] - predicted[i]) for i, j in pairs
                    )
                    n_predicted += len(predicted)
                    n_detected += len(detected)
            error_array = np.asarray(errors)
            boundary_tolerance_rows.append({
                "match_tolerance_hz": tolerance,
                "model": model,
                "n_predicted": n_predicted,
                "n_detected": n_detected,
                "n_matched": len(errors),
                "prediction_coverage": len(errors) / n_predicted,
                "detection_coverage": len(errors) / n_detected,
                "pooled_mae_hz": float(np.mean(abs(error_array))),
                "pooled_rmse_hz": float(np.sqrt(np.mean(error_array**2))),
                "pooled_mean_signed_error_hz": float(np.mean(error_array)),
            })
    write_csv(OUT / "boundary_matching_tolerance.csv", boundary_tolerance_rows)

    sensitivity_rows: list[dict[str, object]] = []
    for prominence in [0.08, 0.12, 0.16]:
        sensitivity_detections = {
            key: detect_peaks(frequency, curve, prominence)[0]
            for key, curve in median_psd_by_group.items()
        }
        for tolerance in [15.0, 20.0, 25.0]:
            for model in MATCH_MODELS:
                errors: list[float] = []
                n_predicted = 0
                n_detected = 0
                for family in FAMILIES:
                    predicted = theory[family][model][1]
                    for condition in CONDITIONS:
                        detected = sensitivity_detections[(family, condition)]
                        pairs = ordered_match(predicted, detected, tolerance)
                        errors.extend(float(detected[j] - predicted[i]) for i, j in pairs)
                        n_predicted += len(predicted)
                        n_detected += len(detected)
                error_array = np.asarray(errors)
                sensitivity_rows.append({
                    "prominence_decades": prominence,
                    "match_tolerance_hz": tolerance,
                    "bootstrap_filter_applied": False,
                    "model": model,
                    "n_predicted": n_predicted,
                    "n_detected": n_detected,
                    "n_matched": len(errors),
                    "prediction_coverage": len(errors) / n_predicted,
                    "detection_coverage": len(errors) / n_detected,
                    "pooled_mae_hz": float(np.mean(abs(error_array))),
                    "pooled_rmse_hz": float(np.sqrt(np.mean(error_array**2))),
                    "pooled_mean_signed_error_hz": float(np.mean(error_array)),
                })
    write_csv(OUT / "detector_matching_sensitivity.csv", sensitivity_rows)

    configuration = {
        "source_cache": str(CACHE),
        "source_signature": source_signature,
        "conditions": CONDITIONS,
        "repetitions_per_condition": 16,
        "families": FAMILIES,
        "family_psd": "sum member-coordinate PSDs within repetition, then median over repetitions",
        "peak_detection": {
            "domain": "log10 PSD",
            "frequency_range_hz": [FMIN_HZ, FMAX_HZ],
            "prominence_decades": PROMINENCE_DECADES,
            "minimum_distance_bins": MIN_DISTANCE_BINS,
            "frequency_resolution_hz": resolution_hz,
            "sub_bin_refinement": "quadratic interpolation of log10 PSD",
        },
        "matching": {
            "method": "maximum-cardinality minimum-error ordered one-to-one assignment",
            "maximum_distance_hz": MATCH_TOLERANCE_HZ,
        },
        "stability": {
            "individual_and_bootstrap_tolerance_hz": PREVALENCE_TOLERANCE_HZ,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "minimum_bootstrap_detection_fraction": MIN_BOOTSTRAP_SUPPORT,
        },
        "physical_parameters": {
            "radius_m": RADIUS_M,
            "surface_tension_N_per_m": SIGMA_N_M,
            "density_kg_per_m3": RHO_KG_M3,
            "gravity_m_per_s2": GRAVITY_M_S2,
            "boundary_condition": "J_m prime(kR)=0; positive roots only",
        },
        "models": {
            "gravity_capillary": "omega^2 = g k + (sigma/rho) k^3",
            "capillary_only": "omega^2 = (sigma/rho) k^3",
            "pinned": "capillary-only anchored-line Rayleigh-Ritz problem",
        },
        "figure_theory_rows": {
            "sliding": "capillary-only positive roots of J_m prime(kR)=0",
            "pinned": "capillary-only anchored-line Rayleigh-Ritz problem",
            "pinned_trial_terms": PINNED_TRIAL_TERMS,
            "pinned_neumann_terms": PINNED_NEUMANN_TERMS,
            "pinned_quadrature_points": PINNED_QUADRATURE_POINTS,
        },
    }
    (OUT / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n")

    # Frequency-ladder plot. Marker size encodes bootstrap stability of each
    # detected peak; the peak positions themselves come from the full median.
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 8.2), sharex=True, layout="constrained")
    row_labels = ["sliding", "pinned"] + [c.replace("p", ".") + " Vpp" for c in CONDITIONS]
    row_y = np.arange(len(row_labels))[::-1]
    for axis, (family, info) in zip(axes, FAMILIES.items()):
        _, sliding_predictions = theory[family]["capillary_only"]
        pinned_predictions = theory[family]["pinned"][1]
        for value in sliding_predictions:
            axis.axvline(value, color="0.88", lw=0.6, zorder=0)
        axis.scatter(sliding_predictions, np.full_like(sliding_predictions, row_y[0]),
                     marker="x", s=35, color="black", lw=1.2, label="Predicted" if family == "m0" else None)
        axis.scatter(pinned_predictions, np.full_like(pinned_predictions, row_y[1]),
                     marker="+", s=42, color="0.35", lw=1.2)
        for condition_offset, condition in enumerate(CONDITIONS, start=2):
            rows = [
                r for r in detection_rows
                if r["family"] == family
                and r["condition"] == condition
                and bool(r["passes_bootstrap_filter"])
            ]
            values = np.array([float(r["detected_hz"]) for r in rows])
            stability = np.array([float(r["bootstrap_detection_fraction"]) for r in rows])
            axis.scatter(values, np.full_like(values, row_y[condition_offset]), marker="x",
                         s=22 + 48 * stability, color="#d55e00", alpha=0.45 + 0.55 * stability,
                         lw=1.2, label="Detected" if family == "m0" and condition_offset == 2 else None)
        axis.set_yticks(row_y, row_labels)
        axis.set_ylim(-0.6, len(row_labels) - 0.4)
        axis.set_xlim(FMIN_HZ, FMAX_HZ)
        axis.set_title(info["label"], loc="left", fontsize=11)
        axis.grid(axis="y", alpha=0.12)
    axes[-1].set_xlabel("Frequency [Hz]")
    handles = [
        plt.Line2D([], [], marker="x", ls="", color="black", label="Sliding contact-line prediction"),
        plt.Line2D([], [], marker="+", ls="", color="0.35", label="Pinned contact-line prediction"),
        plt.Line2D([], [], marker="x", ls="", color="#d55e00", label="Detected from median PSD"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    figure_base = FIG / "bessel_predicted_detected_peak_ladders"
    fig.savefig(figure_base.with_suffix(".pdf"))
    fig.savefig(figure_base.with_suffix(".png"), dpi=220)
    plt.close(fig)

    overall = [r for r in aggregate_rows if r["family"] == "all"]
    model_separations = np.concatenate([
        abs(theory[family]["gravity_capillary"][1] - theory[family]["capillary_only"][1])
        for family in FAMILIES
    ])
    report_lines = [
        "# Idealized circular-mode peak comparison",
        "",
        f"Fixed detector: log-PSD prominence {PROMINENCE_DECADES:.2f} decades, "
        f"minimum spacing {MIN_DISTANCE_BINS} bins ({MIN_DISTANCE_BINS*resolution_hz:.2f} Hz), "
        f"range {FMIN_HZ:.0f}–{FMAX_HZ:.0f} Hz.",
        f"One-to-one matching tolerance: {MATCH_TOLERANCE_HZ:.1f} Hz. Welch resolution: {resolution_hz:.3f} Hz.",
        f"Displayed and matched detections require at least {100*MIN_BOOTSTRAP_SUPPORT:.0f}% bootstrap support.",
        "",
        "| Model | Matched/predicted | Matched/detected | Pooled MAE [Hz] | RMSE [Hz] | Bias [Hz] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in overall:
        report_lines.append(
            f"| {MODEL_LABELS[str(row['model'])]} | {row['n_matched']}/{row['n_predicted']} "
            f"({100*float(row['prediction_coverage']):.1f}%) | {row['n_matched']}/{row['n_detected']} "
            f"({100*float(row['detection_coverage']):.1f}%) | {float(row['pooled_mae_hz']):.2f} | "
            f"{float(row['pooled_rmse_hz']):.2f} | {float(row['pooled_mean_signed_error_hz']):+.2f} |"
        )
    report_lines += [
        "",
        "Errors are conditional on one-to-one matches; coverage is reported alongside them.",
        "All models use the same independently detected peaks, frequency range and matching rule.",
        f"The sliding gravity-capillary and capillary-only variants differ by at most {np.max(model_separations):.2f} Hz "
        f"(median {np.median(model_separations):.2f} Hz), below the {resolution_hz:.2f} Hz Welch-bin spacing.",
        "",
        "## Boundary-condition tolerance sensitivity",
        "",
        "This comparison keeps the bootstrap-filtered detected peaks fixed and varies only the maximum assignment distance.",
        "",
        "| Tolerance [Hz] | Model | Matched/predicted | Matched/detected | MAE [Hz] | RMSE [Hz] |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in boundary_tolerance_rows:
        report_lines.append(
            f"| {float(row['match_tolerance_hz']):.0f} | {MODEL_LABELS[str(row['model'])]} | "
            f"{row['n_matched']}/{row['n_predicted']} "
            f"({100*float(row['prediction_coverage']):.1f}%) | "
            f"{row['n_matched']}/{row['n_detected']} "
            f"({100*float(row['detection_coverage']):.1f}%) | "
            f"{float(row['pooled_mae_hz']):.2f} | "
            f"{float(row['pooled_rmse_hz']):.2f} |"
        )
    report_lines += [
        "",
        "The boundary comparison is descriptive, not a formal significance test. The detector and nominal geometry remain modelling choices.",
        "",
        "## Forcing dependence (sliding, capillary-only model)",
        "",
        "| Forcing | Matched/predicted | MAE [Hz] | RMSE [Hz] | Bias [Hz] |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in condition_rows:
        if row["model"] != "capillary_only":
            continue
        report_lines.append(
            f"| {str(row['condition']).replace('p', '.')} Vpp | "
            f"{row['n_matched']}/{row['n_predicted']} "
            f"({100*float(row['prediction_coverage']):.1f}%) | "
            f"{float(row['pooled_mae_hz']):.2f} | {float(row['pooled_rmse_hz']):.2f} | "
            f"{float(row['pooled_mean_signed_error_hz']):+.2f} |"
        )
    (OUT / "summary.md").write_text("\n".join(report_lines) + "\n")
    print("\n".join(report_lines), flush=True)
    print(f"\nSaved figure: {figure_base.with_suffix('.pdf')}", flush=True)
    print(f"Saved quantitative outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
