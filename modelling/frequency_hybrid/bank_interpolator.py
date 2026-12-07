"""Linear Bessel Bank Interpolator across forcing conditions.

Given physics-locked 3-Family Bessel oscillator banks fitted at discrete training
conditions (e.g. 0p07, 0p08, 0p15, 0p20), this module interpolates the continuous
forcing dependence:
  - Bessel frequencies f_{m,n}: strictly invariant (eigenvalues of Bessel problem)
  - Spatial mode vectors v_i: invariant across forcing
  - Linear damping gamma_i(a): interpolated via monotonic cubic spline (PCHIP)
  - Driving innovation factor_i(a): interpolated via log-space PCHIP (preserving positivity)
  - Innovation covariance cov_i(a) = factor_i(a)^2

For query conditions matching training points, it recovers the fitted parameters exactly.
For unseen interior conditions (e.g. 0p10, 0p18), it predicts the linear oscillator bank
without retraining or accessing the target coordinates.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator


def parse_forcing_amplitude(cond: str | float) -> float:
    """Convert condition string (e.g. '0p08', '0p15', '0.08') to float."""
    if isinstance(cond, (int, float)):
        return float(cond)
    clean = cond.strip().lower()
    if "p" in clean:
        clean = clean.replace("p", ".")
    match = re.search(r"[-+]?\d*\.\d+|\d+", clean)
    if not match:
        raise ValueError(f"Could not parse forcing amplitude from: {cond}")
    return float(match.group())


def format_forcing_condition(val: float) -> str:
    """Convert float forcing (e.g. 0.08) to canonical condition string '0p08'."""
    s = f"{val:.4f}".rstrip("0").rstrip(".")
    if "." in s:
        parts = s.split(".")
        return f"{parts[0]}p{parts[1]}"
    return f"{s}p0"


class BesselBankInterpolator:
    """Interpolates Bessel oscillator bank parameters across forcing amplitudes."""

    def __init__(self, training_banks: dict[float, Path]):
        """
        training_banks: mapping from forcing float (e.g. 0.08) to oscillator dir.
        """
        if len(training_banks) < 1:
            raise ValueError("Must provide at least one training bank.")
        self.cond_floats = sorted(training_banks.keys())
        self.banks: dict[float, list[dict]] = {}
        self.bank_npz: dict[float, list[dict[str, np.ndarray]]] = {}

        for a in self.cond_floats:
            osc_dir = training_banks[a]
            summary_path = osc_dir / "summary.json"
            if not summary_path.exists():
                raise FileNotFoundError(f"Missing summary.json in {osc_dir}")
            with open(summary_path) as f:
                self.banks[a] = json.load(f)["bands"]

            n_bands = len(self.banks[a])
            npz_list = []
            for i in range(n_bands):
                p = osc_dir / f"band_{i:02d}.npz"
                with np.load(p) as data:
                    npz_list.append({k: data[k] for k in data.files})
            self.bank_npz[a] = npz_list

        self.n_bands = len(self.banks[self.cond_floats[0]])
        # Verify consistent band count across all training banks
        for a in self.cond_floats:
            if len(self.banks[a]) != self.n_bands:
                raise ValueError(f"Bank for {a} has {len(self.banks[a])} bands, expected {self.n_bands}")

    def interpolate(self, query_a: float, output_dir: Path) -> Path:
        """Generate a complete oscillator bank for query_a, saving to output_dir."""
        output_dir.mkdir(parents=True, exist_ok=True)

        # If query_a matches a training point within 1e-5, copy or link it directly
        for a in self.cond_floats:
            if abs(query_a - a) < 1e-5:
                # Direct match
                ref_dir = output_dir.parent / f"_ref_{a}"
                # Write exact copies
                for i in range(self.n_bands):
                    np.savez_compressed(output_dir / f"band_{i:02d}.npz", **self.bank_npz[a][i])
                summary_data = {
                    "experiment": format_forcing_condition(query_a),
                    "type": "bessel_locked_3family_v2_interpolated",
                    "source": "exact_training_match",
                    "forcing_amplitude_v": query_a,
                    "n_total_oscillators": self.n_bands,
                    "bands": self.banks[a],
                }
                with open(output_dir / "summary.json", "w") as f:
                    json.dump(summary_data, f, indent=2)
                return output_dir

        # Multi-point interpolation
        # Choose nearest training bank as spatial template
        nearest_a = min(self.cond_floats, key=lambda a: abs(a - query_a))
        ref_summary = self.banks[nearest_a]

        interpolated_bands_summary = []
        a_arr = np.asarray(self.cond_floats, dtype=np.float64)

        for i in range(self.n_bands):
            gammas = np.array([self.bank_npz[a][i]["gamma_per_second"].item() for a in self.cond_floats])
            factors = np.array([abs(self.bank_npz[a][i]["coefficient_factor"].item()) for a in self.cond_floats])
            meas_vars = np.array([self.banks[a][i].get("meas_var", factors[idx] ** 2) for idx, a in enumerate(self.cond_floats)])

            if len(self.cond_floats) >= 2:
                # Monotonic PCHIP interpolation
                pchip_gamma = PchipInterpolator(a_arr, gammas)
                pchip_log_factor = PchipInterpolator(a_arr, np.log(np.maximum(factors, 1e-12)))
                pchip_log_var = PchipInterpolator(a_arr, np.log(np.maximum(meas_vars, 1e-12)))

                q_gamma = float(pchip_gamma(query_a))
                q_factor = float(np.exp(pchip_log_factor(query_a)))
                q_var = float(np.exp(pchip_log_var(query_a)))
            else:
                q_gamma = float(gammas[0])
                q_factor = float(factors[0])
                q_var = float(meas_vars[0])

            # Ensure physical bounds (damping > 0)
            q_gamma = max(q_gamma, 1.0)
            q_cov = q_factor ** 2

            # Build npz dict from template
            template_npz = {k: v.copy() for k, v in self.bank_npz[nearest_a][i].items()}
            template_npz["gamma_per_second"] = np.array(q_gamma, dtype=np.float64)
            template_npz["coefficient_factor"] = np.array([[q_factor + 0.0j]], dtype=np.complex128)
            template_npz["coefficient_covariance"] = np.array([[q_cov + 0.0j]], dtype=np.complex128)

            np.savez_compressed(output_dir / f"band_{i:02d}.npz", **template_npz)

            row = dict(ref_summary[i])
            row["shared_gamma_per_second"] = q_gamma
            row["meas_var"] = q_var
            interpolated_bands_summary.append(row)

        summary_data = {
            "experiment": format_forcing_condition(query_a),
            "type": "bessel_locked_3family_v2_interpolated",
            "source": f"pchip_interpolation_from_{len(self.cond_floats)}_conditions",
            "forcing_amplitude_v": query_a,
            "training_conditions": self.cond_floats,
            "n_total_oscillators": self.n_bands,
            "bands": interpolated_bands_summary,
        }
        with open(output_dir / "summary.json", "w") as f:
            json.dump(summary_data, f, indent=2)

        return output_dir
