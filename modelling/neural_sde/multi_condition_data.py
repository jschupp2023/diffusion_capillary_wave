"""Multi-Condition Remainder Dataset and Physical Energy Standardizer.

Standardizes remainder states z_a(t) and native frame velocities v_a(t) across
heterogeneous forcing levels (a in [0.07, 0.25] V_pp) so the TCN neural network
operates strictly in a dimensionless O(1) space:
    x_tilde_a(t) = z_a(t) / sigma_x(a)
    v_tilde_a(t) = (z_a(t) - z_a(t-1)) / sigma_v(a)
    eta(a) = sigma_v(a) / sigma_x(a)

For query/held-out forcing levels (e.g. 0p10, 0p18), sigma_x(a) and sigma_v(a)
are interpolated in log-space via monotonic cubic splines (PCHIP), preserving strict
positivity, monotonic energy growth, and stable recurrence.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
import torch
from torch import Tensor

from modelling.frequency_hybrid.bank_interpolator import (
    format_forcing_condition,
    parse_forcing_amplitude,
)


class MultiConditionStandardizer:
    """Manages modal standard deviations sigma_x(a) and sigma_v(a) across forcing."""

    def __init__(self, cond_state_sigmas: dict[float, np.ndarray],
                 cond_vel_sigmas: dict[float, np.ndarray]):
        if not cond_state_sigmas:
            raise ValueError("Must provide at least one condition sigma.")
        self.cond_floats = sorted(cond_state_sigmas.keys())
        self.rank = len(next(iter(cond_state_sigmas.values())))
        self.state_sigmas = {a: np.asarray(cond_state_sigmas[a], dtype=np.float64) for a in self.cond_floats}
        self.vel_sigmas = {a: np.asarray(cond_vel_sigmas[a], dtype=np.float64) for a in self.cond_floats}

        # Monotonic PCHIP interpolators in log-space
        if len(self.cond_floats) >= 2:
            a_arr = np.array(self.cond_floats, dtype=np.float64)
            log_state = np.log(np.maximum(np.array([self.state_sigmas[a] for a in self.cond_floats]), 1e-12))
            log_vel = np.log(np.maximum(np.array([self.vel_sigmas[a] for a in self.cond_floats]), 1e-12))
            self._pchip_log_state = PchipInterpolator(a_arr, log_state, axis=0)
            self._pchip_log_vel = PchipInterpolator(a_arr, log_vel, axis=0)
        else:
            self._pchip_log_state = None
            self._pchip_log_vel = None

    def get_state_sigma(self, cond: float | str) -> np.ndarray:
        a = parse_forcing_amplitude(cond)
        for known_a in self.cond_floats:
            if abs(a - known_a) < 1e-5:
                return self.state_sigmas[known_a].copy()
        if self._pchip_log_state is not None:
            return np.exp(self._pchip_log_state(a))
        return self.state_sigmas[self.cond_floats[0]].copy()

    def get_vel_sigma(self, cond: float | str) -> np.ndarray:
        a = parse_forcing_amplitude(cond)
        for known_a in self.cond_floats:
            if abs(a - known_a) < 1e-5:
                return self.vel_sigmas[known_a].copy()
        if self._pchip_log_vel is not None:
            return np.exp(self._pchip_log_vel(a))
        return self.vel_sigmas[self.cond_floats[0]].copy()

    def get_eta(self, cond: float | str) -> np.ndarray:
        """Step size ratio eta = sigma_v / sigma_x for dimensionless position update."""
        return self.get_vel_sigma(cond) / np.maximum(self.get_state_sigma(cond), 1e-12)

    def standardize_state(self, z: np.ndarray | Tensor, cond: float | str) -> np.ndarray | Tensor:
        s = self.get_state_sigma(cond)
        if isinstance(z, torch.Tensor):
            return z / torch.as_tensor(s, dtype=z.dtype, device=z.device)
        return z / s

    def standardize_vel(self, v: np.ndarray | Tensor, cond: float | str) -> np.ndarray | Tensor:
        sv = self.get_vel_sigma(cond)
        if isinstance(v, torch.Tensor):
            return v / torch.as_tensor(sv, dtype=v.dtype, device=v.device)
        return v / sv

    def unstandardize_state(self, z_tilde: np.ndarray | Tensor, cond: float | str) -> np.ndarray | Tensor:
        s = self.get_state_sigma(cond)
        if isinstance(z_tilde, torch.Tensor):
            return z_tilde * torch.as_tensor(s, dtype=z_tilde.dtype, device=z_tilde.device)
        return z_tilde * s


class MultiConditionRemainderDataset:
    """Multi-condition remainder dataset with stratified batch sampling."""

    def __init__(self, condition_manifests: dict[str, Path],
                 train_reps: Sequence[int] = tuple(range(1, 13)),
                 val_reps: Sequence[int] = (13, 14),
                 test_reps: Sequence[int] = (15, 16),
                 history_steps: int = 15):
        self.cond_keys = sorted(condition_manifests.keys(), key=parse_forcing_amplitude)
        self.cond_floats = [parse_forcing_amplitude(k) for k in self.cond_keys]
        self.history_steps = history_steps
        self.train_reps = tuple(train_reps)
        self.val_reps = tuple(val_reps)
        self.test_reps = tuple(test_reps)

        self.raw_data: dict[str, dict[str, list[np.ndarray]]] = {}
        cond_state_sigmas: dict[float, np.ndarray] = {}
        cond_vel_sigmas: dict[float, np.ndarray] = {}

        for cond_str, a in zip(self.cond_keys, self.cond_floats):
            man_path = condition_manifests[cond_str]
            with open(man_path) as f:
                man = json.load(f)
            dd = man_path.parent

            def load_rep_list(reps: Sequence[int]) -> list[np.ndarray]:
                seqs = []
                for r in reps:
                    key = next((k for k in man["records"] if re.search(r"(?:_rep|^rep)" + str(r) + r"$", k)), None)
                    if key is not None:
                        seqs.append(np.load(dd / man["records"][key]["files"]["remainder"]["path"]))
                return seqs

            t_seqs = load_rep_list(self.train_reps)
            v_seqs = load_rep_list(self.val_reps)
            te_seqs = load_rep_list(self.test_reps)

            if not t_seqs:
                raise ValueError(f"No training repetitions found for condition {cond_str}")

            self.raw_data[cond_str] = {"train": t_seqs, "val": v_seqs, "test": te_seqs}
            all_train = np.concatenate(t_seqs, axis=0)
            cond_state_sigmas[a] = np.std(all_train, axis=0)
            # Compute velocity standard deviations
            all_vel = np.concatenate([s[1:] - s[:-1] for s in t_seqs], axis=0)
            cond_vel_sigmas[a] = np.std(all_vel, axis=0)

        self.standardizer = MultiConditionStandardizer(cond_state_sigmas, cond_vel_sigmas)

        # Standardize state and velocity for each condition
        self.norm_data: dict[str, dict[str, list[np.ndarray]]] = {}
        self.norm_vel: dict[str, dict[str, list[np.ndarray]]] = {}
        for cond_str, a in zip(self.cond_keys, self.cond_floats):
            self.norm_data[cond_str] = {
                split: [self.standardizer.standardize_state(s, a).astype(np.float32) for s in seqs]
                for split, seqs in self.raw_data[cond_str].items()
            }
            self.norm_vel[cond_str] = {
                split: [self.standardizer.standardize_vel(s[1:] - s[:-1], a).astype(np.float32) for s in seqs]
                for split, seqs in self.raw_data[cond_str].items()
            }

    def sample_batch(self, split: str, batch_size: int, horizons: Sequence[int] = (2, 5, 10, 20),
                     rng: np.random.Generator | None = None, device: str = "cpu") -> dict[str, Any]:
        """Draw a balanced stratified minibatch across all training conditions."""
        if rng is None:
            rng = np.random.default_rng()

        max_h = max(horizons) if horizons else 1
        n_conds = len(self.cond_keys)
        per_cond = max(1, batch_size // n_conds)

        batch_curr, batch_next, batch_hist, batch_forcing, batch_eta = [], [], [], [], []
        target_vels = {h: [] for h in horizons}

        for cond_str, a in zip(self.cond_keys, self.cond_floats):
            seqs = self.norm_data[cond_str][split]
            vels = self.norm_vel[cond_str][split]
            eta = self.standardizer.get_eta(a).astype(np.float32)
            if not seqs:
                continue
            for _ in range(per_cond):
                rep_idx = int(rng.integers(len(seqs)))
                seq = seqs[rep_idx]
                vel = vels[rep_idx]
                t = int(rng.integers(self.history_steps, len(vel) - max_h - 1))

                batch_curr.append(seq[t])
                batch_next.append(seq[t + 1])
                batch_hist.append(seq[t - self.history_steps:t][::-1])
                batch_forcing.append([a])
                batch_eta.append(eta)

                for h in horizons:
                    target_vels[h].append(vel[t + h - 1])

        res = {
            "current_state": torch.tensor(np.stack(batch_curr), dtype=torch.float32, device=device),
            "next_state": torch.tensor(np.stack(batch_next), dtype=torch.float32, device=device),
            "history_states": torch.tensor(np.stack(batch_hist), dtype=torch.float32, device=device),
            "forcing_param": torch.tensor(np.stack(batch_forcing), dtype=torch.float32, device=device),
            "eta": torch.tensor(np.stack(batch_eta), dtype=torch.float32, device=device),
            "target_velocities": {h: torch.tensor(np.stack(target_vels[h]), dtype=torch.float32, device=device) for h in horizons},
        }
        return res
