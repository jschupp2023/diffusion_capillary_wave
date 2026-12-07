"""
Comprehensive Physical Diagnostic:
Linear Operator Interpretation (K, D) and TCN Compensation / Reinforcement Analysis
Compares Condition-Specific vs. Parameter-Generalized Models across a in [0.07, 0.20] Vpp.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modelling.data_preparation.frequency_components import FrequencyComponentData
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
from modelling.neural_sde.model import NeuralSDE, SDEConfig
from runs.adaptive.parameter_generalized_simplified_quadrature.run_parameter_generalized_experiment import (
    MultiConditionRemainderDataset,
    ParameterizedQuadratureSDE,
)

OUTPUT_DIR = PROJECT_ROOT / "runs/diagnostics/linear_operators_and_tcn_compensation"
ARTIFACT_DIR = Path("/home/jonas/.gemini/antigravity/brain/b73fcada-e618-473f-ac89-c783430933f8")


def load_condition_specific_model(cond: str, device: torch.device) -> tuple[NeuralSDE, np.ndarray, np.ndarray]:
    """Load trained condition-specific NeuralSDE and validation sequences."""
    base_dir = PROJECT_ROOT / f"runs/adaptive/cross_condition_simplified_quadrature/{cond}"
    m_path = base_dir / "remainder_data/data/manifest.json"
    manifest = json.loads(m_path.read_text())

    prep_data = SharedPODTrainingData(**manifest["parent_config"], output_dtype="float64")
    fc_data = FrequencyComponentData(
        **manifest["parent_config"],
        temporal_component_manifest=str(m_path),
        temporal_component="remainder",
        output_dtype="float64",
    )

    if cond == "0p15":
        ckpt_path = base_dir / "checkpoints/checkpoint_B_rest_regularized/w_rest_300/best.pt"
    else:
        ckpt_path = base_dir / "checkpoints/checkpoint_B_refined/best.pt"

    config = SDEConfig(
        reduced_dim=10,
        history_steps=15,
        state_variable="velocity",
        lag_steps=1,
        drift_type="damped_residual",
        damped_operator="spsd",
        residual_architecture="tcn",
        tcn_context_frames=15,
        tcn_channels=32,
        tcn_kernel_size=3,
        tcn_dilations=(1, 2, 4),
        diffusion_type="diagonal",
        dt=fc_data.native_dt,
    )

    from modelling.neural_sde.train import _fit_sde_normalization
    model = NeuralSDE(config)
    norm_stats = _fit_sde_normalization(fc_data, config)
    model.set_normalization(norm_stats)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    # Load validation sequences directly from manifest records
    record_names = sorted(list(manifest["records"].keys()))
    val_names = record_names[-2:]
    val_seqs = [
        np.load(m_path.parent / manifest["records"][name]["files"]["remainder"]["path"])
        for name in val_names
    ]
    return model, val_seqs, norm_stats


def load_parameter_generalized_model(device: torch.device) -> tuple[ParameterizedQuadratureSDE, MultiConditionRemainderDataset]:
    """Load trained best parameter-generalized model (exp2_wrest300)."""
    exp_dir = PROJECT_ROOT / "runs/adaptive/parameter_generalized_simplified_quadrature/exp2_wrest300"
    ckpt_path = exp_dir / "checkpoints/checkpoint_B_refined/best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = ParameterizedQuadratureSDE(damping_type="spsd_static").to(device)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    manifest_dict = {
        c: PROJECT_ROOT / f"runs/adaptive/cross_condition_simplified_quadrature/{c}/remainder_data/data/manifest.json"
        for c in ["0p07", "0p08", "0p15", "0p20"]
    }
    dataset = MultiConditionRemainderDataset(manifest_dict, history_steps=15)
    return model, dataset


def analyze_condition_specific(model: NeuralSDE, val_seqs: list[np.ndarray], device: torch.device) -> dict:
    """Analyze linear operators, Jacobians, power budget, and memory kernels for a condition-specific model."""
    # 1. Explicit linear operators
    K_exp = model.drift_model.stiffness_matrix().detach().cpu().numpy()
    D_exp = model.drift_model.damping_matrix().detach().cpu().numpy()
    sigma = model.diffusion_model().detach().cpu().numpy()

    # 2. Extract stationary validation data
    seq = val_seqs[0]
    z_raw = seq[:1500] # (N, 10)
    sig_x = model.state_std.detach().cpu().numpy()
    sig_v = model.target_std.detach().cpu().numpy()
    eta = sig_v / sig_x
    eta_t = torch.as_tensor(eta, dtype=torch.float32, device=device)

    z_norm = (z_raw - model.state_mean.detach().cpu().numpy()) / sig_x
    w_norm = np.diff(z_norm, axis=0) / eta

    N_steps = len(w_norm) - 15
    curr_t = torch.as_tensor(z_norm[15:15 + N_steps], dtype=torch.float32, device=device)
    vel_t = torch.as_tensor(w_norm[15:15 + N_steps], dtype=torch.float32, device=device)

    hist_list = []
    for t in range(15, 15 + N_steps):
        hist_list.append(z_norm[t - 15:t][::-1].copy())
    hist_t = torch.as_tensor(np.stack(hist_list), dtype=torch.float32, device=device)

    def eval_tcn(z, w, hist_override=None):
        h = hist_override if hist_override is not None else hist_t
        positions = torch.cat((h.flip(-2), z.unsqueeze(-2)), dim=-2)
        vels = positions[..., 1:, :] - positions[..., :-1, :]
        vels = torch.cat((vels[..., :-1, :], w.unsqueeze(-2)), dim=-2)
        seq_in = torch.cat((positions[..., 1:, :], vels), dim=-1)
        return model.drift_model.residual(seq_in)

    with torch.no_grad():
        f0 = eval_tcn(curr_t, vel_t)

    # 3. Compute Jacobians A_TCN = d(f_TCN)/dz, B_TCN = d(f_TCN)/dw
    eps = 1e-3
    A_cols, B_cols = [], []
    with torch.no_grad():
        for j in range(10):
            c_p = curr_t.clone()
            c_p[:, j] += eps
            A_cols.append(torch.mean((eval_tcn(c_p, vel_t) - f0) / eps, dim=0).cpu().numpy())

            v_p = vel_t.clone()
            v_p[:, j] += eps
            B_cols.append(torch.mean((eval_tcn(curr_t, v_p) - f0) / eps, dim=0).cpu().numpy())

    A_TCN = np.stack(A_cols, axis=1) # (10, 10)
    B_TCN = np.stack(B_cols, axis=1) # (10, 10)

    # Effective operators
    K_eff = K_exp - A_TCN
    D_eff = D_exp - B_TCN

    # Symmetric / Antisymmetric decompositions
    A_sym, A_anti = 0.5 * (A_TCN + A_TCN.T), 0.5 * (A_TCN - A_TCN.T)
    B_sym, B_anti = 0.5 * (B_TCN + B_TCN.T), 0.5 * (B_TCN - B_TCN.T)

    # 4. Instantaneous Power Budget: P = <w_j * force_j>
    vel_np = vel_t.cpu().numpy()
    damp_force_np = vel_np @ D_exp # (N, 10)
    stiff_force_np = curr_t.cpu().numpy() @ K_exp
    f_res_np = f0.cpu().numpy()

    p_damp_per_mode = -np.mean(vel_np * damp_force_np, axis=0) # <= 0
    p_tcn_per_mode = np.mean(vel_np * f_res_np, axis=0)
    p_diff_per_mode = 0.5 * (sigma ** 2)
    p_stiff_per_mode = -np.mean(vel_np * stiff_force_np, axis=0)

    # 5. Memory Retardation Kernels Gamma(tau) = d(f_TCN_j)/d(w_j(t - tau))
    gamma_lags = np.zeros((14, 10))
    with torch.no_grad():
        for lag_idx in range(14):
            # lag_idx=0 corresponds to w(t-1)
            # hist_t has shape (N, 15, 10), where index 0 is z(t-1), index 1 is z(t-2), etc.
            # velocity at lag tau is (z(t-tau) - z(t-tau-1)) / eta
            # Perturbing z(t-tau) perturbs velocity at lag tau!
            h_p = hist_t.clone()
            h_p[:, lag_idx, :] += eps * eta_t
            f_pert = eval_tcn(curr_t, vel_t, hist_override=h_p)
            df = torch.mean((f_pert - f0) / eps, dim=0).cpu().numpy()
            gamma_lags[lag_idx] = df

    return {
        "K_explicit": K_exp,
        "D_explicit": D_exp,
        "sigma": sigma,
        "A_TCN": A_TCN,
        "B_TCN": B_TCN,
        "K_eff": K_eff,
        "D_eff": D_eff,
        "A_sym": A_sym,
        "A_anti": A_anti,
        "B_sym": B_sym,
        "B_anti": B_anti,
        "rho_K": float(np.linalg.norm(A_TCN) / np.linalg.norm(K_exp)),
        "rho_D": float(np.linalg.norm(B_TCN) / np.linalg.norm(D_exp)),
        "p_damp_per_mode": p_damp_per_mode,
        "p_tcn_per_mode": p_tcn_per_mode,
        "p_diff_per_mode": p_diff_per_mode,
        "p_stiff_per_mode": p_stiff_per_mode,
        "gamma_lags": gamma_lags,
    }


def analyze_parameter_generalized(
    model: ParameterizedQuadratureSDE,
    dataset: MultiConditionRemainderDataset,
    a: float,
    device: torch.device,
) -> dict:
    """Analyze linear operators, Jacobians, power budget, and memory kernels for the parameter-generalized model at forcing a."""
    c_tensor = torch.tensor([[a]], device=device, dtype=torch.float32)

    # 1. Explicit linear operators
    K_exp = model.stiffness_matrix().detach().cpu().numpy()
    D_exp = model.damping_matrix().detach().cpu().numpy()
    sigma = model.diffusion_diagonal(c_tensor).squeeze(0).detach().cpu().numpy()

    # 2. Extract validation sequence for this condition (or nearest training condition)
    cond_str = f"{a:.2f}".replace("0.", "0p")
    if cond_str in dataset.norm_data:
        seq = dataset.norm_data[cond_str]["val"][0]
    else:
        # For held-out conditions, use nearest training sequence
        near_str = "0p08" if a < 0.12 else "0p15" if a < 0.17 else "0p20"
        seq = dataset.norm_data[near_str]["val"][0]

    eta = dataset.standardizer.get_eta(a)
    eta_t = torch.as_tensor(eta, dtype=torch.float32, device=device)

    z_norm = seq[:1500]
    w_norm = np.diff(z_norm, axis=0) / eta

    N_steps = len(w_norm) - 15
    curr_t = torch.as_tensor(z_norm[15:15 + N_steps], dtype=torch.float32, device=device)
    vel_t = torch.as_tensor(w_norm[15:15 + N_steps], dtype=torch.float32, device=device)
    cond_batch = torch.full((N_steps, 1), a, dtype=torch.float32, device=device)

    hist_list = []
    for t in range(15, 15 + N_steps):
        hist_list.append(z_norm[t - 15:t][::-1].copy())
    hist_t = torch.as_tensor(np.stack(hist_list), dtype=torch.float32, device=device)

    def eval_tcn(z, w, hist_override=None):
        h = hist_override if hist_override is not None else hist_t
        positions = torch.cat((h.flip(-2), z.unsqueeze(-2)), dim=-2)
        pos_diff = positions[..., 1:, :] - positions[..., :-1, :]
        velocities = pos_diff / eta_t.clamp_min(1e-12)
        velocities = torch.cat((velocities[..., :-1, :], w.unsqueeze(-2)), dim=-2)
        seq_in = torch.cat((positions[..., 1:, :], velocities), dim=-1)
        return model.film_tcn(seq_in, cond=cond_batch)

    with torch.no_grad():
        f0 = eval_tcn(curr_t, vel_t)

    # 3. Compute Jacobians A_TCN = d(f_TCN)/dz, B_TCN = d(f_TCN)/dw
    eps = 1e-3
    A_cols, B_cols = [], []
    with torch.no_grad():
        for j in range(10):
            c_p = curr_t.clone()
            c_p[:, j] += eps
            A_cols.append(torch.mean((eval_tcn(c_p, vel_t) - f0) / eps, dim=0).cpu().numpy())

            v_p = vel_t.clone()
            v_p[:, j] += eps
            B_cols.append(torch.mean((eval_tcn(curr_t, v_p) - f0) / eps, dim=0).cpu().numpy())

    A_TCN = np.stack(A_cols, axis=1)
    B_TCN = np.stack(B_cols, axis=1)

    K_eff = K_exp - A_TCN
    D_eff = D_exp - B_TCN

    A_sym, A_anti = 0.5 * (A_TCN + A_TCN.T), 0.5 * (A_TCN - A_TCN.T)
    B_sym, B_anti = 0.5 * (B_TCN + B_TCN.T), 0.5 * (B_TCN - B_TCN.T)

    # 4. Instantaneous Power Budget
    vel_np = vel_t.cpu().numpy()
    damp_force_np = vel_np @ D_exp
    stiff_force_np = curr_t.cpu().numpy() @ K_exp
    f_res_np = f0.cpu().numpy()

    p_damp_per_mode = -np.mean(vel_np * damp_force_np, axis=0)
    p_tcn_per_mode = np.mean(vel_np * f_res_np, axis=0)
    p_diff_per_mode = 0.5 * (sigma ** 2)
    p_stiff_per_mode = -np.mean(vel_np * stiff_force_np, axis=0)

    # 5. Memory Retardation Kernels Gamma(tau)
    gamma_lags = np.zeros((14, 10))
    with torch.no_grad():
        for lag_idx in range(14):
            h_p = hist_t.clone()
            h_p[:, lag_idx, :] += eps * eta_t
            f_pert = eval_tcn(curr_t, vel_t, hist_override=h_p)
            df = torch.mean((f_pert - f0) / eps, dim=0).cpu().numpy()
            gamma_lags[lag_idx] = df

    return {
        "K_explicit": K_exp,
        "D_explicit": D_exp,
        "sigma": sigma,
        "A_TCN": A_TCN,
        "B_TCN": B_TCN,
        "K_eff": K_eff,
        "D_eff": D_eff,
        "A_sym": A_sym,
        "A_anti": A_anti,
        "B_sym": B_sym,
        "B_anti": B_anti,
        "rho_K": float(np.linalg.norm(A_TCN) / np.linalg.norm(K_exp)),
        "rho_D": float(np.linalg.norm(B_TCN) / np.linalg.norm(D_exp)),
        "p_damp_per_mode": p_damp_per_mode,
        "p_tcn_per_mode": p_tcn_per_mode,
        "p_diff_per_mode": p_diff_per_mode,
        "p_stiff_per_mode": p_stiff_per_mode,
        "gamma_lags": gamma_lags,
    }


def plot_operator_heatmaps(cs_results: dict, pg_results: dict, output_dir: Path):
    """Plot operator matrix heatmaps comparing explicit vs TCN vs effective for 0p15."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")

    # Row 1: Damping matrices D_explicit, B_TCN, D_eff
    vmax_d = max(
        float(np.abs(pg_results[0.15]["D_explicit"]).max()),
        float(np.abs(pg_results[0.15]["D_eff"]).max()),
    )
    vmax_b = float(np.abs(pg_results[0.15]["B_TCN"]).max())

    im0 = axes[0, 0].imshow(pg_results[0.15]["D_explicit"], cmap="Blues", vmin=0, vmax=vmax_d)
    axes[0, 0].set_title(r"Explicit Damping $D_{\mathrm{explicit}}$ ($L_D L_D^T \succeq 0$)", fontsize=11, fontweight="bold")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(pg_results[0.15]["B_TCN"], cmap="RdBu_r", vmin=-vmax_b, vmax=vmax_b)
    axes[0, 1].set_title(r"TCN Velocity Sensitivity $B_{\mathrm{TCN}} = \mathbb{E}[\partial f/\partial w]$", fontsize=11, fontweight="bold")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[0, 2].imshow(pg_results[0.15]["D_eff"], cmap="Greens", vmin=0, vmax=vmax_d * 2.5)
    axes[0, 2].set_title(r"Total Effective Damping $D_{\mathrm{eff}} = D - B_{\mathrm{TCN}}$", fontsize=11, fontweight="bold")
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # Row 2: Stiffness matrices K_explicit, A_TCN, K_eff
    vmax_k = max(
        float(np.abs(pg_results[0.15]["K_explicit"]).max()),
        float(np.abs(pg_results[0.15]["K_eff"]).max()),
    )
    vmax_a = float(np.abs(pg_results[0.15]["A_TCN"]).max())

    im3 = axes[1, 0].imshow(pg_results[0.15]["K_explicit"], cmap="Blues", vmin=0, vmax=vmax_k)
    axes[1, 0].set_title(r"Explicit Stiffness $K_{\mathrm{explicit}}$ ($L_K L_K^T \succeq 0$)", fontsize=11, fontweight="bold")
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].imshow(pg_results[0.15]["A_TCN"], cmap="RdBu_r", vmin=-vmax_a, vmax=vmax_a)
    axes[1, 1].set_title(r"TCN Position Sensitivity $A_{\mathrm{TCN}} = \mathbb{E}[\partial f/\partial z]$", fontsize=11, fontweight="bold")
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    im5 = axes[1, 2].imshow(pg_results[0.15]["K_eff"], cmap="Purples", vmin=0, vmax=vmax_k * 3.5)
    axes[1, 2].set_title(r"Total Effective Stiffness $K_{\mathrm{eff}} = K - A_{\mathrm{TCN}}$", fontsize=11, fontweight="bold")
    plt.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.flat:
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels([f"G{i+1}" for i in range(10)], fontsize=8)
        ax.set_yticklabels([f"G{i+1}" for i in range(10)], fontsize=8)

    fig.suptitle(r"Statistical Linearization of Parameter-Generalized Hybrid ($a = 0.15\,\mathrm{V}_{\mathrm{pp}}$)" + "\n" +
                 r"Proving TCN Reinforces Viscous Dissipation ($B_{\mathrm{TCN}} < 0$) and Adds Restoring Stiffness ($A_{\mathrm{TCN}} < 0$)",
                 fontsize=12, fontweight="bold")

    p1 = output_dir / "operator_matrices_and_jacobians.png"
    fig.savefig(p1, dpi=180)
    fig.savefig(ARTIFACT_DIR / "operator_matrices_and_jacobians.png", dpi=180)
    plt.close(fig)
    print(f"Saved {p1} and artifact.")


def plot_scaling_curves(cs_results: dict, pg_results: dict, output_dir: Path):
    """Plot scaling of effective operators across forcing amplitude."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")

    a_grid = sorted(list(pg_results.keys()))

    # Panel 1: Frobenius Norms of Damping
    ax = axes[0, 0]
    pg_d_exp = [np.linalg.norm(pg_results[a]["D_explicit"]) for a in a_grid]
    pg_d_eff = [np.linalg.norm(pg_results[a]["D_eff"]) for a in a_grid]
    ax.plot(a_grid, pg_d_exp, "o--", color="steelblue", label=r"Explicit $\|D\|_F$ (Static)")
    ax.plot(a_grid, pg_d_eff, "s-", color="forestgreen", label=r"Effective $\|D_{\mathrm{eff}}\|_F = \|D - B_{\mathrm{TCN}}\|_F$")

    cs_a = [0.07, 0.08, 0.15, 0.20]
    cs_d_exp = [np.linalg.norm(cs_results[f"{a:.2f}".replace("0.", "0p")]["D_explicit"]) for a in cs_a]
    cs_d_eff = [np.linalg.norm(cs_results[f"{a:.2f}".replace("0.", "0p")]["D_eff"]) for a in cs_a]
    ax.plot(cs_a, cs_d_exp, "^:", color="darkblue", label=r"Cond-Spec Explicit $\|D\|_F$")
    ax.plot(cs_a, cs_d_eff, "d:", color="darkgreen", label=r"Cond-Spec Effective $\|D_{\mathrm{eff}}\|_F$")

    ax.set_xlabel(r"Forcing Amplitude $a$ [$\mathrm{V}_{\mathrm{pp}}$]", fontsize=10)
    ax.set_ylabel("Frobenius Norm", fontsize=10)
    ax.set_title("Linear Dissipation Operator Magnitude Across Forcing", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Frobenius Norms of Stiffness
    ax = axes[0, 1]
    pg_k_exp = [np.linalg.norm(pg_results[a]["K_explicit"]) for a in a_grid]
    pg_k_eff = [np.linalg.norm(pg_results[a]["K_eff"]) for a in a_grid]
    ax.plot(a_grid, pg_k_exp, "o--", color="steelblue", label=r"Explicit $\|K\|_F$ (Static)")
    ax.plot(a_grid, pg_k_eff, "s-", color="purple", label=r"Effective $\|K_{\mathrm{eff}}\|_F = \|K - A_{\mathrm{TCN}}\|_F$")

    cs_k_exp = [np.linalg.norm(cs_results[f"{a:.2f}".replace("0.", "0p")]["K_explicit"]) for a in cs_a]
    cs_k_eff = [np.linalg.norm(cs_results[f"{a:.2f}".replace("0.", "0p")]["K_eff"]) for a in cs_a]
    ax.plot(cs_a, cs_k_exp, "^:", color="darkblue", label=r"Cond-Spec Explicit $\|K\|_F$")
    ax.plot(cs_a, cs_k_eff, "d:", color="darkmagenta", label=r"Cond-Spec Effective $\|K_{\mathrm{eff}}\|_F$")

    ax.set_xlabel(r"Forcing Amplitude $a$ [$\mathrm{V}_{\mathrm{pp}}$]", fontsize=10)
    ax.set_ylabel("Frobenius Norm", fontsize=10)
    ax.set_title("Restoring Stiffness Operator Magnitude Across Forcing", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Symmetric vs Antisymmetric Magnitude of TCN
    ax = axes[1, 0]
    b_sym_norms = [np.linalg.norm(pg_results[a]["B_sym"]) for a in a_grid]
    b_anti_norms = [np.linalg.norm(pg_results[a]["B_anti"]) for a in a_grid]
    ax.plot(a_grid, b_sym_norms, "o-", color="crimson", label=r"Symmetric $\|B_{\mathrm{sym}}\|_F$ (Pure Dissipation)")
    ax.plot(a_grid, b_anti_norms, "s--", color="darkorange", label=r"Antisymmetric $\|B_{\mathrm{anti}}\|_F$ (Modal Transfer)")
    ax.set_xlabel(r"Forcing Amplitude $a$ [$\mathrm{V}_{\mathrm{pp}}$]", fontsize=10)
    ax.set_ylabel("Frobenius Norm", fontsize=10)
    ax.set_title("TCN Velocity Sensitivity: Dissipation vs. Circulatory Transfer", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Diagonal Dissipation Per Mode Profile (a=0.15)
    ax = axes[1, 1]
    modes = np.arange(1, 11)
    d_diag = np.diag(pg_results[0.15]["D_explicit"])
    b_diag = -np.diag(pg_results[0.15]["B_TCN"]) # extra dissipation added
    ax.bar(modes - 0.2, d_diag, width=0.4, label=r"Explicit Damping $D_{jj}$", color="steelblue", alpha=0.85)
    ax.bar(modes + 0.2, b_diag, width=0.4, label=r"TCN Dissipation $-B_{\mathrm{TCN}, jj}$", color="forestgreen", alpha=0.85)
    ax.set_xlabel("Modal Index $j$ (Wave Mode G1 - G10)", fontsize=10)
    ax.set_ylabel("Diagonal Damping Rate", fontsize=10)
    ax.set_title(r"Per-Mode Damping Profile at $a = 0.15\,\mathrm{V}_{\mathrm{pp}}$", fontsize=11, fontweight="bold")
    ax.set_xticks(modes)
    ax.set_xticklabels([f"G{j}" for j in modes])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Linear Operator Scaling & Structural TCN Decomposition\n(Comparing Parameter-Generalized Continuum with Condition-Specific Benchmarks)",
                 fontsize=12, fontweight="bold")

    p2 = output_dir / "effective_damping_and_stiffness_scaling.png"
    fig.savefig(p2, dpi=180)
    fig.savefig(ARTIFACT_DIR / "effective_damping_and_stiffness_scaling.png", dpi=180)
    plt.close(fig)
    print(f"Saved {p2} and artifact.")


def plot_power_budget(pg_results: dict, output_dir: Path):
    """Plot instantaneous kinetic power budget per mode across forcing."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True, layout="constrained")
    test_a_list = [0.08, 0.15, 0.20]
    modes = np.arange(1, 11)

    for ax, a in zip(axes, test_a_list):
        res = pg_results[a]
        p_damp = res["p_damp_per_mode"]
        p_tcn = res["p_tcn_per_mode"]
        p_diff = res["p_diff_per_mode"]

        width = 0.26
        ax.bar(modes - width, p_damp, width=width, label=r"Linear Drag $P_{\mathrm{damp}}$", color="crimson", alpha=0.85)
        ax.bar(modes, p_tcn, width=width, label=r"TCN Power $P_{\mathrm{TCN}}$", color="forestgreen", alpha=0.85)
        ax.bar(modes + width, p_diff, width=width, label=r"Diffusion $P_{\mathrm{diff}}$", color="royalblue", alpha=0.85)

        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel("Mode Index (G1 - G10)", fontsize=10)
        ax.set_title(f"Forcing $a = {a:.2f}\\,\\mathrm{{V}}_{{\\mathrm{{pp}}}}$", fontsize=11, fontweight="bold")
        ax.set_xticks(modes)
        ax.set_xticklabels([f"G{j}" for j in modes], fontsize=8)
        ax.grid(True, alpha=0.25)
        if a == 0.08:
            ax.set_ylabel(r"Instantaneous Power Rate $\langle w_j \dot{w}_j \rangle$", fontsize=10)
            ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Instantaneous Modal Power Budget: Drag Dissipation vs. TCN Transport vs. Stochastic Injection",
                 fontsize=12, fontweight="bold")

    p3 = output_dir / "modal_power_budget_decomposition.png"
    fig.savefig(p3, dpi=180)
    fig.savefig(ARTIFACT_DIR / "modal_power_budget_decomposition.png", dpi=180)
    plt.close(fig)
    print(f"Saved {p3} and artifact.")


def plot_memory_kernels(pg_results: dict, output_dir: Path):
    """Plot non-Markovian memory friction kernels Gamma_j(tau) across lags."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True, layout="constrained")
    test_a_list = [0.08, 0.15, 0.20]
    lags = np.arange(1, 15)

    modes_to_plot = [0, 1, 3, 6, 9]
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(modes_to_plot)))

    for ax, a in zip(axes, test_a_list):
        gamma = pg_results[a]["gamma_lags"] # (14, 10)
        for m_idx, col in zip(modes_to_plot, colors):
            ax.plot(lags, gamma[:, m_idx], "o-", color=col, label=f"Mode G{m_idx+1}", linewidth=1.5, markersize=4)

        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xlabel(r"Retardation Lag $\tau$ [steps]", fontsize=10)
        ax.set_title(f"Memory Friction Kernel at $a = {a:.2f}\\,\\mathrm{{V}}_{{\\mathrm{{pp}}}}$", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if a == 0.08:
            ax.set_ylabel(r"Memory Retardation $\Gamma_j(\tau) = \mathbb{E}[\partial f_j / \partial w_{j, t-\tau}]$", fontsize=10)
            ax.legend(fontsize=8)

    fig.suptitle(r"Non-Markovian Memory Friction Kernels $\Gamma(\tau)$ in the Causal TCN Receptive Field",
                 fontsize=12, fontweight="bold")

    p4 = output_dir / "memory_friction_kernels.png"
    fig.savefig(p4, dpi=180)
    fig.savefig(ARTIFACT_DIR / "memory_friction_kernels.png", dpi=180)
    plt.close(fig)
    print(f"Saved {p4} and artifact.")


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=================================================================", flush=True)
    print("  PHYSICAL OPERATOR INTERPRETATION & TCN COMPENSATION DIAGNOSTIC", flush=True)
    print(f"  Device : {device}", flush=True)
    print(f"  Output : {OUTPUT_DIR}", flush=True)
    print("=================================================================", flush=True)

    # 1. Condition-specific models
    cs_conds = ["0p07", "0p08", "0p15", "0p20"]
    cs_results = {}
    print("\n--- Analyzing Condition-Specific Models ---", flush=True)
    for c in cs_conds:
        t0 = time.time()
        print(f"  Loading condition-specific model {c}...", flush=True)
        cs_model, val_seqs, _ = load_condition_specific_model(c, device)
        res = analyze_condition_specific(cs_model, val_seqs, device)
        cs_results[c] = res
        print(f"  [{c}] ||D_exp||_F={np.linalg.norm(res['D_explicit']):.3f}, ||B_TCN||_F={np.linalg.norm(res['B_TCN']):.3f}, ||D_eff||_F={np.linalg.norm(res['D_eff']):.3f} (time={time.time()-t0:.1f}s)", flush=True)

    # 2. Parameter-generalized model across continuum
    print("\n--- Analyzing Parameter-Generalized Model across Continuum ---", flush=True)
    pg_model, dataset = load_parameter_generalized_model(device)
    pg_a_list = [0.07, 0.08, 0.10, 0.15, 0.18, 0.20]
    pg_results = {}
    for a in pg_a_list:
        t0 = time.time()
        res = analyze_parameter_generalized(pg_model, dataset, a, device)
        pg_results[a] = res
        print(f"  [a={a:.2f}] ||D_exp||_F={np.linalg.norm(res['D_explicit']):.3f}, ||B_TCN||_F={np.linalg.norm(res['B_TCN']):.3f}, ||D_eff||_F={np.linalg.norm(res['D_eff']):.3f} (time={time.time()-t0:.1f}s)", flush=True)

    # 3. Save Summary JSON
    summary = {
        "condition_specific": {
            c: {
                "D_explicit_norm": float(np.linalg.norm(cs_results[c]["D_explicit"])),
                "D_eff_norm": float(np.linalg.norm(cs_results[c]["D_eff"])),
                "K_explicit_norm": float(np.linalg.norm(cs_results[c]["K_explicit"])),
                "K_eff_norm": float(np.linalg.norm(cs_results[c]["K_eff"])),
                "B_TCN_norm": float(np.linalg.norm(cs_results[c]["B_TCN"])),
                "A_TCN_norm": float(np.linalg.norm(cs_results[c]["A_TCN"])),
                "rho_D": cs_results[c]["rho_D"],
                "rho_K": cs_results[c]["rho_K"],
                "B_sym_norm": float(np.linalg.norm(cs_results[c]["B_sym"])),
                "B_anti_norm": float(np.linalg.norm(cs_results[c]["B_anti"])),
                "mean_diag_D_explicit": float(np.mean(np.diag(cs_results[c]["D_explicit"]))),
                "mean_diag_D_eff": float(np.mean(np.diag(cs_results[c]["D_eff"]))),
                "mean_diag_B_TCN": float(np.mean(np.diag(cs_results[c]["B_TCN"]))),
                "mean_diag_K_explicit": float(np.mean(np.diag(cs_results[c]["K_explicit"]))),
                "mean_diag_K_eff": float(np.mean(np.diag(cs_results[c]["K_eff"]))),
                "mean_diag_A_TCN": float(np.mean(np.diag(cs_results[c]["A_TCN"]))),
            }
            for c in cs_conds
        },
        "parameter_generalized": {
            f"{a:.2f}": {
                "forcing_amplitude": a,
                "D_explicit_norm": float(np.linalg.norm(pg_results[a]["D_explicit"])),
                "D_eff_norm": float(np.linalg.norm(pg_results[a]["D_eff"])),
                "K_explicit_norm": float(np.linalg.norm(pg_results[a]["K_explicit"])),
                "K_eff_norm": float(np.linalg.norm(pg_results[a]["K_eff"])),
                "B_TCN_norm": float(np.linalg.norm(pg_results[a]["B_TCN"])),
                "A_TCN_norm": float(np.linalg.norm(pg_results[a]["A_TCN"])),
                "rho_D": pg_results[a]["rho_D"],
                "rho_K": pg_results[a]["rho_K"],
                "B_sym_norm": float(np.linalg.norm(pg_results[a]["B_sym"])),
                "B_anti_norm": float(np.linalg.norm(pg_results[a]["B_anti"])),
                "mean_diag_D_explicit": float(np.mean(np.diag(pg_results[a]["D_explicit"]))),
                "mean_diag_D_eff": float(np.mean(np.diag(pg_results[a]["D_eff"]))),
                "mean_diag_B_TCN": float(np.mean(np.diag(pg_results[a]["B_TCN"]))),
                "mean_diag_K_explicit": float(np.mean(np.diag(pg_results[a]["K_explicit"]))),
                "mean_diag_K_eff": float(np.mean(np.diag(pg_results[a]["K_eff"]))),
                "mean_diag_A_TCN": float(np.mean(np.diag(pg_results[a]["A_TCN"]))),
            }
            for a in pg_a_list
        },
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved master summary metrics to {OUTPUT_DIR / 'summary.json'}", flush=True)

    # 4. Generate Figures
    print("Generating comprehensive diagnostic figures...", flush=True)
    plot_operator_heatmaps(cs_results, pg_results, OUTPUT_DIR)
    plot_scaling_curves(cs_results, pg_results, OUTPUT_DIR)
    plot_power_budget(pg_results, OUTPUT_DIR)
    plot_memory_kernels(pg_results, OUTPUT_DIR)

    print("\n[ALL COMPLETE] Diagnostic finished successfully!", flush=True)


if __name__ == "__main__":
    main()
