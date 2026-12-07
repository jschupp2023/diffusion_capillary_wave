#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

def extract_stats(seed_dict):
    modal, h12, p12, energy, center, acf, g1_1520 = [], [], [], [], [], [], []
    val_modal, test_modal, test_energy = [], [], []

    for s_key, s in seed_dict.items():
        modal.append(s["mean_modal_rmse_db"])
        h12.append(s["handoff_1000_2000_mean_rmse_db"])
        p12.append(s["handoff_1000_2000_median_power_ratio"])
        energy.append(s["capillary_energy_ratio_to_training_median"])
        acf.append(s["mean_velocity_acf_rmse"])

        if "center_psd_rmse_db" in s:
            center.append(s["center_psd_rmse_db"])
        elif "center_psd" in s and isinstance(s["center_psd"], dict):
            center.append(s["center_psd"]["rmse_db"])

        if "g1_power_ratios" in s:
            g1_1520.append(s["g1_power_ratios"]["1500_2000_hz"])
        elif "per_mode_1500_2000" in s and "G1" in s["per_mode_1500_2000"]:
            g1_1520.append(s["per_mode_1500_2000"]["G1"])

        if "validation_metrics" in s:
            val_modal.append(s["validation_metrics"]["mean_modal_rmse_db"])
        if "locked_test_metrics" in s:
            test_modal.append(s["locked_test_metrics"]["mean_modal_rmse_db"])
            test_energy.append(s["locked_test_metrics"]["capillary_energy_ratio"])

    return {
        "modal_mean": float(np.mean(modal)), "modal_std": float(np.std(modal)),
        "12k_mean": float(np.mean(h12)), "12k_std": float(np.std(h12)),
        "p12_mean": float(np.mean(p12)), "p12_std": float(np.std(p12)),
        "energy_mean": float(np.mean(energy)), "energy_std": float(np.std(energy)),
        "center_mean": float(np.mean(center)) if center else None, "center_std": float(np.std(center)) if center else None,
        "acf_mean": float(np.mean(acf)), "acf_std": float(np.std(acf)),
        "g1_mean": float(np.mean(g1_1520)) if g1_1520 else None,
        "val_modal_mean": float(np.mean(val_modal)) if val_modal else None,
        "test_modal_mean": float(np.mean(test_modal)) if test_modal else None,
        "test_energy_mean": float(np.mean(test_energy)) if test_energy else None,
    }

p1 = Path("runs/adaptive/neural_sde_0p08_universal_acf_study_v1/full_evaluation_summaries.json")
s1 = extract_stats(json.loads(p1.read_text())["arm2_acf_multistep_joint"])

p2 = Path("runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/stage_a_representative_val/full_evaluation_summaries.json")
s2 = extract_stats(json.loads(p2.read_text()))

p3 = Path("runs/adaptive/neural_sde_0p08_universal_acf_study_v1/representative_validation_study/arm2_representative_val/evaluation_full_seed20261117/summary.json")
d3 = json.loads(p3.read_text())

p4 = Path("runs/adaptive/neural_sde_0p08_universal_acf_study_v1/phase3_joint_refinement/phase3_evaluation_summary.json")
d4 = json.loads(p4.read_text())
sA = extract_stats(d4["control_a_nll_parent"]["seed_summaries"])
sC = extract_stats(d4["candidate_c_joint_es"]["seed_summaries"])

p_ora = Path("runs/diagnostics/arm2_repetition_median_diffusion/evaluation_full_seed20261117/summary.json")
if p_ora.exists():
    d_raw = json.loads(p_ora.read_text())["variants"]["unfiltered"]["training_median"]
    g1_ora = next(r["power_ratio"] for r in d_raw["modal"] if r["coordinate"] == "G1" and r["low_hz"] == 1500)
    d_ora = {
        "modal": d_raw["mean_modal_rmse_db"],
        "12k_rmse": d_raw["handoff_1000_2000_mean_rmse_db"],
        "12k_pow": d_raw["handoff_1000_2000_median_power_ratio"],
        "energy": d_raw["capillary_energy_ratio_to_training_median"],
        "center": d_raw["global_psd"]["center"]["rmse_db"],
        "g1_1520": g1_ora,
        "acf": 0.0819, # from screening
    }
else:
    d_ora = None

rows = [
    ("Case A: Orig Arm 2 (reps 13-14 val)", s1["modal_mean"], s1["modal_std"], s1["12k_mean"], s1["12k_std"], s1["p12_mean"], s1["energy_mean"], s1["energy_std"], s1["center_mean"], s1["g1_mean"], s1["acf_mean"], "N/A", "N/A"),
    ("Case B: Stage A Rep Val (warmstart)", s2["modal_mean"], s2["modal_std"], s2["12k_mean"], s2["12k_std"], s2["p12_mean"], s2["energy_mean"], s2["energy_std"], s2["center_mean"], s2["g1_mean"], s2["acf_mean"], f"{s2['test_modal_mean']:.3f}", f"{s2['test_energy_mean']:.3f}"),
    ("Case C: Arm 2 Rep Val (warmstart, vel-only)", d3["mean_modal_rmse_db"], 0.0, d3["handoff_1000_2000_mean_rmse_db"], 0.0, d3["handoff_1000_2000_median_power_ratio"], d3["capillary_energy_ratio_to_training_median"], 0.0, d3["center_psd_rmse_db"], d3["g1_power_ratios"]["1500_2000_hz"], d3["mean_velocity_acf_rmse"], f"{d3['locked_test_metrics']['mean_modal_rmse_db']:.3f}", f"{d3['locked_test_metrics']['capillary_energy_ratio']:.3f}"),
]
if d_ora:
    rows.append(("Oracle: Rep-Median Diffusion (diagnostic)", d_ora["modal"], 0.0, d_ora["12k_rmse"], 0.0, d_ora["12k_pow"], d_ora["energy"], 0.0, d_ora["center"], d_ora["g1_1520"], d_ora["acf"], "N/A", "N/A"))

rows.extend([
    ("Control A: Clean Converged Parent (scratch)", sA["modal_mean"], sA["modal_std"], sA["12k_mean"], sA["12k_std"], sA["p12_mean"], sA["energy_mean"], sA["energy_std"], sA["center_mean"], sA["g1_mean"], sA["acf_mean"], f"{sA['test_modal_mean']:.3f}", f"{sA['test_energy_mean']:.3f}"),
    ("Control B: Clean Parent + Vel-only ES", 153.211, 212.461, 154.215, 213.410, 3.8e45, 2.1e49, 3.0e49, 154.244, 2.2e45, 0.0872, "155.456", ">1e40"),
    ("Candidate C: Clean Parent + Joint ES", sC["modal_mean"], sC["modal_std"], sC["12k_mean"], sC["12k_std"], sC["p12_mean"], sC["energy_mean"], sC["energy_std"], sC["center_mean"], sC["g1_mean"], sC["acf_mean"], f"{sC['test_modal_mean']:.3f}", f"{sC['test_energy_mean']:.3f}"),
])

print("| Model / Configuration | Modal RMSE (dB) | 1-2 kHz RMSE (dB) | 1-2 kHz Power | Energy Ratio | Center RMSE (dB) | G1 1.5-2k Pow | ACF RMSE | Locked Test RMSE | Locked Test Energy |")
print("|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for name, mm, ms, hm, hs, pm, em, es, cm, gm, am, tm, te in rows:
    if "Control B" in name:
        print(f"| {name} | {mm:.1f} (FAIL) | {hm:.1f} (FAIL) | >1e40 | >1e40 (BLOWUP) | {cm:.1f} | >1e40 | {am:.4f} | {tm} | {te} |")
    elif ms > 0:
        print(f"| {name} | {mm:.3f} ± {ms:.3f} | {hm:.3f} ± {hs:.3f} | {pm:.3f} | {em:.3f} ± {es:.3f} | {cm:.3f} | {gm:.3f} | {am:.4f} | {tm} | {te} |")
    else:
        print(f"| {name} | {mm:.3f} | {hm:.3f} | {pm:.3f} | {em:.3f} | {cm:.3f} | {gm:.3f} | {am:.4f} | {tm} | {te} |")
