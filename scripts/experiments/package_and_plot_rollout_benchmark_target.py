"""Package 0p08 target-calibrated rollout and run canonical plot_rollout."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MODEL_DIR = PROJECT_ROOT / "runs/experiments/forcing_specific_0p08_benchmark_target"
EVAL_DIR = MODEL_DIR / "eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

# Load generated trajectories (16, 51232, 10)
ens_trajs = np.load(MODEL_DIR / "ens_trajs.npy")
n_paths, scored_len, rank = ens_trajs.shape

# Load reference data
from modelling.data_preparation.prepare_shared_pod_training import SharedPODTrainingData
DATA_ROOT = Path("/home/jonas/ucsd_thesis/reduced_data/clean_red_data")
GLOBAL_BASIS_H5 = PROJECT_ROOT / "runs/diagnostics/bessel_3family_0p08_proto/shared_pod_r200.h5"
START_IDX = 14384

data = SharedPODTrainingData(
    "0p08", rank, data_root=str(DATA_ROOT), shared_basis=str(GLOBAL_BASIS_H5),
    validation_reps=[13, 14], test_reps=[15, 16], output_dtype="float64",
)
fs = 1.0 / data.native_dt

# Use held-out test repetition 15 for canonical evaluation
ref_rep = data.test_repetitions[0]  # "Ca_ac_0p000664_rep15"
time_arr, ref_coords = data.read_coordinates(ref_rep, START_IDX, START_IDX + scored_len)

# Shape requirements:
# trajectories: (n_cond, n_paths, scored_len, rank)
# reference: (n_cond, scored_len, rank)
# reference_time: (n_cond, scored_len)
traj_4d = ens_trajs[np.newaxis, ...]
ref_3d = ref_coords[np.newaxis, ...]
time_2d = time_arr[np.newaxis, ...]

np.savez_compressed(
    EVAL_DIR / "rollout.npz",
    trajectories=traj_4d,
    reference=ref_3d,
    reference_time=time_2d,
    repetition=np.array([ref_rep]),
    start_index=np.array([START_IDX]),
)

metrics = {
    "rank": rank,
    "include_spatial_mean": False,
    "spatial_mean_representation": "embedded_in_pod",
    "source_shared_basis": str(GLOBAL_BASIS_H5.resolve()),
    "time_units": "s",
    "signal_units": "microns",
    "fs": float(fs),
    "physical_lag": float(data.native_dt),
    "lag_steps": 1,
    "spatial_mean_highpass_hz": None,
    "checkpoint": str((MODEL_DIR / "checkpoint/best_intrinsic.pt").resolve()),
}

with open(EVAL_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"Packaged rollout.npz and metrics.json into {EVAL_DIR}")

# Run canonical plot_rollout
cmd = [
    "/home/jonas/miniforge3/envs/diff-model-mit/bin/python",
    "-m", "data_analysis.plot_rollout",
    str(EVAL_DIR),
    "--nperseg", "8192",
    "--modal-psd",
    "--overwrite",
]
print(f"Running: {' '.join(cmd)}")
res = subprocess.run(cmd, cwd=str(PROJECT_ROOT), capture_output=True, text=True)
print(res.stdout)
if res.returncode != 0:
    print("STDERR:", res.stderr)
    raise RuntimeError(f"plot_rollout failed with code {res.returncode}")

print("plot_rollout finished successfully!")
