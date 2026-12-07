"""Matched 0p20 capillary energies before/after production hybrid cleaning.

Reuse the saved 2000-frame raw-energy sample and its time-mean weights.
Recompute spatial cleaning with the production function; read final filtered
fields from the production export. No POD truncation or mean subtraction.
Run from the repository root with the capillarywave environment.
"""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_analysis.export_cleaned_dataset import _restore_frame_hybrid, HYBRID_PARAMETERS
from data_analysis.energy.capillary_energy import field_energies
import h5py
import numpy as np


def main():
    raw_path = ROOT.parent / '11272025_c_0.2vpp_data_roi-none_cal-true.hdf5'
    clean_path = raw_path.with_name(raw_path.stem + '_cleaned_hybrid_hp50hz.hdf5')
    cache_path = ROOT.parent / 'reduced_data/capillary_energy/raw_11272025_c_0p2_frames_2000/raw_capillary_energy_020.h5'
    out = ROOT / 'runs/diagnostics/hybrid_cleaning_energy_0p20'
    out.mkdir(parents=True, exist_ok=True)
    gamma = 0.0728
    with h5py.File(cache_path, 'r') as cache:
        config = json.loads(cache.attrs['configuration'])
        assert config['source']['path'] == str(raw_path)
        assert config['source']['size'] == raw_path.stat().st_size
        assert config['source']['mtime_ns'] == raw_path.stat().st_mtime_ns
        frames = cache['frame_numbers'][:]
        weights = cache['mean_weights'][:]
        x, y = cache['x_m'][:], cache['y_m'][:]
        original = np.column_stack([cache['raw_as_stored/E_quad'][:], cache['raw_as_stored/E_exact'][:]])
    production = json.loads(clean_path.with_suffix('.cleaning_summary.json').read_text())
    assert production['hybrid_parameters'] == HYBRID_PARAMETERS
    stages = ['raw', 'spatial_hybrid', 'final_hp50']
    energies = np.empty((len(frames), 3, 2))
    with h5py.File(raw_path, 'r') as raw, h5py.File(clean_path, 'r') as clean:
        assert clean.attrs['source_file'] == str(raw_path)
        q, tau = float(clean.attrs['q_microns']), float(clean.attrs['tau_microns'])
        np.testing.assert_allclose(raw['meta/x'][:] * 1e-6, x)
        np.testing.assert_allclose(raw['meta/y'][:] * 1e-6, y)
        for i, frame in enumerate(frames):
            key = f'{int(frame):05d}'
            h = raw[f'main/{key}'][:]
            spatial, _ = _restore_frame_hybrid(h, q=q, tau=tau)
            final = clean[f'main/{key}'][:]
            fields = np.stack([h, spatial, final]).astype(float) * 1e-6
            quad, exact = field_energies(fields, x, y)
            energies[i] = gamma * np.column_stack([quad, exact])
            if (i+1) % 250 == 0:
                print(f'{i+1}/{len(frames)} frames', flush=True)
    np.testing.assert_allclose(energies[:, 0, :], original, rtol=1e-10, atol=1e-24)
    means = np.einsum('i,ijk->jk', weights, energies) * 1e12
    summary = dict(
        raw_file=str(raw_path), cleaned_file=str(clean_path), sample_cache=str(cache_path),
        frames_evaluated=len(frames), full_frame_count=config['full_frame_count'],
        frame_seed=config['frame_seed'], estimation=config['estimation'],
        gamma_N_per_m=gamma, q_um=q, tau_um=tau, hybrid_parameters=HYBRID_PARAMETERS,
        preprocessing='Full fields; no POD or temporal-mean subtraction. Spatial stage before temporal alignment/filtering; final stage includes temporal alignment and 50 Hz high-pass.',
        mean_energy_pJ={s: dict(quadratic=float(means[j, 0]), geometric=float(means[j, 1])) for j, s in enumerate(stages)},
        reduction_from_raw_pct={s: dict(quadratic=float(100*(1-means[j, 0]/means[0, 0])), geometric=float(100*(1-means[j, 1]/means[0, 1]))) for j, s in enumerate(stages) if j},
    )
    with (out / 'samples.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'mean_weight'] + [f'{s}_{kind}_J' for s in stages for kind in ['quadratic', 'geometric']])
        for frame, w, values in zip(frames, weights, energies):
            writer.writerow([int(frame), w, *values.ravel()])
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['mean_energy_pJ'], indent=2))
    print(json.dumps(summary['reduction_from_raw_pct'], indent=2))


if __name__ == '__main__':
    main()
