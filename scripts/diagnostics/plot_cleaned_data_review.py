"""Figures for the revised-data section, using saved production diagnostics.

Run from the repository root with the capillarywave Python environment.
Source HDF5 files are read only. Cache the global-coordinate Welch spectra and
rank-10 subspace comparisons; no raw fields or new POD bases are constructed.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np
from scipy.signal import welch
from scipy.special import jnp_zeros, jv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from data_analysis.compare_full_field_pod_diagnostics import load_full_field, load_rank_energy

DATA = ROOT.parent / 'reduced_data'
AUDIT = ROOT / 'runs/diagnostics/cross_condition_shared_pod'
OUT = ROOT / 'runs/diagnostics/cleaned_notes_review'
FIG = ROOT / 'thesis_notes/figures'
CONDITIONS = ['0p07', '0p08', '0p10', '0p15', '0p18', '0p20', '0p25']
COLORS = dict(zip(['0p0'] + CONDITIONS,
                  ['#777777', '#e69f00', '#009e73', '#d55e00', '#9467bd', '#17a6a6', '#8c564b', '#cc79a7']))
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(FIG / f'revised_{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def basis_path(c):
    p = DATA / f'clean_red_data/{c}/shared_pod/shared_pod_r200.h5'
    return p if p.exists() else AUDIT / f'cond_bases/{c}_shared_pod_r200.h5'


def records(c):
    with h5py.File(basis_path(c), 'r') as f:
        return [(name, DATA / f'clean_red_data/{c}/{name}' / Path(str(g.attrs['source_pod_file'])).name)
                for name, g in sorted(f['repetitions'].items(), key=lambda item: int(item[0].rsplit('rep', 1)[-1]))]


def global_diagnostics():
    sources = [AUDIT / 'global_shared_pod_balanced_r200.h5']
    sources += [basis_path(c) for c in CONDITIONS]
    sources += [p for c in CONDITIONS for _, p in records(c)]
    signature = hashlib.sha256(json.dumps([(str(p), p.stat().st_size, p.stat().st_mtime_ns)
                                           for p in sources]).encode()).hexdigest()
    cache = OUT / 'global_spectra_subspaces.npz'
    if cache.exists():
        z = np.load(cache)
        if str(z['source_signature']) == signature:
            return dict(z)
    with h5py.File(sources[0], 'r') as f:
        modes = f['pod/modes'][:10].astype(float)
        x, y = f['grid/x'][:], f['grid/y'][:]
    ug = modes.reshape(10, -1).T
    assert np.allclose(ug.T @ ug, np.eye(10), atol=1e-6)
    with h5py.File(DATA/'pod_input_diagnostics_r200/pod_input_diagnostics.h5', 'r') as f:
        production = {(c, name): (json.loads(g.attrs['summary_json']), json.loads(g.attrs['preprocessing_json']))
                      for c in CONDITIONS for name, g in f[f'recordings/{c}'].items()}
    all_psd, within, bases = [], [], []
    for c in CONDITIONS:
        with h5py.File(basis_path(c), 'r') as f:
            uc = f['pod/modes'][:].astype(float).reshape(200, -1).T
            projections = {name: f[f'repetitions/{name}/projection'][:] for name, _ in records(c)}
        bases.append(np.linalg.qr(uc[:, :10])[0])
        transform = ug.T @ uc
        psds, local_bases = [], []
        for name, path in records(c):
            with h5py.File(path, 'r') as f:
                summary, preprocessing = production[(c, name)]
                assert str(f.attrs['source_file']) == summary['source_file']
                assert preprocessing['cutoff_hz'] == 50
                if preprocessing['mode'] == 'recreated_temporary_highpass':
                    assert f.attrs['input_full_field_highpass_applied']
                    assert f.attrs['input_highpass_cutoff_hz'] == 50
                else:
                    assert preprocessing['mode'] == 'stored_preprocessed_source'
                assert f.attrs['temporal_mean_field_removed']
                assert not f.attrs['instantaneous_spatial_mean_removed']
                q = np.linalg.qr(f['pod/modes'][:10].astype(float).reshape(10, -1).T)[0]
                local_bases.append(q)
                coeff = f['reduced/coefficients'][:].astype(float)
                times = f['grid/time'][:]
            fs = 1 / np.mean(np.diff(times))
            trajectory = coeff @ (transform @ projections[name]).T
            freq, p = welch(trajectory, fs=fs, nperseg=16384, noverlap=8192, axis=0)
            use = (freq >= 50) & (freq <= 1500)
            psds.append(p[use])
        all_psd.append(psds)
        gram = np.hstack(local_bases).T @ np.hstack(local_bases)
        within.append([np.sum(gram[i*10:(i+1)*10, j*10:(j+1)*10]**2)/10
                       for i in range(16) for j in range(i)])
        print(f'{c}: 16 global-coordinate PSDs and 120 within-condition subspace pairs', flush=True)
    between = np.array([[np.sum((a.T @ b)**2)/10 for b in bases] for a in bases])
    result = dict(source_signature=signature, conditions=np.array(CONDITIONS),
                  frequency_hz=freq[use], psd=np.array(all_psd), within=np.array(within),
                  between=between, modes=modes, x=x, y=y)
    np.savez_compressed(cache, **result)
    return result


def overview(report):
    source = DATA / 'pod_input_diagnostics_r200/pod_input_diagnostics.h5'
    f, psd, energy, metadata = load_full_field(source)
    rank10 = load_rank_energy(ROOT / 'runs/clean_reduced_r10_capillary_energy/all_conditions', 10)
    assert set(energy) == set(rank10)
    conds = ['0p0'] + CONDITIONS
    fig, ax = plt.subplots(figsize=(8.7, 4.1), layout='constrained')
    for c in conds:
        ax.loglog(f[1:], np.median(psd[c], axis=0)[1:], color=COLORS[c], label=c)
    ax.axvline(50, color='.4', ls=':', lw=1)
    ax.set(xlim=(20, 57600), xlabel='Frequency [Hz]', ylabel=r'Center PSD [$\mu$m$^2$/Hz]')
    ax.legend(ncol=4, fontsize=9, frameon=False)
    ax.grid(alpha=.2, which='both')
    save(fig, 'cleaned_center_psd')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    pos = np.arange(len(conds))
    full = np.array([[energy[(c, r)]['exact_J'] for r in range(1, 17)] for c in conds])
    pod = np.array([[rank10[(c, r)]['exact_J'] for r in range(1, 17)] for c in conds])
    for values, label, color in [(full*1e12, 'Cleaned full field', '.15'), (pod*1e12, 'Local rank 10', '#e69f00')]:
        lo, hi = np.quantile(values, [.1, .9], axis=1)
        axes[0].semilogy(pos, np.mean(values, axis=1), 'o-', color=color, label=label)
        axes[0].fill_between(pos, lo, hi, color=color, alpha=.15)
    ratio = 100*pod/full
    ratio_of_means = 100*np.mean(pod, axis=1)/np.mean(full, axis=1)
    for i, values in enumerate(ratio):
        axes[1].scatter(i + np.linspace(-.12, .12, len(values)), values,
                        color='.55', alpha=.65, s=12,
                        label='Individual recordings' if i == 0 else None)
    axes[1].plot(pos, ratio_of_means, 'o-', color='#e69f00', label='Ratio of ensemble means')
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].axhline(100, color='.4', ls='--', lw=1)
    for ax in axes:
        ax.set(xticks=pos, xticklabels=[c.replace('p', '.') for c in conds], xlabel='Forcing amplitude [Vpp]')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Geometric capillary excess energy [pJ]')
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(ylabel='Rank 10 / full field [%]', ylim=(0, max(105, float(np.max(ratio))+3)))
    save(fig, 'cleaned_capillary_energy')
    report['energy'] = {c: dict(full_mean_pJ=float(np.mean(full[i])*1e12),
                               rank10_mean_pJ=float(np.mean(pod[i])*1e12),
                               ratio_of_means_pct=float(ratio_of_means[i]),
                               full_median_pJ=float(np.median(full[i])*1e12),
                               rank10_median_pJ=float(np.median(pod[i])*1e12),
                               paired_retention_median_pct=float(np.median(ratio[i]))) for i, c in enumerate(conds)}
    report['energy_method'] = {'full': '2000 sampled frames; exact graph-area formula',
                              'rank10': 'Full quadratic time mean times sampled 256-frame exact/quadratic ratio; per-recording POD',
                              'plot_aggregation': 'Left: arithmetic means with repetition 10th-90th percentile bands. Right: ratio of arithmetic means with individual paired ratios as points. No noise subtraction.',
                              'preprocessing': metadata['configuration']['matched_preprocessing']}
    # Historical raw means include static shape and low frequencies. Audit identities
    # before reporting their total difference; do not call this the cleaning-only effect.
    rows = list(csv.DictReader((DATA / 'capillary_energy/raw_capillary_energy_2000frames/recording_summary.csv').open()))
    report['raw_vs_processed'] = {}
    with h5py.File(source, 'r') as h:
        for c in ['0p15', '0p18', '0p20', '0p25']:
            matched = [r for r in rows if r['power'] == c]
            assert len(matched) == 16
            for row in matched:
                g = h[f"recordings/{c}/{row['realization']}"]
                s = json.loads(g.attrs['summary_json'])
                assert Path(s['source_file']).name.startswith(Path(row['raw_filename']).stem)
            raw = np.array([float(r['Ebar_exact_J']) for r in matched])
            report['raw_vs_processed'][c] = dict(raw_median_pJ=float(np.median(raw)*1e12),
                                                processed_median_pJ=report['energy'][c]['full_median_pJ'],
                                                caveat='Combined branch cleaning, 50-Hz filtering and static-mean removal; not a cleaning-only comparison')


def subspaces_and_modes(z, report):
    names = [c.replace('p', '.') for c in CONDITIONS]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout='constrained', gridspec_kw={'width_ratios': [1, 1.15, 1]})
    axes[0].boxplot((100*z['within']).T, tick_labels=names, showfliers=True, flierprops={'markersize': 2})
    axes[0].set(title='Within each forcing', ylabel='Rank-10 subspace similarity [%]')
    axes[0].tick_params(axis='x', rotation=45)
    im = axes[1].imshow(100*z['between'], vmin=min(98, float(100*z['between'].min())), vmax=100, cmap='viridis')
    for i in range(7):
        for j in range(7):
            axes[1].text(j, i, f'{100*z["between"][i,j]:.1f}', ha='center', va='center', fontsize=7,
                         color='white' if z['between'][i,j] < .99 else 'black')
    axes[1].set(title='Between forcing-specific bases', xticks=range(7), yticks=range(7), xticklabels=names, yticklabels=names)
    axes[1].tick_params(axis='x', rotation=45)
    summary = json.loads((AUDIT/'rank10_comparison_summary.json').read_text())
    local, glob = [], []
    for c in CONDITIONS:
        d = summary['per_condition'][c]['global_balanced']
        local.append(100*d['spec_r10_frac']); glob.append(100*d['cand_r10_frac'])
    axes[2].plot(names, local, 'o-', color='.2', label='Forcing-specific')
    axes[2].plot(names, glob, 's--', color='#009e73', label='Balanced global')
    axes[2].set(title='Retained rank-200 reference', ylabel='Height variance captured [%]')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=.2); axes[2].grid(alpha=.2)
    save(fig, 'subspace_comparison')
    report['subspaces'] = dict(within_median_pct=(np.median(z['within'],axis=1)*100).tolist(),
                              within_min_pct=(z['within'].min(axis=1)*100).tolist(),
                              between_min_pct=float(100*z['between'].min()),
                              global_capture_pct=glob, local_capture_pct=local,
                              loss_pp=(np.array(local)-glob).tolist(),
                              denominator='Retained rank-200 condition covariance, not full-field gradient energy')
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.4), layout='constrained')
    for i, ax in enumerate(axes.flat):
        m = z['modes'][i]; m = m / np.max(np.abs(m))
        ax.imshow(m, origin='lower', extent=[0, z['x'][-1], 0, z['y'][-1]], cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set(title=f'Mode {i+1}', xticks=[0, 150, 300], yticks=[0, 150, 300])
        ax.tick_params(labelsize=8)
        if i >= 5: ax.set_xlabel(r'$x$ [$\mu$m]')
        if i % 5 == 0: ax.set_ylabel(r'$y$ [$\mu$m]')
    save(fig, 'global_modes')


def families(z, *, show_predictions=True):
    fig, axes = plt.subplots(3, 3, figsize=(10, 6.8), sharex=True, layout='constrained')
    groups = [(0, 3), (1, 2), (4, 5)]
    radius, sigma, rho = .0047625, .0728, 998.
    freq = z['frequency_hz']
    use = freq <= 1100
    for row, group in enumerate(groups):
        k = jnp_zeros(row, 16)/radius
        predictions = np.sqrt(9.81*k+sigma/rho*k**3)/(2*np.pi)
        for col, c in enumerate(['0p07', '0p10', '0p20']):
            ax = axes[row, col]
            med = np.median(z['psd'][CONDITIONS.index(c)], axis=0)
            for mode, color in zip(group, ['#0072b2', '#d55e00']):
                ax.semilogy(freq[use], med[use, mode], color=color, label=f'G{mode+1}', lw=1.2)
            if show_predictions:
                for pred in predictions[(predictions >= 50) & (predictions <= 1100)]:
                    ax.axvline(pred, color='.45', ls=':', lw=.8, zorder=0)
            ax.legend(fontsize=8, frameon=False, loc='lower left')
            ax.grid(alpha=.15)
            if row == 0: ax.set_title(c.replace('p','.')+' Vpp')
            if col == 0:
                family_label = f'$m={row}$' if show_predictions else ['G1 / G4', 'G2 / G3', 'G5 / G6'][row]
                ax.set_ylabel(family_label + '\n' + r'Modal PSD [$\mu$m$^2$/Hz]')
            if row == 2: ax.set_xlabel('Frequency [Hz]')
            ax.set_xlim(50,1100)
    save(fig, 'modal_families' if show_predictions else 'modal_families_observed')


def local_shapes():
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 4.8), layout='constrained')
    radius_mm = 4.7625
    half_patch = .312/2
    grid = np.linspace(-radius_mm, radius_mm, 501)
    xx, yy = np.meshgrid(grid, grid); rr = np.hypot(xx, yy); theta = np.arctan2(yy, xx)
    local = np.linspace(-half_patch, half_patch, 101)
    xp, yp = np.meshgrid(local, local); rp = np.hypot(xp, yp); tp = np.arctan2(yp, xp)
    for m in range(3):
        alpha = jnp_zeros(m, 4)[-1]; k = alpha/radius_mm
        whole = jv(m,k*rr)*np.cos(m*theta); whole[rr > radius_mm] = np.nan
        axes[0,m].imshow(whole, origin='lower', extent=[-radius_mm,radius_mm]*2, cmap='RdBu_r',
                         vmin=-np.nanmax(abs(whole)), vmax=np.nanmax(abs(whole)))
        axes[0,m].add_patch(Rectangle((-half_patch,-half_patch),2*half_patch,2*half_patch,fill=False,edgecolor='black',lw=1))
        axes[0,m].set(title=f'Illustrative $m={m}$ mode', xlabel='$x$ [mm]', xticks=[-4,0,4],yticks=[-4,0,4])
        patch = jv(m,k*rp)*np.cos(m*tp)
        axes[1,m].imshow(patch,origin='lower',extent=[-156,156]*2,cmap='RdBu_r',vmin=-np.max(abs(patch)),vmax=np.max(abs(patch)))
        axes[1,m].set(title=['Piston + radial curvature','Tilt','Saddle'][m],xlabel=r'$x$ [$\mu$m]',xticks=[-150,0,150],yticks=[-150,0,150])
    axes[0,0].set_ylabel('$y$ [mm]');axes[1,0].set_ylabel(r'$y$ [$\mu$m]')
    save(fig, 'bessel_local_shapes')


def bessel_radial_order_grid(n_max=5):
    """Illustrate radial orders for the three Bessel families on the full disk."""
    radius_mm = 4.7625
    window_side_mm = .312
    half_window = window_side_mm / 2
    grid = np.linspace(-radius_mm, radius_mm, 601)
    xx, yy = np.meshgrid(grid, grid)
    rr = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    roots = {m: jnp_zeros(m, n_max) for m in range(3)}

    fig, axes = plt.subplots(
        n_max, 3, figsize=(7.6, 2.35*n_max),
        sharex=True, sharey=True, layout='constrained',
    )
    for n in range(n_max):
        for m in range(3):
            ax = axes[n, m]
            k = roots[m][n] / radius_mm
            field = jv(m, k*rr) * np.cos(m*theta)
            field[rr > radius_mm] = np.nan
            field /= np.nanmax(np.abs(field))
            ax.imshow(
                field, origin='lower', extent=[-radius_mm, radius_mm]*2,
                cmap='RdBu_r', vmin=-1, vmax=1, interpolation='bilinear',
            )
            ax.add_patch(Circle((0, 0), radius_mm, fill=False,
                                edgecolor='.25', linewidth=.7))
            ax.add_patch(Rectangle(
                (-half_window, -half_window), window_side_mm, window_side_mm,
                fill=False, edgecolor='black', linewidth=1.4,
            ))
            ax.set_aspect('equal')
            ax.set_xticks([-4, 0, 4])
            ax.set_yticks([-4, 0, 4])
            if n == 0:
                ax.set_title(fr'$m={m}$')
            if m == 0:
                ax.set_ylabel(fr'$n={n+1}$' + '\n' + r'$y$ [mm]')
            if n == n_max - 1:
                ax.set_xlabel(r'$x$ [mm]')

    fig.suptitle("Sliding-contact-line Bessel modes "
                 r"($J_m'(k_{mn}R)=0$)", fontsize=12)
    fig.text(
        .5, -.005,
        r'Black square: centred $312\times312\,\mu$m observation window; '
        r'each mode is normalized independently.  Cosine polarization is shown.',
        ha='center', va='top', fontsize=9,
    )
    save(fig, 'bessel_radial_orders')


def main():
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    report = {'conditions': CONDITIONS, 'repetitions_per_condition': 16}
    overview(report)
    z = global_diagnostics()
    subspaces_and_modes(z, report)
    families(z)
    families(z, show_predictions=False)
    local_shapes()
    bessel_radial_order_grid()
    report['global_source_signature'] = str(z['source_signature'])
    (OUT/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
