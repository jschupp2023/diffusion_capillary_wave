"""Clean + 50 Hz high-pass raw recordings in scratch and immediately run POD.

Designed for storage-constrained runs on raw lower-forcing regimes (e.g. ``0p07``,
``0p08``, ``0p10``) using the lab directory layout:

    --input-root  (default: /disk/hyk049/DHM_new_experiment)
    --output-root (default: /disk/hyk049/jschupp/clean_red_data)
    --scratch-root (default: /dev/shm/<user>_clean_pod)

For each recording sequentially:
1. Runs hybrid spatial restoration + kinematic temporal alignment + 50 Hz
   Butterworth high-pass filtering via :func:`export_cleaned_dataset`, writing
   all temporary files inside a per-job directory under ``--scratch-root``.
2. Extracts compact per-recording spatial/temporal cleaning statistics to
   ``<realization>/cleaning_summary.json``.
3. If zero spatial frames and zero temporal corrections were applied AND a valid
   matching ``pod_2d_r200.h5`` already exists in ``--output-root``, keeps the
   existing POD file untouched (unless ``--force-pod`` is set).
4. Otherwise runs :mod:`data_analysis.pod.pod_2d` (``--rank 200``,
   ``--keep-spatial-mean``, temporal mean-field centered), attaches full cleaning
   and high-pass provenance to ``pod_2d_r200.h5``, and atomically promotes it.
5. Removes all temporary full-field cleaned HDF5 and memmap scratch data
   immediately after each job so only ``pod_2d_r200.h5``,
   ``cleaning_summary.json``, and the batch log/summary remain on disk.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
from typing import Any, TextIO

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_analysis.export_cleaned_dataset import export_cleaned_dataset
from data_analysis.pod.run_highpass_pod_batch import (
    FILTER_TYPE,
    _existing_output_matches,
)
from data_analysis.pod.run_pod_batch import (
    DEFAULT_INPUT_ROOT,
    PodJob,
    announce,
    build_command,
    discover_jobs,
    run_and_tee,
    subprocess_environment,
)
from data_analysis.temporal_alignment import DEFAULT_Q, DEFAULT_TAU


DEFAULT_OUTPUT_ROOT = Path("/disk/hyk049/jschupp/clean_red_data")
DEFAULT_SCRATCH_ROOT = Path("/dev/shm") / f"{os.environ.get('USER', 'user')}_clean_pod"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--powers", nargs="+", required=True, help="Conditions, e.g. 0p07 0p08 0p10.")
    parser.add_argument("--reps", type=int, nargs="+", help="Optional subset of repetition numbers.")
    parser.add_argument(
        "--file-pattern",
        default="*data_roi-none_cal-true*.hdf5",
        help="Raw input filename pattern (matches ...cal-true.hdf5 and ...cal-true_100k.hdf5).",
    )
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
    parser.add_argument(
        "--stage-input-to-scratch",
        action="store_true",
        help="Stage raw HDF5 into --scratch-root before reading.",
    )

    # Cleaning + 50 Hz high-pass options (production hybrid defaults)
    parser.add_argument("--method", choices=("hybrid", "integer", "poisson"), default="hybrid")
    parser.add_argument("--q", type=float, default=DEFAULT_Q)
    parser.add_argument("--tau", type=float, default=DEFAULT_TAU)
    parser.add_argument("--no-temporal-align", dest="temporal_align", action="store_false")
    parser.add_argument("--no-highpass-50hz", dest="apply_highpass_50hz", action="store_false")
    parser.add_argument("--cutoff-hz", type=float, default=50.0)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8, help="Spatial cleaning worker processes per file.")
    parser.add_argument("--chunk-size", type=int, default=500)

    # POD options (exact clean_red_data rank-200 production defaults)
    parser.add_argument("--rank", type=int, default=200)
    parser.add_argument("--training-frames", type=int, default=5_000)
    parser.add_argument("--oversampling", type=int, default=20)
    parser.add_argument("--power-iterations", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1_024)
    parser.add_argument("--seed", type=int, default=12_345)
    parser.add_argument("--storage-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    parser.add_argument("--gzip-level", type=int, choices=range(1, 10), default=4)
    parser.add_argument("--blas-threads", type=int, default=24)
    parser.add_argument("--pod-script", type=Path, default=Path(__file__).with_name("pod_2d.py"))

    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--max-frames", type=int, help="Optional frame limit for quick smoke tests.")
    parser.add_argument(
        "--force-pod",
        action="store_true",
        help="Recompute pod_2d_r<rank>.h5 even when cleaning made 0 spatial and 0 temporal changes.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run jobs even when matching cleaning_summary.json and pod_2d_r<rank>.h5 already exist.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    for name in ("rank", "training_frames", "batch_size", "blas_threads", "workers", "chunk_size"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if not np.isfinite(args.cutoff_hz) or args.cutoff_hz <= 0:
        raise ValueError("--cutoff-hz must be finite and positive.")
    if args.oversampling < 0 or args.power_iterations < 0:
        raise ValueError("--oversampling and --power-iterations must be non-negative.")
    # Fixed conventions matching clean_red_data
    args.keep_spatial_mean = True
    args.no_temporal_centering = False


def _extract_cleaning_stats(
    cleaned_h5: Path,
    raw_source: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Read compact spatial/temporal QC summary before temp HDF5 deletion."""
    summary: dict[str, Any] = {}
    sidecar = cleaned_h5.with_suffix(".cleaning_summary.json")
    if sidecar.is_file():
        summary = json.loads(sidecar.read_text(encoding="utf-8"))

    if not cleaned_h5.is_file() and not summary:
        raise FileNotFoundError(
            f"Neither cleaned HDF5 ({cleaned_h5}) nor sidecar summary ({sidecar}) exists."
        )

    if "spatial_raw_max_gradient_um" in summary and "sampling_hz" in summary:
        spatial_modified_frames = int(summary["spatial_modified_frame_count"])
        temporal_corrections = int(summary["temporal_corrections_count"])
        changes_applied = (spatial_modified_frames > 0) or (temporal_corrections > 0)
        stats: dict[str, Any] = {
            "schema_version": "1.0",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_file": str(raw_source.resolve()),
            "n_frames": int(summary["n_frames"]),
            "sampling_hz": float(summary["sampling_hz"]),
            "method": args.method,
            "q_um": float(args.q),
            "tau_um": float(args.tau),
            "temporal_align": bool(args.temporal_align),
            "highpass_filter_applied": bool(args.apply_highpass_50hz),
            "highpass_cutoff_hz": float(args.cutoff_hz),
            "changes_applied": bool(changes_applied),
            "export_skipped_unchanged": bool(summary.get("export_skipped_unchanged", False)),
            "spatial": {
                "modified_frame_count": spatial_modified_frames,
                "max_modified_frame_fraction": float(
                    summary.get("spatial_max_modified_frame_fraction", 0.0)
                ),
                "modified_fraction_quantiles": summary.get("spatial_modified_fraction_quantiles", {}),
                "raw_max_gradient_um": float(summary["spatial_raw_max_gradient_um"]),
                "restored_max_gradient_um": float(summary["spatial_restored_max_gradient_um"]),
                "review_counts": summary.get("review_counts", {}),
                "review_frame_positions": summary.get("review_frame_positions", []),
                "review_frame_ids": summary.get("review_frame_ids", []),
            },
            "temporal": {
                "corrections_count": temporal_corrections,
                "large_corrections_count": int(summary.get("temporal_large_corrections_count", 0)),
                "small_corrections_count": int(summary.get("temporal_small_corrections_count", 0)),
                "flagged_count": int(summary.get("temporal_flagged_count", 0)),
                "max_abs_accumulated_offset_cycles": int(
                    summary.get("temporal_max_abs_accumulated_offset_cycles", 0)
                ),
                "max_residual_increment_um": float(
                    summary.get("temporal_max_residual_increment_um", 0.0)
                ),
            },
        }
        if "hybrid_parameters" in summary:
            stats["hybrid_parameters"] = summary["hybrid_parameters"]
        return stats

    with h5py.File(cleaned_h5, "r") as h5:
        root_attrs = dict(h5.attrs)
        spatial_grp = h5["cleaning_diagnostics"]["spatial"]
        raw_grad = np.asarray(spatial_grp["raw_max_gradient_um"], dtype=np.float64)
        rest_grad = np.asarray(spatial_grp["restored_max_gradient_um"], dtype=np.float64)
        mod_frac = np.asarray(spatial_grp["modified_fraction"], dtype=np.float64)
        offsets = np.asarray(h5["meta"]["temporal_offset_cycles"], dtype=np.int64)
        t_arr = np.asarray(h5["meta"]["t"], dtype=np.float64)
        mean_dt = float(np.mean(np.diff(t_arr))) if t_arr.size > 1 else float("nan")
        sampling_hz = (1.0 / mean_dt) if (np.isfinite(mean_dt) and mean_dt > 0) else float("nan")

        spatial_modified_frames = int(
            summary.get("spatial_modified_frame_count", int(np.count_nonzero(mod_frac > 0)))
        )
        temporal_corrections = int(root_attrs.get("temporal_corrections_count", 0))
        changes_applied = (spatial_modified_frames > 0) or (temporal_corrections > 0)

        stats = {
            "schema_version": "1.0",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_file": str(raw_source.resolve()),
            "n_frames": int(mod_frac.size),
            "sampling_hz": sampling_hz,
            "method": args.method,
            "q_um": float(args.q),
            "tau_um": float(args.tau),
            "temporal_align": bool(args.temporal_align),
            "highpass_filter_applied": bool(args.apply_highpass_50hz),
            "highpass_cutoff_hz": float(args.cutoff_hz),
            "changes_applied": bool(changes_applied),
            "export_skipped_unchanged": False,
            "spatial": {
                "modified_frame_count": spatial_modified_frames,
                "max_modified_frame_fraction": float(np.max(mod_frac)) if mod_frac.size else 0.0,
                "modified_fraction_quantiles": summary.get("spatial_modified_fraction_quantiles", {}),
                "raw_max_gradient_um": float(np.max(raw_grad)) if raw_grad.size else 0.0,
                "restored_max_gradient_um": float(np.max(rest_grad)) if rest_grad.size else 0.0,
                "review_counts": summary.get("review_counts", {}),
                "review_frame_positions": summary.get("review_frame_positions", []),
                "review_frame_ids": summary.get("review_frame_ids", []),
            },
            "temporal": {
                "corrections_count": temporal_corrections,
                "large_corrections_count": int(root_attrs.get("temporal_large_corrections_count", 0)),
                "small_corrections_count": int(root_attrs.get("temporal_small_corrections_count", 0)),
                "flagged_count": int(root_attrs.get("temporal_flagged_count", 0)),
                "max_abs_accumulated_offset_cycles": int(np.max(np.abs(offsets))) if offsets.size else 0,
                "max_residual_increment_um": float(root_attrs.get("max_residual_increment_um", 0.0)),
            },
        }
        if "hybrid_parameters" in summary:
            stats["hybrid_parameters"] = summary["hybrid_parameters"]
    return stats


def _summary_matches(summary_path: Path, raw_source: Path, args: argparse.Namespace) -> bool:
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return (
            data.get("source_file") == str(raw_source.resolve())
            and data.get("method") == args.method
            and math.isclose(float(data.get("q_um", math.nan)), float(args.q), rel_tol=0.0, abs_tol=1e-9)
            and math.isclose(float(data.get("tau_um", math.nan)), float(args.tau), rel_tol=0.0, abs_tol=1e-9)
            and bool(data.get("temporal_align")) == bool(args.temporal_align)
            and bool(data.get("highpass_filter_applied")) == bool(args.apply_highpass_50hz)
            and math.isclose(float(data.get("highpass_cutoff_hz", math.nan)), float(args.cutoff_hz), rel_tol=0.0, abs_tol=1e-9)
        )
    except (OSError, ValueError, TypeError):
        return False


def _write_clean_pod_provenance(
    pod_path: Path,
    raw_source: Path,
    stats: dict[str, Any],
    summary_path: Path,
    args: argparse.Namespace,
) -> None:
    """Attach cleaning + high-pass provenance matching clean_red_data conventions."""
    with h5py.File(pod_path, "r+") as output:
        output.attrs["source_file"] = str(raw_source.resolve())
        output.attrs["input_cleaning_applied"] = True
        output.attrs["input_cleaning_changes_applied"] = bool(stats["changes_applied"])
        output.attrs["cleaning_method"] = args.method
        output.attrs["cleaning_q_um"] = float(args.q)
        output.attrs["cleaning_tau_um"] = float(args.tau)
        output.attrs["cleaning_temporal_align"] = bool(args.temporal_align)
        output.attrs["cleaning_spatial_modified_frames"] = int(stats["spatial"]["modified_frame_count"])
        output.attrs["cleaning_temporal_corrections_count"] = int(stats["temporal"]["corrections_count"])
        output.attrs["cleaning_summary_file"] = str(summary_path)

        output.attrs["input_full_field_highpass_applied"] = bool(args.apply_highpass_50hz)
        output.attrs["input_highpass_cutoff_hz"] = float(args.cutoff_hz)
        output.attrs["input_highpass_filter_order"] = int(args.filter_order)
        output.attrs["input_highpass_filter_type"] = FILTER_TYPE
        output.attrs["input_highpass_sampling_hz"] = float(stats["sampling_hz"])
        output.attrs["input_highpass_applied_to"] = "every spatial pixel"
        output.attrs["input_highpass_zero_phase"] = bool(args.apply_highpass_50hz)
        output.attrs["production_preprocessing"] = (
            f"{args.method} spatial + kinematic temporal cleaning; full-field "
            "temporal high-pass; temporal mean-field centering; instantaneous "
            "spatial mean retained"
        )
        if "preprocessing" in output:
            prep = output["preprocessing"]
            prep.attrs["cleaning_applied"] = True
            prep.attrs["cleaning_method"] = args.method
            prep.attrs["cleaning_changes_applied"] = bool(stats["changes_applied"])
            prep.attrs["full_field_highpass_applied"] = bool(args.apply_highpass_50hz)
            prep.attrs["highpass_cutoff_hz"] = float(args.cutoff_hz)
            prep.attrs["highpass_filter_order"] = int(args.filter_order)
            prep.attrs["highpass_filter_type"] = FILTER_TYPE
            prep.attrs["highpass_sampling_hz"] = float(stats["sampling_hz"])


def run_batch(args: argparse.Namespace, log: TextIO) -> int:
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    scratch_root = args.scratch_root.expanduser().resolve()
    args.pod_script = args.pod_script.expanduser().resolve()

    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")
    if not args.pod_script.is_file():
        raise FileNotFoundError(f"POD script does not exist: {args.pod_script}")
    scratch_root.mkdir(parents=True, exist_ok=True)

    jobs, issues = discover_jobs(
        input_root,
        output_root,
        args.rank,
        powers=args.powers,
        reps=args.reps,
        file_pattern=args.file_pattern,
    )
    if args.max_files is not None:
        jobs = jobs[: args.max_files]

    announce(log, f"Input root:   {input_root}")
    announce(log, f"Output root:  {output_root}")
    announce(log, f"Scratch root: {scratch_root}")
    announce(
        log,
        f"Cleaning: method={args.method}, q={args.q}, tau={args.tau}, "
        f"temporal_align={args.temporal_align}, hp={args.apply_highpass_50hz} ({args.cutoff_hz:g} Hz), "
        f"workers={args.workers}",
    )
    announce(
        log,
        f"POD: rank={args.rank}, training_frames={args.training_frames}, "
        f"oversampling={args.oversampling}, power_iterations={args.power_iterations}, "
        f"batch_size={args.batch_size}, BLAS threads={args.blas_threads}, "
        f"force_pod={args.force_pod}",
    )
    for issue in issues:
        announce(log, f"SKIP invalid folder {issue.directory}: {issue.reason}")
    announce(log, f"Discovered {len(jobs)} valid job(s).")
    if not jobs:
        return 1

    environment = subprocess_environment(args.blas_threads)
    recomputed = kept_unchanged = skipped_done = failed = 0
    records: list[dict[str, Any]] = []
    batch_started = time.perf_counter()

    for index, job in enumerate(jobs, start=1):
        label = f"[{index}/{len(jobs)}] {job.condition}/{job.realization}"
        summary_path = job.output_path.parent / "cleaning_summary.json"

        if (
            not args.overwrite
            and job.output_path.exists()
            and summary_path.is_file()
            and _summary_matches(summary_path, job.input_path, args)
        ):
            announce(log, f"SKIP already cleaned & summarized {label}: {job.output_path}")
            skipped_done += 1
            records.append(
                {
                    "condition": job.condition,
                    "realization": job.realization,
                    "status": "SKIPPED_DONE",
                    "pod_path": str(job.output_path),
                    "summary_path": str(summary_path),
                }
            )
            continue

        announce(log, f"START {label}: {job.input_path}")
        if args.dry_run:
            existing_pod = job.output_path.exists()
            announce(
                log,
                f"  DRY-RUN out_pod={job.output_path} (exists={existing_pod}) | summary={summary_path}",
            )
            continue

        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        provisional_output = job.output_path.with_name(f".{job.output_path.name}.clean_inprogress")
        provisional_output.unlink(missing_ok=True)
        job_started = time.perf_counter()

        try:
            pod_exists = job.output_path.is_file()
            existing_ok = False
            existing_reason = "missing"
            if pod_exists:
                existing_ok, existing_reason = _existing_output_matches(
                    job.output_path, job.input_path, args
                )
            can_keep_existing = (
                pod_exists
                and existing_ok
                and (not args.force_pod)
                and (args.max_frames is None)
            )
            if pod_exists and (not existing_ok) and (not args.force_pod) and (args.max_frames is None):
                announce(
                    log,
                    f"  Existing POD incompatible ({existing_reason}); full export + POD recompute will run.",
                )

            prefix = f"{job.condition}_{job.realization}_"
            with tempfile.TemporaryDirectory(prefix=prefix, dir=scratch_root) as temporary:
                work_dir = Path(temporary)
                temp_cleaned = work_dir / f"{job.input_path.stem}_cleaned_{args.method}.hdf5"

                export_cleaned_dataset(
                    raw_input=job.input_path,
                    output_file=temp_cleaned,
                    q=args.q,
                    tau=args.tau,
                    method=args.method,
                    temporal_align=args.temporal_align,
                    apply_highpass_50hz=args.apply_highpass_50hz,
                    highpass_cutoff_hz=args.cutoff_hz,
                    workers=args.workers,
                    chunk_size=args.chunk_size,
                    scratch_dir=work_dir,
                    stage_input_to_scratch=args.stage_input_to_scratch,
                    max_frames=args.max_frames,
                    overwrite=True,
                    skip_export_if_unchanged=can_keep_existing,
                )

                stats = _extract_cleaning_stats(temp_cleaned, job.input_path, args)
                changes = stats["changes_applied"]
                sp_mod = stats["spatial"]["modified_frame_count"]
                tp_mod = stats["temporal"]["corrections_count"]
                raw_grad = stats["spatial"]["raw_max_gradient_um"]
                rest_grad = stats["spatial"]["restored_max_gradient_um"]
                max_inc = stats["temporal"]["max_residual_increment_um"]
                announce(
                    log,
                    f"  CLEANED {label}: changes={changes} | spat_mod_frames={sp_mod} "
                    f"| temp_corr={tp_mod} | grad={raw_grad:.2f}->{rest_grad:.2f} um | max_inc={max_inc:.2f} um",
                )

                if (not changes) and can_keep_existing:
                    pod_action = "kept_existing_unchanged"
                    kept_unchanged += 1
                    announce(
                        log,
                        f"  KEEP existing POD {label} (0 spatial & 0 temporal changes): {job.output_path}",
                    )
                else:
                    if not temp_cleaned.is_file():
                        raise FileNotFoundError(
                            f"Expected cleaned HDF5 for POD recomputation, missing: {temp_cleaned}"
                        )
                    staged_job = PodJob(
                        condition=job.condition,
                        realization=job.realization,
                        input_path=temp_cleaned,
                        output_path=provisional_output,
                    )
                    # Always overwrite provisional_output; build_command reads args.overwrite
                    orig_overwrite = args.overwrite
                    args.overwrite = True
                    try:
                        cmd = build_command(args, staged_job)
                    finally:
                        args.overwrite = orig_overwrite
                    return_code = run_and_tee(cmd, environment, log)
                    if return_code != 0 or not provisional_output.is_file():
                        raise RuntimeError(f"pod_2d.py failed with exit code {return_code}")
                    _write_clean_pod_provenance(
                        provisional_output, job.input_path, stats, summary_path, args
                    )
                    os.replace(provisional_output, job.output_path)
                    pod_action = "computed_pod"
                    recomputed += 1

                stats["pod_action"] = pod_action
                stats["pod_path"] = str(job.output_path)
                stats["elapsed_seconds"] = round(time.perf_counter() - job_started, 2)
                tmp_sum = summary_path.with_name(f".{summary_path.name}.tmp")
                tmp_sum.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_sum, summary_path)

                records.append(
                    {
                        "condition": job.condition,
                        "realization": job.realization,
                        "status": "SUCCESS",
                        "pod_action": pod_action,
                        "changes_applied": changes,
                        "spatial_modified_frames": sp_mod,
                        "temporal_corrections": tp_mod,
                        "raw_max_gradient_um": raw_grad,
                        "restored_max_gradient_um": rest_grad,
                        "max_residual_increment_um": max_inc,
                        "elapsed_seconds": stats["elapsed_seconds"],
                        "pod_path": str(job.output_path),
                        "summary_path": str(summary_path),
                    }
                )
        except KeyboardInterrupt:
            provisional_output.unlink(missing_ok=True)
            announce(log, f"INTERRUPTED during {label}")
            return 130
        except BaseException as exc:
            provisional_output.unlink(missing_ok=True)
            failed += 1
            announce(log, f"FAILED {label}: {type(exc).__name__}: {exc}")
            traceback.print_exc(file=log)
            log.flush()
            records.append(
                {
                    "condition": job.condition,
                    "realization": job.realization,
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        announce(log, f"DONE {label} ({pod_action}) in {time.perf_counter() - job_started:.1f} s")

    elapsed = time.perf_counter() - batch_started
    if args.dry_run:
        announce(log, f"Dry run listed {len(jobs)} job(s) in {elapsed:.1f} s.")
        return 0

    summary_out = output_root / f"clean_and_pod_summary_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    summary_out.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "input_root": str(input_root),
                "output_root": str(output_root),
                "powers": args.powers,
                "rank": args.rank,
                "method": args.method,
                "recomputed_pod": recomputed,
                "kept_existing_pod": kept_unchanged,
                "skipped_done": skipped_done,
                "failed": failed,
                "elapsed_seconds": round(elapsed, 2),
                "jobs": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    announce(
        log,
        f"Batch summary: {recomputed} POD recomputed, {kept_unchanged} unchanged POD kept, "
        f"{skipped_done} already-done skipped, {len(issues)} invalid skipped, {failed} failed; "
        f"elapsed {elapsed:.1f} s | summary={summary_out}",
    )
    return 1 if failed else 0


def main() -> int:
    args = parse_args()
    validate_args(args)
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = (
        args.log_file.expanduser().resolve()
        if args.log_file is not None
        else output_root / f"clean_and_pod_batch_{timestamp}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        announce(log, f"Batch log: {log_path}")
        try:
            return run_batch(args, log)
        except BaseException:
            announce(log, "Batch setup failed.")
            traceback.print_exc(file=log)
            log.flush()
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
