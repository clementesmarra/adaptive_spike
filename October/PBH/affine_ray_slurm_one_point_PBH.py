#!/usr/bin/env python3
"""Run exactly one affine-ray grid point per SLURM array element.

The SLURM array-task ID is used as the flattened index of the
(log10ga, log10ma) grid. This program creates no child processes: SLURM
provides all parallelism. The output format is compatible with
plot_affine_grid_points_floor1.py.
"""

from __future__ import annotations

import argparse
import os
import tempfile
import traceback
from pathlib import Path
from typing import Any

# One CPU per SLURM array element. Prevent numerical libraries and Numba from
# starting additional threads inside that CPU allocation.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np


# =====================================================================
# USER SETTINGS: edit only this section when changing the parameter grid.
# =====================================================================
log10ga = np.round(np.arange(-14.0, -9.9, 0.1, dtype=np.float64), 12)
log10ma = np.round(np.arange(-12.0, -10.0, 0.1, dtype=np.float64), 12)

x_probe = 200.0
output_directory = Path("affine_grid_output_5e28_PBH")


# =====================================================================
# GRID HELPERS
# =====================================================================
def total_grid_points() -> int:
    return int(log10ga.size * log10ma.size)


def grid_point_from_flat_index(flat_index: int) -> tuple[float, float]:
    if flat_index < 0 or flat_index >= total_grid_points():
        raise IndexError(
            f"Grid index {flat_index} is outside 0..{total_grid_points() - 1}."
        )
    ga_index, ma_index = divmod(flat_index, int(log10ma.size))
    return float(log10ga[ga_index]), float(log10ma[ma_index])


def output_filename(log_ga: float, log_ma: float) -> Path:
    ga10 = 10.0 ** log_ga
    ma6 = 10.0 ** log_ma
    return output_directory / f"ga_{ga10:.8e}_ma_{ma6:.8e}.npz"


def output_is_complete(path: Path, log_ga: float, log_ma: float) -> bool:
    """Return True when an existing NPZ is a complete result for this point."""
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "output_times",
                "photon_out",
                "photon_in",
                "log10ga",
                "log10ma",
                "success",
            }
            if not required.issubset(data.files):
                return False
            out = np.asarray(data["photon_out"]).reshape(-1)
            inc = np.asarray(data["photon_in"]).reshape(-1)
            times = np.asarray(data["output_times"]).reshape(-1)
            saved_ga = float(np.asarray(data["log10ga"]).reshape(-1)[0])
            saved_ma = float(np.asarray(data["log10ma"]).reshape(-1)[0])
            return (
                out.size == times.size
                and inc.size == times.size
                and times.size > 0
                and np.isclose(saved_ga, log_ga, rtol=0.0, atol=1.0e-12)
                and np.isclose(saved_ma, log_ma, rtol=0.0, atol=1.0e-12)
            )
    except Exception:
        return False


def save_npz_atomically(path: Path, **payload: Any) -> None:
    """Write one result atomically so interrupted jobs do not leave valid-looking files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".npz", prefix=f".{path.stem}.",
            dir=path.parent, delete=False
        ) as temporary:
            temp_name = temporary.name
            np.savez_compressed(temporary, **payload)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.remove(temp_name)


# =====================================================================
# ONE PHYSICS RUN
# =====================================================================
def run_one_point(log_ga: float, log_ma: float, overwrite: bool = False) -> tuple[Path, bool, str]:
    destination = output_filename(log_ga, log_ma)
    if not overwrite and output_is_complete(destination, log_ga, log_ma):
        return destination, True, "skipped existing complete output"

    # Heavy imports are delayed so --count and --show-assignment work even on
    # a login node where the full scientific environment has not been loaded.
    import astropy.constants as const
    import affine_ray_hybrid_solver as fun

    ga10 = 10.0 ** log_ga
    ma6 = 10.0 ** log_ma

    # Fixed physical and numerical settings converted from the notebook.
    hbar = const.hbar.value / 1.6 * 10**19
    clight = const.c.value
    pc = const.pc.value
    invcmtoeV = hbar * clight * 100.0

    ugeom = const.G.value * const.M_sun.value / clight**2
    MBH = 10*ugeom #4.297e6 * ugeom
    Rt = 6.0 * MBH

    rho0 = 5.625e28 #2.55382e19
    f0 = 1.0e8
    gamma0 = 0.0#0.8
    Rsp = 0.64*pc/Rt #25.2 * pc / Rt
    gammaSP0 = (9.0 - 2.0 * gamma0) / (4.0 - gamma0)

    rmax = 200.0
    dx = 0.01
    x_p = np.arange(1.0, rmax + 0.5 * dx, dx)
    n_initial = fun.na0_cusp_norm(x_p, gammaSP0, Rsp).astype(np.float64)

    t_H0_adim = 1.0 / 70000.0 * 1.0e6 * pc / (Rt / clight)
    output_times = np.concatenate(
        (np.array([0.0]), np.geomspace(1.0e-1, t_H0_adim, 99))
    )

    dynamic_dt_min = max(1.0e-8, 1.0e-12 * dx)
    photon_memory_time = 2.0 * (x_p[-1] - x_p[0])
    qs_check_interval = max(dx, 0.05 * photon_memory_time)
    ix_probe = int(np.argmin(np.abs(x_p - x_probe)))

    success = False
    error_message = ""
    final_phase = "failed"
    diagnostics_summary: dict[str, Any] = {}

    try:
        GEnh0_adim = (
            np.sqrt(np.pi * (gammaSP0 + 1.0)) / 2.0
            * (ga10 * 1.0e-9) ** 2
            * (rho0 * 1.0e9 * invcmtoeV**3)
            / ma6
            / hbar
            / clight
            * Rt
        )
        G_a = (ga10 * 1.0e-9) ** 2 * ma6**3 / (64.0 * np.pi) / hbar

        _, fg_out_history, fg_in_history, diagnostics = fun.evolve_coupled_affine_hybrid(
            n_initial=n_initial,
            x_p=x_p,
            output_times=output_times,
            Rt=Rt,
            clight=clight,
            G_a=G_a,
            f0=f0,
            GEnh0_adim=GEnh0_adim,
            initial_photons="zero",
            dynamic_spatial_order=1,
            dynamic_dt_initial=None,
            dynamic_dt_min=dynamic_dt_min,
            dynamic_dt_max=None,
            dynamic_rtol_n=1.0e-3,
            dynamic_atol_n=1.0e-9 * max(1.0, float(np.max(n_initial))),
            dynamic_rtol_fg=1.0e-3,
            dynamic_atol_fg=1.0e-9 * max(1.0, 1.0 + 2.0 * f0),
            dynamic_rms_limit=1.0,
            dynamic_max_limit=10.0,
            dynamic_max_photon_increment=0.5,
            dynamic_max_log_density_change=0.5,
            active_density_fraction=1.0e-10,
            max_dynamic_steps=2_000_000,
            dynamic_diagnostic_stride=0,
            progress_every_dynamic=0,
            qs_check_interval=qs_check_interval,
            switch_rtol=1.0e-1,
            switch_atol_fg=1.0e-7,
            switch_rms_limit=1.0,
            switch_max_limit=10.0,
            switch_slow_threshold=1.0e-1,
            switch_hold_memory_times=0.5,
            minimum_switch_time=None,
            print_qs_checks=False,
            live_diagnostics_path=None,
            macro_dt_initial=dx,
            macro_dt_min=1.0e-14,
            macro_dt_max=np.inf,
            macro_rtol=1.0e-5,
            macro_atol=1.0e-12 * max(1.0, float(np.max(n_initial))),
            macro_rms_limit=1.0,
            macro_max_limit=10.0,
            max_log_density_change=0.2,
            allow_return_to_dynamic=True,
            qs_exit_factor=5.0,
            progress_every_macro=0,
            announce_phase_changes=False,
        )

        photon_out = fg_out_history[ix_probe, :].copy()
        photon_in = fg_in_history[ix_probe, :].copy()
        success = True
        final_phase = str(diagnostics["final_phase"])
        diagnostics_summary = {
            "dynamic_accepted": int(diagnostics.get("dynamic_accepted", -1)),
            "dynamic_rejected": int(diagnostics.get("dynamic_rejected", -1)),
            "macro_accepted": int(diagnostics.get("macro_accepted", -1)),
            "macro_rejected": int(diagnostics.get("macro_rejected", -1)),
        }

    except Exception as exc:
        # Requested fallback for unresolved dynamics, exceeded step budget,
        # and any other failed grid point.
        photon_out = np.ones_like(output_times)
        photon_in = np.ones_like(output_times)
        error_message = "".join(
            traceback.format_exception_only(type(exc), exc)
        ).strip()

    save_npz_atomically(
        destination,
        output_times=output_times,
        photon_out=photon_out,
        photon_in=photon_in,
        x_probe=x_probe,
        x_probe_actual=x_p[ix_probe],
        log10ga=log_ga,
        log10ma=log_ma,
        ga10=ga10,
        ma6=ma6,
        success=success,
        error_message=error_message,
        final_phase=final_phase,
        slurm_job_id=os.environ.get("SLURM_JOB_ID", ""),
        slurm_array_job_id=os.environ.get("SLURM_ARRAY_JOB_ID", ""),
        slurm_array_task_id=os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        diagnostics_summary=np.asarray([str(diagnostics_summary)]),
    )
    return destination, success, error_message


# =====================================================================
# ONE ARRAY ELEMENT = ONE GRID POINT
# =====================================================================
def run_array_task(task_id: int, overwrite: bool) -> None:
    if task_id < 0 or task_id >= total_grid_points():
        raise SystemExit(
            f"SLURM array task ID {task_id} is outside the valid range "
            f"0..{total_grid_points() - 1}."
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    log_ga, log_ma = grid_point_from_flat_index(task_id)
    print(
        f"Grid point {task_id + 1}/{total_grid_points()}: "
        f"log10ga={log_ga:.12g}, log10ma={log_ma:.12g}",
        flush=True,
    )

    destination, success, message = run_one_point(log_ga, log_ma, overwrite)
    if success:
        print(f"Saved: {destination}", flush=True)
    else:
        print(
            f"Fallback arrays of ones saved: {destination}\n"
            f"Reason: {message}",
            flush=True,
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one log10ga-log10ma grid point selected by a SLURM array ID."
    )
    parser.add_argument(
        "--count-points", action="store_true",
        help="Print the total number of ga-ma grid points and exit.",
    )
    parser.add_argument(
        "--show-point", type=int, metavar="TASK_ID",
        help="Print the log10ga and log10ma values for one task ID and exit.",
    )
    parser.add_argument(
        "--task-id", type=int, default=None,
        help="Override SLURM_ARRAY_TASK_ID, mainly for local mapping tests.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.count_points:
        print(total_grid_points())
        return

    if args.show_point is not None:
        log_ga, log_ma = grid_point_from_flat_index(args.show_point)
        print(args.show_point, log_ga, log_ma)
        return

    task_id = args.task_id
    if task_id is None:
        raw_task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        if raw_task_id is None:
            raise SystemExit(
                "SLURM_ARRAY_TASK_ID is not set. Submit with "
                "submit_affine_grid_one_point.sh, or use --task-id for a test."
            )
        task_id = int(raw_task_id)

    run_array_task(task_id, args.overwrite)


if __name__ == "__main__":
    main()
