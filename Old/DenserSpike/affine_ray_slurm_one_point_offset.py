#!/usr/bin/env python3
"""Offset-aware wrapper for the one-point-per-SLURM-task worker.

Each submitted SLURM array can start from zero. The global grid index is

    global_index = GRID_OFFSET + SLURM_ARRAY_TASK_ID

The existing physics implementation remains in affine_ray_slurm_one_point.py.
"""

from __future__ import annotations

import argparse
import os

import affine_ray_slurm_one_point as base


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one ga-ma grid point using SLURM_ARRAY_TASK_ID + GRID_OFFSET."
    )
    parser.add_argument(
        "--count-points",
        action="store_true",
        help="Print the total number of grid points and exit.",
    )
    parser.add_argument(
        "--show-point",
        type=int,
        metavar="GLOBAL_INDEX",
        help="Print the ga-ma values for one global grid index and exit.",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=None,
        help="Override SLURM_ARRAY_TASK_ID for a local test.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Override GRID_OFFSET for a local test.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.count_points:
        print(base.total_grid_points())
        return

    if args.show_point is not None:
        log_ga, log_ma = base.grid_point_from_flat_index(args.show_point)
        print(args.show_point, log_ga, log_ma)
        return

    local_task_id = args.task_id
    if local_task_id is None:
        raw_task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
        if raw_task_id is None:
            raise SystemExit(
                "SLURM_ARRAY_TASK_ID is not set. Submit through the helper script "
                "or use --task-id for a local test."
            )
        local_task_id = int(raw_task_id)

    if args.offset is not None:
        grid_offset = args.offset
    else:
        grid_offset = int(os.environ.get("GRID_OFFSET", "0"))

    global_index = grid_offset + local_task_id

    if global_index < 0 or global_index >= base.total_grid_points():
        raise SystemExit(
            f"Global grid index {global_index} is outside 0.."
            f"{base.total_grid_points() - 1}. "
            f"(local task ID={local_task_id}, GRID_OFFSET={grid_offset})"
        )

    log_ga, log_ma = base.grid_point_from_flat_index(global_index)
    print(
        f"Local SLURM task ID: {local_task_id}\n"
        f"GRID_OFFSET: {grid_offset}\n"
        f"Global grid index: {global_index}\n"
        f"log10ga={log_ga:.12g}, log10ma={log_ma:.12g}",
        flush=True,
    )

    # Reuse the existing one-point physics runner directly.
    destination, success, message = base.run_one_point(
        log_ga, log_ma, overwrite=args.overwrite
    )

    if success:
        print(f"Saved: {destination}", flush=True)
    else:
        print(
            f"Fallback arrays of ones saved: {destination}\nReason: {message}",
            flush=True,
        )


if __name__ == "__main__":
    main()
