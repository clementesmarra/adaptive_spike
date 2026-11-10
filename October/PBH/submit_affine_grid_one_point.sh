#!/bin/bash
# Submit one SLURM array element for every log10ga-log10ma point.

set -euo pipefail

# At most this many independent simulations run simultaneously.
# Lower this if your partition or account has a smaller concurrency limit.
MAX_CONCURRENT_TASKS=30

module load conda-miniforge3-25.3.1
source /shared/home/smarra/.bashrc
conda activate stimem

cd /shared/home/smarra/BoseAxions/October/PBH/

TOTAL_POINTS=$(python affine_ray_slurm_one_point_PBH.py --count-points)
LAST_ARRAY_INDEX=$((TOTAL_POINTS - 1))

printf 'Total grid points / array elements: %s\n' "${TOTAL_POINTS}"
printf 'Maximum simultaneous simulations: %s\n' "${MAX_CONCURRENT_TASKS}"
printf 'Submitting array range: 0-%s%%%s\n' \
    "${LAST_ARRAY_INDEX}" "${MAX_CONCURRENT_TASKS}"

sbatch \
    --array="0-${LAST_ARRAY_INDEX}%${MAX_CONCURRENT_TASKS}" \
    run_affine_grid_one_point_PBH.slurm
