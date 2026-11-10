#!/bin/bash
# Submit one SLURM array element for every log10ga-log10ma point.
# Every submitted array starts at 0. GRID_OFFSET maps the local array
# task ID back to the global flattened grid index.

set -euo pipefail

MAX_CONCURRENT_TASKS=30
MAX_ARRAY_ELEMENTS=1000

module load conda-miniforge3-25.3.1
source /shared/home/smarra/.bashrc
conda activate stimem

cd /shared/home/smarra/BoseAxions/DenserSpike/

TOTAL_POINTS=$(python affine_ray_slurm_one_point_offset.py --count-points)

printf 'Total grid points / array elements: %s\n' "${TOTAL_POINTS}"
printf 'Maximum simultaneous simulations per submitted array: %s\n' "${MAX_CONCURRENT_TASKS}"
printf 'Maximum local array elements per submission: %s\n' "${MAX_ARRAY_ELEMENTS}"

OFFSET=0
CHUNK_NUMBER=0

while [ "${OFFSET}" -lt "${TOTAL_POINTS}" ]; do
    REMAINING=$((TOTAL_POINTS - OFFSET))

    if [ "${REMAINING}" -gt "${MAX_ARRAY_ELEMENTS}" ]; then
        CHUNK_SIZE=${MAX_ARRAY_ELEMENTS}
    else
        CHUNK_SIZE=${REMAINING}
    fi

    LOCAL_LAST_INDEX=$((CHUNK_SIZE - 1))
    GLOBAL_LAST_INDEX=$((OFFSET + CHUNK_SIZE - 1))

    printf '\nChunk %s\n' "${CHUNK_NUMBER}"
    printf '  Global grid indices : %s-%s\n' "${OFFSET}" "${GLOBAL_LAST_INDEX}"
    printf '  Local array indices : 0-%s\n' "${LOCAL_LAST_INDEX}"
    printf '  GRID_OFFSET         : %s\n' "${OFFSET}"
    printf '  Submitting          : 0-%s%%%s\n' "${LOCAL_LAST_INDEX}" "${MAX_CONCURRENT_TASKS}"

    sbatch \
        --array="0-${LOCAL_LAST_INDEX}%${MAX_CONCURRENT_TASKS}" \
        --export="ALL,GRID_OFFSET=${OFFSET}" \
        run_affine_grid_one_point_offset.slurm

    OFFSET=$((OFFSET + CHUNK_SIZE))
    CHUNK_NUMBER=$((CHUNK_NUMBER + 1))
done

printf '\nAll chunks submitted.\n'
