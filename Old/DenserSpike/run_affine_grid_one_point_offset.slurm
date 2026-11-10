#!/bin/bash
#SBATCH --job-name=affine-grid
#SBATCH --output=/shared/home/smarra/Output/JOB-%x.%A_%a.out
#SBATCH --error=/shared/home/smarra/Output/JOB-%x.%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=clemente.smarra@unipd.it

# The array range is supplied by submit_affine_grid_one_point.sh.
# Every array element runs exactly one (log10ga, log10ma) point.

set -euo pipefail

module load conda-miniforge3-25.3.1
source /shared/home/smarra/.bashrc
conda activate stimem


# Directory containing affine_ray_slurm_one_point.py and
# affine_ray_hybrid_solver.py.
cd /shared/home/smarra/BoseAxions/DenserSpike/

# One CPU was allocated, so prevent nested numerical-library threading.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1

srun --ntasks=1 --cpus-per-task=1 \
    python -u affine_ray_slurm_one_point_offset.py
