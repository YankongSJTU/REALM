#!/bin/bash
# After the 3-D array (jobs/biomech3d_cpu.slurm) finishes: volumetric table + 3-D figure, screen and print.
#SBATCH --job-name=realm_post3d
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
echo "3-D post-processing on $(hostname), start $(date)"
python scripts/10_3d_table.py
python scripts/06_figures.py --geometry oof --eye Subject_01 --part biomech
python scripts/06_figures.py --geometry oof --eye Subject_01 --part biomech --print
echo "end $(date)"
