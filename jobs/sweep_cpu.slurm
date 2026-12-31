#!/bin/bash
# Sobol (Saltelli) global sensitivity analysis - one eye per array task.
#SBATCH --job-name=realm_sweep
#SBATCH --partition=cpu
#SBATCH --array=0-9%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
S=$((SLURM_ARRAY_TASK_ID + 1))
echo "node $(hostname) subject $S start $(date)"
python scripts/05_sweep_sobol.py --n ${N:-256} --workers 8 --chunk ${CHUNK:-64} --x_step ${XSTEP:-2} --subjects $S --no-aggregate
echo "end $(date)"
