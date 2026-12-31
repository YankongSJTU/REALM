#!/bin/bash
# Task-based evaluation: segmentation- vs material-induced spread of the FE outputs (scripts/17_seg_uncertainty.py).
#SBATCH --job-name=realm_segunc
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
echo "start $(date)"
python scripts/17_seg_uncertainty.py --mode seg --workers 8
python scripts/17_seg_uncertainty.py --mode mat --workers 8 --draws ${DRAWS:-48}
echo "end $(date)"
