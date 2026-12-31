#!/bin/bash
# Healthy / MS retina biomechanical baseline on the JHU dataset (scripts/16_jhu_biomech.py), cpu partition.
#SBATCH --job-name=realm_jhu_bmech
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
echo "start $(date)"
python scripts/16_jhu_biomech.py --slices ${SLICES:-11} --workers 8
echo "end $(date)"
