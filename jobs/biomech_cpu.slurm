#!/bin/bash
# Layer-resolved FEM on all annotated B-scans (standard scenario families) - one eye per array task.
#SBATCH --job-name=realm_biomech
#SBATCH --partition=cpu
#SBATCH --array=0-9%8
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
S=$((SLURM_ARRAY_TASK_ID + 1))
echo "node $(hostname) subject $S geometry ${GEOMETRY:-gt} start $(date)"
python scripts/04_biomech_demo.py --geometry ${GEOMETRY:-gt} --pred_exp ${PRED_EXP:-unet_convnext_s} \
    --workers ${WORKERS:-8} --subjects $S --no-aggregate
echo "end $(date)"
