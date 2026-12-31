#!/bin/bash
# 3-D volumetric layer-resolved FEM of one OCT volume per array task.
#SBATCH --job-name=realm_3d
#SBATCH --partition=cpu
#SBATCH --array=0-9%4
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd $HOME/projects/REALM
S=$((SLURM_ARRAY_TASK_ID + 1))
printf -v SUBJ "Subject_%02d" $S
echo "node $(hostname) $SUBJ geometry ${GEOMETRY:-pred} start $(date)"
python scripts/07_biomech_3d.py --subject $SUBJ --geometry ${GEOMETRY:-pred} --pred_exp ${PRED_EXP:-unet_convnext_s} \
    --x_step ${XSTEP:-2} --k_step ${KSTEP:-1} --half_x_px ${HX:-200} --half_k ${HK:-24} --tol ${TOL:-1e-6}
echo "end $(date)"
