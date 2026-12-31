#!/bin/bash
# JHU leave-one-subject-out cross-validation (35 folds, one held-out subject per array task; scripts/15_jhu_adapt.py
# --mode loso): U-Net ConvNeXt-S, ImageNet initialisation, trained on the other 34 subjects, tested on the held-out one.
# At most 4 GPUs at a time (shared-account rule); ~22 min per fold.
#SBATCH --job-name=realm_jhu_loso
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-34%4
#SBATCH --cpus-per-task=9
#SBATCH --mem=72G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$HOME/projects/REALM/cache/hf
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
echo "fold ${SLURM_ARRAY_TASK_ID} on $(hostname) start $(date)"
python scripts/15_jhu_adapt.py --mode loso --fold ${SLURM_ARRAY_TASK_ID} --iters ${ITERS:-3000} --lr ${LR:-3e-4} \
    --val_every 0 --workers 8
echo "end $(date)"
