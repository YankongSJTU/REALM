#!/bin/bash
# Deep ensembles for boundary uncertainty: one array task per (held-out eye, member).  10 folds x 5 members,
# 4 GPUs at a time (~15 min each).  Needs 02_train_fold.py (imported) and data/processed.
#SBATCH --job-name=realm_ens
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --array=0-49%4
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$HOME/projects/REALM/cache/hf
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
M=${MEMBERS:-5}
F=$((SLURM_ARRAY_TASK_ID / M))
K=$((SLURM_ARRAY_TASK_ID % M))
echo "fold $F member $K on $(hostname) start $(date)"
python scripts/18_deep_ensemble.py --fold $F --member $K --members $M
echo "end $(date)"
