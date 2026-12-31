#!/bin/bash
#SBATCH --job-name=realm_iovs_pred
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A.out
# Healthy-eye baseline: convert the Duke IOVS-2012 volumes (01c) and segment them zero-shot with the
# Duke-DME-trained fold models (14c).  Overrides: ARCHS, FOLDS, SUBJECTS (debug), SKIP_PREP=1.
source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=4
cd $HOME/projects/REALM
set -e
mkdir -p logs
ARCHS=${ARCHS:-"unet_convnext_s"}
FOLDS=${FOLDS:-"0 1 2 3 4 5 6 7 8 9"}
SUBJ=""
[ -n "${SUBJECTS:-}" ] && SUBJ="--subjects $SUBJECTS"
if [ "${SKIP_PREP:-0}" != "1" ]; then
  python -I scripts/01c_prepare_iovs.py
fi
python -I scripts/14c_iovs_predict.py --archs $ARCHS --folds $FOLDS $SUBJ --overwrite
