#!/bin/bash
#SBATCH --job-name=realm_gamma_zs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A.out
# GAMMA (Topcon Triton) zero-shot feasibility test: 01d (JPEG stacks -> npz, needs the extracted release in
# data/raw/GAMMA/Glaucoma_grading) and 14d (native + duke-resampled variants).  Overrides: SUBJECTS, FOLDS, VARIANTS, SKIP_PREP=1.
source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=4
cd $HOME/projects/REALM
set -e
mkdir -p logs
SUBJ=""
[ -n "${SUBJECTS:-}" ] && SUBJ="--subjects $SUBJECTS"
if [ "${SKIP_PREP:-0}" != "1" ]; then
  python -I scripts/01d_prepare_gamma.py --labeled_only
fi
python -I scripts/14d_gamma_predict.py --folds ${FOLDS:-0 1 2} --variants ${VARIANTS:-native duke} $SUBJ
