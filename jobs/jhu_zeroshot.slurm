#!/bin/bash
#SBATCH --job-name=realm_jhu_zs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A.out
# Zero-shot test of the Duke-trained fold models on the JHU MS/HC dataset (scripts/14_prepare_jhu.py,
# scripts/14b_jhu_zeroshot.py).  Overrides: ARCHS, VARIANTS, FOLDS, OUT, LIMIT (debug), SKIP_PREP=1.
source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export OMP_NUM_THREADS=4
cd $HOME/projects/REALM
set -e
ARCHS=${ARCHS:-"unet_r34 unet_convnext_s"}
VARIANTS=${VARIANTS:-"native duke"}
FOLDS=${FOLDS:-"0 1 2 3 4 5 6 7 8 9"}
OUT=${OUT:-results/jhu_zeroshot}
LIMIT=${LIMIT:-}
if [ "${SKIP_PREP:-0}" != "1" ]; then
  python -I scripts/14_prepare_jhu.py
fi
LIM=""
[ -n "$LIMIT" ] && LIM="--limit $LIMIT"
python -I scripts/14b_jhu_zeroshot.py --archs $ARCHS --variants $VARIANTS --folds $FOLDS --out $OUT $LIM --overwrite
python -I scripts/14b_jhu_zeroshot.py --summarize --archs $ARCHS --out $OUT
