#!/bin/bash
# JHU validation, part 2 (GPU): (1) resampling check of the zero-shot run (cubic / nearest instead of
# area), (2) fine-tune the Duke model on the JHU training split, (3) train from scratch on it, and the
# comparison table on the held-out JHU test split.  Needs data/processed_jhu (14_prepare_jhu.py).
#SBATCH --job-name=realm_jhu_adapt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$HOME/projects/REALM/cache/hf
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
set -e
if [ "${SKIP_RESAMPLE:-0}" != "1" ]; then
  python scripts/14b_jhu_zeroshot.py --archs unet_convnext_s --variants duke_cubic duke_nearest \
      --folds 0 1 2 3 4 5 6 7 8 9 --out results/jhu_zeroshot
  python scripts/14b_jhu_zeroshot.py --summarize --archs unet_convnext_s --out results/jhu_zeroshot
fi
python scripts/15_jhu_adapt.py --mode finetune --iters ${ITERS_FT:-1500} --lr ${LR_FT:-1e-4} --eval_before
python scripts/15_jhu_adapt.py --mode scratch --iters ${ITERS_SC:-3000} --lr ${LR_SC:-3e-4}
python scripts/15_jhu_adapt.py --summarize
