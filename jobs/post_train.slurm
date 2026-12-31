#!/bin/bash
# After a training array finishes: cross-validated evaluation, FEM on the predicted geometry, figures, tables.
#SBATCH --job-name=realm_post
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd $HOME/projects/REALM
EXP=${EXP:-unet_convnext_s}
echo "post-processing for $EXP on $(hostname), start $(date)"
python scripts/03_eval_cv.py --exp $EXP
if [ "${SKIP_FEM:-0}" != "1" ]; then
  python scripts/04_biomech_demo.py --geometry oof --pred_exp $EXP --workers 8
  python scripts/06_figures.py --exp $EXP --geometry oof --eye Subject_01
  python scripts/06_figures.py --exp $EXP --geometry gt --eye Subject_01
  python scripts/06_figures.py --exp $EXP --geometry oof --eye Subject_01 --print
  python scripts/06_figures.py --exp $EXP --geometry gt --eye Subject_01 --print
  python scripts/09_tables.py
else
  python scripts/06_figures.py --exp $EXP --geometry gt --eye Subject_01
fi
python scripts/08_compare.py
echo "end $(date)"
