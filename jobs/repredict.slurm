#!/bin/bash
# Re-run inference from saved checkpoints (light GPU job).
#SBATCH --job-name=realm_repred
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
python scripts/02b_repredict.py --exp ${EXP:-ablate_nohm} --arch ${ARCH:-unet} --encoder ${ENCODER:-resnet34} \
    --w_hm ${W_HM:-0} --folds ${FOLDS:-0,1,2,3,4,5,6,7}
