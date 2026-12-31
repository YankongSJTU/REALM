#!/bin/bash
# Leave-one-subject-out training, one fold per array task.
#SBATCH --job-name=realm_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=$HOME/projects/REALM/cache/hf
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
echo "node $(hostname) fold ${SLURM_ARRAY_TASK_ID} exp ${EXP} start $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python scripts/02_train_fold.py --fold ${SLURM_ARRAY_TASK_ID} \
    --exp ${EXP:-unet_convnext_s} --arch ${ARCH:-unet} --encoder ${ENCODER:-tu-convnext_small} \
    --iters ${ITERS:-3000} --batch ${BATCH:-16} --lr ${LR:-3e-4} --w_hm ${W_HM:-1.0} \
    --in_ch ${IN_CH:-1} --pretrained ${PRETRAINED:-1} --workers ${WORKERS:-8}
echo "end $(date)"
