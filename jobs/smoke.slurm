#!/bin/bash
# Smoke test: encoder / pretrained-weight availability + a few training iterations.
#SBATCH --job-name=realm_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A.out

source ~/envs/digeye/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DOWNLOAD_TIMEOUT=30
export HF_HOME=$HOME/projects/REALM/cache/hf
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=1
cd $HOME/projects/REALM
echo "node $(hostname) $(date)"; nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader
python - <<'EOF'
import time, torch, segmentation_models_pytorch as smp
for enc in ["resnet34", "tu-resnet34", "tu-convnext_tiny", "tu-convnext_small", "tu-swin_tiny_patch4_window7_224", "tu-maxvit_tiny_tf_224"]:
    try:
        t=time.time()
        m=smp.Unet(encoder_name=enc, encoder_weights="imagenet", in_channels=1, classes=16)
        print(f"OK   {enc:34s} params {sum(p.numel() for p in m.parameters())/1e6:6.1f}M  {time.time()-t:.1f}s", flush=True)
    except Exception as e:
        print(f"FAIL {enc:34s} {type(e).__name__}: {str(e)[:160]}", flush=True)
EOF
python scripts/02_train_fold.py --fold 0 --exp smoke --iters 60 --val_every 30 --workers 10
echo "end $(date)"
