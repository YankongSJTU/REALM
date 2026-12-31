#!/bin/bash
#SBATCH --job-name=realm_3d_iovs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A.out
# Healthy-eye 3-D volume: Duke IOVS-2012 "Reproducibility Study" volume (100 B-scans, Bioptigen, 6 mm raster)
# with the zero-shot 10-fold 8-boundary prediction (scripts/14c).  Pixel sizes: axial 3.87 um, lateral 11.3 um
# (anatomically calibrated, = DME release), pitch 110 um (nominal).  Overrides: VOL, HX, HK, XSTEP, KSTEP.
source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd $HOME/projects/REALM
VOL=${VOL:-Patient1_Degree00}
echo "node $(hostname) $VOL start $(date)"
python scripts/07_biomech_3d.py --subject $VOL --geometry pred \
    --eye_npz data/processed_iovs/$VOL.npz --pred_npz data/pred_iovs/$VOL.npz \
    --axial_um ${AXIAL:-3.87} --lateral_um ${LAT:-11.3} --pitch_um ${PITCH:-110} \
    --x_step ${XSTEP:-4} --k_step ${KSTEP:-2} --half_x_px ${HX:-450} --half_k ${HK:-48} --despike ${DESPIKE:-11} --z_smooth ${ZSMOOTH:-2} --tol ${TOL:-1e-6}
echo "end $(date)"
