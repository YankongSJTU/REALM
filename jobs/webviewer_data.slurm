#!/bin/bash
#SBATCH --job-name=realm_viewer_data
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A.out
# Regenerate the interactive viewer data: 2-D cases (healthy Duke IOVS-2012 normals if predicted, JHU healthy
# controls with the auto-selected foveal B-scan, MS macula, DME eye, ONH model) and the 3-D export of the
# existing Subject_01_pred volume.  Run after jobs/iovs_predict.slurm (submit with --dependency=afterok).
source ~/envs/digeye/bin/activate
export PYTHONPATH=$HOME/projects/REALM/src
export OMP_NUM_THREADS=4
cd $HOME/projects/REALM
set -e
python scripts/20_webviewer_data.py
python scripts/21_webviewer_3d_data.py --npz results/biomech3d/Subject_01_pred/fields.npz
if [ -f results/biomech3d/Patient1_Degree00_pred/fields.npz ]; then
  python scripts/21_webviewer_3d_data.py --npz results/biomech3d/Patient1_Degree00_pred/fields.npz
fi
ls -l webviewer/data webviewer3d/data
