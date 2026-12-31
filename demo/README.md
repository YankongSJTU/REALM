# REALM demo

* `make_demo_data.py` builds `data/demo_bscan.npz`: a synthetic macular B-scan (Duke DME grid, 496 x 768 px) with a foveal pit and two
  cystoid spaces, its 'manual' boundaries and fluid mask, and a simulated network output (boundaries perturbed by ~1.5 px of smooth error,
  fluid mask dilated on one side and eroded on the other). No patient data is involved.
* `run_demo.py` meshes the simulated output, solves IOP 15 / 45 mmHg, +10 % axial stretch and 10 % ERM traction (and the same for the
  'manual' geometry), writes `output/summary.json` and `output/fig_demo.png`, and with `--viewer` the data of the interactive viewers.

## Using the released checkpoint on your own B-scans

1. Download `realm_unet_convnext_s_fold0.pt` from the [releases](https://github.com/YankongSJTU/REALM/releases) page
   (`gh release download v0.1 -p '*.pt'` or `curl -L -o realm_unet_convnext_s_fold0.pt <asset url>`).
2. Prepare your volume in the Duke DME convention with `scripts/01_prepare_data.py` (8 boundaries: ILM, NFL/GCL-IPL, GCL-IPL/INL, INL/OPL,
   OPL/ONL, ISM/ISE, ISE/OS, RPE/BM; 3.87 um axial, 11.3 um lateral pixel size assumed), i.e. `data/processed/<Subject>.npz`
   with `images (61, 496, 768)`, optional `boundaries (2, 61, 8, 768)` and `fluid`.
3. Predict (CPU or GPU): `PYTHONPATH=src python scripts/02c_predict.py --ckpt realm_unet_convnext_s_fold0.pt --data data/processed`
   -> `runs/released/fold0/pred/<Subject>.npz` with `boundaries`, `conf`, `labels`, `fluid_prob` (same layout as the training-time predictions).
4. Mesh and solve: load the prediction npz and call `digeye.biomech.pipeline.mesh_from_slice(boundaries, fluid_mask, DUKE8, xwin=...)` and
   `digeye.biomech.scenarios.run_case(...)` exactly as `demo/run_demo.py` does for the simulated output. For volumes named like the Duke release
   (`Subject_01.npz` ...) the batch script works too: `PYTHONPATH=src python scripts/04_biomech_demo.py --geometry oof --pred_exp released --subjects Subject_01`
   (it reads `runs/<pred_exp>/fold<k>/pred/<Subject>.npz` with k = subject number - 1).

The checkpoint was trained on Duke DME eyes 2-10 (fold 0 of the leave-one-patient-out cross-validation) and is released for research use only;
it inherits the terms of the Duke DME dataset. The 5-member deep ensembles and the JHU-adapted models of the paper are not released.
