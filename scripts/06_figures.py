"""Build all report figures from the saved results (light-weight; login-node safe)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.pipeline import central_slice  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.viz import biomech_plots as BP  # noqa: E402
from digeye.viz import seg_plots as SP  # noqa: E402

PROTO = PROTOCOLS["duke8"]
OUT = ROOT / "results" / "figures"
from digeye.viz import style as VS  # noqa: E402

# canvas scale per figure for the print (Word) version: smaller canvas, unchanged font sizes
PRINT_SCALE = {"boundary": 0.75, "examples": 0.6, "pipeline": 0.6, "fields": 0.55, "shear": 0.6, "dose": 0.75,
               "population": 0.8, "sobol": 0.8, "3d": 0.6}


def render(fn, key, *args, **kwargs):
    VS.set_scale(PRINT_SCALE.get(key, 0.7) if OUT.name == "print" else 1.0,
                 dpi=220 if OUT.name == "print" else 150)
    return fn(*args, **kwargs)


def seg_figures(exp, subjects_for_maps="Subject_08", maps=False):
    OUT.mkdir(parents=True, exist_ok=True)
    summ_path = ROOT / "results" / "eval" / f"{exp}_summary.json"
    if summ_path.exists():
        render(SP.fig_boundary_accuracy, "boundary", json.load(open(summ_path)), PROTO,
               OUT / f"fig_{exp}_boundary_accuracy.png")
    items = []
    for k in range(10):
        name = f"Subject_{k + 1:02d}"
        gt = np.load(ROOT / "data" / "processed" / f"{name}.npz")
        pp = ROOT / "runs" / exp / f"fold{k}" / "pred" / f"{name}.npz"
        if not pp.exists():
            continue
        pr = np.load(pp)
        s = central_slice(dict(gt))
        errs = [np.abs(pr["boundaries"][s][b] - gt["boundaries"][0, s, b])[np.isfinite(gt["boundaries"][0, s, b])]
                for b in range(PROTO.n_boundaries)]
        items.append(dict(img=gt["images"][s], pred_labels=pr["labels"][s], gt_b=gt["boundaries"][0, s],
                          pred_b=pr["boundaries"][s], name=name, slice=int(s), mad=float(np.concatenate(errs).mean())))
        if maps and name == subjects_for_maps:
            ann = np.where(np.isfinite(gt["boundaries"][0]).any(axis=(1, 2)))[0]
            VS.set_scale(1.0)
            SP.fig_thickness_maps(ann, gt["boundaries"][0, ann], pr["boundaries"][ann], PROTO, name,
                                  OUT / f"fig_{exp}_thickness_maps_{name}.png")
    render(SP.fig_segmentation_examples, "examples", items, PROTO, OUT / f"fig_{exp}_segmentation_examples.png", 3)
    print("segmentation figures written to", OUT)


def biomech_figures(geometry="oof", eye="Subject_01"):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "" if geometry == "oof" else f"_{geometry}"                 # predicted geometry = the default pipeline
    d = BP.load_central(geometry, eye, ROOT)
    render(BP.fig_pipeline, "pipeline", d, PROTO, OUT / f"fig_biomech_pipeline_{eye}{tag}.png")
    render(BP.fig_scenario_fields, "fields", d, PROTO, OUT / f"fig_biomech_fields_{eye}{tag}.png")
    render(BP.fig_interface_shear, "shear", d, PROTO, OUT / f"fig_biomech_interface_shear_{eye}{tag}.png")
    df = pd.read_csv(ROOT / "results" / "biomech" / geometry / "summaries.csv")
    render(BP.fig_dose_response, "dose", df, OUT / f"fig_biomech_dose_response{tag}.png")
    render(BP.fig_population, "population", df, OUT / f"fig_biomech_population{tag}.png")
    sob = ROOT / "results" / "sensitivity" / "sobol_mean.csv"
    if sob.exists() and geometry == "oof":
        n = 1024 * (14 + 2)
        render(BP.fig_sobol, "sobol", sob, OUT / "fig_sobol_sensitivity.png", n_solves=f"{n:,}")
    for name in sorted((ROOT / "results" / "biomech3d").glob(f"{eye}_pred/fields.npz")):
        render(BP.fig_3d, "3d", name, PROTO, OUT / f"fig_biomech_3d_{eye}.png")
    print("biomechanics figures written to", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="unet_convnext_s")
    ap.add_argument("--geometry", default="oof")
    ap.add_argument("--eye", default="Subject_01")
    ap.add_argument("--part", default="all", choices=["all", "seg", "biomech"])
    ap.add_argument("--print", dest="print_mode", action="store_true", help="print (Word) version: smaller canvas")
    a = ap.parse_args()
    if a.print_mode:
        OUT = ROOT / "results" / "figures" / "print"
    if a.part in ("all", "seg"):
        seg_figures(a.exp, maps=not a.print_mode)
    if a.part in ("all", "biomech"):
        biomech_figures(a.geometry, a.eye)
