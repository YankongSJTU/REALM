"""Does the foveal pit under the membrane explain the DME-vs-JHU ERM gap? (reviewer R2.2 follow-up, 2026-12-29)
JHU manual geometry, ERM 10 % (IOP 15 superposed), reference vs 'pit flattened': within |x - x_fovea| <= 0.6 mm the ILM is
replaced by the straight line between its values at the window edges of that range and every inner boundary is shifted
down by the same amount (layers preserved, pit removed). Also reports the pit depth of the Duke (smoothed manual) and JHU eyes.
Usage: python scripts/31_foveal_pit_test.py [--workers 8]  -> results/review_protocol/E_foveal_pit.csv"""
import argparse
import dataclasses
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.materials import load_table, material_vectors  # noqa: E402
from digeye.biomech.pipeline import far_strain, mesh_from_slice  # noqa: E402
from digeye.biomech.scenarios import run_case, summarise  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

JHU = PROTOCOLS["jhu9"]
TAB = load_table(ROOT / "configs" / "materials.yaml")
ERM = dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10))
IOP15 = dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB))
OUT = ROOT / "results" / "review_protocol"
CTX = {}


def init(meta):
    CTX["meta"] = meta


def flatten_pit(b, lat_um, half_mm=0.6):
    b = b.copy()
    ok = np.isfinite(b[0])
    xs = np.where(ok)[0]
    if len(xs) < 10:
        return b
    jf = int(xs[np.argmin(b[0][xs])])                     # ILM minimum = fovea
    hw = int(round(half_mm * 1e3 / lat_um))
    jl, jr = max(0, jf - hw), min(b.shape[1] - 1, jf + hw)
    y0, y1 = float(b[0][jl]), float(b[0][jr])
    for j in range(jl, jr + 1):
        target = y0 + (y1 - y0) * (j - jl) / max(jr - jl, 1)
        shift = target - float(b[0][j])
        for k in range(8):
            if np.isfinite(b[k][j]):
                b[k][j] += max(shift, 0.0)                 # move the whole stack down where the ILM dips
    return b


def jhu_task(task):
    sid, s = task
    m = CTX["meta"]["subjects"][sid]
    proto = dataclasses.replace(JHU, px_axial_um=m["scale_z_um"], px_lateral_um=m["scale_x_um"], slice_pitch_um=m["distance_um"])
    d = np.load(ROOT / "data" / "processed_jhu" / f"{sid}.npz")
    b0 = d["boundaries"][s].astype(np.float32)
    H, W = d["images"].shape[1:]
    ok = np.isfinite(b0[0]); xs = np.where(ok)[0]
    pit = float(np.nanmax(b0[0][xs]) - np.nanmin(b0[0][xs])) * m["scale_z_um"] if len(xs) else np.nan
    out = []
    for src, bnd in (("ref", b0), ("pit_flat", flatten_pit(b0, m["scale_x_um"]))):
        mesh, fem = mesh_from_slice(bnd, np.zeros((H, W), bool), proto, x_step=1)
        E, nu = material_vectors(TAB, mesh.elem_layer, proto)
        r15 = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **IOP15))
        re_ = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **ERM))
        ifp = max(v for k, v in re_.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
        out.append(dict(subject=sid, group=m["group"], slice=int(s), variant=src, pit_depth_um=pit,
                        thick_erm_incr=re_["thick_retina_pct"] - r15["thick_retina_pct"], if_peak=ifp,
                        exx_in=re_["exx_inner_pct"], exx_out=re_["exx_outer_pct"], dstrain=re_["dstrain_inner_minus_outer_pct"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    meta = json.load(open(ROOT / "data" / "processed_jhu" / "meta.json"))
    tasks = [(sid, s) for sid in sorted(meta["subjects"]) for s in range(19, 30)]
    with Pool(a.workers, initializer=init, initargs=(meta,)) as pool:
        res = [r for rr in pool.imap_unordered(jhu_task, tasks, chunksize=2) for r in rr]
    E = pd.DataFrame(res); E.to_csv(OUT / "E_foveal_pit.csv", index=False)
    pd.set_option("display.width", 200)
    print("JHU ERM 10 %: reference vs foveal pit flattened (mean over subjects):")
    print(E.groupby(["group", "variant"]).apply(lambda x: x.groupby("subject")[["pit_depth_um", "thick_erm_incr", "if_peak", "exx_in", "exx_out", "dstrain"]].mean().mean()).round(2).to_string())
    # pit depth of the Duke eyes (smoothed manual geometry) for comparison
    from scipy.ndimage import gaussian_filter1d
    rows = []
    for k in range(10):
        subj = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{subj}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            b = gaussian_filter1d(np.nan_to_num(eye["boundaries"][0, s], nan=0.0), 1.0, axis=1)[0]
            cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
            j0, j1 = int(cols[0]) + 12, int(cols[-1]) - 12
            bb = b[j0:j1]
            rows.append(dict(subject=subj, central=int(s) == int(ann[np.argmin(np.abs(ann - (eye["images"].shape[0] - 1) / 2))]), pit_depth_um=float(bb.max() - bb.min()) * 3.87))
    P = pd.DataFrame(rows)
    print("\nILM pit depth (max - min over the analysis window, um), mean over subjects / central B-scan:")
    print(P.groupby("subject").pit_depth_um.agg(["mean", "max"]).round(0).T.to_string())
    print("Duke central B-scan pit depth (um):", round(float(P[P.central].pit_depth_um.mean()), 0), "| JHU central B-scan pit depth (um):", round(float(E[(E.slice == 24) & (E.group == "HC")].pit_depth_um.mean()), 0))


if __name__ == "__main__":
    main()
