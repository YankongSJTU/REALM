"""Why do the smooth JHU lines behave like the unsmoothed Duke lines under ERM traction? (reviewer R2.2, 2026-12-29)

A  roughness of the three inner boundaries (mean |second difference| along x, px and µm, delineated columns):
   JHU manual splines vs Duke manual lines (grader 1, as stored) vs Duke predicted boundaries
B  JHU ERM variants (35 subjects x 11 central B-scans; IOP 15 + ERM 10 %): reference | boundaries smoothed along x
   (sigma = 1 px = 5.8 um, and sigma = 11.3 um) | outer-layer priors set to the Duke values (IS / OS / RPE = 20 kPa,
   nu 0.48) | both
C  Duke window-width control: smoothed-manual (gts) and predicted (oof) Duke geometry re-solved with the analysis
   window narrowed to the mean JHU width (centred on the fovea); IOP 15 + ERM 10 %
D  inner-layer thickness (RNFL + GCC + INL + OPL, window mean, um) of the Duke vs JHU eyes from the saved summaries
Usage: python scripts/30_protocol_checks.py [--workers 8]     -> results/review_protocol/*.csv + printed summary
"""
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

JHU, DUKE = PROTOCOLS["jhu9"], PROTOCOLS["duke8"]
TAB = load_table(ROOT / "configs" / "materials.yaml")
OUT = ROOT / "results" / "review_protocol"
OUT.mkdir(parents=True, exist_ok=True)
CTX = {}
ERM = dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10))
IOP15 = dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB))
DUKE_OUTER = {"IS": dict(E=20.0, nu=0.48), "OS": dict(E=20.0, nu=0.48), "RPE": dict(E=20.0, nu=0.48)}


def rough(b, lat_um, ks=(0, 1, 2)):
    v = []
    for k in ks:
        ok = np.isfinite(b[k])
        d2 = np.abs(np.diff(b[k][ok], 2))
        v.append(d2.mean() if len(d2) else np.nan)
    return float(np.nanmean(v)), float(np.nanmean(v) * lat_um)


def init_jhu(meta, jhu_width_mm):
    CTX["meta"], CTX["jhu_width_mm"] = meta, jhu_width_mm


def jhu_task(task):
    sid, s = task
    m = CTX["meta"]["subjects"][sid]
    proto = dataclasses.replace(JHU, px_axial_um=m["scale_z_um"], px_lateral_um=m["scale_x_um"], slice_pitch_um=m["distance_um"])
    d = np.load(ROOT / "data" / "processed_jhu" / f"{sid}.npz")
    b0 = d["boundaries"][s].astype(np.float32)
    H, W = d["images"].shape[1:]
    from scipy.ndimage import gaussian_filter1d
    out = []
    variants = (("ref", b0, False), ("smooth1px", gaussian_filter1d(b0, 1.0, axis=1), False),
                ("smooth11um", gaussian_filter1d(b0, 11.3 / m["scale_x_um"], axis=1), False), ("duke_outer", b0, True),
                ("smooth11um_duke_outer", gaussian_filter1d(b0, 11.3 / m["scale_x_um"], axis=1), True))
    for src, bnd, duk in variants:
        mesh, fem = mesh_from_slice(bnd, np.zeros((H, W), bool), proto, x_step=1)
        E, nu = material_vectors(TAB, mesh.elem_layer, proto, overrides=DUKE_OUTER if duk else None)
        r15 = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **IOP15))
        re_ = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **ERM))
        ifp = max(v for k, v in re_.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
        inner = sum(re_[f"thick_{k}_um"] for k in ("RNFL", "GCC", "INL", "OPL") if np.isfinite(re_[f"thick_{k}_um"]))
        out.append(dict(subject=sid, group=m["group"], slice=int(s), variant=src, width_mm=mesh.width,
                        thick_iop15=r15["thick_retina_pct"], thick_erm=re_["thick_retina_pct"], thick_erm_incr=re_["thick_retina_pct"] - r15["thick_retina_pct"],
                        if_peak=ifp, exx_in=re_["exx_inner_pct"], exx_out=re_["exx_outer_pct"], dstrain=re_["dstrain_inner_minus_outer_pct"],
                        inner_thick_um=inner))
    return out


def duke_task(task):
    subj, s, geom, half_w_cols = task
    eye = dict(np.load(ROOT / "data" / "processed" / f"{subj}.npz"))
    if geom == "gts":
        from scipy.ndimage import gaussian_filter1d
        bnd = gaussian_filter1d(np.nan_to_num(eye["boundaries"][0, s], nan=0.0), 1.0, axis=1); fl = eye["fluid"][0, s] > 0
    else:
        k = int(subj.split("_")[1]) - 1
        pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{subj}.npz")
        bnd, fl = pr["boundaries"][s], pr["labels"][s] == DUKE.fluid_id
    cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
    j0, j1 = int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN
    c = 0.5 * (j0 + j1)
    out = []
    for name, xwin in (("full", (j0, j1)), ("jhu_width", (int(round(c - half_w_cols)), int(round(c + half_w_cols))))):
        mesh, fem = mesh_from_slice(bnd, fl, DUKE, x_step=1, xwin=xwin)
        E, nu = material_vectors(TAB, mesh.elem_layer, DUKE)
        r15 = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **IOP15))
        re_ = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **ERM))
        ifp = max(v for k, v in re_.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
        inner = sum(re_[f"thick_{k}_um"] for k in ("RNFL", "GCC", "INL", "OPL") if np.isfinite(re_[f"thick_{k}_um"]))
        out.append(dict(subject=subj, geometry=geom, slice=int(s), variant=name, width_mm=mesh.width,
                        thick_iop15=r15["thick_retina_pct"], thick_erm=re_["thick_retina_pct"], thick_erm_incr=re_["thick_retina_pct"] - r15["thick_retina_pct"],
                        if_peak=ifp, exx_in=re_["exx_inner_pct"], exx_out=re_["exx_outer_pct"], dstrain=re_["dstrain_inner_minus_outer_pct"], inner_thick_um=inner))
    return out


MARGIN = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    meta = json.load(open(ROOT / "data" / "processed_jhu" / "meta.json"))
    jhu_sum = pd.read_csv(ROOT / "results" / "jhu_biomech" / "summaries.csv")
    jhu_width = float(jhu_sum.width_mm.mean())
    # ---- A roughness
    rows = []
    for sid in sorted(meta["subjects"]):
        m = meta["subjects"][sid]
        d = np.load(ROOT / "data" / "processed_jhu" / f"{sid}.npz")
        r = np.mean([rough(d["boundaries"][s], m["scale_x_um"])[0] for s in range(19, 30)]), np.mean([rough(d["boundaries"][s], m["scale_x_um"])[1] for s in range(19, 30)])
        rows.append(dict(set="JHU manual spline", subject=sid, rough_px=r[0], rough_um=r[1]))
    for k in range(10):
        subj = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{subj}.npz")
        pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{subj}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        rows.append(dict(set="Duke manual (grader 1)", subject=subj, rough_px=np.mean([rough(eye["boundaries"][0, s], 11.3)[0] for s in ann]), rough_um=np.mean([rough(eye["boundaries"][0, s], 11.3)[1] for s in ann])))
        rows.append(dict(set="Duke predicted", subject=subj, rough_px=np.mean([rough(pr["boundaries"][s], 11.3)[0] for s in ann]), rough_um=np.mean([rough(pr["boundaries"][s], 11.3)[1] for s in ann])))
    A = pd.DataFrame(rows); A.to_csv(OUT / "A_roughness.csv", index=False)
    print("A. roughness of the inner boundaries (mean |2nd difference|):")
    print(A.groupby("set")[["rough_px", "rough_um"]].agg(["mean", "std"]).round(3).to_string())
    print(f"   JHU analysis-window width: {jhu_width:.2f} mm (mean over B-scans)")
    # ---- B JHU variants
    tasks = [(sid, s) for sid in sorted(meta["subjects"]) for s in range(19, 30)]
    with Pool(a.workers, initializer=init_jhu, initargs=(meta, jhu_width)) as pool:
        res = [r for rr in pool.imap_unordered(jhu_task, tasks, chunksize=2) for r in rr]
    B = pd.DataFrame(res); B.to_csv(OUT / "B_jhu_variants.csv", index=False)
    print("\nB. JHU ERM 10 % (IOP 15 superposed) — variants (mean over subjects of the B-scan means):")
    g = B.groupby(["group", "variant"])[["thick_erm", "thick_erm_incr", "if_peak", "dstrain", "exx_in", "exx_out"]].apply(lambda d: d.groupby(B.loc[d.index, "subject"]).mean().mean())
    print(g.round(2).to_string())
    # ---- C Duke window control
    half_w_cols = 0.5 * jhu_width * 1e3 / 11.3
    tasks = []
    for k in range(10):
        subj = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{subj}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            for geom in ("gts", "oof"):
                tasks.append((subj, int(s), geom, half_w_cols))
    with Pool(a.workers) as pool:
        res = [r for rr in pool.imap_unordered(duke_task, tasks, chunksize=2) for r in rr]
    C = pd.DataFrame(res); C.to_csv(OUT / "C_duke_window.csv", index=False)
    print("\nC. Duke ERM 10 % — full analysis window vs window narrowed to the JHU width:")
    g = C.groupby(["geometry", "variant"])[["width_mm", "thick_erm", "thick_erm_incr", "if_peak", "dstrain", "exx_in", "exx_out"]].apply(lambda d: d.groupby(C.loc[d.index, "subject"]).mean().mean())
    print(g.round(2).to_string())
    # ---- D inner-layer thickness
    D = pd.concat([B[B.variant == "ref"].assign(set="JHU " + B.group), C[C.variant == "full"].assign(set="Duke " + C.geometry)])
    print("\nD. inner-layer thickness (RNFL+GCC+INL+OPL, window mean, um) and ERM inner strain:")
    print(D.groupby("set")[["inner_thick_um", "exx_in", "exx_out", "dstrain"]].apply(lambda d: d.groupby(D.loc[d.index, "subject"]).mean().mean()).round(2).to_string())
    D.to_csv(OUT / "D_inner_thickness.csv", index=False)


if __name__ == "__main__":
    main()
