"""Dissection of the fixed-radius cyst-wall stress measure (reviewer round 3, S1 / S3).

The measure of Table 11 averages the in-plane maximum shear over ALL retinal solid elements within a fixed
physical radius of a cyst-wall element.  A 50-um disc spans several layers and need not be made of cyst-wall
elements at all, so an average over it can exceed the single-element peak of the cyst wall.  This script
locates the elements behind the Table 11 maxima and computes alternatives with the same fixed support:

  all     all retinal solid (non-degenerate) elements within r          [Table 11 definition]
  wall    cyst-wall elements (fluid-adjacent, non-degenerate) within r  [fixed length of cyst wall]
  layer   elements of the centre element's own layer within r           [same-material average]
  gam     area-weighted tmax/G over all retinal elements within r       [strain concentration, E-normalised]

K  production mesh (guarded), all annotated B-scans, stretch 10 % and ERM 10 %: measures (window-restricted
   centres, plus the full-width 'all' maximum of Table 11 with its dissection: position, layer, layer
   composition of the disc, centre / disc-max stress) and the window-restricted cyst-wall statistics with n
L  convergence of the alternatives under h-refinement (8 B-scans of part D/G, levels 0-2)
C  geometry swap (pred / grader-1 boundaries x pred / grader-1 fluid) with the alternatives
D  predicted boundaries Gaussian-smoothed (sigma = 1 px along x) vs as predicted
Usage: python scripts/32_wall_stress_dissect.py K|L|C|D [--workers 10] [--level-max 2]
"""
import argparse
import importlib
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
R24 = importlib.import_module("24_review_fe_checks")
P, TAB = R24.P, R24.TAB
CASES = (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=R24.far_strain(15.0, TAB) + 0.10)),
         ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=R24.far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10))))
OUT = ROOT / "results" / "review_r5"
RADII = (50.0, 100.0)
XWIN = 1.5


def layer_name(i):
    return P.layers[i] if 0 <= i < P.n_layers else ("FLUID" if i == P.fluid_id else f"id{i}")


def fields(mesh, sol, E, nu):
    sig = sol["sig"]
    sxx, syy, sxy = sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0)
    tmax, _, _, _ = R24.invariants(sxx, syy, sxy)
    X = mesh.nodes[mesh.elems]
    cen = X.mean(axis=1) * 1e3                                                      # um
    area = 0.5 * np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
    fl = mesh.elem_is_fluid
    F = mesh.to_grid(fl.astype(np.float32)) > 0.5
    N = np.zeros_like(F)
    N[1:, :] |= F[:-1, :]; N[:-1, :] |= F[1:, :]; N[:, 1:] |= F[:, :-1]; N[:, :-1] |= F[:, 1:]
    ret = (mesh.elem_row < mesh.boundary_row[-1]) & ~fl & ~mesh.elem_degenerate
    wall = ret & N.ravel()
    wcols = np.zeros(mesh.nx, bool); wcols[mesh.window_cols(XWIN)[:-1]] = True
    inwin = np.repeat(wcols, mesh.R)
    return dict(tmax=tmax, gam=tmax / (E / (2.0 * (1.0 + nu))), cen=cen, area=area, ret=ret, wall=wall, inwin=inwin, fluid=bool(fl.any()))


def measures(mesh, sol, E, nu, radii=RADII):
    f = fields(mesh, sol, E, nu)
    out = {}
    if not f["fluid"]:
        return out
    tmax, gam, cen, area, ret, wall, inwin = (f[k] for k in ("tmax", "gam", "cen", "area", "ret", "wall", "inwin"))
    x = cen[:, 0] * 1e-3 - mesh.x_center
    solid = np.where(ret)[0]
    wall_idx = np.where(wall)[0]
    tree, tree_w = cKDTree(cen[solid]), cKDTree(cen[wall_idx])
    centres = np.where(wall & inwin)[0]
    if centres.size == 0:
        centres = wall_idx
    for r in radii:
        v = {k: np.empty(len(centres)) for k in ("all", "wall", "layer", "gam")}
        for i, e in enumerate(centres):
            idx = solid[tree.query_ball_point(cen[e], r)]
            a = area[idx]
            v["all"][i] = np.sum(tmax[idx] * a) / np.sum(a)
            v["gam"][i] = np.sum(gam[idx] * a) / np.sum(a)
            jw = wall_idx[tree_w.query_ball_point(cen[e], r)]
            v["wall"][i] = tmax[jw].mean() if jw.size else tmax[e]
            ls = idx[mesh.elem_layer[idx] == mesh.elem_layer[e]]
            v["layer"][i] = np.sum(tmax[ls] * area[ls]) / np.sum(area[ls]) if ls.size else tmax[e]
        for k in ("all", "wall", "layer"):
            out[f"{k}{int(r)}_max"] = float(v[k].max() * 1e3); out[f"{k}{int(r)}_mean"] = float(v[k].mean() * 1e3)
        out[f"gam{int(r)}_max"] = float(v["gam"].max() * 100); out[f"gam{int(r)}_mean"] = float(v["gam"].mean() * 100)
    # the Table 11 value: largest 'all' 50-um average over ALL cyst-wall elements of the mesh (no window), dissected
    for r in radii[:1]:
        best, be = -1.0, None
        for e in wall_idx:
            idx = solid[tree.query_ball_point(cen[e], r)]
            val = np.sum(tmax[idx] * area[idx]) / np.sum(area[idx])
            if val > best:
                best, be, bidx = val, e, idx
        e, idx = be, bidx
        lay = mesh.elem_layer[idx]
        comp = {layer_name(l): round(float(area[idx][lay == l].sum() / area[idx].sum()), 2) for l in np.unique(lay)}
        im = idx[np.argmax(tmax[idx])]
        jw = wall_idx[tree_w.query_ball_point(cen[e], r)]
        out.update(allN_max=float(best * 1e3), allN_x_mm=float(x[e]), allN_in_window=bool(abs(x[e]) <= XWIN), allN_layer=layer_name(mesh.elem_layer[e]),
                   allN_centre_pa=float(tmax[e] * 1e3), allN_discmax_pa=float(tmax[im] * 1e3), allN_discmax_layer=layer_name(mesh.elem_layer[im]),
                   allN_n=int(len(idx)), allN_wall_share=round(float(wall[idx].mean()), 2), allN_wall50=float(tmax[jw].mean() * 1e3) if jw.size else float(tmax[e] * 1e3),
                   allN_comp="; ".join(f"{k} {v}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])))
    # window-restricted argmax of 'all' (what the revised table reports) with the same dissection
    e = centres[int(np.argmax([np.sum(tmax[solid[tree.query_ball_point(cen[c], radii[0])]] * area[solid[tree.query_ball_point(cen[c], radii[0])]])
                               / np.sum(area[solid[tree.query_ball_point(cen[c], radii[0])]]) for c in centres]))]
    idx = solid[tree.query_ball_point(cen[e], radii[0])]
    lay = mesh.elem_layer[idx]
    comp = {layer_name(l): round(float(area[idx][lay == l].sum() / area[idx].sum()), 2) for l in np.unique(lay)}
    out.update(allW_x_mm=float(x[e]), allW_layer=layer_name(mesh.elem_layer[e]), allW_centre_pa=float(tmax[e] * 1e3),
               allN_wall_shareW=round(float(wall[idx].mean()), 2), allW_comp="; ".join(f"{k} {v}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])))
    return out


def solve_slice(bnd, fluid, j0, j1, level=0, guard=True, cname=None):
    mesh, fem = R24.build_mesh(bnd, fluid, j0, j1, level=level, guard=guard)
    E, nu = R24.material_vectors(TAB, mesh.elem_layer, P)
    rows = []
    for cn, kw in CASES:
        if cname and cn != cname:
            continue
        t0 = time.time()
        sol = R24.run_case(mesh, fem, E, nu, **kw)
        sm = R24.summarise(mesh, fem, E, nu, sol)
        row = dict(case=cn, dof=fem.ndof, solve_s=time.time() - t0, fluid_fraction=sm["fluid_fraction"], cw_mean=sm["cyst_wall_taumax_Pa"], cw_p95=sm["cyst_wall_taumax_p95_Pa"],
                   cw_p99=sm["cyst_wall_taumax_p99_Pa"], cw_peak=sm["cyst_wall_taumax_peak_Pa"], cw_n=sm["cyst_wall_taumax_n"], if_peak=sm["if0_tau_peak_Pa"],
                   thick=sm["thick_retina_pct"], dstrain=sm["dstrain_inner_minus_outer_pct"])
        row.update(measures(mesh, sol, E, nu))
        rows.append(row)
    return rows


def _eye(subj):
    return R24.oof_geometry(subj)


def task_k(subj):
    eye, pr = _eye(subj)
    rows = []
    for s in np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]:
        s = int(s)
        for r in solve_slice(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, *R24.window_of(eye, s)):
            rows.append(dict(subject=subj, slice=s, level=0, **r))
        print(f"K {subj} slice {s} done", flush=True)
    return rows


def task_l(subj, level_max):
    summ = pd.read_csv(ROOT / "results" / "review_fe_fixed" / "J_wall_stress_per_slice.csv")
    sel = summ[(summ.subject == subj) & (summ.case == "Axial stretch +10%")].sort_values("nb50_max", ascending=False).head(2)
    eye, pr = _eye(subj)
    rows = []
    for _, r in sel.iterrows():
        s = int(r["slice"]); j0, j1 = R24.window_of(eye, s)
        for level in range(0, level_max + 1):
            for rr in solve_slice(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, j0, j1, level=level):
                rows.append(dict(subject=subj, slice=s, level=level, **{k: v for k, v in rr.items() if not k.startswith("allN_") and not k.startswith("allW_")}))
            print(f"L {subj} slice {s} level {level} done", flush=True)
    return rows


def task_c(subj):
    eye, pr = _eye(subj)
    rows = []
    for s in np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]:
        s = int(s); j0, j1 = R24.window_of(eye, s)
        gb, gf = eye["boundaries"][0, s], eye["fluid"][0, s] > 0
        pb, pf = pr["boundaries"][s], pr["labels"][s] == P.fluid_id
        ps = gaussian_filter1d(pb.astype(np.float64), sigma=1.0, axis=1, mode="nearest").astype(np.float32)
        for src, bnd, fl in (("pred_b+pred_f", pb, pf), ("pred_b+gt_f", pb, gf), ("gt_b+pred_f", gb, pf), ("gt_b+gt_f", gb, gf), ("predsmooth_b+pred_f", ps, pf)):
            for r in solve_slice(bnd, fl, j0, j1, guard=src.startswith("pred")):
                rows.append(dict(subject=subj, slice=s, source=src, **{k: v for k, v in r.items() if not k.startswith("allN_") and not k.startswith("allW_")}))
        print(f"C {subj} slice {s} done", flush=True)
    return rows


def run(part, fn, args, workers, out_name):
    subs = [f"Subject_{k + 1:02d}" for k in range(10)] if part != "L" else ["Subject_02", "Subject_04", "Subject_08", "Subject_09"]
    t0 = time.time()
    with Pool(min(workers, len(subs))) as pool:
        res = pool.starmap(fn, [(s, *args) for s in subs]) if args else pool.map(fn, subs)
    df = pd.DataFrame([r for rs in res for r in rs])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / out_name, index=False)
    print(f"written {OUT / out_name}: {len(df)} rows in {time.time() - t0:.0f} s")
    return df


def summary_k(df):
    st = df[df.case == "Axial stretch +10%"]
    e = st.groupby("subject").agg(fluid=("fluid_fraction", "mean"), cw_n=("cw_n", "mean"), cw_p95=("cw_p95", "max"), cw_peak=("cw_peak", "max"), allN_max=("allN_max", "max"),
                                  all50_max=("all50_max", "max"), wall50_max=("wall50_max", "max"), layer50_max=("layer50_max", "max"), gam50_max=("gam50_max", "max"),
                                  wall100_max=("wall100_max", "max"), allN_layer=("allN_layer", "first"), allN_x=("allN_x_mm", "first"))
    print(e.round(2).to_string())
    for c in ("allN_max", "all50_max", "wall50_max", "layer50_max", "gam50_max", "wall100_max", "cw_p95", "cw_peak"):
        r = spearmanr(e[c], e.fluid)
        print(f"  {c:12s} per-eye largest {e[c].min():.0f}-{e[c].max():.0f} ({e[c].max() / max(e[c].min(), 1e-9):.1f}x) | rho vs fluid {r.correlation:+.2f} p={r.pvalue:.3f}")
    print("Table-11 maxima inside the central window:", int(st.allN_in_window.sum()), "/", len(st), "| layer of the centre element:",
          st.allN_layer.value_counts().to_dict())
    print("wall share of the disc at the Table-11 maximum: median", round(float(st.allN_wall_share.median()), 2))
    print(st.loc[st.groupby("subject").allN_max.idxmax(), ["subject", "slice", "allN_max", "allN_x_mm", "allN_in_window", "allN_layer", "allN_centre_pa", "allN_discmax_pa", "allN_discmax_layer", "allN_wall50", "cw_peak", "allN_comp"]].round(1).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=list("KLCD"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--level-max", type=int, default=2)
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    if a.part == "K":
        summary_k(run("K", task_k, [], a.workers, "K_wall_stress_dissect.csv"))
    elif a.part == "L":
        df = run("L", task_l, [a.level_max], min(a.workers, 4), "L_alt_convergence.csv")
        cols = ["dof", "solve_s", "all50_max", "wall50_max", "layer50_max", "gam50_max", "all100_max", "wall100_max", "cw_p95", "cw_peak"]
        print(df.groupby(["case", "level"])[cols].mean().round(1).to_string())
    elif a.part == "C":
        df = run("C", task_c, [], a.workers, "C_swap_alt.csv")
        cols = ["cw_mean", "cw_p95", "cw_peak", "cw_n", "all50_max", "wall50_max", "layer50_max", "dstrain", "if_peak"]
        print(df.groupby(["case", "source"])[cols].mean().round(1).to_string())
