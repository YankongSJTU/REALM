"""Finite-element checks raised by the reviewer (2026-12-28).

A  flat-stretch   flat layered block (production materials): IOP 15 vs IOP 15 + 10 % stretch, per-layer
                  thinning increment against the plane-strain bound -nu/(1-nu)*eps  -> tests the solver,
                  the B-bar formulation and the thickness measurement independently of geometry
B  fields         saved foveal-slice fields (results/biomech/oof/*_central.npz): eps_xx / eps_yy per layer,
                  vertical strain and u_y of the lowest sclera node rows at the edge vs the interior
C  real-stretch   re-solve selected B-scans: per-layer increments, column-wise thickness strain, eps_xx by
                  column band; virtual-layer discretisation variants (n_choroid, n_sclera); tau_nt vs tau_xy
D  convergence    cyst-wall shear under mesh h-refinement (level 0,1,2) and fluid-mask corner rounding
                  (Gaussian sigma r px): peak / P99 / P95 / mean and the inter-eye ratio (02 vs 08)
Usage: python scripts/24_review_fe_checks.py A|B|C|D [--subjects 01,02,08] [--level-max 2] [--out results/review_fe]
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.fem2d import Elasticity2D, lame  # noqa: E402
from digeye.biomech.materials import load_table, material_vectors  # noqa: E402
from digeye.biomech.mesh import LayeredMesh  # noqa: E402
from digeye.biomech.pipeline import clean_fluid, far_strain, mesh_from_slice  # noqa: E402
from digeye.biomech.scenarios import invariants, run_case, summarise  # noqa: E402
from digeye.schema import DUKE8  # noqa: E402
from digeye.seg.boundaries import fill_boundaries_safe  # noqa: E402

P = DUKE8
TAB = load_table(ROOT / "configs" / "materials.yaml")
OUT = ROOT / "results" / "review_fe"
FIG_DIR = ROOT / "results" / "figures"
MARGIN = 12


# ----------------------------------------------------------------------------- helpers
def layer_increment(s_a, s_b, keys):
    return {k: s_b[f"thick_{k}_pct"] - s_a[f"thick_{k}_pct"] for k in keys}


def analytic_increment(keys, eps=0.10):
    out = {}
    for k in keys:
        nu = TAB["layers"][k]["nu"] if k in TAB["layers"] else {"choroid": TAB["tissues"]["CHOROID"]["nu"], "sclera": TAB["tissues"]["SCLERA"]["nu"]}[k]
        out[k] = -nu / (1.0 - nu) * eps * 100.0
    return out


def cyst_wall_stats(mesh, sol, restrict_window=True):
    """|tau| statistics (Pa) in solid elements sharing a face with a fluid element."""
    sig = sol["sig"]
    sxx, syy, sxy = sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0)
    tmax, _, _, _ = invariants(sxx, syy, sxy)
    fl = mesh.elem_is_fluid
    if not fl.any():
        return dict(n=0)
    F = mesh.to_grid(fl.astype(np.float32)) > 0.5
    N = np.zeros_like(F)
    N[1:, :] |= F[:-1, :]
    N[:-1, :] |= F[1:, :]
    N[:, 1:] |= F[:, :-1]
    N[:, :-1] |= F[:, 1:]
    nb = (~fl) & ~mesh.elem_degenerate & N.ravel()
    if restrict_window:
        ecols = np.zeros(mesh.nx, bool)
        ecols[mesh.window_cols(1.5)[:-1]] = True
        nb &= np.repeat(ecols, mesh.R)
    v = tmax[nb] * 1e3
    vxy = np.abs(sxy[nb]) * 1e3
    return dict(n=int(nb.sum()), mean=float(v.mean()), p95=float(np.percentile(v, 95)), p99=float(np.percentile(v, 99)),
                peak=float(v.max()), peak_xy=float(vxy.max()), p99_xy=float(np.percentile(vxy, 99)),
                fluid_elems=int(fl.sum()))


def tau_nt(mesh, sol, b):
    """Interface shear in the local interface frame (|tau_nt| = |n . sigma . t|, element rows above/below the
    boundary, undeformed tangent) vs the global |tau_xy|, for boundary b, in the central window."""
    sig = sol["sig"]
    sxy = sig[..., 2].mean(0)
    g_xy, g_xx, g_yy = mesh.to_grid(sxy), mesh.to_grid(sig[..., 0].mean(0)), mesh.to_grid(sig[..., 1].mean(0))
    r = mesh.boundary_row[b]
    dx, dy = np.diff(mesh.X[r]), np.diff(mesh.Y0[r])            # element-wise tangent of the boundary row
    L = np.hypot(dx, dy)
    tx, ty = dx / L, dy / L
    nx_, ny_ = ty, -tx
    cols = mesh.window_cols(1.5)[:-1]
    tn_all, xy_all = [], []
    for rr in (r - 1, r):
        if 0 <= rr < mesh.R:
            tn = nx_ * g_xx[rr] * tx + nx_ * g_xy[rr] * ty + ny_ * g_xy[rr] * tx + ny_ * g_yy[rr] * ty
            tn_all.append(np.abs(tn[cols]))
            xy_all.append(np.abs(g_xy[rr][cols]))
    tn, xy = np.concatenate(tn_all), np.concatenate(xy_all)
    return dict(taunt_mean=float(tn.mean() * 1e3), taunt_peak=float(tn.max() * 1e3), tauxy_mean=float(xy.mean() * 1e3), tauxy_peak=float(xy.max() * 1e3))


def oof_geometry(subject):
    eye = dict(np.load(ROOT / "data" / "processed" / f"{subject}.npz"))
    k = int(subject.split("_")[1]) - 1
    pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{subject}.npz")
    return eye, pr


def window_of(eye, s):
    cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
    return int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN


def build_mesh(bnd, fluid, j0, j1, level=0, round_px=0.0, guard=True, **kw):
    """Production mesh (level 0) or a uniformly h-refined copy (lateral spacing /2^level, element rows x2^level)
    with the SAME geometry: production fluid cleaning at level 0, optional Gaussian corner rounding."""
    fluid = clean_fluid(np.asarray(fluid, bool))
    if round_px > 0:
        from scipy.ndimage import gaussian_filter
        fluid = gaussian_filter(fluid.astype(float), round_px) > 0.5
    if guard:
        from digeye.biomech.pipeline import spike_guard
        bnd = spike_guard(bnd)[0]                      # on the original columns, before any lateral interpolation
    if level == 0:
        return mesh_from_slice(bnd, fluid, P, x_step=1, xwin=(j0, j1), clean=False, spike_guard_kw={} if guard else False, **kw)
    f = 2 ** level
    W = bnd.shape[1]
    xf = np.arange((W - 1) * f + 1) / f
    b_f = np.stack([np.interp(xf, np.arange(W), b) for b in bnd]).astype(np.float32)
    fluid_f = np.repeat(fluid, f, axis=1)[:, :xf.size]                     # (H, (W-1)*f+1): matches the interpolated boundaries
    proto_f = dataclasses.replace(P, px_lateral_um=P.px_lateral_um / f, n_sub=tuple(n * f for n in P.n_sub))
    return mesh_from_slice(b_f, fluid_f, proto_f, x_step=1, xwin=(j0 * f, j1 * f), clean=False, spike_guard_kw={} if guard else False, **kw)


def sclera_edge_metrics(mesh, sol):
    """u_y and vertical strain of the lowest sclera node rows: outermost 5 columns vs interior."""
    u = sol["u"].reshape(-1, 2)[:, 1]
    npr = mesh.nx + 1
    R = mesh.R
    rows = {"uy_rowR-1_um": u[(R - 1) * npr:R * npr] * 1e3, "uy_rowR-2_um": u[(R - 2) * npr:(R - 1) * npr] * 1e3}
    dy = (mesh.Y0[R] - mesh.Y0[R - 1])[0]
    eyy_bottom = (u[R * npr:(R + 1) * npr] - u[(R - 1) * npr:R * npr]) / dy * 100
    out = {}
    for k, v in rows.items():
        out[k + "_edge"] = [float(x) for x in v[:5]] + [float(x) for x in v[-5:]]
        out[k + "_interior"] = float(np.median(v[10:-10]))
    out["eyy_bottomrow_edge_pct"] = [float(x) for x in eyy_bottom[:5]] + [float(x) for x in eyy_bottom[-5:]]
    out["eyy_bottomrow_interior_pct"] = float(np.median(eyy_bottom[10:-10]))
    e = sol["eps"][..., 1].mean(0).reshape(R, mesh.nx)
    out["eyy_elem_bottomrow_edge_pct"] = [float(x) for x in e[-1, :5] * 100] + [float(x) for x in e[-1, -5:] * 100]
    out["eyy_elem_bottomrow_interior_pct"] = float(np.median(e[-1, 10:-10]) * 100)
    out["eyy_elem_row_above_bottom_edge_pct"] = [float(x) for x in e[-2, :5] * 100] + [float(x) for x in e[-2, -5:] * 100]
    out["eyy_elem_row_above_bottom_interior_pct"] = float(np.median(e[-2, 10:-10]) * 100)
    return out


# ----------------------------------------------------------------------------- A
def part_a():
    W, H = 768, 496
    thick_px = np.array([10, 15, 13, 16, 6, 4, 2], float)
    top = 200.0
    yb = (top + np.concatenate([[0], np.cumsum(thick_px)]))[:, None].repeat(W, 1)
    yy = np.arange(H)[:, None]
    lab0 = (yb[:, None, :] + 0.5 <= yy[None, :, :]).sum(axis=0).astype(np.uint8)
    cx, cy, rx, ry = W // 2, int(top + 38), 40, 4
    X, Y = np.meshgrid(np.arange(W), np.arange(H))
    cyst = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
    rows = []
    for name, lab in (("flat_no_cyst", lab0), ("flat_with_cyst", np.where(cyst, P.fluid_id, lab0))):
        mesh = LayeredMesh(yb, P, lab, j0=MARGIN, j1=W - 1 - MARGIN)
        fem = Elasticity2D(mesh.nodes, mesh.elems)
        E, nu = material_vectors(TAB, mesh.elem_layer, P)
        es = far_strain(15.0, TAB)
        cases = {"iop15": dict(iop_mmhg=15.0, far_strain=es), "iop15_stretch10": dict(iop_mmhg=15.0, far_strain=es + 0.10),
                 "stretch10_only": dict(iop_mmhg=0.0, far_strain=0.10)}
        S = {k: summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **kw)) for k, kw in cases.items()}
        keys = list(P.layers) + ["choroid", "sclera"]
        inc = layer_increment(S["iop15"], S["iop15_stretch10"], keys)
        ana = analytic_increment(keys)
        row = dict(mesh=name, dof=fem.ndof, retina_inc=S["iop15_stretch10"]["thick_retina_pct"] - S["iop15"]["thick_retina_pct"],
                   retina_pure=S["stretch10_only"]["thick_retina_pct"], exx_inner=S["iop15_stretch10"]["exx_inner_pct"])
        for k in keys:
            row[f"inc_{k}"] = inc[k]; row[f"ana_{k}"] = ana[k]; row[f"pure_{k}"] = S["stretch10_only"][f"thick_{k}_pct"]
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "A_flat_stretch.csv", index=False)
    pd.set_option("display.width", 250)
    for k in list(P.layers) + ["choroid", "sclera"]:
        df[f"diff_{k}"] = df[f"inc_{k}"] - df[f"ana_{k}"]
    print(df[["mesh", "dof", "retina_inc", "retina_pure", "exx_inner"] + [f"inc_{k}" for k in keys] + [f"diff_{k}" for k in keys]].T.to_string())


# ----------------------------------------------------------------------------- B
def part_b(subjects):
    rows = []
    for subj in subjects:
        f = np.load(ROOT / "results" / "biomech" / "oof" / f"{subj}_central.npz")
        names = [str(x) for x in f["case_names"]]
        X, Y0, br, xw = f["X"], f["Y0"], f["boundary_row"], f["xw_cols"]
        R, nx = X.shape[0] - 1, X.shape[1] - 1
        n_scl, n_ch = 6, 5
        for cname in ("IOP 15 mmHg", "Axial stretch +10%", "ERM traction 10%"):
            ci = names.index(cname)
            exx, eyy, uy = f[f"c{ci}_exx"], f[f"c{ci}_eyy"], f[f"c{ci}_uy"]
            u = f[f"c{ci}_u"].reshape(-1, 2)[:, 1]
            npr = nx + 1
            row = dict(subject=subj, case=cname)
            # per-layer mean strain over the window columns (element rows of the layer)
            for i, k in enumerate(P.layers):
                r0, r1 = br[i], br[i + 1]
                row[f"exx_{k}"] = float(exx[r0:r1][:, xw[:-1]].mean() * 100)
                row[f"eyy_{k}"] = float(eyy[r0:r1][:, xw[:-1]].mean() * 100)
            row["exx_choroid"] = float(exx[R - n_scl - n_ch:R - n_scl][:, xw[:-1]].mean() * 100)
            row["exx_sclera"] = float(exx[R - n_scl:, :][:, xw[:-1]].mean() * 100)
            # eps_xx by column band for the inner layers (rows 0..br[3])
            inner = exx[:br[3]]
            xc = nx // 2
            row["exx_inner_center"] = float(inner[:, xc - 20:xc + 20].mean() * 100)
            row["exx_inner_window"] = float(inner[:, xw[:-1]].mean() * 100)
            row["exx_inner_edges"] = float(np.concatenate([inner[:, :30].ravel(), inner[:, -30:].ravel()]).mean() * 100)
            # sclera bottom node rows
            dy = (Y0[R] - Y0[R - 1])[0]
            eyy_b = (u[R * npr:(R + 1) * npr] - u[(R - 1) * npr:R * npr]) / dy * 100
            row["uy_bottomm1_edge"] = float(np.mean(np.abs(u[(R - 1) * npr:(R - 1) * npr + 5]) * 1e3))
            row["uy_bottomm1_edge_vals"] = [round(float(x) * 1e3, 1) for x in u[(R - 1) * npr:(R - 1) * npr + 5]] + [round(float(x) * 1e3, 1) for x in u[R * npr - 5:R * npr]]
            row["uy_bottomm1_interior"] = float(np.median(u[(R - 1) * npr + 10:(R - 1) * npr + nx - 10]) * 1e3)
            row["eyy_nodal_bottomrow_edge_vals"] = [round(float(x), 2) for x in eyy_b[:5]] + [round(float(x), 2) for x in eyy_b[-5:]]
            row["eyy_nodal_bottomrow_interior"] = float(np.median(eyy_b[10:-10]))
            row["eyy_elem_bottomrow_edge_vals"] = [round(float(x) * 100, 2) for x in eyy[-1, :5]] + [round(float(x) * 100, 2) for x in eyy[-1, -5:]]
            row["eyy_elem_bottomrow_interior"] = float(np.median(eyy[-1, 10:-10]) * 100)
            row["eyy_elem_sclera_all_interior"] = float(np.median(eyy[R - n_scl:, 10:-10]) * 100)
            row["exx_elem_sclera_interior"] = float(np.median(exx[R - n_scl:, 10:-10]) * 100)
            rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in df.columns if c.endswith("_vals")]).to_csv(OUT / "B_fields_summary.csv", index=False)
    df.to_json(OUT / "B_fields_all.json", orient="records", indent=1)
    pd.set_option("display.width", 250)
    cols = ["subject", "case", "exx_RNFL", "exx_GCC", "exx_INL", "exx_OPL", "exx_ONL_ISM", "exx_ISE", "exx_OS_RPE", "exx_choroid", "exx_sclera",
            "exx_inner_center", "exx_inner_window", "exx_inner_edges", "eyy_nodal_bottomrow_interior", "eyy_elem_bottomrow_interior", "eyy_elem_sclera_all_interior"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].round(3).to_string())
    for _, r in df.iterrows():
        print(f"{r['subject']} {r['case']}: uy row R-1 edge vals {r['uy_bottomm1_edge_vals']} | interior {r['uy_bottomm1_interior']:.1f} um ; "
              f"eyy nodal bottom edge {r['eyy_nodal_bottomrow_edge_vals']} ; eyy elem bottom edge {r['eyy_elem_bottomrow_edge_vals']}")


# ----------------------------------------------------------------------------- C
def part_c(subjects):
    rows, edge_rows = [], []
    variants = {"prod(5,6)": dict(n_choroid=5, n_sclera=6), "ref(10,24)": dict(n_choroid=10, n_sclera=24), "ref(5,60)": dict(n_choroid=5, n_sclera=60)}
    for subj in subjects:
        eye, pr = oof_geometry(subj)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        s = int(ann[np.argmin(np.abs(ann - (eye["images"].shape[0] - 1) / 2))])
        j0, j1 = window_of(eye, s)
        keys = list(P.layers) + ["choroid", "sclera"]
        for vname, vk in variants.items():
            mesh, fem = build_mesh(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, j0, j1, level=0, **vk)
            E, nu = material_vectors(TAB, mesh.elem_layer, P)
            es = far_strain(15.0, TAB)
            t0 = time.time()
            S = {"iop15": summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es)),
                 "iop15_stretch10": summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es + 0.10))}
            dt = time.time() - t0
            inc = layer_increment(S["iop15"], S["iop15_stretch10"], keys)
            ana = analytic_increment(keys)
            row = dict(subject=subj, variant=vname, dof=fem.ndof, solve_s=dt,
                       retina_inc=S["iop15_stretch10"]["thick_retina_pct"] - S["iop15"]["thick_retina_pct"],
                       exx_inner=S["iop15_stretch10"]["exx_inner_pct"], exx_outer=S["iop15_stretch10"]["exx_outer_pct"])
            for k in keys:
                row[f"inc_{k}"] = inc[k]; row[f"diff_{k}"] = inc[k] - ana[k]
            rows.append(row)
            # column-wise thickness strain and eps_xx by band (stretch case, production variant only)
            sol = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es + 0.10)
            sol0 = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es)
            t1 = mesh.retina_thickness(sol["u"]); t1_0 = mesh.retina_thickness(sol0["u"]); t_ref = mesh.retina_thickness()
            strain_col = (t1 - t1_0) / t_ref * 100
            xw = mesh.window_cols(1.5)[:-1]
            exx = sol["eps"][..., 0].mean(0).reshape(mesh.R, mesh.nx)
            inner_rows = slice(0, mesh.boundary_row[3])
            xc = mesh.nx // 2
            er = dict(subject=subj, variant=vname, dof=fem.ndof,
                      col_strain_median=float(np.median(strain_col[xw])), col_strain_p5=float(np.percentile(strain_col[xw], 5)),
                      col_strain_p95=float(np.percentile(strain_col[xw], 95)), col_strain_min=float(strain_col[xw].min()), col_strain_max=float(strain_col[xw].max()),
                      exx_inner_center=float(exx[inner_rows, xc - 20:xc + 20].mean() * 100), exx_inner_window=float(exx[inner_rows][:, xw].mean() * 100),
                      exx_inner_edges=float(np.concatenate([exx[inner_rows, :30].ravel(), exx[inner_rows, -30:].ravel()]).mean() * 100),
                      exx_outer_window=float(exx[mesh.boundary_row[3]:mesh.boundary_row[7]][:, xw].mean() * 100),
                      exx_sclera_window=float(exx[mesh.R - vk["n_sclera"]:, :][:, xw].mean() * 100),
                      far_field=float((es + 0.10) * 100))
            er.update(sclera_edge_metrics(mesh, sol))
            # tau_nt vs tau_xy at the two inner interfaces and the ERM-free shear level
            for b in (0, 1):
                tn = tau_nt(mesh, sol, b)
                er[f"b{b}_taunt_mean"] = tn["taunt_mean"]; er[f"b{b}_tauxy_mean"] = tn["tauxy_mean"]; er[f"b{b}_taunt_peak"] = tn["taunt_peak"]; er[f"b{b}_tauxy_peak"] = tn["tauxy_peak"]
            edge_rows.append(er)
            if vname == "prod(5,6)":
                sol_e = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es, erm=dict(half_mm=1.0, EA=100.0, alpha=0.10))
                er_e = dict(subject=subj, variant=vname + " ERM10", dof=fem.ndof)
                er_e.update(sclera_edge_metrics(mesh, sol_e))
                for b in range(P.n_boundaries):
                    tn = tau_nt(mesh, sol_e, b)
                    er_e[f"b{b}_taunt_mean"] = tn["taunt_mean"]; er_e[f"b{b}_tauxy_mean"] = tn["tauxy_mean"]
                    er_e[f"b{b}_taunt_peak"] = tn["taunt_peak"]; er_e[f"b{b}_tauxy_peak"] = tn["tauxy_peak"]
                edge_rows.append(er_e)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / "C_real_stretch.csv", index=False)
    de = pd.DataFrame(edge_rows); de.to_csv(OUT / "C_edge_and_taunt.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["subject", "variant", "dof", "solve_s", "retina_inc", "exx_inner", "exx_outer"] + [f"diff_{k}" for k in keys]].round(3).to_string())
    cols = ["subject", "variant", "dof", "col_strain_median", "col_strain_p5", "col_strain_p95", "exx_inner_center", "exx_inner_window", "exx_inner_edges", "exx_outer_window", "exx_sclera_window", "far_field"]
    print(de[cols].round(3).to_string())
    ecols = [c for c in de.columns if c.startswith("eyy_") or c.startswith("uy_")]
    print(de[["subject", "variant"] + ecols].round(2).to_string())
    tcols = [c for c in de.columns if "_taunt_" in c or "_tauxy_" in c]
    print(de[["subject", "variant"] + tcols].round(1).to_string())


# ----------------------------------------------------------------------------- D
def part_d(subjects, level_max=2, top_k=2):
    summ = pd.read_csv(ROOT / "results" / "biomech" / "oof" / "summaries.csv")
    rows = []
    for subj in subjects:
        sel = summ[(summ.subject == subj) & (summ.case == "Axial stretch +10%")].sort_values("cyst_wall_taumax_peak_Pa", ascending=False).head(top_k)
        eye, pr = oof_geometry(subj)
        for _, r in sel.iterrows():
            s = int(r["slice"])
            j0, j1 = window_of(eye, s)
            for level in range(0, level_max + 1):
                for rnd in ([0.0, 1.0, 2.0, 3.0] if level == 0 else [0.0]):
                    for cname, kw in (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)),
                                      ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10)))):
                        t0 = time.time()
                        try:
                            mesh, fem = build_mesh(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, j0, j1, level=level, round_px=rnd)
                            E, nu = material_vectors(TAB, mesh.elem_layer, P)
                            sol = run_case(mesh, fem, E, nu, **kw)
                            sm = summarise(mesh, fem, E, nu, sol)
                            cw = cyst_wall_stats(mesh, sol)
                            row = dict(subject=subj, slice=s, level=level, round_px=rnd, case=cname, dof=fem.ndof, solve_s=time.time() - t0,
                                       thick=sm["thick_retina_pct"], if_peak=max(v for k, v in sm.items() if k.startswith("if") and k.endswith("_tau_peak_Pa")),
                                       **{f"cw_{k}": v for k, v in cw.items()})
                        except Exception as ex:  # noqa: BLE001
                            row = dict(subject=subj, slice=s, level=level, round_px=rnd, case=cname, error=str(ex)[:200])
                        rows.append(row)
                        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, str) or k in ("case", "error")}), flush=True)
            pd.DataFrame(rows).to_csv(OUT / "D_convergence_parts.csv", index=False)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "D_convergence.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string())


# ----------------------------------------------------------------------------- E
def part_e(subjects):
    """Geometry swap: predicted boundaries with grader-1 fluid and vice versa (ERM 10 %, stretch 10 %), to see
    whether the predicted-vs-manual difference of the traction outputs comes from the boundaries or the fluid."""
    rows = []
    for subj in subjects:
        eye, pr = oof_geometry(subj)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            s = int(s)
            j0, j1 = window_of(eye, s)
            gb, gf = eye["boundaries"][0, s], eye["fluid"][0, s] > 0
            pb, pf = pr["boundaries"][s], pr["labels"][s] == P.fluid_id
            for src, bnd, fl in (("pred_b+pred_f", pb, pf), ("pred_b+gt_f", pb, gf), ("gt_b+pred_f", gb, pf), ("gt_b+gt_f", gb, gf)):
                mesh, fem = build_mesh(bnd, fl, j0, j1, level=0, guard=src.startswith("pred"))
                E, nu = material_vectors(TAB, mesh.elem_layer, P)
                # roughness of the ILM and of the inner boundaries: mean |second difference| along x (px)
                rough = float(np.mean([np.abs(np.diff(bnd[k][j0:j1], 2)).mean() for k in range(3)]))
                for cname, kw in (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)),
                                  ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10)))):
                    sol = run_case(mesh, fem, E, nu, **kw)
                    sm = summarise(mesh, fem, E, nu, sol)
                    rows.append(dict(subject=subj, slice=s, case=cname, source=src, dof=fem.ndof, rough_inner_px=rough,
                                     fluid_elems=int(mesh.elem_is_fluid.sum()), thick=sm["thick_retina_pct"],
                                     if_peak=max(v for k, v in sm.items() if k.startswith("if") and k.endswith("_tau_peak_Pa")),
                                     if0_peak=sm["if0_tau_peak_Pa"], if1_peak=sm["if1_tau_peak_Pa"],
                                     cw_mean=sm["cyst_wall_taumax_Pa"], cw_peak=sm["cyst_wall_taumax_peak_Pa"], cw_p95=sm["cyst_wall_taumax_p95_Pa"], cw_p99=sm["cyst_wall_taumax_p99_Pa"],
                                     exx_in=sm["exx_inner_pct"], exx_out=sm["exx_outer_pct"], dstrain=sm["dstrain_inner_minus_outer_pct"],
                                     thick_RNFL=sm["thick_RNFL_pct"], thick_GCC=sm["thick_GCC_pct"], thick_ONL=sm["thick_ONL_ISM_pct"]))
            print(subj, s, "done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "E_geometry_swap.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["case", "source"])[["rough_inner_px", "fluid_elems", "thick", "if0_peak", "if1_peak", "if_peak", "cw_mean", "cw_peak", "exx_in", "exx_out", "dstrain", "thick_RNFL", "thick_GCC", "thick_ONL"]].mean().round(2).to_string())


# ----------------------------------------------------------------------------- F
def part_f(subjects):
    """Is the manual-vs-predicted difference of the traction outputs a roughness / element-distortion effect?
    Manual (grader-1) boundaries: as stored (integer rows), Gaussian-smoothed along x (sigma 1 / 2 px), and
    h-refined (level 1); compared with the predicted boundaries, ERM 10 % and stretch 10 %."""
    from scipy.ndimage import gaussian_filter1d
    rows = []
    for subj in subjects:
        eye, pr = oof_geometry(subj)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            s = int(s)
            j0, j1 = window_of(eye, s)
            gb, gf = fill_boundaries_safe(eye["boundaries"][0, s]), eye["fluid"][0, s] > 0
            pb, pf = pr["boundaries"][s], pr["labels"][s] == P.fluid_id
            variants = (("gt", gb, gf, 0, 0.0), ("gt_smooth1", gaussian_filter1d(gb, 1.0, axis=1), gf, 0, 0.0),
                        ("gt_smooth2", gaussian_filter1d(gb, 2.0, axis=1), gf, 0, 0.0), ("gt_ref1", gb, gf, 1, 0.0),
                        ("pred", pb, pf, 0, 0.0), ("pred_ref1", pb, pf, 1, 0.0))
            for src, bnd, fl, level, rnd in variants:
                mesh, fem = build_mesh(bnd, fl, j0, j1, level=level, round_px=rnd, guard=src.startswith("pred"))
                E, nu = material_vectors(TAB, mesh.elem_layer, P)
                rough = float(np.mean([np.abs(np.diff(bnd[k][j0:j1], 2)).mean() for k in range(3)]))
                for cname, kw in (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)),
                                  ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10)))):
                    sol = run_case(mesh, fem, E, nu, **kw)
                    sm = summarise(mesh, fem, E, nu, sol)
                    rows.append(dict(subject=subj, slice=s, case=cname, source=src, dof=fem.ndof, rough_inner_px=rough,
                                     thick=sm["thick_retina_pct"], if0_peak=sm["if0_tau_peak_Pa"], if1_peak=sm["if1_tau_peak_Pa"],
                                     cw_mean=sm["cyst_wall_taumax_Pa"], cw_peak=sm["cyst_wall_taumax_peak_Pa"],
                                     exx_in=sm["exx_inner_pct"], exx_out=sm["exx_outer_pct"], dstrain=sm["dstrain_inner_minus_outer_pct"],
                                     thick_RNFL=sm["thick_RNFL_pct"], thick_GCC=sm["thick_GCC_pct"], thick_ONL=sm["thick_ONL_ISM_pct"]))
        print(subj, "done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "F_manual_smoothing.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby(["case", "source"])[["dof", "rough_inner_px", "thick", "if0_peak", "if1_peak", "cw_mean", "cw_peak", "exx_in", "exx_out", "dstrain", "thick_RNFL", "thick_GCC", "thick_ONL"]].mean().round(2).to_string())


# ----------------------------------------------------------------------------- G
def wall_stress_neighbourhood(mesh, sol, radii_um=(50.0, 100.0)):
    """Fixed-physical-radius neighbourhood average of the in-plane maximum shear around the cyst wall:
    for every solid element touching a fluid element, the mean of tmax over all solid elements with centroids
    within r (area-weighted by element area); returns the max / P95 / P99 / mean over the cyst-wall elements
    of that average, per radius — a measure whose support does not shrink with the mesh."""
    from scipy.spatial import cKDTree
    sig = sol["sig"]
    sxx, syy, sxy = sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0)
    tmax, _, _, _ = invariants(sxx, syy, sxy)
    fl = mesh.elem_is_fluid
    if not fl.any():
        return {}
    X = mesh.nodes[mesh.elems]                                      # (M,4,2)
    cen = X.mean(axis=1) * 1e3                                      # um
    area = 0.5 * np.abs((X[:, 1, 0] - X[:, 0, 0]) * (X[:, 2, 1] - X[:, 0, 1]) - (X[:, 2, 0] - X[:, 0, 0]) * (X[:, 1, 1] - X[:, 0, 1]))
    F = mesh.to_grid(fl.astype(np.float32)) > 0.5
    N = np.zeros_like(F)
    N[1:, :] |= F[:-1, :]; N[:-1, :] |= F[1:, :]; N[:, 1:] |= F[:, :-1]; N[:, :-1] |= F[:, 1:]
    ret = (mesh.elem_row < mesh.boundary_row[-1]) & ~fl & ~mesh.elem_degenerate      # retinal, solid, non-degenerate
    nb = np.where(ret & N.ravel())[0]
    solid = np.where(ret)[0]
    tree = cKDTree(cen[solid])
    out = {}
    for r in radii_um:
        vals = np.empty(len(nb))
        for i, e in enumerate(nb):
            idx = solid[tree.query_ball_point(cen[e], r)]
            vals[i] = np.sum(tmax[idx] * area[idx]) / np.sum(area[idx])
        v = vals * 1e3
        out[f"nb{int(r)}_mean"] = float(v.mean()); out[f"nb{int(r)}_p95"] = float(np.percentile(v, 95))
        out[f"nb{int(r)}_p99"] = float(np.percentile(v, 99)); out[f"nb{int(r)}_max"] = float(v.max())
        out[f"nb{int(r)}_n"] = int(len(idx))
    return out


def part_g(subjects, level_max=2):
    """Convergence of fixed-radius neighbourhood averages of the cyst-wall stress (and of the raw statistics
    with the area-weighted definition) under h-refinement; same 8 B-scans as part D."""
    summ = pd.read_csv(ROOT / "results" / "biomech" / "oof" / "summaries.csv")
    rows = []
    for subj in subjects:
        sel = summ[(summ.subject == subj) & (summ.case == "Axial stretch +10%")].sort_values("cyst_wall_taumax_peak_Pa", ascending=False).head(2)
        eye, pr = oof_geometry(subj)
        for _, r in sel.iterrows():
            s = int(r["slice"]); j0, j1 = window_of(eye, s)
            for level in range(0, level_max + 1):
                mesh, fem = build_mesh(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, j0, j1, level=level)
                E, nu = material_vectors(TAB, mesh.elem_layer, P)
                for cname, kw in (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)),
                                  ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10)))):
                    t0 = time.time()
                    sol = run_case(mesh, fem, E, nu, **kw)
                    row = dict(subject=subj, slice=s, level=level, case=cname, dof=fem.ndof, solve_s=time.time() - t0, **wall_stress_neighbourhood(mesh, sol))
                    rows.append(row)
                    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "G_neighbourhood_convergence.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["dof", "solve_s", "nb50_mean", "nb50_p95", "nb50_p99", "nb50_max", "nb100_mean", "nb100_p95", "nb100_p99", "nb100_max"]
    print(df.groupby(["case", "level"])[cols].mean().round(1).to_string())
    print(df.groupby(["subject", "level", "case"])[["nb50_max", "nb50_p95", "nb100_max"]].mean().round(0).to_string())


# ----------------------------------------------------------------------------- H
def bar_stats(mesh, u):
    """Inclination and vertical-force fraction of the membrane bars actually used in run_case (IOP 15, ERM)."""
    x = mesh.nodes[mesh.top_nodes, 0]
    a = 1.0
    inside = np.where(np.abs(x - mesh.x_center) <= a)[0]
    n1 = mesh.top_nodes[inside[:-1]]; n2 = mesh.top_nodes[inside[1:]]
    d = mesh.nodes[n2] - mesh.nodes[n1]
    L = np.linalg.norm(d, axis=1); c = d / L[:, None]
    theta = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    return dict(bar_theta_mean_deg=float(theta.mean()), bar_theta_p90_deg=float(np.percentile(theta, 90)),
                bar_cos2=float(np.mean(c[:, 0] ** 2)), bar_dy_abs_px_mean=float(np.abs(d[:, 1]).mean() / mesh.ax),
                bar_len_mean_um=float(L.mean() * 1e3), n_bars=int(len(n1)))


def part_h(subjects):
    """Mechanics of the roughness effect: manual boundaries as stored, smoothed (all / ILM only / inner only /
    outer only), predicted boundaries, and predicted boundaries rounded to integer rows; ERM 10 %."""
    from scipy.ndimage import gaussian_filter1d
    rows = []
    for subj in subjects:
        eye, pr = oof_geometry(subj)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            s = int(s); j0, j1 = window_of(eye, s)
            gb, gf = fill_boundaries_safe(eye["boundaries"][0, s]), eye["fluid"][0, s] > 0
            pb, pf = pr["boundaries"][s], pr["labels"][s] == P.fluid_id
            def sm(b, ks, sig=1.0):
                b = b.copy()
                for k in ks:
                    b[k] = gaussian_filter1d(b[k], sig)
                return b
            variants = (("gt", gb, gf), ("gt_smooth_all", sm(gb, range(8)), gf), ("gt_smooth_ilm", sm(gb, [0]), gf),
                        ("gt_smooth_inner", sm(gb, [0, 1, 2, 3]), gf), ("gt_smooth_outer", sm(gb, [4, 5, 6, 7]), gf),
                        ("pred", pb, pf), ("pred_round", np.round(pb), pf))
            for src, bnd, fl in variants:
                mesh, fem = build_mesh(bnd, fl, j0, j1, level=0, guard=src.startswith("pred"))
                E, nu = material_vectors(TAB, mesh.elem_layer, P)
                sol = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10))
                sm_ = summarise(mesh, fem, E, nu, sol)
                u = sol["u"].reshape(-1, 2)
                rows.append(dict(subject=subj, slice=s, source=src, dof=fem.ndof, thick=sm_["thick_retina_pct"],
                                 if0_peak=sm_["if0_tau_peak_Pa"], if1_peak=sm_["if1_tau_peak_Pa"], exx_in=sm_["exx_inner_pct"], exx_out=sm_["exx_outer_pct"],
                                 dstrain=sm_["dstrain_inner_minus_outer_pct"], thick_RNFL=sm_["thick_RNFL_pct"], thick_GCC=sm_["thick_GCC_pct"],
                                 **bar_stats(mesh, u)))
            print(subj, s, "done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "H_roughness_mechanics.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.groupby("source")[["thick", "if0_peak", "if1_peak", "exx_in", "exx_out", "dstrain", "thick_RNFL", "thick_GCC", "bar_theta_mean_deg", "bar_theta_p90_deg", "bar_cos2", "bar_dy_abs_px_mean", "bar_len_mean_um"]].mean().round(2).to_string())


# ----------------------------------------------------------------------------- I
def part_i(subjects=("02",)):
    """Is the eye-02 'fluid column' real anatomy or a segmentation error? Overlay predicted and grader-1 fluid and
    boundaries on the B-scans with the largest cyst-wall shear, and report fluid Dice / boundary error there."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from digeye.seg.boundaries import boundary_errors
    summ = pd.read_csv(ROOT / "results" / "biomech" / "oof" / "summaries.csv")
    rows = []
    fig, axs = plt.subplots(len(subjects), 2, figsize=(16, 5 * len(subjects)))
    axs = np.atleast_2d(axs)
    for r_, s_ in enumerate(subjects):
        subj = f"Subject_{s_}"
        eye, pr = oof_geometry(subj)
        sel = summ[(summ.subject == subj) & (summ.case == "Axial stretch +10%")].sort_values("cyst_wall_taumax_peak_Pa", ascending=False).head(2)
        for c_, (_, r) in enumerate(sel.iterrows()):
            s = int(r["slice"])
            img = eye["images"][s]; gf = eye["fluid"][0, s] > 0; pf = pr["labels"][s] == P.fluid_id
            inter = (gf & pf).sum(); dice = 2 * inter / max(gf.sum() + pf.sum(), 1)
            gb = eye["boundaries"][0, s]; pb = pr["boundaries"][s]
            ok = np.isfinite(gb).all(axis=0)
            mad = float(np.mean([np.abs(pb[k][ok] - gb[k][ok]).mean() for k in range(8)]))
            # is the grader's fluid a single connected space where the prediction has a column?
            from scipy.ndimage import label
            _, ngt = label(gf); _, npf = label(pf)
            mesh, fem = build_mesh(pb, pf, *window_of(eye, s), level=0)
            E, nu = material_vectors(TAB, mesh.elem_layer, P)
            sol = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)
            sig = sol["sig"]; tm, _, _, _ = invariants(sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0))
            fl = mesh.elem_is_fluid; Fg = mesh.to_grid(fl.astype(np.float32)) > 0.5; Nn = np.zeros_like(Fg)
            Nn[1:, :] |= Fg[:-1, :]; Nn[:-1, :] |= Fg[1:, :]; Nn[:, 1:] |= Fg[:, :-1]; Nn[:, :-1] |= Fg[:, 1:]
            nbm = np.where((~fl) & Nn.ravel())[0]; e = nbm[np.argmax(tm[nbm])]
            Xe = mesh.nodes[mesh.elems[e]] * 1e3
            rows.append(dict(subject=subj, slice=s, fluid_dice=dice, fluid_px_gt=int(gf.sum()), fluid_px_pred=int(pf.sum()), n_components_gt=int(ngt), n_components_pred=int(npf),
                             boundary_mad_px=mad, cw_peak_Pa=r["cyst_wall_taumax_peak_Pa"], cw_p99_Pa=r["cyst_wall_taumax_p99_Pa"],
                             peak_elem_layer=int(mesh.elem_layer[e]), peak_elem_degenerate=bool(mesh.elem_degenerate[e]),
                             peak_elem_height_um=float(min(Xe[:, 1].max() - Xe[:, 1].min(), 1e9)), peak_elem_width_um=float(Xe[:, 0].max() - Xe[:, 0].min()),
                             n_cyst_wall_elems=int(len(nbm))))
            ax = axs[r_, c_]
            ax.imshow(img, cmap="gray")
            ov = np.zeros(img.shape + (4,)); ov[gf] = (0, 1, 0, 0.35); ax.imshow(ov)
            ov = np.zeros(img.shape + (4,)); ov[pf & ~gf] = (1, 0, 0, 0.45); ov[pf & gf] = (1, 1, 0, 0.45); ax.imshow(ov)
            for k in range(8):
                ax.plot(gb[k], lw=0.6, color="lime"); ax.plot(pb[k], lw=0.6, color="cyan", ls="--")
            ax.set_title(f"{subj} slice {s}: fluid Dice {dice:.2f}; grader {ngt} / predicted {npf} fluid components; cyst-wall peak {r['cyst_wall_taumax_peak_Pa']:.0f} Pa", fontsize=9)
            ax.set_xlim(150, 650)
    fig.tight_layout(); fig.savefig(FIG_DIR / "qc_fluid_column.png", dpi=130)
    df = pd.DataFrame(rows); df.to_csv(OUT / "I_fluid_column_check.csv", index=False)
    print(df.round(3).to_string())


# ----------------------------------------------------------------------------- J
def part_j():
    """Production-mesh, fixed-radius (50 / 100 um) neighbourhood averages of the cyst-wall stress for every annotated
    B-scan of the predicted geometry (stretch 10 % and ERM 10 %) -> per-eye table for Table 11 (mesh-converged measure)."""
    rows = []
    for k in range(10):
        subj = f"Subject_{k + 1:02d}"
        eye, pr = oof_geometry(subj)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            s = int(s)
            mesh, fem = build_mesh(pr["boundaries"][s], pr["labels"][s] == P.fluid_id, *window_of(eye, s), level=0)
            E, nu = material_vectors(TAB, mesh.elem_layer, P)
            for cname, kw in (("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)),
                              ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB), erm=dict(half_mm=1.0, EA=100.0, alpha=0.10)))):
                sol = run_case(mesh, fem, E, nu, **kw)
                sm = summarise(mesh, fem, E, nu, sol)
                rows.append(dict(subject=subj, slice=s, case=cname, fluid_fraction=sm["fluid_fraction"], cw_mean=sm["cyst_wall_taumax_Pa"],
                                 cw_p95=sm["cyst_wall_taumax_p95_Pa"], cw_p99=sm["cyst_wall_taumax_p99_Pa"], cw_peak=sm["cyst_wall_taumax_peak_Pa"],
                                 **wall_stress_neighbourhood(mesh, sol)))
        print(subj, "done", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "J_wall_stress_per_slice.csv", index=False)
    e = df[df.case == "Axial stretch +10%"].groupby("subject").agg(nb50_max=("nb50_max", "max"), nb100_max=("nb100_max", "max"), nb50_mean=("nb50_mean", "mean"), fluid=("fluid_fraction", "mean"))
    for c in ("nb50_max", "nb100_max", "nb50_mean"):
        r = spearmanr(e[c], e.fluid)
        print(f"{c:10s} per-eye largest: range {e[c].min():.0f}-{e[c].max():.0f} ({e[c].max() / e[c].min():.1f}x) | rho vs fluid fraction {r.correlation:+.2f} p={r.pvalue:.3f}")
    print(e.round(0).to_string())

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=list("ABCDEFGHIJ"))
    ap.add_argument("--subjects", default="01,02,08")  # E uses all 10 eyes when given 01-10
    ap.add_argument("--level-max", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    subs = [f"Subject_{int(x):02d}" for x in a.subjects.split(",")]
    {"A": part_a, "B": lambda: part_b(subs), "C": lambda: part_c(subs), "D": lambda: part_d(subs, a.level_max), "E": lambda: part_e(subs), "F": lambda: part_f(subs), "G": lambda: part_g(subs, a.level_max), "H": lambda: part_h(subs), "I": lambda: part_i(tuple(x[-2:] for x in a.subjects.split(","))), "J": lambda: part_j()}[a.part]()
