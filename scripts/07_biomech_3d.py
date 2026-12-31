"""3-D (volumetric) layer-resolved finite-element model of an OCT volume patch.

Uses the segmented boundaries of all B-scans of one eye (predicted or automatic), builds a
hexahedral layered mesh of a central patch + virtual choroid/sclera and solves the same load
cases as the 2-D model: IOP, axial stretch and a circular contracting membrane (ERM).
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.fem2d import lame  # noqa: E402
from digeye.biomech.fem3d import (Elasticity3D, apply_dirichlet, pressure_load_3d, solve_amg,  # noqa: E402
                                  truss3d)
from digeye.biomech.materials import material_vectors  # noqa: E402
from digeye.biomech.mesh3d import LayeredVolume  # noqa: E402
from digeye.biomech.pipeline import clean_fluid, default_table, far_strain  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import despike_boundaries, fill_boundaries_safe  # noqa: E402

PROTO = PROTOCOLS["duke8"]
MMHG_TO_KPA = 0.13332236842105263


def run_case_3d(vol, fem, E, nu, *, iop_mmhg, far_strain, erm=None, stretch_x=0.0, tol=1e-6, verbose=False):
    """`stretch_x` adds an extra in-plane strain along x only (the B-scan direction), i.e. the
    3-D counterpart of the 2-D plane-strain 'axial stretch' case; `far_strain` applies to both
    in-plane directions."""
    lam, mu = lame(E, nu)
    nd = fem.nodes
    F = pressure_load_3d(nd, vol.top_quads, iop_mmhg * MMHG_TO_KPA).ravel()
    xc, zc = vol.x_center, vol.z_center
    side, bot = vol.side_nodes, vol.bottom_nodes
    fixed = np.concatenate([3 * side, 3 * side + 2, 3 * bot, 3 * bot + 1, 3 * bot + 2])
    ex = far_strain + stretch_x
    vals = np.concatenate([ex * (nd[side, 0] - xc), far_strain * (nd[side, 2] - zc),
                           ex * (nd[bot, 0] - xc), np.zeros(len(bot)), far_strain * (nd[bot, 2] - zc)])
    K = fem.assemble(lam, mu)
    if erm is not None:
        a = float(erm["half_mm"])
        X0, Z0 = vol.X[0, 0, :], vol.Z[:, 0, 0]                     # top node coordinates
        rr = np.sqrt((X0[None, :] - xc) ** 2 + (Z0[:, None] - zc) ** 2)      # (nz+1, nx+1)
        inside = rr <= a
        taper = float(erm.get("taper", 0.15))
        npr, nx = vol.npr, vol.nx

        def n(k, j):
            return k * (nx + 1) + j
        jmid = 0.5 * (X0[:-1] + X0[1:])[None, :]
        kx, jx = np.where(inside[:-1, :-1] & inside[:-1, 1:])
        kz, jz = np.where(inside[:-1, :-1] & inside[1:, :-1])
        w = lambda r: np.where(r > a * (1 - taper), 0.5 * (1 + np.cos(np.pi * (r - a * (1 - taper)) / (a * taper))), 1.0)  # noqa: E731
        zmid = 0.5 * (Z0[:-1] + Z0[1:])[:, None]
        pairs = [(n(kx, jx), n(kx, jx + 1), w(np.sqrt((jmid[0, jx] - xc) ** 2 + (Z0[kx] - zc) ** 2))),
                 (n(kz, jz), n(kz + 1, jz), w(np.sqrt((X0[jz] - xc) ** 2 + (zmid[kz, 0] - zc) ** 2)))]
        for n1, n2, ww in pairs:
            K, F = truss3d(K, F, nd, n1, n2, float(erm["EA"]) * ww, float(erm["alpha"]))
    Kff, rhs, rf, fd, fv = apply_dirichlet(K, F, fixed, vals)
    t0 = time.time()
    xf, info, iters, res = solve_amg(Kff, rhs, nd, rf, tol=tol, verbose=verbose)
    u = np.zeros(fem.ndof)
    u[fd] = fv
    u[rf] = xf
    e, s = fem.stresses(u, lam, mu)
    return dict(u=u, eps=e, sig=s, info=info, iters=iters, res=res, solve_s=time.time() - t0)


def summarise_3d(vol, fem, E, nu, sol):
    k, j = vol.window(1.2, 1.2)
    out = dict(iters=sol["iters"], residual=sol["res"])
    br = vol.boundary_row
    v = sol["u"].reshape(-1, 3)[:, 1].reshape(vol.R + 1, vol.nz + 1, vol.nx + 1)
    tmin = vol.min_thick_px * vol.ax
    for i, key in enumerate(PROTO.layers):
        t0 = (vol.Y0[:-1, br[i + 1], :-1] - vol.Y0[:-1, br[i], :-1])[np.ix_(k, j)]
        t1 = t0 + (v[br[i + 1], :-1, :-1] - v[br[i], :-1, :-1])[np.ix_(k, j)]
        keep = t0 >= tmin
        out[f"thick_{key}_pct"] = float(np.mean((t1[keep] - t0[keep]) / t0[keep]) * 100) if keep.any() else float("nan")
    t0 = (vol.Y0[:-1, br[-1], :-1] - vol.Y0[:-1, br[0], :-1])[np.ix_(k, j)]
    t1 = t0 + (v[br[-1], :-1, :-1] - v[br[0], :-1, :-1])[np.ix_(k, j)]
    out["thick_retina_pct"] = float(np.mean((t1 - t0) / t0) * 100)
    out["thick_retina_um"] = float(t0.mean() * 1000)
    # interlaminar shear (in-plane shear on horizontal faces) per boundary, central window
    s = sol["sig"]
    tau = np.sqrt(s[:, 3] ** 2 + s[:, 5] ** 2).reshape(vol.R, vol.nz, vol.nx)
    lay = vol.elem_layer.reshape(vol.R, vol.nz, vol.nx)
    for b, r in enumerate(br):
        rows = [tau[q] for q in (r - 1, r) if 0 <= q < vol.R]
        vv = np.mean(rows, axis=0)[np.ix_(k, j)]
        out[f"if{b}_tau_Pa"] = float(vv.mean() * 1e3)
        out[f"if{b}_tau_peak_Pa"] = float(vv.max() * 1e3)
    dev = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                  + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    tmax = dev.reshape(vol.R, vol.nz, vol.nx) / np.sqrt(3.0)
    ret = ((lay < PROTO.n_layers) | (lay == PROTO.fluid_id)) & ~vol.elem_degenerate.reshape(vol.R, vol.nz, vol.nx)
    fl = vol.elem_is_fluid.reshape(vol.R, vol.nz, vol.nx)
    nb = np.zeros_like(fl)
    nb[1:] |= fl[:-1]
    nb[:-1] |= fl[1:]
    nb[:, 1:] |= fl[:, :-1]
    nb[:, :-1] |= fl[:, 1:]
    wall = nb & ~fl & ret
    ww = np.where(wall, tmax, 0)[np.ix_(range(vol.R), k, j)]
    out["cyst_wall_taumax_peak_Pa"] = float(ww.max() * 1e3) if fl.any() else 0.0
    wv = ww[ww > 0]                                                   # cyst-wall elements inside the window (collapsed-layer excluded)
    out["cyst_wall_taumax_Pa"] = float(wv.mean() * 1e3) if wv.size else 0.0
    out["cyst_wall_taumax_p95_Pa"] = float(np.percentile(wv, 95) * 1e3) if wv.size else 0.0
    out["cyst_wall_taumax_n"] = int(wv.size)
    out["fluid_fraction"] = float(fl.mean())
    # strains in inner vs outer retina (window)
    e = sol["eps"]
    exx = e[:, 0].reshape(vol.R, vol.nz, vol.nx)

    def rows_of(keys):
        m = np.zeros(vol.R, bool)
        for kk in keys:
            a, b = vol.layer_rows[PROTO.layers.index(kk)]
            m[a:b] = True
        return m

    inner = rows_of(PROTO.inner)                                     # (R,) row masks
    outer = rows_of(PROTO.outer)
    ok2 = np.zeros((vol.nz, vol.nx), bool)
    ok2[np.ix_(k, j)] = True
    m2 = np.broadcast_to(ok2, (vol.R, vol.nz, vol.nx))
    inner = np.broadcast_to(inner[:, None, None], (vol.R, vol.nz, vol.nx))
    outer = np.broadcast_to(outer[:, None, None], (vol.R, vol.nz, vol.nx))
    out["exx_inner_pct"] = float(exx[inner & m2 & ret].mean() * 100)
    out["exx_outer_pct"] = float(exx[outer & m2 & ret].mean() * 100)
    out["dstrain_inner_minus_outer_pct"] = out["exx_inner_pct"] - out["exx_outer_pct"]
    # largest normal strain: single-element maximum inside the central window (collapsed-layer elements excluded),
    # with the window P99 next to it so that the tail can be judged; the volume-wide maximum is kept as well
    emax = np.maximum(np.abs(e[:, 0]), np.abs(e[:, 1])).reshape(vol.R, vol.nz, vol.nx)
    ew = np.where(ret & m2, emax, 0.0)
    ew = ew[ew > 0]
    out["max_strain_pct"] = float(ew.max() * 100) if ew.size else float("nan")
    out["max_strain_p99_pct"] = float(np.percentile(ew, 99) * 100) if ew.size else float("nan")
    ea = emax[ret]
    out["max_strain_all_pct"] = float(ea.max() * 100) if ea.size else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="Subject_01")
    ap.add_argument("--geometry", default="auto", choices=["auto", "pred"], help="boundaries for all B-scans")
    ap.add_argument("--pred_exp", default="unet_convnext_s")
    ap.add_argument("--x_step", type=int, default=4)
    ap.add_argument("--k_step", type=int, default=2)
    ap.add_argument("--half_x_px", type=int, default=200)
    ap.add_argument("--half_k", type=int, default=24)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--z_smooth", type=int, default=1, help="passes of a [1,2,1] smoother along the B-scan axis")
    ap.add_argument("--out_dir", default=None, help="override results/biomech3d/<subject>_<geometry>")
    ap.add_argument("--no_spike_guard", action="store_true", help="control run without the narrow-spike guard (reviewer round 2)")
    ap.add_argument("--despike", type=int, default=5, help="median-filter width (A-scans) for isolated boundary spikes; scale with the lateral pixel size (5 px at 11.3 um -> 11 px at 6 um)")
    ap.add_argument("--eye_npz", default=None, help="volume npz with images (S,H,W); default data/processed/<subject>.npz")
    ap.add_argument("--pred_npz", default=None,
                    help="predicted boundaries (S,8,W) + labels (S,H,W) of any volume (e.g. data/pred_iovs); overrides --pred_exp")
    ap.add_argument("--axial_um", type=float, default=None, help="override the protocol's axial pixel size")
    ap.add_argument("--lateral_um", type=float, default=None, help="override the protocol's lateral pixel size")
    ap.add_argument("--pitch_um", type=float, default=None, help="override the protocol's B-scan pitch")
    a = ap.parse_args()
    global PROTO
    over = {k: v for k, v in dict(px_axial_um=a.axial_um, px_lateral_um=a.lateral_um, slice_pitch_um=a.pitch_um).items() if v is not None}
    if over:
        PROTO = dataclasses.replace(PROTO, **over)
        print("protocol overrides:", over)
    eye = dict(np.load(a.eye_npz or ROOT / "data" / "processed" / f"{a.subject}.npz"))
    S, H, W = eye["images"].shape
    table = default_table()
    if a.pred_npz:
        a.geometry = "pred"
        pr = dict(np.load(a.pred_npz))
        yb = pr["boundaries"]
        fluid_vol = np.stack([clean_fluid(pr["labels"][s] == PROTO.fluid_id) for s in range(S)])
    elif a.geometry == "auto":
        yb = eye["auto_layers"]
        fluid_vol = None
    else:
        k = int(a.subject.split("_")[1]) - 1
        pr = np.load(ROOT / "runs" / a.pred_exp / f"fold{k}" / "pred" / f"{a.subject}.npz")
        yb = pr["boundaries"]
        fluid_vol = np.stack([clean_fluid(pr["labels"][s] == PROTO.fluid_id) for s in range(S)])
    if "boundaries" in eye:                                               # annotated B-scans of the Duke releases
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
    else:                                                                  # other volumes: macula-centred raster, middle slice
        ann = np.arange(S)
    kc = int(ann[np.argmin(np.abs(ann - (S - 1) / 2))])
    okc = np.isfinite(yb[max(0, kc - 3):kc + 4]).all(axis=1)           # columns valid near the foveal B-scan
    valid_cols = np.where(okc.all(axis=0))[0]
    if len(valid_cols) < 50:
        valid_cols = np.arange(W)
    jc = int(0.5 * (valid_cols[0] + valid_cols[-1]))
    j0, j1 = max(int(valid_cols[0]) + 6, jc - a.half_x_px), min(int(valid_cols[-1]) - 6, jc + a.half_x_px)
    k0, k1 = max(0, kc - a.half_k), min(S - 1, kc + a.half_k)
    yb = np.stack([fill_boundaries_safe(yb[s]) for s in range(S)])
    good = np.isfinite(yb).all(axis=(1, 2))                           # B-scans with no boundary at all
    if not good.all():
        idx = np.where(good)[0]
        for s in np.where(~good)[0]:
            yb[s] = yb[idx[np.argmin(np.abs(idx - s))]]
    assert np.isfinite(yb).all()
    yb = despike_boundaries(yb, a.despike)                          # isolated A-scan spikes (width scales with pixel size)
    if a.geometry == "pred" and not a.no_spike_guard:                 # narrow 300-px 'columns' that survive the median filter
        from digeye.biomech.pipeline import spike_guard
        yb = np.stack([spike_guard(yb[s])[0] for s in range(yb.shape[0])])
    for _ in range(a.z_smooth):                                     # anatomy varies slowly across B-scans:
        yb[1:-1] = 0.25 * yb[:-2] + 0.5 * yb[1:-1] + 0.25 * yb[2:]   # suppress inter-slice segmentation jitter
    assert np.isfinite(yb).all()
    t0 = time.time()
    vol = LayeredVolume(yb, PROTO, fluid_vol, j0=j0, j1=j1, x_step=a.x_step, k0=k0, k1=k1, k_step=a.k_step)
    fem = Elasticity3D(vol.nodes, vol.elems)
    print(f"{a.subject}: mesh {vol.R}x{vol.nz}x{vol.nx} = {vol.M} elements, {fem.N} nodes, {fem.ndof} DOFs, "
          f"fluid elems {vol.elem_is_fluid.sum()}, build {time.time() - t0:.1f}s", flush=True)
    E, nu = material_vectors(table, vol.elem_layer, PROTO)
    cases = [("IOP 15 mmHg", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, table))),
             ("IOP 45 mmHg", dict(iop_mmhg=45.0, far_strain=far_strain(45.0, table))),
             ("Axial stretch +10% (x only)", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, table), stretch_x=0.10)),
             ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, table),
                                       erm=dict(half_mm=1.2, EA=100.0, alpha=0.10)))]
    out = Path(a.out_dir) if a.out_dir else ROOT / "results" / "biomech3d" / f"{a.subject}_{a.geometry}"
    out.mkdir(parents=True, exist_ok=True)
    rows, fields = [], dict(nodes=vol.nodes.astype(np.float32), elems=vol.elems.astype(np.int64),
                            elem_layer=vol.elem_layer.astype(np.int16),
                            elem_degenerate=vol.elem_degenerate.astype(np.uint8), X=vol.X.astype(np.float32),
                            Y0=vol.Y0.astype(np.float32), Z=vol.Z.astype(np.float32), R=vol.R, nz=vol.nz,
                            nx=vol.nx, boundary_row=vol.boundary_row, kc=int(np.argmin(np.abs(vol.slices - kc))),
                            ax_um=float(PROTO.px_axial_um), lat_um=float(PROTO.px_lateral_um), pitch_um=float(PROTO.slice_pitch_um),
                            subject=a.subject, geometry=a.geometry,
                            j0=j0, j1=j1, k0=k0, k1=k1)
    for ci, (name, kw) in enumerate(cases):
        t0 = time.time()
        sol = run_case_3d(vol, fem, E, nu, tol=a.tol, verbose=True, **kw)
        sm = summarise_3d(vol, fem, E, nu, sol)
        rows.append(dict(subject=a.subject, geometry=a.geometry, case=name, nelem=vol.M, ndof=fem.ndof, **sm))
        s = sol["sig"]
        tmax = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                       + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2)) / np.sqrt(3.0)
        tauh = np.sqrt(s[:, 3] ** 2 + s[:, 5] ** 2)
        fields[f"c{ci}_u"] = sol["u"].astype(np.float32)
        fields[f"c{ci}_tmax"] = tmax.astype(np.float32)
        fields[f"c{ci}_tauh"] = tauh.astype(np.float32)
        fields[f"c{ci}_exx"] = sol["eps"][:, 0].astype(np.float32)
        fields[f"c{ci}_eyy"] = sol["eps"][:, 1].astype(np.float32)
        print(f"  {name}: iters {sol['iters']} res {sol['res']:.1e} solve {sol['solve_s']:.0f}s | "
              + " ".join(f"{k2}={v2:.3g}" for k2, v2 in sm.items() if k2 in ("thick_retina_pct", "if1_tau_peak_Pa",
                                                                           "cyst_wall_taumax_peak_Pa", "cyst_wall_taumax_p95_Pa",
                                                                           "max_strain_pct", "max_strain_p99_pct")),
              flush=True)
    np.savez_compressed(out / "fields.npz", case_names=np.array([c for c, _ in cases]), **fields)
    pd.DataFrame(rows).to_csv(out / "summaries.csv", index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
