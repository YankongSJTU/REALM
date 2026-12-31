"""REALM one-click demo: OCT B-scan -> layered finite-element model -> biomechanical read-outs, on a synthetic B-scan.

Steps (all offline, CPU, about 10 s):
  1. demo/data/demo_bscan.npz is generated if missing (synthetic macular B-scan with a foveal pit and two cystoid
     spaces, its 'manual' boundaries / fluid mask and a simulated network output with ~1.5 px boundary error).
  2. The simulated segmentation output is converted into the body-fitted layered mesh (virtual choroid + sclera).
  3. Plane-strain FE solutions for IOP 15 mmHg, IOP 45 mmHg, +10 % axial stretch and 10 % ERM traction, for both the
     simulated prediction and the 'manual' geometry.
  4. Read-outs (per-layer thickness change, interlaminar shear, cyst-wall shear) are written to demo/output/summary.json,
     a six-panel figure to demo/output/fig_demo.png (also copied to docs/), and -- optionally -- the data for the
     interactive 2-D and 3-D web viewers.
Usage:  python demo/run_demo.py [--viewer] [--no-figure]
  To run the released network on your own Duke-format B-scans use scripts/02c_predict.py (demo/README.md).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))
from digeye.schema import DUKE8  # noqa: E402
from digeye.biomech.materials import load_table  # noqa: E402
from digeye.biomech.pipeline import far_strain, mesh_from_slice, nominal_materials  # noqa: E402
from digeye.biomech.scenarios import invariants, run_case, summarise  # noqa: E402

DATA = ROOT / "demo" / "data" / "demo_bscan.npz"
OUT = ROOT / "demo" / "output"
ERM = dict(half_mm=1.0, EA=100.0, alpha=0.10)
READ_OUTS = ("thick_retina_pct", "dstrain_inner_minus_outer_pct", "cyst_wall_taumax_Pa", "cyst_wall_taumax_p95_Pa", "cyst_wall_taumax_peak_Pa")


def cases(table):
    e15 = far_strain(15.0, table)
    return [("IOP 15 mmHg", dict(iop_mmhg=15.0, far_strain=e15)),
            ("IOP 45 mmHg", dict(iop_mmhg=45.0, far_strain=far_strain(45.0, table))),
            ("Axial stretch +10%", dict(iop_mmhg=15.0, far_strain=far_strain(15.0, table, extra=0.10))),
            ("ERM traction 10%", dict(iop_mmhg=15.0, far_strain=e15, erm=ERM))]


def solve_geometry(bnd, fluid, xwin, table, fields=False):
    mesh, fem = mesh_from_slice(bnd, fluid, DUKE8, x_step=1, xwin=tuple(int(v) for v in xwin), spike_guard_kw={})
    E, nu = nominal_materials(mesh, DUKE8, table)
    out = {}
    for name, kw in cases(table):
        sol = run_case(mesh, fem, E, nu, **kw)
        r = dict(summarise(mesh, fem, E, nu, sol))
        if fields:
            sig = sol["sig"]
            tmax, _, _, _ = invariants(sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0))
            r["_tmax"] = tmax
            g = mesh.to_grid(np.abs(sig[..., 2].mean(0))) * 1e3                   # |tau_xy| per element (R, nx), Pa
            r["_if"] = [np.mean([g[q] for q in (int(mesh.boundary_row[k]) - 1, int(mesh.boundary_row[k])) if 0 <= q < mesh.R], axis=0) for k in range(8)]
            r["_ilm_uy_um"] = float(np.mean(sol["u"][2 * mesh.top_nodes + 1]) * 1e3)
        out[name] = r
    return mesh, E, nu, out


def make_figure(d, mesh, res, table, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from digeye.viz.style import FLUID, layer_colors, setup
    setup()
    cols = layer_colors(DUKE8)
    img, b, bp = d["image"], d["boundaries"], d["pred_boundaries"]
    H, W = img.shape
    x = np.arange(W)
    j0, j1 = int(d["xwin"][0]), int(d["xwin"][1])
    lat = DUKE8.px_lateral_um
    fig, ax = plt.subplots(2, 3, figsize=(19, 9.4))
    # (a) B-scan with manual (white dashed) and simulated predicted (cyan) boundaries and the predicted fluid
    a = ax[0, 0]
    a.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(0, W, H, 0), aspect="auto")
    for k in range(8):
        a.plot(x, b[k], "w--", lw=0.8)
        a.plot(x, bp[k], color="c", lw=0.6)
    a.contour(x, np.arange(H), d["pred_fluid"].astype(float), levels=[0.5], colors=[FLUID], linewidths=0.9)
    a.set_xlim(j0 - 10, j1 + 10); a.set_ylim(float(b[-1].max()) + 90, float(b[0].min()) - 40)
    a.set_xlabel("A-scan (column)"); a.set_ylabel("depth (pixel)")
    a.set_title("(a) synthetic B-scan: manual boundaries (white dashed),\nsimulated network output (cyan), predicted fluid (contour)", fontsize=10)
    # (b) mesh: element layers incl. the virtual layers (sclera compressed in the display)
    a = ax[0, 1]
    grid = mesh.to_grid(mesh.elem_layer.astype(np.float32))
    palette = {i: cols[k] for i, k in enumerate(DUKE8.layers)}
    palette[DUKE8.fluid_id] = FLUID; palette[DUKE8.choroid_id] = "#b07a6a"; palette[DUKE8.sclera_id] = "#7a7a7a"
    rgba = np.zeros(grid.shape + (4,))
    for i, c in palette.items():
        rgba[grid == i] = matplotlib.colors.to_rgba(c)
    yc = mesh.Y0.copy()
    rs = int(mesh.sclera_rows[0])
    yc[rs:] = yc[rs] + (yc[rs:] - yc[rs]) * 0.25
    a.pcolormesh(mesh.X * 1e3, yc * 1e3, rgba, shading="flat")
    a.set_xlim((j0 - 5) * lat, (j1 + 5) * lat); a.set_ylim(yc[-1, 0] * 1e3 + 30, yc[0, 0] * 1e3 - 40)
    a.set_xlabel("x (um)"); a.set_ylabel("depth (um; sclera compressed)")
    a.set_title(f"(b) body-fitted layered mesh: {mesh.M:,} elements / {2 * len(mesh.nodes):,} DOFs; 7 retinal layers,\nfluid (yellow), virtual choroid and sclera", fontsize=10)
    # (c) max shear under stretch, (d) under ERM with the membrane segment
    ymax = mesh.Y0[0, 0] * 1e3 - 60
    rshow = int(mesh.boundary_row[-1]) + 4                                                 # retina + 4 choroid rows
    ymin = mesh.Y0[rshow, 0] * 1e3 + 20
    ret = (mesh.elem_row < mesh.boundary_row[-1]) & ~mesh.elem_is_fluid
    for a, key, title in ((ax[0, 2], "Axial stretch +10%", "(c) in-plane maximum shear, +10 % axial stretch on the 15-mmHg state"),
                          (ax[1, 0], "ERM traction 10%", "(d) in-plane maximum shear, 10 % ERM traction (membrane half-width 1 mm)")):
        g = mesh.to_grid(res[key]["_tmax"] * 1e3)
        vmax = float(np.percentile(res[key]["_tmax"][ret] * 1e3, 99.7))
        g = np.where(mesh.to_grid(ret.astype(np.float32)) > 0.5, g, np.nan)
        a.pcolormesh(mesh.X[:rshow + 1] * 1e3, mesh.Y0[:rshow + 1] * 1e3, g[:rshow], cmap="magma", shading="flat", vmin=0, vmax=vmax)
        a.set_xlim((j0 - 5) * lat, (j1 + 5) * lat); a.set_ylim(ymin, ymax)
        if "ERM" in key:
            xm, xp = (mesh.x_center - ERM["half_mm"]) * 1e3, (mesh.x_center + ERM["half_mm"]) * 1e3
            a.plot([xm, xp], [mesh.Y0[0, 0] * 1e3 - 25] * 2, color="k", lw=5, solid_capstyle="butt")
            a.text(0.02, 0.04, "black bar: contracting membrane (10 %, half-width 1 mm)", transform=a.transAxes, fontsize=8)
        a.set_xlabel("x (um)"); a.set_ylabel("depth (um)"); a.set_title(title, fontsize=10)
        fig.colorbar(a.collections[0], ax=a, fraction=0.04, pad=0.02).set_label("max shear, retinal tissue (Pa)")
    # (e) thickness change per layer for the four load cases (simulated prediction)
    a = ax[1, 1]
    keys = list(DUKE8.layers) + ["retina"]
    w = 0.2
    for i, (name, _) in enumerate(cases(table)):
        vals = [res[name][f"thick_{k}_pct"] for k in keys]
        a.bar(np.arange(len(keys)) + (i - 1.5) * w, vals, w, label=name)
    a.set_xticks(np.arange(len(keys))); a.set_xticklabels([k.replace("_", "+") for k in keys], rotation=20)
    a.axhline(0, color="k", lw=0.6); a.set_ylabel("thickness change (%)"); a.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    a.set_title("(e) layer thickness change (simulated prediction)", fontsize=10)
    # (f) interlaminar |tau_xy| along the eight interfaces under ERM traction
    a = ax[1, 2]
    r = res["ERM traction 10%"]
    for k in range(8):
        a.plot(mesh.X[0, :-1] * 1e3 - mesh.x_center * 1e3, r["_if"][k], lw=0.9, label=f"{k} {DUKE8.boundaries[k]}")
    a.set_xlabel("x - centre (um)"); a.set_ylabel("|tau_xy| (Pa)"); a.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    a.set_title(f"(f) interlaminar shear along the interfaces, ERM 10 %\n(mean ILM displacement {r['_ilm_uy_um']:+.1f} um; spikes at the cyst walls)", fontsize=10)
    for a in ax.ravel():
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("REALM demo — synthetic macular B-scan (no patient data): segmentation output -> layered FE model -> read-outs", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true", help="also write the interactive 2-D / 3-D viewer data")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if not DATA.exists():
        import make_demo_data
        make_demo_data.build(DATA)
    d = dict(np.load(DATA))
    print(f"demo B-scan: {d['image'].shape}, {len(d['boundaries'])} boundaries, fluid {100 * d['fluid'].mean():.1f} % of the field")
    bnd, fluid = d["pred_boundaries"], d["pred_fluid"]
    table = load_table(ROOT / "configs" / "materials.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    print("meshing + solving the simulated prediction ...", flush=True)
    mesh, E, nu, res = solve_geometry(bnd, fluid, d["xwin"], table, fields=True)
    print("meshing + solving the manual geometry ...", flush=True)
    _, _, _, res_ref = solve_geometry(d["boundaries"], d["fluid"], d["xwin"], table)
    summary = {"mesh": dict(elements=int(mesh.M), dofs=int(2 * len(mesh.nodes)), rows=int(mesh.R), columns=int(mesh.nx)),
               "simulated_prediction": {}, "manual_geometry": {}}
    for name, _ in cases(table):
        summary["simulated_prediction"][name] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                                                  for k, v in res[name].items() if not k.startswith("_") and k != "spike_log"}
        summary["manual_geometry"][name] = {k: float(res_ref[name][k]) for k in READ_OUTS if k in res_ref[name]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    for name, _ in cases(table):
        r, rr = res[name], res_ref[name]
        print(f"  {name:20s} retina {r['thick_retina_pct']:+.2f} % (manual {rr['thick_retina_pct']:+.2f}), inner-outer strain "
              f"{r['dstrain_inner_minus_outer_pct']:+.2f} points, cyst-wall shear mean / P95 / peak {r['cyst_wall_taumax_Pa']:.0f} / "
              f"{r['cyst_wall_taumax_p95_Pa']:.0f} / {r['cyst_wall_taumax_peak_Pa']:.0f} Pa, peak interlaminar shear "
              f"{max(v for k, v in r.items() if k.startswith('if') and k.endswith('_tau_peak_Pa')):.0f} Pa")
    print(f"read-outs written to {OUT / 'summary.json'}  ({time.time() - t0:.1f} s)")
    if not a.no_figure:
        make_figure(d, mesh, res, table, OUT / "fig_demo.png")
        docs = ROOT / "docs"; docs.mkdir(exist_ok=True)
        shutil.copy(OUT / "fig_demo.png", docs / "fig_demo_output.png")
        print(f"figure written to {OUT / 'fig_demo.png'} (copied to docs/fig_demo_output.png)")
    if a.viewer:
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        for args in (["scripts/20_webviewer_data.py", "--demo"], ["scripts/21_webviewer_3d_data.py", "--synthetic"]):
            print("running", " ".join(args), flush=True)
            subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=False)
        print(f"viewer data written; open webviewer/index.html?case=demo_synthetic and webviewer3d/index.html in a browser")


if __name__ == "__main__":
    main()
