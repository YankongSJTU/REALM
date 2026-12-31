"""Export the 3-D (volumetric) FE results of `07_biomech_3d.py` for the interactive web viewer.

Input : results/biomech3d/<subject>_<geometry>/fields.npz  (nodes, elems, per-case fields)
Output: webviewer3d/data/<id>.js  (JSON header + base64 float32 blob, same convention as the 2-D viewer)

`07_biomech_3d.py` solves four ABSOLUTE cases (IOP 15, IOP 45, x-stretch +10 %, ERM 10 %).  The
model is linear, so the viewer drives the volume with three unit responses obtained from them:

    P  (per mmHg, with the coupled scleral strain) = c0 / 15
    Sx (per 1 % x-only axial stretch)              = (c2 - c0) / 10
    E  (per 1 % ERM contraction)                   = (c3 - c0) / 10

which reproduces the four solved cases exactly; mixed settings neglect only the cross-term
between the ERM bars' stiffening and the IOP / stretch loads (the exact version needs the
five unit solves of the 2-D viewer; `--exact` is a placeholder for that).

The grid is decimated (every k_step-th B-scan, j_step-th column) and only interface node rows
are kept; element fields are averaged inside each anatomical region.

Run (cluster, no FEM needed):  PYTHONPATH=src python scripts/21_webviewer_3d_data.py
Local synthetic test volume:    PYTHONPATH=src python scripts/21_webviewer_3d_data.py --synthetic
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.pipeline import far_strain  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
OUT = ROOT / "webviewer3d" / "data"
FIELDS = ("tmax", "tauh", "exx", "eyy")          # element fields exported per region
STRESS_KPA_TO_PA = 1e3                                 # 07 saves stresses in kPa (summarise_3d multiplies by 1e3); the viewer shows Pa


# ----------------------------------------------------------------------------- synthetic volume
def synthetic_volume(x_step=4, k_step=2):
    """Healthy-macula-like layered volume with a foveal pit and analytic (plausible, not solved)
    fields, to develop / test the viewer without the cluster.  Same grid conventions as
    `07_biomech_3d.py`."""
    from digeye.biomech.mesh3d import LayeredVolume
    S, W = 61, 768
    ax, lat, pit = PROTO.px_axial_um, PROTO.px_lateral_um, PROTO.slice_pitch_um
    x = (np.arange(W) - W / 2.0) * lat / 1000.0                       # mm, lateral
    z = (np.arange(S) - S / 2.0) * pit / 1000.0                       # mm, through the volume
    r = np.sqrt(x[None, :] ** 2 + z[:, None] ** 2)                    # (S, W) distance from the umbo
    rpe = 300.0 + (x[None, :] ** 2 + z[:, None] ** 2) / (2 * 12.0) * 1000 / ax   # posterior-pole curvature, px
    inner = (10.0 + 180.0 * (1 - np.exp(-(r / 0.5) ** 2))) / ax       # RNFL+GCC+INL+OPL, px
    outer = (130.0 + 60.0 * np.exp(-(r / 0.4) ** 2)) / ax             # ONL+ISE+OS, px
    frac_in = np.array([0.12, 0.40, 0.28, 0.20])
    frac_out = np.array([0.62, 0.17, 0.21])
    yb = np.empty((S, 8, W), np.float32)
    yb[:, 7] = rpe
    yb[:, 6] = rpe - frac_out[2] * outer
    yb[:, 5] = yb[:, 6] - frac_out[1] * outer
    yb[:, 4] = yb[:, 5] - frac_out[0] * outer
    yb[:, 3] = yb[:, 4] - frac_in[3] * inner
    yb[:, 2] = yb[:, 3] - frac_in[2] * inner
    yb[:, 1] = yb[:, 2] - frac_in[1] * inner
    yb[:, 0] = yb[:, 1] - frac_in[0] * inner
    vol = LayeredVolume(yb, PROTO, None, j0=64, j1=703, x_step=x_step, k0=6, k1=54, k_step=k_step)
    R, nz, nx, nl = vol.R, vol.nz, vol.nx, PROTO.n_layers
    N, M = len(vol.nodes), vol.M
    nd = vol.nodes.reshape(R + 1, nz + 1, nx + 1, 3)
    depth = (nd[..., 1] - nd[0, :, :, 1][None]) / np.maximum(nd[-1] - nd[0], 1e-6)[..., 1]     # 0 at ILM, 1 at sclera bottom
    rr = np.sqrt((nd[..., 0] - vol.x_center) ** 2 + (nd[..., 2] - vol.z_center) ** 2)
    u = np.zeros((4, R + 1, nz + 1, nx + 1, 3), np.float32)
    # c0 / c1: IOP -> the ILM sinks a little, the sides follow the scleral membrane strain
    for ci, p in ((0, 15.0), (1, 45.0)):
        e = p * 7e-6
        u[ci, ..., 0] = e * (nd[..., 0] - vol.x_center)
        u[ci, ..., 2] = e * (nd[..., 2] - vol.z_center)
        u[ci, ..., 1] = 0.0015 * (p / 15.0) * (1 - depth) ** 2
    # c2: x-only stretch +10 % (sides follow, tissue thins a little)
    e = 0.10
    u[2, ..., 0] = u[0, ..., 0] / 15 * 15 + e * (nd[..., 0] - vol.x_center)
    u[2, ..., 1] = 0.0015 * (1 - depth) ** 2 - 0.02 * 0.3 * depth * (1 - depth) * 0.05
    # c3: ERM 10 % -> tent-shaped pull of the ILM towards the membrane centre (radius 1.2 mm)
    a = 0.10
    w = np.exp(-(rr / 1.2) ** 4) * (1 - depth) ** 2
    u[3, ..., 1] = 0.0015 * (1 - depth) ** 2 + 0.25 * a * w
    u[3, ..., 0] = u[0, ..., 0] - 0.08 * a * w * (nd[..., 0] - vol.x_center)
    u[3, ..., 2] = u[0, ..., 2] - 0.08 * a * w * (nd[..., 2] - vol.z_center)
    def cellmean(a):                                   # (.., nz+1, nx+1) -> (.., nz, nx): 4-corner mean
        return 0.25 * (a[..., :-1, :-1] + a[..., :-1, 1:] + a[..., 1:, :-1] + a[..., 1:, 1:])
    dpt = 0.5 * (cellmean(depth)[:-1] + cellmean(depth)[1:])          # (R, nz, nx) element depth, 0 at ILM
    rc = 0.5 * (cellmean(rr)[:-1] + cellmean(rr)[1:])                 # (R, nz, nx) element distance from centre
    lay = vol.elem_layer.reshape(R, nz, nx)
    is_ret = lay < nl
    f = {}
    for ci in range(4):
        base = 150.0 * (0.3 + dpt) * is_ret                                   # Pa-ish
        tmax = base * (1 + 0.5 * np.exp(-(rc / 0.8) ** 2) * (1 - dpt) * ci / 3)
        tauh = 0.6 * base * (1 + 1.5 * np.exp(-(rc / 1.0) ** 2) * (1 - dpt) * ci / 3)
        exx = -(1e-4 * ci) * is_ret + 0.0
        eyy = (-3e-4 * (1 + 0.5 * np.exp(-(rc / 0.8) ** 2) * ci) - 0.004 * ci / 3 * np.exp(-(rc / 1.0) ** 2) * (1 - dpt)) * is_ret
        f[f"c{ci}_u"] = u[ci].ravel().astype(np.float32)
        f[f"c{ci}_tmax"] = tmax.ravel().astype(np.float32)
        f[f"c{ci}_tauh"] = tauh.ravel().astype(np.float32)
        f[f"c{ci}_exx"] = exx.ravel().astype(np.float32)
        f[f"c{ci}_eyy"] = eyy.ravel().astype(np.float32)
    d = dict(nodes=vol.nodes.astype(np.float32), elems=vol.elems.astype(np.int64),
             elem_layer=vol.elem_layer.astype(np.int16), elem_degenerate=vol.elem_degenerate.astype(np.uint8),
             X=vol.X.astype(np.float32), Y0=vol.Y0.astype(np.float32), Z=vol.Z.astype(np.float32),
             R=R, nz=nz, nx=nx, boundary_row=np.asarray(vol.boundary_row), kc=int(np.argmin(np.abs(vol.slices - 30))),
             subject="synthetic", geometry="synthetic", j0=64, j1=703, k0=6, k1=54,
             case_names=np.array(["IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10% (x only)", "ERM traction 10%"]))
    d.update(f)
    return d


# ----------------------------------------------------------------------------- export
def block_mean(g, edges, axis):
    """mean of `g` over consecutive blocks [edges[i], edges[i+1]) along `axis`"""
    out = [g.take(range(edges[i], edges[i + 1]), axis=axis).mean(axis=axis) for i in range(len(edges) - 1)]
    return np.stack(out, axis=axis)


def export(fields, subject, geometry, max_cells=(26, 110), label=None, out_id=None):
    nl = PROTO.n_layers
    R, nz, nx = int(fields["R"]), int(fields["nz"]), int(fields["nx"])
    cum = np.asarray(fields["boundary_row"], int)
    n_choroid, n_sclera = 3, 4                      # LayeredVolume defaults
    region_rows = [(int(cum[i]), int(cum[i + 1])) for i in range(nl)] + \
                  [(int(cum[nl]), int(cum[nl]) + n_choroid), (int(cum[nl]) + n_choroid, R)]
    node_rows = [int(c) for c in cum] + [int(cum[nl]) + n_choroid, R]
    n_regions = len(region_rows)
    assert len(fields["nodes"]) == (R + 1) * (nz + 1) * (nx + 1), "node count does not match R/nz/nx"
    assert int(fields["elems"].shape[0]) == R * nz * nx, "element count does not match R/nz/nx"
    # decimation grid (always include the last slice / column)
    k_step = max(1, int(np.ceil(nz / max_cells[0])))
    j_step = max(1, int(np.ceil(nx / max_cells[1])))
    ks, js = np.arange(0, nz + 1, k_step), np.arange(0, nx + 1, j_step)
    if ks[-1] != nz:
        ks = np.append(ks, nz)
    if js[-1] != nx:
        js = np.append(js, nx)
    ns, nc = len(ks), len(js)

    X, Y0, Z = fields["X"], fields["Y0"], fields["Z"]           # (nz+1, R+1, nx+1)
    Y0s = Y0[ks][:, node_rows][:, :, js].transpose(1, 0, 2)       # (nrows, ns, nc)
    Xs, Zs = X[0, 0, js], Z[ks, 0, 0]

    def unit_u(ci):
        u = fields[f"c{ci}_u"].astype(np.float64).reshape(R + 1, nz + 1, nx + 1, 3)
        return u[node_rows][:, ks][:, :, js]                       # (nrows, ns, nc, 3)

    def unit_f(ci, name):
        g = fields[f"c{ci}_{name}"].astype(np.float64).reshape(R, nz, nx)
        return g * STRESS_KPA_TO_PA if name in ("tmax", "tauh") else g.reshape(R, nz, nx)

    units = {"P": unit_u(0) / 15.0, "S": (unit_u(2) - unit_u(0)) / 10.0, "E": (unit_u(3) - unit_u(0)) / 10.0}
    arrays = dict(X=Xs.astype(np.float32), Z=Zs.astype(np.float32), Y0=Y0s.astype(np.float32).ravel())
    for key, u in units.items():
        arrays[f"u_{key}"] = u.astype(np.float32).ravel()
    # region-averaged element fields
    for key, (a, b, c) in {"P": (1 / 15.0, 0.0, 0.0), "S": (-1 / 10.0, 1 / 10.0, 0.0), "E": (-1 / 10.0, 0.0, 1 / 10.0)}.items():
        for name in FIELDS:
            g = a * unit_f(0, name) + b * unit_f(2, name) + c * unit_f(3, name)      # (R, nz, nx)
            reg = np.stack([block_mean(block_mean(g[r0:r1].mean(0), ks, 0), js, 1) for r0, r1 in region_rows])  # (n_regions, ns-1, nc-1)
            arrays[f"f_{key}_{name}"] = reg.astype(np.float32).ravel()
    # cystoid fluid fraction per retinal region cell
    fl = (fields["elem_layer"] == PROTO.fluid_id).astype(np.float32).reshape(R, nz, nx)
    fluid = np.stack([block_mean(block_mean(fl[r0:r1].mean(0), ks, 0), js, 1) for r0, r1 in region_rows[:nl]])
    arrays["fluid"] = fluid.astype(np.float32).ravel()
    # case-0 (IOP 15) field magnitudes for colour scales, per field
    scale = {name: float(np.percentile(np.abs(np.stack([block_mean(block_mean(unit_f(0, name)[r0:r1].mean(0), ks, 0), js, 1)
                                                          for r0, r1 in region_rows]).ravel()), 99)) or 1.0 for name in FIELDS}

    reference = {}
    csv = Path(fields.get("_csv", ROOT / "results" / "biomech3d" / f"{subject}_{geometry}" / "summaries.csv"))
    if csv.exists():
        import pandas as pd
        for _, row in pd.read_csv(csv).iterrows():
            reference[str(row["case"])] = {k: float(v) for k, v in row.items()
                                           if k in ("thick_retina_pct", "if1_tau_peak_Pa", "cyst_wall_taumax_peak_Pa",
                                                    "max_strain_pct", "ilm_v_um")}
    header = dict(
        id=out_id or f"{subject.lower()}_{geometry}_3d",
        label=label or f"{subject} ({geometry}), 3-D volume",
        subject=subject, geometry=geometry, kind="volume3d",
        layers=list(PROTO.layers), layer_long=list(PROTO.long), boundaries=list(PROTO.boundaries),
        regions=list(PROTO.long) + ["Choroid (virtual)", "Sclera (virtual)"],
        n_retinal=nl, n_regions=n_regions, nrows=len(node_rows), ns=ns, nc=nc,
        R=R, nz=nz, nx=nx, k_step=int(k_step), j_step=int(j_step),
        ax_mm=float(fields.get("ax_um", PROTO.px_axial_um) / 1000), lat_mm=float(fields.get("lat_um", PROTO.px_lateral_um) / 1000),
        slice_pitch_mm=float(fields.get("pitch_um", PROTO.slice_pitch_um) / 1000),
        x_center_mm=float(0.5 * (Xs[0] + Xs[-1])), z_center_mm=float(0.5 * (Zs[0] + Zs[-1])),
        kc=int(np.argmin(np.abs(ks - int(fields["kc"])))),            # foveal B-scan, downsampled index
        eps_per_mmhg=float(far_strain(1.0)),
        superposition="approximate: P = c0/15 (IOP with coupled scleral strain), S = (c2-c0)/10 (x-only stretch), "
                      "E = (c3-c0)/10 (ERM); exact at the four solved cases, ERM-stiffening cross-terms neglected",
        fields=list(FIELDS), field_scale=scale,
        n_fluid_cells=int((fluid > 0.5).sum()), reference=reference)
    return write_case(header, arrays)


def write_case(header, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    blob, layout, off = [], {}, 0
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr, np.float32)
        layout[name] = [off, a.size]
        blob.append(a.tobytes())
        off += a.size
    header["layout"] = layout
    header["blob"] = base64.b64encode(b"".join(blob)).decode("ascii")
    (OUT / f"{header['id']}.js").write_text(
        "window.DE3D = window.DE3D || {};\n"
        f"window.DE3D[{json.dumps(header['id'])}] = {json.dumps(header)};\n", encoding="utf-8")
    print(f"written {header['id']}.js: grid {header['nrows']} rows x {header['ns']} slices x {header['nc']} cols, "
          f"{header['n_regions']} regions, blob {len(header['blob']) / 1e6:.1f} MB (b64), fluid cells {header['n_fluid_cells']}")
    update_index(header)
    return header["id"]


def update_index(header):
    """keep data/index3d.js (the viewer's case list) in sync with the exported files"""
    import re
    idx = OUT / "index3d.js"
    entries = {}
    if idx.exists():
        m = re.search(r"window.DE3D_CASES\s*=\s*(\[.*\]);", idx.read_text(encoding="utf-8"), re.S)
        if m:
            for e in json.loads(m.group(1)):
                entries[e["id"]] = e
    entries[header["id"]] = dict(id=header["id"], label=header["label"], group=header.get("subject", ""),
                                 file=header["id"] + ".js")
    order = sorted(entries, key=lambda k: (not k.startswith("synthetic"), k))     # synthetic test case first
    idx.write_text("window.DE3D_CASES = " + json.dumps([entries[k] for k in order], indent=1, ensure_ascii=False) + ";\n",
                   encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="fields.npz of 07_biomech_3d.py (default: results/biomech3d/Subject_01_auto)")
    ap.add_argument("--synthetic", action="store_true", help="healthy-macula-like synthetic volume (viewer test)")
    a = ap.parse_args()
    if a.synthetic:
        export(synthetic_volume(), "Synthetic", "healthy_fovea", label="Synthetic healthy macula with foveal pit (3-D, analytic fields)")
        return
    npz = Path(a.npz) if a.npz else ROOT / "results" / "biomech3d" / "Subject_01_auto" / "fields.npz"
    fields = dict(np.load(npz))
    fields["_csv"] = str(npz.with_name("summaries.csv"))
    export(fields, str(fields.get("subject", "Subject_01")), str(fields.get("geometry", "auto")))


if __name__ == "__main__":
    main()
