"""Precompute the unit-load responses of the 2-D layered FE model for the interactive web viewer.

The retinal model is linear plane-strain elasticity, so the solution for any mix of IOP, axial
stretch and ERM contraction is an exact linear combination of unit responses.  For every case
(eye, B-scan, geometry) we solve

    P   : IOP 1 mmHg with the coupled scleral membrane strain (far_strain(1 mmHg))
    S   : far-field strain 1 % (axial elongation), no pressure
    E   : ERM contraction 1 % (EA 100 kPa mm, half-width 1 mm, as in standard_cases)
    P_e / S_e : the same as P / S but with the membrane bars in the stiffness matrix

and store displacement, stress and strain component fields per node / element.  Output:
webviewer/data/<case>.js (JSON header + one base64 float32 blob) and webviewer/data/index.js.
Run on the cluster (CPU):  PYTHONPATH=src python scripts/20_webviewer_data.py
"""
import base64
import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.pipeline import central_slice, far_strain, mesh_from_slice, nominal_materials  # noqa: E402
from digeye.biomech.scenarios import run_case, summarise  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

MARGIN = 12                      # A-scans trimmed at each end of the delineated range (as 04_biomech_demo)
ERM_KW = dict(half_mm=1.0, EA=100.0, alpha=0.01)
OUT = ROOT / "webviewer" / "data"


def duke_case(subject):
    """Duke DME eye: out-of-fold predicted geometry of the main model on the central B-scan.
    (Every Duke DME eye has cystoid oedema; the foveal pit is obliterated in most of them.)"""
    k = int(subject.split("_")[1]) - 1
    eye = dict(np.load(ROOT / "data" / "processed" / f"{subject}.npz"))
    s = central_slice(eye)
    pr = dict(np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{subject}.npz"))
    proto = PROTOCOLS["duke8"]
    bnd = pr["boundaries"][s]
    fluid = pr["labels"][s] == proto.fluid_id
    cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
    xwin = (int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN)
    ref = eye["boundaries"][0, s]
    return dict(id=f"duke_{subject.lower()}",
                label=f"DME eye, oedematous ({subject.replace('_', ' ')}, foveal B-scan, no pit)",
                group="Duke DME", proto=proto, bnd=bnd, fluid=fluid, xwin=xwin, image=eye["images"][s],
                ref=ref, slice=int(s), geometry="automatic (out-of-fold ConvNeXt-S prediction)")


def foveal_slice(bnd_vol, ax_um, smooth_px=25, min_valid=0.3, lat_um=6.0):
    """Pick the B-scan through the foveal umbo and locate the umbo column.

    For every slice with enough delineated A-scans (finite ILM and last boundary; manual delineations
    are NaN elsewhere), the total retinal thickness (rows * axial pixel size) is gap-filled for the
    search, smoothed, and its minimum inside the central 60 % of the width is a candidate umbo (it must
    be a delineated column); the slice with the thinnest umbo wins (in a healthy macula that is the slice
    through the deepest foveal pit, judged relative to the parafoveal ring).  Returns
    (slice, umbo_col, thickness_at_umbo_um).
    """
    best = None
    n_s, n_b, W = bnd_vol.shape
    lo, hi = int(0.25 * W), int(0.75 * W)                            # ... and near the horizontal centre
    x = np.arange(W)
    for s in range(int(0.3 * n_s), int(0.7 * n_s) + 1):              # macula-centred raster: the fovea lies centrally
        b = bnd_vol[s]
        ok = np.isfinite(b[0]) & np.isfinite(b[-1])
        if ok.mean() < min_valid:
            continue
        th = (b[-1] - b[0]) * ax_um
        th_f = np.interp(x, x[ok], th[ok])                           # fill the undelineated gaps for the search only
        th_s = np.convolve(th_f, np.ones(smooth_px) / smooth_px, mode="same")
        th_s[:smooth_px] = th_s[-smooth_px:] = np.inf
        j = lo + int(np.argmin(np.where(ok, th_s, np.inf)[lo:hi]))
        seg, near = th[max(0, j - 40): j + 41], ok[max(0, j - 40): j + 41]
        val = float(np.mean(seg[near])) if near.any() else np.inf
        # parafoveal ring (1.5-2 mm off the umbo): the true foveal slice has the deepest pit RELATIVE to it,
        # which rejects slices whose "thin spot" is a segmentation artefact rather than a fovea
        d = np.abs(np.arange(W) - j)                                          # columns away from the umbo
        ring = ok & (d >= 1.5e3 / lat_um) & (d <= 2.0e3 / lat_um)              # parafoveal ring, ~1.5-2 mm off the umbo
        para = float(np.mean(th[ring])) if ring.sum() >= 8 else 300.0
        score = val / max(para, 1.0)
        if best is None or score < best[3]:
            best = (s, int(j), val, score)
    return best[:3] if best else None


def jhu_case(sid):
    """JHU healthy / MS subject: manual 9-boundary geometry on the foveal B-scan
    (auto-selected by `foveal_slice`), window centred on the umbo."""
    meta = json.load(open(ROOT / "data" / "processed_jhu" / "meta.json"))
    m = meta["subjects"][sid]
    proto = dataclasses.replace(PROTOCOLS["jhu9"], px_axial_um=m["scale_z_um"], px_lateral_um=m["scale_x_um"],
                                slice_pitch_um=m["distance_um"])
    d = np.load(ROOT / "data" / "processed_jhu" / f"{sid}.npz")
    s, jc, t_umbo = foveal_slice(d["boundaries"], proto.px_axial_um, lat_um=proto.px_lateral_um)
    H, W = d["images"].shape[1:]
    bnd = d["boundaries"][s].astype(np.float32)
    cols = np.where(np.isfinite(bnd).all(axis=0))[0]
    c0, c1 = (int(cols[0]), int(cols[-1])) if len(cols) else (0, W - 1)
    half = min(jc - c0, c1 - jc) - MARGIN                           # widest window centred on the umbo inside the delineations
    need = int(1.6 / proto.px_lateral_um * 1000)                     # keep at least the +-1.5 mm analysis window on both sides
    if half >= need:
        xwin = (jc - half, jc + half)
    else:                                                             # narrow delineation: full delineated range as before
        xwin, jc = None, None
    grp = "Healthy control" if m["group"].lower().startswith("hc") else "MS subject"
    print(f"  {sid}: foveal slice {s}, umbo column {jc}, retinal thickness at umbo {t_umbo:.0f} um, window {xwin}")
    return dict(id=f"jhu_{sid}", label=f"{grp} ({sid}, foveal B-scan, pit {t_umbo:.0f} µm)",
                group=f"JHU {m['group']}", proto=proto, bnd=bnd, fluid=np.zeros((H, W), bool), xwin=xwin,
                image=d["images"][s], ref=bnd, slice=int(s), geometry="manual delineation (9 boundaries)")


def demo_case(path=None):
    """Synthetic demo B-scan (demo/data/demo_bscan.npz, made by demo/make_demo_data.py): simulated network output as the
    geometry, the synthetic 'manual' lines as the reference -- the offline case of the public repository."""
    d = dict(np.load(path or ROOT / "demo" / "data" / "demo_bscan.npz"))
    proto = PROTOCOLS[str(d["protocol"])]
    return dict(id="demo_synthetic", label="Demo: synthetic macular B-scan (foveal pit, two cysts)",
                group="Demo", proto=proto, bnd=d["pred_boundaries"], fluid=d["pred_fluid"], xwin=tuple(int(v) for v in d["xwin"]),
                image=d["image"], ref=d["boundaries"], slice=0, geometry="simulated network output (no patient data)")


def unit_responses(mesh, fem, E, nu):
    eps1 = far_strain(1.0)
    cases = {
        "P": dict(iop_mmhg=1.0, far_strain=eps1),
        "S": dict(iop_mmhg=0.0, far_strain=0.01),
        "E": dict(iop_mmhg=0.0, far_strain=0.0, erm=dict(ERM_KW, alpha=0.01)),
        "Pe": dict(iop_mmhg=1.0, far_strain=eps1, erm=dict(ERM_KW, alpha=0.0)),
        "Se": dict(iop_mmhg=0.0, far_strain=0.01, erm=dict(ERM_KW, alpha=0.0)),
    }
    out = {}
    for key, kw in cases.items():
        sol = run_case(mesh, fem, E, nu, **kw)
        out[key] = dict(u=sol["u"].astype(np.float32), sig=sol["sig"].mean(0).astype(np.float32),
                        eps=sol["eps"].mean(0).astype(np.float32))
    return out, eps1


def combine(resp, p, s, a):
    """Linear combination of the unit responses (what the viewer does): p in mmHg, s and a as fractions
    (unit responses are per 1 %)."""
    s, a = s / 0.01, a / 0.01
    if a > 0:
        u = p * resp["Pe"]["u"] + s * resp["Se"]["u"] + a * resp["E"]["u"]
        sig = p * resp["Pe"]["sig"] + s * resp["Se"]["sig"] + a * resp["E"]["sig"]
        eps = p * resp["Pe"]["eps"] + s * resp["Se"]["eps"] + a * resp["E"]["eps"]
    else:
        u = p * resp["P"]["u"] + s * resp["S"]["u"]
        sig = p * resp["P"]["sig"] + s * resp["S"]["sig"]
        eps = p * resp["P"]["eps"] + s * resp["S"]["eps"]
    return dict(u=u.astype(np.float64), sig=np.stack([sig, sig, sig, sig]).astype(np.float64),
                eps=np.stack([eps, eps, eps, eps]).astype(np.float64))


def check(mesh, fem, E, nu, resp, eps1):
    """Superposition must reproduce the direct solves."""
    p, s, a = 15.0, 0.05, 0.10
    direct = run_case(mesh, fem, E, nu, iop_mmhg=p, far_strain=far_strain(p) + s, erm=dict(ERM_KW, alpha=a))
    lin = combine(resp, p, s, a)
    err = np.abs(lin["u"] - direct["u"]).max() / np.abs(direct["u"]).max()
    s_lin, s_dir = summarise(mesh, fem, E, nu, lin), summarise(mesh, fem, E, nu, direct)
    diffs = {k: (s_lin[k], s_dir[k]) for k in ("thick_retina_pct", "cyst_wall_taumax_peak_Pa", "if0_tau_peak_Pa")
             if k in s_dir}
    print(f"  superposition check: max |du|/|u| = {err:.2e};", {k: f"{a:.4g} vs {b:.4g}" for k, (a, b) in diffs.items()})
    assert err < 1e-5, "linear superposition failed"
    ref = {}
    for name, kw in (("iop15", dict(iop_mmhg=15.0, far_strain=far_strain(15.0))),
                     ("iop45", dict(iop_mmhg=45.0, far_strain=far_strain(45.0))),
                     ("stretch10", dict(iop_mmhg=15.0, far_strain=far_strain(15.0) + 0.10)),
                     ("erm10", dict(iop_mmhg=15.0, far_strain=far_strain(15.0), erm=dict(ERM_KW, alpha=0.10)))):
        sm = summarise(mesh, fem, E, nu, run_case(mesh, fem, E, nu, **kw))
        ref[name] = {k: float(v) for k, v in sm.items() if k.startswith(("thick_", "cyst_", "if")) or k in ("ilm_v_um", "exx_inner_pct")}
    return ref


def onh_case():
    """Axisymmetric optic-nerve-head / lamina cribrosa model (onh.py, parametric geometry,
    default priors): unit responses to IOP (with the coupled scleral hoop expansion) and CSFP."""
    from digeye.biomech.onh import (REGION_NAMES, AxisymmetricElasticity2D, ONHMesh, run_onh_case,
                                    summarise_onh)
    mesh = ONHMesh()
    fem = AxisymmetricElasticity2D(mesh.nodes, mesh.elems)
    resp = {}
    for key, kw in (("iop", dict(iop_mmhg=1.0, csfp_mmhg=0.0)), ("csf", dict(iop_mmhg=0.0, csfp_mmhg=1.0))):
        sol = run_onh_case(mesh, fem, **kw)
        resp[key] = dict(u=sol["u"].astype(np.float32), sig=sol["sig"].mean(0).astype(np.float32),
                         eps=sol["eps"].mean(0).astype(np.float32))
    # superposition check against the direct solve
    p, c = 15.0, 10.0
    d = run_onh_case(mesh, fem, iop_mmhg=p, csfp_mmhg=c)
    u_lin = p * resp["iop"]["u"] + c * resp["csf"]["u"]
    err = np.abs(u_lin - d["u"]).max() / np.abs(d["u"]).max()
    s_lin = summarise_onh(mesh, fem, dict(u=u_lin, sig=np.stack([p * resp["iop"]["sig"] + c * resp["csf"]["sig"]] * 4),
                                           eps=np.stack([p * resp["iop"]["eps"] + c * resp["csf"]["eps"]] * 4), iop_mmhg=p, csfp_mmhg=c))
    s_dir = summarise_onh(mesh, fem, d)
    print(f"  ONH superposition check: max |du|/|u| = {err:.2e}; LC displacement {s_lin['lc_post_disp_um']:.2f} vs "
          f"{s_dir['lc_post_disp_um']:.2f} um, LC eps1 peak {s_lin['lc_eps1_peak_pct']:.3f} vs {s_dir['lc_eps1_peak_pct']:.3f} %")
    assert err < 1e-5
    ref = {}
    for name, (pi, ci) in {"iop15_csf10": (15, 10), "iop30_csf10": (30, 10), "iop45_csf10": (45, 10),
                           "iop15_csf0": (15, 0), "iop15_csf20": (15, 20), "iop60_csf10": (60, 10)}.items():
        ref[name] = {k: float(v) for k, v in summarise_onh(mesh, fem, run_onh_case(mesh, fem, iop_mmhg=pi, csfp_mmhg=ci)).items()}
    nid, rc = mesh.nid, mesh.row_z1
    arrays = dict(X=mesh.nodes[:, 0].astype(np.float32), Y0=mesh.nodes[:, 1].astype(np.float32),
                  elems=mesh.elems.astype(np.float32).ravel(), region=mesh.elem_region.astype(np.float32),
                  r_cen=fem.centroids[:, 0].astype(np.float32),
                  surf_top=mesh.top_nodes.astype(np.float32), post_lc=mesh.post_lc_nodes.astype(np.float32),
                  pia_outer=mesh.pia_outer_nodes.astype(np.float32), outer=mesh.outer_nodes.astype(np.float32),
                  lc_top=nid[rc, :mesh.col_canal + 1].astype(np.float32),
                  canal_wall=nid[rc:mesh.row_z2 + 1, mesh.col_canal].astype(np.float32))
    for key, r in resp.items():
        arrays[f"u_{key}"] = r["u"]
        arrays[f"sig_{key}"] = r["sig"].T.ravel()            # (4, M): srr, szz, stt, srz
        arrays[f"eps_{key}"] = r["eps"].T.ravel()            # (4, M): err, ezz, ett, grz
    header = dict(id="onh_default", kind="onh", label="视神经头 / 筛板（轴对称参数化模型）", group="ONH glaucoma model",
                  geometry=f"parametric: canal r {mesh.r_canal} mm, outer r {mesh.r_outer} mm, "
                           f"LC {0.30 if not hasattr(mesh, 't_lc') else mesh.t_lc} mm, sclera {mesh.t_sclera} mm",
                  regions=list(REGION_NAMES), N=len(mesh.nodes), M=len(mesh.elems), r_canal=mesh.r_canal, r_outer=mesh.r_outer,
                  key_nodes=dict(lc_center_ant=mesh.lc_center_ant_node, canal_edge=mesh.canal_edge_node),
                  x_center_mm=0.0, reference=ref)
    print(f"  onh_default: {len(mesh.nodes)} nodes, {len(mesh.elems)} elements; IOP 15 / CSFP 10: LC displacement "
          f"{ref['iop15_csf10']['lc_post_disp_um']:+.1f} um, LC eps1 peak {ref['iop15_csf10']['lc_eps1_peak_pct']:.2f} %, "
          f"canal expansion {ref['iop15_csf10']['canal_expansion_um']:+.1f} um")
    return header, arrays


def image_png(img, j0, j1, top_row):
    """8-bit display render of the B-scan window; the saturated top rows of the Duke exports
    (rows above the ILM with a high mean) are replaced by the vitreous background level."""
    import cv2
    im = np.asarray(img, dtype=np.float32)[:, j0:j1 + 1]
    if np.nanmax(im) > 1.5:
        im = im / 255.0
    rm = np.nanmean(im, axis=1)
    dark = np.where((rm > 0.02) & (rm < 0.3))[0]
    bg = float(np.median(im[dark])) if len(dark) else 0.0
    bad = (rm > 0.3) & (np.arange(len(rm)) < max(top_row, 0))
    im[bad, :] = bg
    im = np.clip(im, 0, 1)
    lo, hi = np.percentile(im, 3.0), np.percentile(im, 99.7)
    im = np.clip((im - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.85
    im8 = (im * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", im8)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii"), [int(im8.shape[0]), int(im8.shape[1])]


def export(case):
    proto = case["proto"]
    # spike width scales with the lateral pixel size (5 px was tuned on the 11.3 um Duke grid)
    despike = int(2 * round(2.5 * 11.3 / proto.px_lateral_um) + 1)       # 5 px at 11.3 um, 11 px at 6 um
    mesh, fem = mesh_from_slice(case["bnd"], case["fluid"], proto, x_step=1, xwin=case["xwin"], despike=despike)
    E, nu = nominal_materials(mesh, proto)
    resp, eps1 = unit_responses(mesh, fem, E, nu)
    ref = check(mesh, fem, E, nu, resp, eps1)

    R, nx, npr = mesh.R, mesh.nx, mesh.nx + 1
    N, M = len(mesh.nodes), mesh.M
    fl = mesh.elem_is_fluid
    Fg = mesh.to_grid(fl.astype(np.float32)) > 0.5
    Nn = np.zeros_like(Fg)
    Nn[1:, :] |= Fg[:-1, :]
    Nn[:-1, :] |= Fg[1:, :]
    Nn[:, 1:] |= Fg[:, :-1]
    Nn[:, :-1] |= Fg[:, 1:]
    cyst_wall = ((~fl) & Nn.ravel()).astype(np.float32)
    win_cols = np.asarray(mesh.window_cols(1.5), np.float32)
    j0, j1 = int(mesh.cols[0]), int(mesh.cols[-1])
    png, ishape = image_png(case["image"], j0, j1, int(np.nanmin(case["bnd"][0])) - 8)

    # display coordinates: columns relative to the cropped image (which starts at j0); a boundary at
    # float row b lies between pixel rows b and b+1, so nodes are drawn half a pixel lower
    arrays = dict(X=(mesh.X - j0 * mesh.lat).astype(np.float32).ravel(), Y0=(mesh.Y0 + 0.5 * mesh.ax).astype(np.float32).ravel(),
                  elem_layer=mesh.elem_layer.astype(np.float32), is_fluid=fl.astype(np.float32),
                  cyst_wall=cyst_wall, win_cols=win_cols,
                  bnd_used=np.asarray(case["bnd"][:, j0:j1 + 1], np.float32),
                  bnd_ref=np.asarray(case["ref"][:, j0:j1 + 1], np.float32),
                  E=E.astype(np.float32), nu=nu.astype(np.float32))
    for key, r in resp.items():
        arrays[f"u_{key}"] = r["u"]
        arrays[f"sig_{key}"] = r["sig"].T.ravel()            # (3, M): sxx, syy, sxy
        arrays[f"eps_{key}"] = r["eps"].T.ravel()            # (3, M): exx, eyy, gxy
    header = dict(id=case["id"], label=case["label"], group=case["group"], geometry=case["geometry"],
                  slice=case["slice"], R=R, nx=nx, npr=npr, N=N, M=M, j0=j0, j1=j1, image_shape=ishape,
                  ax_mm=mesh.ax, lat_mm=mesh.lat, eps_per_mmhg=float(eps1), erm_half_mm=ERM_KW["half_mm"],
                  erm_EA=ERM_KW["EA"], boundary_row=[int(v) for v in mesh.boundary_row],
                  layers=list(proto.layers), boundaries=list(proto.boundaries),
                  layer_color=list(proto.layer_color) if hasattr(proto, "layer_color") else None,
                  n_layers=proto.n_layers, choroid_id=int(proto.choroid_id), sclera_id=int(proto.sclera_id),
                  fluid_id=int(proto.fluid_id), min_thick_mm=float(mesh.min_thick_px * mesh.ax),
                  x_center_mm=float(mesh.x_center - j0 * mesh.lat), reference=ref, image_png=png)
    entry = write_case(header, arrays)
    print(f"  {case['id']}: {N} nodes, {M} elements, {R} rows, window {j0}-{j1}, "
          f"blob {len(header['blob']) / 1e6:.2f} MB (b64); IOP15: retina {ref['iop15']['thick_retina_pct']:+.2f} %, "
          f"ILM v {ref['iop15']['ilm_v_um']:+.1f} um, cyst-wall {ref['iop15'].get('cyst_wall_taumax_peak_Pa', 0):.0f} Pa")
    return entry


def write_case(header, arrays):
    blob, layout, off = [], {}, 0
    for name, arr in arrays.items():
        a = np.ascontiguousarray(arr, np.float32)
        layout[name] = [off, a.size]
        blob.append(a.tobytes())
        off += a.size
    header["layout"] = layout
    header["blob"] = base64.b64encode(b"".join(blob)).decode("ascii")
    (OUT / f"{header['id']}.js").write_text(
        "window.DE_DATA = window.DE_DATA || {};\n"
        f"window.DE_DATA[{json.dumps(header['id'])}] = {json.dumps(header)};\n", encoding="utf-8")
    return dict(id=header["id"], label=header["label"], group=header["group"], file=f"{header['id']}.js")


TMAX_UM = (70.0, 90.0, 70.0, 50.0, 130.0, 60.0, 50.0)    # RNFL, GCC, INL, OPL, ONL+IS, ISE, OS+RPE: generous anatomical caps


def clamp_layers(bnd, ax_um, lat_um=11.3):
    """Repair the zero-shot boundaries of one B-scan for the mechanics:
    1. light median along x (removes single-A-scan jitter of the heatmap peaks);
    2. anatomical clamp, top down: no layer thicker than a generous maximum (where the network lets an
       inner boundary collapse onto the RPE at the fovea, it is pulled back up; genuine pits, i.e. thin
       inner layers, are untouched);
    3. wide median (~0.7 mm) on the three outer boundaries (ISM/ISE, ISE/OS, RPE/BM): the outer retina is
       anatomically smooth across a macular scan, and this removes the RPE drop the network produces in
       the foveal reflex / shadow; then the clamp is re-applied to keep the order."""
    from scipy.ndimage import median_filter
    b = median_filter(np.array(bnd, np.float32, copy=True), size=(1, 9), mode="nearest")
    wide = max(3, int(round(0.7e3 / lat_um)) | 1)
    for i in (5, 6, 7):
        b[i] = median_filter(b[i], size=wide, mode="nearest")
    for _ in range(2):
        for i, t in enumerate(TMAX_UM):
            b[i + 1] = np.minimum(b[i + 1], b[i] + t / ax_um)
    return b


def iovs_case(name, groups=("normal",)):
    """Duke IOVS-2012 volume as the healthy-eye baseline: zero-shot 10-fold 8-boundary prediction
    (scripts/14c_iovs_predict.py) on the foveal B-scan, same Bioptigen system as the DME training data."""
    meta = json.load(open(ROOT / "data" / "processed_iovs" / "meta.json"))
    m = meta["subjects"][name]
    d = dict(np.load(ROOT / "data" / "processed_iovs" / f"{name}.npz"))
    pr = dict(np.load(ROOT / "data" / "pred_iovs" / f"{name}.npz"))
    pitch = m.get("slice_pitch_um") or meta["slice_pitch_um_100scan_volumes"]
    proto = dataclasses.replace(PROTOCOLS["duke8"], px_axial_um=meta["px_axial_um"],
                                px_lateral_um=meta["px_lateral_um_nominal"], slice_pitch_um=pitch)
    s, jc, t_umbo = foveal_slice(pr["boundaries"], proto.px_axial_um, lat_um=proto.px_lateral_um)
    bnd = clamp_layers(pr["boundaries"][s].astype(np.float32), proto.px_axial_um, proto.px_lateral_um)
    fluid = pr["labels"][s] == proto.fluid_id
    man_ok = np.isfinite(d["manual3"][0, s, 0])
    cols = np.where(man_ok)[0] if man_ok.any() else np.arange(int(0.2 * bnd.shape[1]), int(0.8 * bnd.shape[1]))
    xwin = (int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN)        # the graders' delineated range: the model is unreliable at the image edges
    ref = bnd                                   # the release's manual 3 boundaries are evaluated in 14c, not drawn here
    label = {"normal": "Healthy eye", "patient": "Eye"}.get(m["group"], m["group"].replace("_", " "))
    print(f"  {name}: foveal slice {s}, umbo column {jc}, retinal thickness at umbo {t_umbo:.0f} um")
    return dict(id=f"iovs_{name.lower()}", label=f"{label} (Duke IOVS-2012 {name}, foveal B-scan, pit {t_umbo:.0f} µm)",
                group=f"Duke IOVS-2012 {m['study']}", proto=proto, bnd=bnd, fluid=fluid, xwin=xwin, image=d["images"][s],
                ref=ref, slice=int(s), geometry="zero-shot 10-fold ConvNeXt-S prediction (8 boundaries)")


def main(demo_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    if demo_only:
        index.append(export(demo_case()))
        (OUT / "index.js").write_text("window.DE_CASES = " + json.dumps(index, indent=1) + ";\n", encoding="utf-8")
        print("written", OUT / "index.js", "with", len(index), "case (demo)")
        return
    # healthy eyes first: the viewer opens on the first case, which must show a normal foveal pit.
    # Duke IOVS-2012 normals (same device as the DME data, zero-shot model geometry), then all JHU healthy
    # controls (manual 9-boundary geometry), one MS macula (normal pit), and finally the oedematous DME eye.
    iovs_meta = ROOT / "data" / "processed_iovs" / "meta.json"
    if iovs_meta.exists():
        im = json.load(open(iovs_meta))
        for name, m in sorted(im["subjects"].items()):
            if m["group"] == "normal" and (ROOT / "data" / "pred_iovs" / f"{name}.npz").exists():
                index.append(export(iovs_case(name)))
    meta = json.load(open(ROOT / "data" / "processed_jhu" / "meta.json"))
    hc = sorted(sid for sid, m in meta["subjects"].items() if m["group"].lower().startswith("hc"))
    for c in [jhu_case(sid) for sid in hc] + [jhu_case("ms01"), duke_case("Subject_01")]:
        index.append(export(c))
    h, arrays = onh_case()
    index.append(write_case(h, arrays))
    (OUT / "index.js").write_text("window.DE_CASES = " + json.dumps(index, indent=1) + ";\n", encoding="utf-8")
    print("written", OUT / "index.js", "with", len(index), "cases")


if __name__ == "__main__":
    main(demo_only="--demo" in sys.argv)
