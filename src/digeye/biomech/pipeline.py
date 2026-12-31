"""OCT B-scan -> layered mesh -> FEM cases (the glue between segmentation and mechanics)."""
from __future__ import annotations

import numpy as np

from ..seg.boundaries import despike_boundaries, fill_boundaries_safe, labels_from_boundaries
from .fem2d import Elasticity2D
from .materials import load_table, material_vectors
from .mesh import LayeredMesh
from .scenarios import scleral_membrane_strain

DEFAULT_TABLE = None


def default_table():
    global DEFAULT_TABLE
    if DEFAULT_TABLE is None:
        DEFAULT_TABLE = load_table()
    return DEFAULT_TABLE


def central_slice(eye):
    """Annotated slice closest to the middle of the volume (foveal B-scan)."""
    ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
    mid = (eye["images"].shape[0] - 1) / 2.0
    return int(ann[np.argmin(np.abs(ann - mid))])


def clean_fluid(fluid, close_px=4, min_hole=200, min_blob=40):
    """Morphological clean-up of a predicted fluid mask: close thin tissue slivers inside
    cysts, fill small holes, drop tiny specks (manual tracings pass through unchanged)."""
    from skimage.morphology import binary_closing, disk, remove_small_holes, remove_small_objects
    f = np.asarray(fluid, bool)
    if not f.any():
        return f
    g = binary_closing(f, disk(close_px))
    g = remove_small_holes(g, min_hole)
    g = remove_small_objects(g, min_blob)
    g |= f
    return g


def spike_guard(b, window=41, threshold=12.0, max_run=10):
    """Replace narrow excursions of each boundary by the running median (see module note above).
    Returns (b_fixed, number of replaced (boundary, column) entries, list of (boundary, col0, run, depth))."""
    b = np.array(b, dtype=np.float32)
    replaced, log = 0, []
    half = window // 2
    for k in range(b.shape[0]):
        x = b[k]
        ok = np.isfinite(x)
        if ok.sum() < window:
            continue
        xs = np.where(ok, x, np.nan)
        idx = np.arange(len(x))
        med = np.array([np.nanmedian(xs[max(0, i - half):i + half + 1]) for i in idx])
        bad = ok & ~np.isnan(med) & (np.abs(x - med) > threshold)
        i = 0
        while i < len(bad):
            if bad[i]:
                j = i
                while j + 1 < len(bad) and bad[j + 1]:
                    j += 1
                if j - i + 1 <= max_run:
                    x[i:j + 1] = med[i:j + 1]
                    replaced += j - i + 1
                    log.append((int(k), int(i), int(j - i + 1)))
                i = j + 1
            else:
                i += 1
    return b.astype(np.float32), replaced, log


def mesh_from_slice(boundaries, fluid, proto, x_step=1, margin=12, xwin=None, clean=True, despike=5, spike_guard_kw=None, **kw):
    """Build the body-fitted mesh from one B-scan.

    boundaries: (B, W) float rows (NaN allowed); fluid: (H, W) bool; xwin: optional (j0, j1)
    returns (mesh, fem)
    """
    b = despike_boundaries(fill_boundaries_safe(boundaries), despike)
    b, n_spiked, spike_log = spike_guard(b, **(spike_guard_kw or {})) if spike_guard_kw not in (None, False) else (b, 0, [])
    H = fluid.shape[0]
    # fluid can only lie inside the retina: drop predictions in the vitreous, the choroid or the
    # black image margin (a column of "fluid" outside the retina gives a degenerate, unconfined cavity)
    yy = np.arange(H, dtype=np.float32)[:, None]
    inside = (yy >= b[0][None, :] + 0.5) & (yy < b[-1][None, :] + 0.5)
    fluid = np.asarray(fluid, bool) & inside
    if clean:
        fluid = clean_fluid(fluid)
    valid = np.isfinite(boundaries).all(axis=0)
    cols = np.where(valid)[0]
    if xwin is None:
        j0, j1 = int(cols[0]) + margin, int(cols[-1]) - margin
    else:
        j0, j1 = xwin
    lab = labels_from_boundaries(b, H, proto, fluid=fluid)
    mesh = LayeredMesh(b, proto, lab, x_step=x_step, j0=j0, j1=j1, **kw)
    mesh.n_spiked_cols, mesh.spike_log = n_spiked, spike_log
    fem = Elasticity2D(mesh.nodes, mesh.elems)
    return mesh, fem


def nominal_materials(mesh, proto, table=None, **kw):
    return material_vectors(table or default_table(), mesh.elem_layer, proto, **kw)


def far_strain(iop_mmhg, table=None, extra=0.0, sclera_scale=1.0):
    t = table or default_table()
    g = t["globe"]
    return scleral_membrane_strain(iop_mmhg, t["tissues"]["SCLERA"]["E"] * sclera_scale, g["sclera_nu"],
                                   g["radius_mm"], g["scleral_thickness_mm"]) + extra


def standard_cases(iop_levels=(10, 15, 20, 25, 30, 35, 40, 45), stretch_levels=(0.025, 0.05, 0.075, 0.10),
                   erm_levels=(0.025, 0.05, 0.075, 0.10), base_iop=15.0, table=None):
    """Standard scenario families with a dose axis each.

    returns list of dict(name, family, dose, kw) where kw feeds run_case()."""
    cases = []
    for p in iop_levels:
        cases.append(dict(name=f"IOP {p:g} mmHg", family="IOP", dose=float(p),
                          kw=dict(iop_mmhg=float(p), far_strain=far_strain(p, table))))
    for s in stretch_levels:
        cases.append(dict(name=f"Axial stretch +{s * 100:g}%", family="Stretch", dose=s * 100,
                          kw=dict(iop_mmhg=base_iop, far_strain=far_strain(base_iop, table, extra=s))))
    for alpha in erm_levels:
        cases.append(dict(name=f"ERM traction {alpha * 100:g}%", family="ERM", dose=alpha * 100,
                          kw=dict(iop_mmhg=base_iop, far_strain=far_strain(base_iop, table),
                                  erm=dict(half_mm=1.0, EA=100.0, alpha=float(alpha)))))
    return cases
