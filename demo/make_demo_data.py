"""Synthetic macular B-scan for the REALM demo (no patient data).

A healthy-macula-like layered retina in the Duke 8-boundary convention (496 x 768 px, 3.87 um axial / 11.3 um lateral
pixel size) with a foveal pit and two cystoid spaces, rendered with layer-specific speckle.  Stored next to the
'manual' boundaries and fluid mask is a simulated network output: boundaries perturbed by about 1.5 px of smooth,
spatially correlated error (less at the ILM) and a fluid mask slightly over- and under-segmented on its two sides.

Output: demo/data/demo_bscan.npz
Usage: python demo/make_demo_data.py [--out demo/data/demo_bscan.npz] [--force]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import DUKE8  # noqa: E402
from digeye.seg.boundaries import labels_from_boundaries  # noqa: E402

H, W = 496, 768                                      # Duke DME release grid (61 x 496 x 768)
XC, SIG = 384.0, 48.0                       # fovea centre (column) and pit width
INTENSITY = {"vitreous": 0.07, "RNFL": 0.74, "GCC": 0.46, "INL": 0.37, "OPL": 0.24, "ONL_ISM": 0.47, "ISE": 0.72,
             "OS_RPE": 0.34, "rpe_band": 0.88, "fluid": 0.10, "choroid": 0.50, "sclera": 0.22}


def boundaries(seed=0):
    """Eight boundary curves (8, W), image rows (0 = vitreous side)."""
    x = np.arange(W, dtype=np.float64)
    pit = np.exp(-0.5 * ((x - XC) / SIG) ** 2)                       # 1 at the fovea
    cx = np.exp(-0.5 * ((x - (XC - 112)) / 42.0) ** 2)                # cyst region ~1.3 mm from the fovea
    b0 = 118.0 + 26.0 * pit                                          # ILM dips towards the RPE at the fovea
    th = {"RNFL": (7.0 + 2.0 * np.exp(-((x - XC) / 170.0) ** 2)) * (1 - 0.95 * pit),
          "GCC": (13.0 + 3.0 * cx) * (1 - 0.97 * pit),
          "INL": (11.0 + 7.0 * cx) * (1 - 0.97 * pit),
          "OPL": (7.0 + 3.0 * cx) * (1 - 0.95 * pit),
          "ONL_ISM": 15.0 + 9.0 * pit,
          "ISE": 4.0,
          "OS_RPE": 7.0}
    b = [b0]
    for k in DUKE8.layers:
        b.append(b[-1] + th[k])
    return np.stack(b).astype(np.float32)


def fluid_mask(b):
    """Two cystoid spaces inside the inner nuclear / plexiform layers of the cyst region."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    f = np.zeros((H, W), bool)
    for xc, rx in ((272.0, 30.0), (268.0, 11.0)):
        xci = int(xc)
        top, bot = b[2, xci], b[4, xci]                               # GCL-IPL/INL .. OPL/ONL
        yc, ry = 0.5 * (top + bot), 0.46 * (bot - top)
        f |= ((xx - xc) / rx) ** 2 + ((yy - yc) / ry) ** 2 <= 1.0
    return f


def render(b, fluid, seed=1):
    """OCT-like speckle image: per-region reflectivity x Rayleigh speckle, axial attenuation, lateral blur."""
    rng = np.random.default_rng(seed)
    lab = labels_from_boundaries(b, H, DUKE8, fluid=fluid)
    img = np.zeros((H, W), np.float64)
    ids = list(DUKE8.layers)
    for i, k in enumerate(ids):
        img[lab == i] = INTENSITY[k]
    rows0 = np.arange(H)[:, None]
    img[rows0 < b[0][None, :]] = INTENSITY["vitreous"]             # above the ILM
    img[lab == DUKE8.fluid_id] = INTENSITY["fluid"]
    img[lab == DUKE8.rbr_id] = INTENSITY["choroid"]                   # below RPE/BM: choroid, then sclera
    rows = np.arange(H)[:, None]
    img[rows > b[-1][None, :] + 52] = INTENSITY["sclera"]
    band = (rows > b[-1][None, :] - 2.5) & (rows <= b[-1][None, :])
    img[band] = INTENSITY["rpe_band"]
    # large choroidal vessels: dark blobs
    for cx0, r in ((150, 14), (330, 18), (520, 12), (650, 16)):
        yc = b[-1, cx0] + 30
        img[((np.arange(H)[:, None] - yc) ** 2 + (np.arange(W)[None, :] - cx0) ** 2) < r ** 2] = 0.12
    speckle = np.sqrt(-2.0 * np.log(rng.random((H, W)) + 1e-12))       # Rayleigh speckle
    speckle = gaussian_filter(speckle, (0.8, 1.6))
    speckle /= speckle.mean()
    img = img * speckle * np.exp(-rows / 420.0)
    img = gaussian_filter(img, (0.6, 0.9))
    img += rng.normal(0, 0.012, img.shape)
    return np.clip(img / np.percentile(img[lab < DUKE8.rbr_id], 99.5), 0, 1).astype(np.float32), lab


def simulate_prediction(b, fluid, seed=2):
    """Boundary error ~ N(0, 1.5 px) smooth along x (0.8 px at the ILM, larger at the outer lines), ordering kept;
    fluid dilated by 1 px on the left half and eroded by 1 px on the right half."""
    rng = np.random.default_rng(seed)
    scale = np.array([1.2, 1.9, 2.1, 2.2, 2.1, 1.8, 1.6, 1.5])[:, None]      # SD in px -> mean |error| about 1.5 px
    n = gaussian_filter1d(rng.normal(0, 1, b.shape), 5.0, axis=1)
    n /= n.std(axis=1, keepdims=True)                                 # unit SD per boundary after the smoothing
    bp = b + n * scale
    for k in range(1, len(bp)):
        bp[k] = np.maximum(bp[k], bp[k - 1] + 0.75)
    fp = fluid.copy()
    fp[:, :W // 2] = binary_dilation(fluid[:, :W // 2], iterations=1)
    fp[:, W // 2:] = binary_erosion(fluid[:, W // 2:], iterations=1)
    return bp.astype(np.float32), fp


def build(out, force=False):
    out = Path(out)
    if out.exists() and not force:
        print(f"{out} exists (use --force to regenerate)")
        return out
    b = boundaries()
    f = fluid_mask(b)
    img, lab = render(b, f)
    bp, fp = simulate_prediction(b, f)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, image=img, boundaries=b, fluid=f, pred_boundaries=bp, pred_fluid=fp,
                        xwin=np.array([64, 704]), px_axial_um=DUKE8.px_axial_um, px_lateral_um=DUKE8.px_lateral_um,
                        protocol=DUKE8.name, layers=np.array(DUKE8.layers), boundaries_names=np.array(DUKE8.boundaries))
    err = np.abs(bp - b)
    print(f"written {out}: image {img.shape}, {len(b)} boundaries, fluid {100 * f.mean():.1f} % of the field, "
          f"simulated boundary error mean {err.mean():.2f} px (ILM {err[0].mean():.2f}), fluid Dice "
          f"{2 * (f & fp).sum() / (f.sum() + fp.sum()):.2f}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo" / "data" / "demo_bscan.npz"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.out, a.force)
