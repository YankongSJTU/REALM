"""Boundary <-> label-map <-> heatmap conversions (protocol aware).

Row convention: a boundary stored at float row b lies *between* pixel rows b and b+1, i.e.
its continuous position is b + 0.5.  Pixels with row y >= b + 0.5 belong to the layer below.
"""
from __future__ import annotations

import numpy as np

IGNORE = 255


def labels_from_boundaries(b, H, proto, fluid=None, filled=None):
    """b: (B, W) float rows (NaN = undefined) -> label map (H, W) uint8.

    Columns with undefined boundaries get the label map built from `filled` (if given)
    and are marked IGNORE otherwise.  `fluid` (H, W) bool overrides with the fluid id."""
    b = np.asarray(b, dtype=np.float32)
    valid = np.isfinite(b).all(axis=0)
    bb = filled if filled is not None else np.nan_to_num(b, nan=0.0)
    yy = np.arange(H, dtype=np.float32)[:, None, None]
    lab = (bb[None, :, :] + 0.5 <= yy).sum(axis=1).astype(np.uint8)      # (H, W)
    if filled is not None:
        lab[:, ~valid] = IGNORE
    if fluid is not None:
        lab[fluid & (lab != IGNORE)] = proto.fluid_id
    return lab


def fill_nan(b):
    """(B, W): interpolate NaN along x, nearest-value extrapolate. Returns (filled, still_bad)."""
    b = np.array(b, dtype=np.float32)
    bad = ~np.isfinite(b)
    x = np.arange(b.shape[-1], dtype=np.float64)
    for k in range(b.shape[0]):
        ok = ~bad[k]
        if not ok.any():
            continue
        if bad[k].any():
            b[k, bad[k]] = np.interp(x[bad[k]], x[ok], b[k, ok].astype(np.float64)).astype(np.float32)
    return b, ~np.isfinite(b).any(axis=1)          # (B,) boundaries undefined in the whole slice


def fill_boundaries_safe(b):
    """Like fill_nan but guarantees a finite result: a boundary that is undefined in a
    whole slice is collapsed onto its nearest defined neighbour (zero thickness)."""
    b, bad = fill_nan(b)
    if bad.any():
        ok = ~bad
        idx = np.where(ok, np.arange(len(ok)), -1)
        last = np.maximum.accumulate(idx)
        for k in range(len(ok)):
            if not ok[k]:
                b[k] = b[last[k]] + 0.5 if last[k] >= 0 else b[np.argmax(ok)] - 0.5
    return b


def despike_boundaries(b, size=5):
    """Remove isolated A-scan spikes (median filter along x per boundary).  Keeps genuine
    foveal dips, which span many A-scans."""
    from scipy.ndimage import median_filter
    b = np.array(b, dtype=np.float32)
    if size <= 1:
        return b
    return median_filter(b, size=(1,) * (b.ndim - 1) + (size,), mode="nearest").astype(np.float32)


def boundary_heatmaps(b, H, sigma=1.0):
    """(B, W) float rows (NaN allowed) -> (B, H, W) float32 Gaussian ridges centred at b+0.5."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    bb = np.where(np.isfinite(b), b + 0.5, 1e6).astype(np.float32)
    z = (yy[None] - bb[:, None, :]) / sigma
    return np.exp(-0.5 * z * z).astype(np.float32)


def extract_boundaries(hm, win=2.0):
    """Soft-argmax of boundary heatmaps hm (B, H, W) -> (b (B, W) float rows, confidence (B, W))."""
    H = hm.shape[1]
    k = hm.argmax(axis=1)
    conf = np.take_along_axis(hm, k[:, None, :], axis=1)[:, 0, :]
    offs = np.arange(-int(np.ceil(win)), int(np.ceil(win)) + 1)
    yy = np.clip(k[:, None, :] + offs[None, :, None], 0, H - 1)
    w = np.take_along_axis(hm, yy, axis=1)
    w = w * (np.abs(offs)[None, :, None] <= win)
    pos = (w * yy).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-9)
    return (pos - 0.5).astype(np.float32), conf


def enforce_order(b):
    return np.maximum.accumulate(b, axis=0)


def boundary_errors(pred, ref, min_sep=None):
    """|pred - ref| per boundary where ref is finite -> list of B arrays (pixels)."""
    out = []
    for k in range(ref.shape[0]):
        m = np.isfinite(ref[k])
        out.append(np.abs(pred[k][m] - ref[k][m]))
    return out


def dice(a, b, n_classes, ignore=IGNORE, skip=()):
    """Per-class Dice between two (H, W) label maps. Returns array (n_classes,) with NaN where absent."""
    out = np.full(n_classes, np.nan)
    valid = (a != ignore) & (b != ignore)
    for c in range(n_classes):
        if c in skip:
            continue
        pa, pb = (a == c) & valid, (b == c) & valid
        s = pa.sum() + pb.sum()
        if s > 0:
            out[c] = 2.0 * (pa & pb).sum() / s
    return out
