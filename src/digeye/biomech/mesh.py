"""Body-fitted, layer-conforming structured quadrilateral meshes built from OCT boundaries.

The mesh is a logically regular grid: every column (A-scan) has the same number of node
rows, and the node rows follow the segmented layer boundaries, so every element belongs
to exactly one anatomical layer (or to an over-ridden material such as cystoid fluid).
Two virtual layers (choroid, sclera) are appended below the last boundary because they
carry the mechanical boundary conditions but are not resolved in standard OCT.

Units: node coordinates in mm; y points down (depth), x lateral.
"""
from __future__ import annotations

import numpy as np


def enforce_monotonic(yb, min_gap=0.25):
    """Make the boundary rows (B, W) strictly increasing downward with a minimum gap."""
    yb = np.array(yb, dtype=np.float64)
    assert np.isfinite(yb).all(), "boundaries must be finite (fill NaN first)"
    for _ in range(4):
        for k in range(1, yb.shape[0]):
            yb[k] = np.maximum(yb[k], yb[k - 1] + min_gap)
        for k in range(yb.shape[0] - 2, -1, -1):
            yb[k] = np.minimum(yb[k], yb[k + 1] - min_gap)
    return yb


def fill_boundaries(b):
    """Fill NaN entries of a (B, W) boundary array by linear interpolation along x,
    then nearest-value extrapolation from the closest valid column."""
    b = np.array(b, dtype=np.float32)
    bad = ~np.isfinite(b)
    if not bad.any():
        return b
    x = np.arange(b.shape[-1], dtype=np.float64)
    for k in range(b.shape[0]):
        ok = ~bad[k]
        if not ok.any():
            continue
        b[k, bad[k]] = np.interp(x[bad[k]], x[ok], b[k, ok].astype(np.float64)).astype(np.float32)
    return b


class LayeredMesh:
    def __init__(self, yb, proto, labelmap=None, *, n_sub=None, choroid_um=200.0, sclera_um=1000.0,
                 n_choroid=5, n_sclera=6, x_step=1, j0=0, j1=None, min_gap=0.25, min_thick_px=1.5):
        yb = np.asarray(yb, dtype=np.float64)
        nl, nb = proto.n_layers, proto.n_boundaries
        assert yb.shape[0] == nb, f"expected {nb} boundaries, got {yb.shape[0]}"
        self.proto = proto
        self.n_layers = nl
        W = yb.shape[1]
        j1 = W - 1 if j1 is None else j1
        n_sub = list(n_sub or proto.n_sub)
        assert len(n_sub) == nl
        self.ax = proto.px_axial_um / 1000.0          # mm per axial pixel
        self.lat = proto.px_lateral_um / 1000.0       # mm per lateral pixel
        self.fluid_id = proto.fluid_id

        cols = np.arange(j0, j1 + 1, x_step)
        if cols[-1] != j1:
            cols = np.append(cols, j1)
        self.cols = cols
        nx = len(cols) - 1
        self.nx = nx

        ybc = enforce_monotonic(yb[:, cols], min_gap)          # (nb, nx+1) in pixel rows
        t_ch = choroid_um / proto.px_axial_um
        t_sc = sclera_um / proto.px_axial_um
        y_ch = ybc[nl] + t_ch

        rows = [ybc[0]]
        row_layer = []
        for i in range(nl):
            for m in range(1, n_sub[i] + 1):
                rows.append(ybc[i] + (ybc[i + 1] - ybc[i]) * m / n_sub[i])
                row_layer.append(i)
        for m in range(1, n_choroid + 1):
            rows.append(ybc[nl] + t_ch * m / n_choroid)
            row_layer.append(proto.choroid_id)
        for m in range(1, n_sclera + 1):
            rows.append(y_ch + t_sc * m / n_sclera)
            row_layer.append(proto.sclera_id)

        self.R = len(row_layer)                               # number of element rows
        self.row_layer = np.asarray(row_layer)
        Y = np.stack(rows) * self.ax                          # (R+1, nx+1) mm
        X = cols[None, :] * self.lat * np.ones_like(Y)
        self.Y0, self.X = Y, X
        self.nodes = np.stack([X, Y], axis=-1).reshape(-1, 2)

        # element connectivity in natural-coordinate order (-1,-1),(1,-1),(1,1),(-1,1)
        jj = np.arange(nx)
        n0 = np.arange(self.R)[:, None] * (nx + 1) + jj[None, :]
        self.elems = np.stack([n0, n0 + 1, n0 + 1 + (nx + 1), n0 + (nx + 1)], axis=-1).reshape(-1, 4)
        self.elem_layer = np.repeat(self.row_layer, nx)
        self.elem_row = np.repeat(np.arange(self.R), nx)
        self.elem_col = np.tile(np.arange(nx), self.R)
        self.M = len(self.elems)

        # a layer that has locally collapsed (thinner than min_thick_px) is no longer a distinct
        # mechanical layer: its elements take the material of the nearest intact neighbour
        cum = np.concatenate([[0], np.cumsum(n_sub)]).astype(int)
        th = 0.5 * ((ybc[1:nl + 1, :-1] - ybc[0:nl, :-1]) + (ybc[1:nl + 1, 1:] - ybc[0:nl, 1:]))   # (nl, nx)
        self.layer_thick_px, self.min_thick_px = th, min_thick_px
        deg = th < min_thick_px
        don = np.full((nl, nx), -1, dtype=int)
        for i in range(nl):
            for k in (i - 1, i + 1, i - 2, i + 2):
                if 0 <= k < nl:
                    use = deg[i] & (don[i] < 0) & ~deg[k]
                    don[i, use] = k
        don = np.where(don < 0, np.arange(nl)[:, None], don)
        self.layer_degenerate, self.layer_donor = deg, don
        self.elem_layer = self.elem_layer.copy()
        for i in range(nl):
            for rr in range(cum[i], cum[i + 1]):
                self.elem_layer[rr * nx:(rr + 1) * nx] = np.where(deg[i], don[i], i)
        is_ret = self.row_layer < nl
        self.elem_degenerate = (deg[np.clip(self.row_layer, 0, nl - 1)] & is_ret[:, None]).ravel()

        # fluid override from the label map
        self.elem_is_fluid = np.zeros(self.M, bool)
        if labelmap is not None:
            cen = self.nodes[self.elems].mean(axis=1)
            rr = np.clip(np.rint(cen[:, 1] / self.ax).astype(int), 0, labelmap.shape[0] - 1)
            cc = np.clip(np.rint(cen[:, 0] / self.lat).astype(int), 0, labelmap.shape[1] - 1)
            self.elem_is_fluid = labelmap[rr, cc] == proto.fluid_id
            self.elem_layer = self.elem_layer.copy()
            self.elem_layer[self.elem_is_fluid] = proto.fluid_id

        npr = nx + 1
        self.top_nodes = np.arange(npr)                               # ILM
        self.bottom_nodes = np.arange(self.R * npr, (self.R + 1) * npr)
        self.left_nodes = np.arange(0, (self.R + 1) * npr, npr)
        self.right_nodes = self.left_nodes + nx
        cum = np.concatenate([[0], np.cumsum(n_sub)]).astype(int)
        self.boundary_row = cum                                      # node row of every boundary
        self.n_sub = n_sub
        self.layer_rows = [(int(cum[i]), int(cum[i + 1])) for i in range(nl)]
        self.choroid_rows = (int(cum[nl]), int(cum[nl]) + n_choroid)
        self.sclera_rows = (int(cum[nl]) + n_choroid, self.R)
        self.x_center = 0.5 * (X[0, 0] + X[0, -1])
        self.width = float(X[0, -1] - X[0, 0])

    # ------------------------------------------------------------------ helpers
    def to_grid(self, field):
        """Element-wise vector (M,) -> (R, nx) image aligned with the mesh."""
        return np.asarray(field).reshape(self.R, self.nx)

    def _thickness(self, r0, r1, u):
        npr = self.nx + 1
        t0 = self.Y0[r1] - self.Y0[r0]
        if u is None:
            return t0
        v = u.reshape(-1, 2)[:, 1]
        return t0 + v[r1 * npr:(r1 + 1) * npr] - v[r0 * npr:(r0 + 1) * npr]

    def layer_thickness(self, layer, u=None):
        """Initial (and deformed if u is given) thickness of an anatomical layer per column [mm]."""
        return self._thickness(self.boundary_row[layer], self.boundary_row[layer + 1], u)

    def virtual_thickness(self, rows, u=None):
        """Thickness of a virtual layer given as element-row range (a, b) [mm]."""
        return self._thickness(rows[0], rows[1], u)

    def retina_thickness(self, u=None):
        return self._thickness(self.boundary_row[0], self.boundary_row[self.n_layers], u)

    def interface_shear(self, boundary, sxy_gp):
        """|tau_xy| (kPa) along a boundary, per column, on the element row just above and
        just below it -> (above, below); either may be None."""
        sxy = np.abs(sxy_gp).mean(axis=0)
        r = self.boundary_row[boundary]
        g = self.to_grid(sxy)
        above = g[r - 1] if r >= 1 else None
        below = g[r] if r < self.R else None
        return above, below

    # ------------------------------------------------------------------ analysis
    def window_cols(self, xwin_mm):
        x = self.X[0]
        xc = self.x_center
        return np.where((x >= xc - xwin_mm) & (x <= xc + xwin_mm))[0]

    def rows_of(self, keys):
        """Element-row ranges for a list of layer keys."""
        return [self.layer_rows[self.proto.layers.index(k)] for k in keys]
