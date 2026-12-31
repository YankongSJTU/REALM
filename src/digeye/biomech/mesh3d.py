"""Structured, layer-conforming hexahedral mesh of an OCT volume patch.

For every selected B-scan the same node rows follow that B-scan's layer boundaries, so the
volume is a logically regular grid (rows r, slices k, columns j) in which every element
belongs to one anatomical layer (or to fluid, or to the virtual choroid/sclera).
Units: mm; x lateral, y down (depth), z through the volume (B-scan direction).
"""
from __future__ import annotations

import numpy as np

from .mesh import enforce_monotonic


class LayeredVolume:
    def __init__(self, yb, proto, label_vol=None, *, j0, j1, x_step=2, k0, k1, k_step=1, n_sub=None,
                 choroid_um=200.0, sclera_um=1000.0, n_choroid=3, n_sclera=4, min_gap=0.25, min_thick_px=1.5):
        """yb: (S, B, W) boundary rows for all S B-scans (finite); label_vol: (S, H, W) or None."""
        nl, nb = proto.n_layers, proto.n_boundaries
        assert yb.shape[1] == nb
        assert np.isfinite(yb).all(), "3-D mesh needs boundaries on every selected B-scan"
        n_sub = list(n_sub or proto.n_sub)
        self.proto, self.n_layers = proto, nl
        self.ax = proto.px_axial_um / 1000.0
        self.lat = proto.px_lateral_um / 1000.0
        self.pit = proto.slice_pitch_um / 1000.0
        cols = np.arange(j0, j1 + 1, x_step)
        if cols[-1] != j1:
            cols = np.append(cols, j1)
        sl = np.arange(k0, k1 + 1, k_step)
        if sl[-1] != k1:
            sl = np.append(sl, k1)
        self.cols, self.slices = cols, sl
        nx, nz = len(cols) - 1, len(sl) - 1
        self.nx, self.nz = nx, nz

        t_ch, t_sc = choroid_um / proto.px_axial_um, sclera_um / proto.px_axial_um
        row_layer = []
        for i in range(nl):
            for m in range(1, n_sub[i] + 1):
                row_layer.append(i)
        row_layer += [proto.choroid_id] * n_choroid + [proto.sclera_id] * n_sclera
        R = len(row_layer)
        self.R, self.row_layer = R, np.asarray(row_layer)
        rows = np.empty((nz + 1, R + 1, nx + 1))
        ybc = np.stack([enforce_monotonic(yb[s][:, cols], min_gap) for s in sl])     # (nz+1, nb, nx+1)
        for q in range(nz + 1):
            rr = [ybc[q, 0]]
            for i in range(nl):
                for m in range(1, n_sub[i] + 1):
                    rr.append(ybc[q, i] + (ybc[q, i + 1] - ybc[q, i]) * m / n_sub[i])
            y_ch = ybc[q, nl] + t_ch
            for m in range(1, n_choroid + 1):
                rr.append(ybc[q, nl] + t_ch * m / n_choroid)
            for m in range(1, n_sclera + 1):
                rr.append(y_ch + t_sc * m / n_sclera)
            rows[q] = np.stack(rr) * self.ax                                 # mm
        self.Y0 = rows                                                        # (nz+1, R+1, nx+1)
        self.X = cols[None, None, :] * self.lat * np.ones_like(rows)
        self.Z = sl[:, None, None] * self.pit * np.ones_like(rows)
        npr = (nx + 1) * (nz + 1)
        self.npr = npr

        def n(r, k, j):
            return r * npr + k * (nx + 1) + j

        self.nodes = np.stack([self.X, self.Y0, self.Z], axis=-1).transpose(1, 0, 2, 3).reshape(-1, 3)   # (r, k, j)
        # element ordering: row (r) slowest, then slice (k), then column (j) -> index = (r*nz + k)*nx + j
        rr, kk, jj = np.meshgrid(np.arange(R), np.arange(nz), np.arange(nx), indexing="ij")   # (R, nz, nx)
        rr, kk, jj = rr.ravel(), kk.ravel(), jj.ravel()
        base = [n(rr, kk, jj), n(rr, kk, jj + 1), n(rr + 1, kk, jj + 1), n(rr + 1, kk, jj),
                n(rr, kk + 1, jj), n(rr, kk + 1, jj + 1), n(rr + 1, kk + 1, jj + 1), n(rr + 1, kk + 1, jj)]
        self.elems = np.stack(base, axis=1)
        self.elem_row, self.elem_col, self.elem_slice = rr, jj, kk
        self.elem_layer = self.row_layer[rr].copy()
        self.M = len(self.elems)
        # collapsed layers take the material of the nearest intact neighbour (same rule as 2-D)
        th = 0.5 * ((ybc[:-1, 1:nl + 1, :-1] - ybc[:-1, 0:nl, :-1]) + (ybc[:-1, 1:nl + 1, 1:] - ybc[:-1, 0:nl, 1:]))
        self.layer_thick_px, self.min_thick_px = th, min_thick_px           # (nz, nl, nx)
        deg = th < min_thick_px
        don = np.full((nz, nl, nx), -1, dtype=int)
        for i in range(nl):
            for k in (i - 1, i + 1, i - 2, i + 2):
                if 0 <= k < nl:
                    use = deg[:, i] & (don[:, i] < 0) & ~deg[:, k]
                    r_, c_ = np.where(use)
                    don[r_, i, c_] = k
        don = np.where(don < 0, np.broadcast_to(np.arange(nl)[None, :, None], don.shape), don)
        self.layer_degenerate, self.layer_donor = deg, don
        cum = np.concatenate([[0], np.cumsum(n_sub)]).astype(int)
        for i in range(nl):
            for r0 in range(cum[i], cum[i + 1]):
                for k0 in range(nz):
                    base = (r0 * nz + k0) * nx
                    self.elem_layer[base:base + nx] = np.where(deg[k0, i], don[k0, i], i)
        is_ret = self.row_layer < nl
        self.elem_degenerate = (deg[self.elem_slice, np.clip(self.row_layer[self.elem_row], 0, nl - 1), self.elem_col]
                                & is_ret[self.elem_row])

        # fluid override from the volumetric label map
        self.elem_is_fluid = np.zeros(self.M, bool)
        if label_vol is not None:
            cen = self.nodes[self.elems].mean(axis=1)
            ks = sl[self.elem_slice]
            ry = np.clip(np.rint(cen[:, 1] / self.ax).astype(int), 0, label_vol.shape[1] - 1)
            cx = np.clip(np.rint(cen[:, 0] / self.lat).astype(int), 0, label_vol.shape[2] - 1)
            v = label_vol[ks, ry, cx]
            self.elem_is_fluid = v.astype(bool) if label_vol.dtype == bool else (v == proto.fluid_id)
            self.elem_layer[self.elem_is_fluid] = proto.fluid_id
        # surfaces
        kj = np.meshgrid(np.arange(nz), np.arange(nx), indexing="ij")
        k0_, j0_ = kj[0].ravel(), kj[1].ravel()
        self.top_quads = np.stack([n(0, k0_, j0_), n(0, k0_, j0_ + 1), n(0, k0_ + 1, j0_ + 1), n(0, k0_ + 1, j0_)], axis=1)
        self.top_nodes = np.unique(self.top_quads)
        self.bottom_nodes = np.unique([n(R, k, j) for k in range(nz + 1) for j in range(nx + 1)])
        side = []
        for r in range(R + 1):
            for k in range(nz + 1):
                side += [n(r, k, 0), n(r, k, nx)]
            for j in range(nx + 1):
                side += [n(r, 0, j), n(r, nz, j)]
        self.side_nodes = np.unique(side)
        cum = np.concatenate([[0], np.cumsum(n_sub)]).astype(int)
        self.boundary_row = cum
        self.layer_rows = [(int(cum[i]), int(cum[i + 1])) for i in range(nl)]
        self.choroid_rows = (int(cum[nl]), int(cum[nl]) + n_choroid)
        self.sclera_rows = (int(cum[nl]) + n_choroid, R)
        self.x_center = 0.5 * (self.X[0, 0, 0] + self.X[0, 0, -1])
        self.z_center = 0.5 * (self.Z[0, 0, 0] + self.Z[-1, 0, 0])
        self.n_sub = n_sub

    # ------------------------------------------------------------------ helpers
    def to_grid(self, field, k):
        """Element-wise vector (M,) -> (R, nx) for element-slice index k."""
        g = np.asarray(field).reshape(self.R, self.nz, self.nx)
        return g[:, k, :]

    def enface(self, field, rows):
        """(M,) -> (nz, nx): mean over the given element-row range."""
        g = np.asarray(field).reshape(self.R, self.nz, self.nx)
        return g[rows[0]:rows[1]].mean(axis=0)

    def layer_thickness(self, layer, u=None):
        """(nz, nx): initial (or deformed) thickness of an anatomical layer per (k, j)."""
        r0, r1 = self.boundary_row[layer], self.boundary_row[layer + 1]
        t0 = self.Y0[:-1, r1, :-1] - self.Y0[:-1, r0, :-1]
        if u is None:
            return t0
        v = u.reshape(-1, 3)[:, 1].reshape(self.R + 1, self.nz + 1, self.nx + 1)
        return t0 + (v[r1, :-1, :-1] - v[r0, :-1, :-1])

    def window(self, xwin_mm, zwin_mm):
        x = self.X[0, 0, :-1]
        z = self.Z[:-1, 0, 0]
        j = np.where((x >= self.x_center - xwin_mm) & (x <= self.x_center + xwin_mm))[0]
        k = np.where((z >= self.z_center - zwin_mm) & (z <= self.z_center + zwin_mm))[0]
        return k, j
