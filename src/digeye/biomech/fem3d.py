"""3-D linear elasticity on hexahedra (B-bar volumetric part), structured layered meshes.

Same modelling assumptions as the 2-D plane-strain model (fem2d.py), but the patch is a
volume built from the segmented boundaries of many B-scans:
  * IOP pressure on the ILM surface, far-field in-plane scleral strain on the four lateral
    faces and on the outer sclera, outer sclera normal displacement blocked,
  * optional contracting membrane (ERM / attached hyaloid) as a network of truss bars on the
    ILM nodes inside a disc,
  * layer-specific E, nu per element; cystoid fluid overridden from the label map.
Units: mm, kPa.  Solved with algebraic multigrid (pyamg) preconditioned CG.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

NAT = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)   # natural coords of the 8 nodes
GP = NAT / np.sqrt(3.0)                                              # 2x2x2 Gauss points


def dnat3(xi, eta, zeta):
    """Derivatives of the trilinear shape functions w.r.t. (xi, eta, zeta) -> (8, 3)."""
    d = np.zeros((8, 3))
    for i, (a, b, c) in enumerate(NAT):
        d[i] = 0.125 * np.array([a * (1 + b * eta) * (1 + c * zeta),
                                 b * (1 + a * xi) * (1 + c * zeta),
                                 c * (1 + a * xi) * (1 + b * eta)])
    return d


def D3(lam, mu):
    """(M, 6, 6) elasticity matrices for [xx, yy, zz, xy, yz, zx] engineering strains."""
    M = np.shape(lam)[0] if np.ndim(lam) else 1
    lam = np.broadcast_to(np.asarray(lam, float), (M,))
    mu = np.broadcast_to(np.asarray(mu, float), (M,))
    D = np.zeros((M, 6, 6))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        D[:, a, b] = D[:, b, a] = lam
    for a in range(3):
        D[:, a, a] = lam + 2 * mu
    for a in range(3, 6):
        D[:, a, a] = mu
    return D


class Elasticity3D:
    def __init__(self, nodes, elems):
        self.nodes = np.ascontiguousarray(nodes, float)
        self.elems = np.ascontiguousarray(elems, np.int64)
        self.N, self.M = len(self.nodes), len(self.elems)
        self.ndof = 3 * self.N
        X = self.nodes[self.elems]                                   # (M,8,3)
        M = self.M
        A_dev = np.zeros((M, 24, 24))
        bv = np.zeros((M, 24))
        det_gp = np.zeros((8, M))
        vol = np.zeros(M)
        for g, (xi, eta, zeta) in enumerate(GP):
            dn = dnat3(xi, eta, zeta)                                 # (8,3)
            J = np.einsum('ia,mib->mab', dn, X)                       # (M,3,3)
            det = np.linalg.det(J)
            if np.any(det <= 0):
                raise ValueError(f"{int((det <= 0).sum())} inverted hexahedra")
            inv = np.linalg.inv(J)
            dndx = np.einsum('mab,ib->mia', inv, dn)                  # (M,8,3)
            B = np.zeros((M, 6, 24))
            B[:, 0, 0::3] = dndx[:, :, 0]
            B[:, 1, 1::3] = dndx[:, :, 1]
            B[:, 2, 2::3] = dndx[:, :, 2]
            B[:, 3, 0::3] = dndx[:, :, 1]
            B[:, 3, 1::3] = dndx[:, :, 0]
            B[:, 4, 1::3] = dndx[:, :, 2]
            B[:, 4, 2::3] = dndx[:, :, 1]
            B[:, 5, 0::3] = dndx[:, :, 2]
            B[:, 5, 2::3] = dndx[:, :, 0]
            det_gp[g] = det
            vol += det
            bv += det[:, None] * (B[:, 0] + B[:, 1] + B[:, 2])
            acc = np.zeros((M, 24, 24))
            for a, w in ((0, 1.0), (1, 1.0), (2, 1.0), (3, 0.5), (4, 0.5), (5, 0.5)):
                acc += w * (B[:, a][:, :, None] * B[:, a][:, None, :])
            A_dev += det[:, None, None] * acc
        self.det_gp, self.vol = det_gp, vol
        bv /= vol[:, None]
        self.A_dev = A_dev
        self.A_vol = bv[:, :, None] * bv[:, None, :] * vol[:, None, None]
        self.centroids = X.mean(axis=1)
        ed = (3 * self.elems[:, :, None] + np.arange(3)[None, None, :]).reshape(M, 24)
        self.ed = ed
        rows = np.repeat(ed[:, :, None], 24, axis=2).ravel()
        cols = np.repeat(ed[:, None, :], 24, axis=1).ravel()
        key = rows.astype(np.int64) * self.ndof + cols
        self.uk, self.inv = np.unique(key, return_inverse=True)
        self.ur = (self.uk // self.ndof).astype(np.int64)
        self.uc = (self.uk % self.ndof).astype(np.int64)

    def assemble(self, lam, mu):
        lam = np.broadcast_to(np.asarray(lam, float), (self.M,))
        mu = np.broadcast_to(np.asarray(mu, float), (self.M,))
        Ke = 2.0 * mu[:, None, None] * self.A_dev + lam[:, None, None] * self.A_vol
        data = np.bincount(self.inv, weights=Ke.ravel(), minlength=len(self.uk))
        return sp.csr_matrix((data, (self.ur, self.uc)), shape=(self.ndof, self.ndof))

    def _bmat_center(self):
        dn = dnat3(0.0, 0.0, 0.0)
        X = self.nodes[self.elems]
        J = np.einsum('ia,mib->mab', dn, X)
        inv = np.linalg.inv(J)
        dndx = np.einsum('mab,ib->mia', inv, dn)
        B = np.zeros((self.M, 6, 24))
        B[:, 0, 0::3] = dndx[:, :, 0]
        B[:, 1, 1::3] = dndx[:, :, 1]
        B[:, 2, 2::3] = dndx[:, :, 2]
        B[:, 3, 0::3] = dndx[:, :, 1]
        B[:, 3, 1::3] = dndx[:, :, 0]
        B[:, 4, 1::3] = dndx[:, :, 2]
        B[:, 4, 2::3] = dndx[:, :, 1]
        B[:, 5, 0::3] = dndx[:, :, 2]
        B[:, 5, 2::3] = dndx[:, :, 0]
        return B

    def stresses(self, u, lam, mu):
        """Element-centre strains / stresses (B-bar: dilatation replaced by its element mean
        computed from the 8 Gauss points) -> eps (M,6) engineering, sig (M,6) (kPa)."""
        B = self._bmat_center()
        e = np.einsum('mij,mj->mi', B, u[self.ed])                   # (M,6)
        Bg = self._bmat_gp()
        eg = np.einsum('gmij,mj->gmi', Bg, u[self.ed])
        tr_gp = eg[..., 0] + eg[..., 1] + eg[..., 2]
        tr_bar = (self.det_gp * tr_gp).sum(axis=0) / self.vol
        tr = e[:, 0] + e[:, 1] + e[:, 2]
        d = (tr_bar - tr) / 3.0
        e[:, 0] += d
        e[:, 1] += d
        e[:, 2] += d
        lam = np.asarray(lam, float)
        mu = np.asarray(mu, float)
        s = np.empty_like(e)
        s[:, 0] = 2 * mu * e[:, 0] + lam * tr_bar
        s[:, 1] = 2 * mu * e[:, 1] + lam * tr_bar
        s[:, 2] = 2 * mu * e[:, 2] + lam * tr_bar
        s[:, 3] = mu * e[:, 3]
        s[:, 4] = mu * e[:, 4]
        s[:, 5] = mu * e[:, 5]
        return e, s

    def _bmat_gp(self):
        out = np.zeros((8, self.M, 6, 24))
        for g, (xi, eta, zeta) in enumerate(GP):
            dn = dnat3(xi, eta, zeta)
            X = self.nodes[self.elems]
            J = np.einsum('ia,mib->mab', dn, X)
            inv = np.linalg.inv(J)
            dndx = np.einsum('mab,ib->mia', inv, dn)
            B = out[g]
            B[:, 0, 0::3] = dndx[:, :, 0]
            B[:, 1, 1::3] = dndx[:, :, 1]
            B[:, 2, 2::3] = dndx[:, :, 2]
            B[:, 3, 0::3] = dndx[:, :, 1]
            B[:, 3, 1::3] = dndx[:, :, 0]
            B[:, 4, 1::3] = dndx[:, :, 2]
            B[:, 4, 2::3] = dndx[:, :, 1]
            B[:, 5, 0::3] = dndx[:, :, 2]
            B[:, 5, 2::3] = dndx[:, :, 0]
        return out


# ---------------------------------------------------------------------- surface loads
def pressure_load_3d(nodes, quads, p):
    """Nodal forces of a pressure p acting on quad faces `quads` (F,4) (counter-clockwise seen
    from the outside, i.e. outward normal = (b-a)x(d-a) direction).  Returns (N, 3)."""
    a, b, c, d = (nodes[quads[:, i]] for i in range(4))
    n1 = np.cross(b - a, c - a)
    n2 = np.cross(c - a, d - a)
    A = 0.5 * (np.linalg.norm(n1, axis=1) + np.linalg.norm(n2, axis=1))
    nhat = n1 + n2
    nhat /= np.linalg.norm(nhat, axis=1)[:, None]
    f = -p * A[:, None] * nhat * 0.25                                 # per node
    F = np.zeros((len(nodes), 3))
    for i in range(4):
        np.add.at(F, quads[:, i], f)
    return F


def truss3d(K, F, nodes, n1, n2, EA, alpha=0.0):
    """3-D truss elements with optional eigen-contraction (adds to K, returns new (K, F))."""
    d = nodes[n2] - nodes[n1]
    L = np.linalg.norm(d, axis=1)
    c = d / L[:, None]
    B = len(n1)
    ke = np.zeros((B, 6, 6))
    cc = c[:, :, None] * c[:, None, :]
    ke[:, :3, :3] = cc
    ke[:, 3:, :3] = -cc
    ke[:, :3, 3:] = -cc
    ke[:, 3:, 3:] = cc
    ke *= (EA / L)[:, None, None]
    dofs = np.concatenate([3 * n1[:, None] + np.arange(3), 3 * n2[:, None] + np.arange(3)], axis=1)   # (B,6)
    rows = np.repeat(dofs[:, :, None], 6, axis=2).ravel()
    cols = np.repeat(dofs[:, None, :], 6, axis=1).ravel()
    K = K + sp.csr_matrix((ke.ravel(), (rows, cols)), shape=K.shape)
    if np.any(alpha != 0):
        fe = (np.asarray(alpha) * np.asarray(EA))[:, None] * np.concatenate([c, -c], axis=1)
        F = F.copy()
        np.add.at(F.ravel(), dofs.ravel(), fe.ravel())
    return K, F


def apply_dirichlet(K, F, fixed_dofs, fixed_vals):
    """Eliminate prescribed dofs.  Dofs listed twice (the bottom perimeter belongs to both the lateral
    faces and the bottom face) are condensed once: duplicates double-count the prescribed value and act
    as a spurious load along that perimeter (found 2026-12-28, same bug as in fem2d.solve)."""
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_vals = np.asarray(fixed_vals, float)
    uf, idx = np.unique(fixed_dofs, return_index=True)
    if len(uf) != len(fixed_dofs):
        vals = fixed_vals[idx]
        if not np.allclose(fixed_vals, vals[np.searchsorted(uf, fixed_dofs)]):
            raise ValueError("a prescribed dof has two different values")
        fixed_dofs, fixed_vals = uf, vals
    n = K.shape[0]
    free = np.ones(n, bool)
    free[fixed_dofs] = False
    rf = np.where(free)[0]
    rhs = F[rf] - (K[rf][:, fixed_dofs] @ fixed_vals if len(fixed_dofs) else 0.0)
    return K[rf][:, rf].tocsr(), rhs, rf, fixed_dofs, fixed_vals


def rigid_body_modes(X):
    """(N, 3) nodal coordinates -> (3N, 6) rigid-body modes (3 translations, 3 rotations),
    ordered like the DOF vector (x, y, z per node)."""
    X = np.asarray(X, float)
    r = X - X.mean(axis=0)
    modes = np.zeros((3 * len(X), 6))
    eye = np.eye(3)
    for a in range(3):
        modes[a::3, a] = 1.0
        d = np.cross(eye[a], r)                                      # rotation about axis a
        for b in range(3):
            modes[b::3, 3 + a] = d[:, b]
    return modes


def solve_amg(Kff, rhs, nodes, rf, tol=1e-6, maxiter=2000, verbose=False):
    """CG preconditioned with smoothed-aggregation AMG (rigid-body near-nullspace).
    `rf` = indices of the free DOFs in the full system, `nodes` = (N, 3) coordinates."""
    import pyamg
    Bnull = rigid_body_modes(nodes)[rf]
    ml = pyamg.smoothed_aggregation_solver(Kff, B=Bnull, symmetry="symmetric", max_coarse=300)
    Prec = ml.aspreconditioner(cycle="V")
    res = []
    it = [0]

    def cb(xn):
        it[0] += 1
        res.append(np.linalg.norm(Kff @ xn - rhs) / np.linalg.norm(rhs))
    x, info = spla.cg(Kff, rhs, M=Prec, rtol=tol, maxiter=maxiter, callback=cb)
    if verbose:
        print(f"    AMG-CG: info={info} iters={it[0]} rel.res={res[-1] if res else float('nan'):.2e}")
    return x, info, it[0], (res[-1] if res else float("nan"))
