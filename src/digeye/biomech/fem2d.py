"""Minimal but fast 2-D plane-strain linear elasticity on Q4 quadrilaterals.

The volumetric part uses mean-dilatation (B-bar style) integration so that nearly
incompressible soft tissues (nu -> 0.5) do not lock.  Assembly is fully vectorised
over elements and the sparsity pattern is pre-computed once per mesh, so that
re-assembling for a new material field costs a few tens of milliseconds.

Units: length [mm], modulus [kPa] -> stress [kPa], force per unit thickness [kPa*mm].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

_GP = 0.5 ** 0.5 * np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def dnat(xi, eta):
    """Derivatives of the Q4 shape functions w.r.t. (xi, eta) -> (4, 2)."""
    return 0.25 * np.array([[eta - 1.0, xi - 1.0],
                            [1.0 - eta, -1.0 - xi],
                            [1.0 + eta, 1.0 + xi],
                            [-1.0 - eta, 1.0 - xi]])


def lame(E, nu):
    E = np.asarray(E, float)
    nu = np.asarray(nu, float)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def _mmT(a):
    return a[:, :, None] * a[:, None, :]


class Elasticity2D:
    """Pre-computes the geometry-dependent arrays of a Q4 mesh."""

    def __init__(self, nodes, elems):
        self.nodes = np.ascontiguousarray(nodes, dtype=float)
        self.elems = np.ascontiguousarray(elems, dtype=np.int64)
        self.N = len(self.nodes)
        self.M = len(self.elems)
        self.ndof = 2 * self.N
        X = self.nodes[self.elems]                       # (M,4,2)
        M = self.M
        A_dev = np.zeros((M, 8, 8))
        bv_bar = np.zeros((M, 8))
        det_gp = np.zeros((4, M))
        B_gp = np.zeros((4, M, 3, 8))
        for g, (xi, eta) in enumerate(_GP):
            dn = dnat(xi, eta)                             # (4,2)
            J = np.einsum('ia,mib->mab', dn, X)            # (M,2,2)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            if np.any(det <= 0):
                raise ValueError(f"{int((det <= 0).sum())} inverted/degenerate elements (detJ<=0)")
            inv = np.empty_like(J)
            inv[:, 0, 0] = J[:, 1, 1]
            inv[:, 1, 1] = J[:, 0, 0]
            inv[:, 0, 1] = -J[:, 0, 1]
            inv[:, 1, 0] = -J[:, 1, 0]
            inv /= det[:, None, None]
            dndx = np.einsum('mab,ib->mia', inv, dn)       # (M,4,2)
            B = np.zeros((M, 3, 8))
            B[:, 0, 0::2] = dndx[:, :, 0]
            B[:, 1, 1::2] = dndx[:, :, 1]
            B[:, 2, 0::2] = dndx[:, :, 1]
            B[:, 2, 1::2] = dndx[:, :, 0]
            det_gp[g] = det
            bv_bar += det[:, None] * (B[:, 0] + B[:, 1])
            A_dev += det[:, None, None] * (_mmT(B[:, 0]) + _mmT(B[:, 1]) + 0.5 * _mmT(B[:, 2]))
            B_gp[g] = B
        self.vol = det_gp.sum(axis=0)
        self.det_gp = det_gp
        self.centroids = X.mean(axis=1)
        bv_bar /= self.vol[:, None]
        self.A_dev = A_dev
        self.A_vol = bv_bar[:, :, None] * bv_bar[:, None, :] * self.vol[:, None, None]
        self.B_gp = B_gp
        self.ed = np.stack([2 * self.elems, 2 * self.elems + 1], axis=-1).reshape(M, 8)
        rows = np.repeat(self.ed[:, :, None], 8, axis=2).ravel()
        cols = np.repeat(self.ed[:, None, :], 8, axis=1).ravel()
        key = rows.astype(np.int64) * self.ndof + cols
        self.uk, self.inv = np.unique(key, return_inverse=True)
        self.ur = (self.uk // self.ndof).astype(np.int32)
        self.uc = (self.uk % self.ndof).astype(np.int32)

    # ------------------------------------------------------------------ assembly
    def assemble(self, lam, mu, extra=None):
        """Stiffness matrix for per-element Lame parameters (scalars or (M,) arrays)."""
        lam = np.broadcast_to(np.asarray(lam, float), (self.M,))
        mu = np.broadcast_to(np.asarray(mu, float), (self.M,))
        Ke = 2.0 * mu[:, None, None] * self.A_dev + lam[:, None, None] * self.A_vol
        data = np.bincount(self.inv, weights=Ke.ravel(), minlength=len(self.uk))
        K = sp.csr_matrix((data, (self.ur, self.uc)), shape=(self.ndof, self.ndof))
        if extra is not None:
            K = K + extra
        return K

    # ------------------------------------------------------------------ recovery
    def strains(self, u):
        """B-bar strains at the 4 Gauss points -> (4, M, 3) [exx, eyy, gxy]."""
        ue = u[self.ed]
        e = np.einsum('gmij,mj->gmi', self.B_gp, ue)
        tr = e[..., 0] + e[..., 1]
        tr_bar = (self.det_gp * tr).sum(axis=0) / self.vol
        d = (tr_bar - tr) / 3.0
        e[..., 0] += d
        e[..., 1] += d
        return e

    def stresses(self, u, lam, mu):
        """Cauchy stress at the 4 Gauss points -> (4, M, 3) [sxx, syy, sxy] (kPa)."""
        e = self.strains(u)
        tr = e[..., 0] + e[..., 1]
        mu = np.asarray(mu, float)
        lam = np.asarray(lam, float)
        sxx = 2.0 * mu * e[..., 0] + lam * tr
        syy = 2.0 * mu * e[..., 1] + lam * tr
        sxy = mu * e[..., 2]
        return np.stack([sxx, syy, sxy], axis=-1)


# ---------------------------------------------------------------------- loads
def pressure_load(nodes, surf_nodes, p):
    """Nodal forces (len(surf), 2) of a pressure p acting on a polyline (pushes
    along the outward normal on the left of the direction of travel... see note).

    The polyline is traversed in +x order; with y pointing down, the outward
    (upward) unit normal of a segment with tangent t=(tx,ty) is n=(ty,-tx)."""
    P = nodes[surf_nodes]
    seg = P[1:] - P[:-1]
    L = np.linalg.norm(seg, axis=1)
    t = seg / L[:, None]
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    f = -p * L[:, None] * n
    F = np.zeros((len(P), 2))
    F[:-1] += 0.5 * f
    F[1:] += 0.5 * f
    return F


def add_bars(K, F, nodes, n1, n2, EA, alpha=0.0):
    """2-D truss (membrane) elements between node pairs, with eigen-contraction alpha.

    EA: stiffness per unit out-of-plane thickness [kPa*mm].  A positive alpha makes
    the bar want to shorten by alpha*L, pulling its two end nodes together.
    Returns the updated (K, F) with the eigen-strain load added to F."""
    n1 = np.asarray(n1)
    n2 = np.asarray(n2)
    d = nodes[n2] - nodes[n1]
    L = np.linalg.norm(d, axis=1)
    c = d / L[:, None]
    cc = c[:, :, None] * c[:, None, :]                        # (B,2,2)
    B = len(n1)
    ke = np.zeros((B, 4, 4))
    ke[:, :2, :2] = cc
    ke[:, 2:, :2] = -cc
    ke[:, :2, 2:] = -cc
    ke[:, 2:, 2:] = cc
    ke *= (EA / L)[:, None, None]
    dofs = np.stack([2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1], axis=-1)   # (B,4)
    rows = np.repeat(dofs[:, :, None], 4, axis=2).ravel()
    cols = np.repeat(dofs[:, None, :], 4, axis=1).ravel()
    Kb = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=K.shape)
    K = K + Kb
    if np.any(alpha != 0):
        fe = (np.asarray(alpha) * np.asarray(EA))[:, None] * np.concatenate([c, -c], axis=1)
        F = F.copy()
        np.add.at(F, dofs.ravel(), fe.ravel())
    return K, F


def solve(K, F, fixed_dofs=None, fixed_vals=None):
    """Direct (SuperLU) solve with Dirichlet conditions applied by elimination.

    A dof listed twice (e.g. a corner node that belongs to both the lateral face and the
    bottom face) must contribute once to the condensed right-hand side: duplicate entries
    would double-count its prescribed value and act as a spurious load at that node
    (found 2026-12-28; this was the origin of the corner 'checkerboard' in the virtual sclera)."""
    n = K.shape[0]
    if fixed_dofs is None or len(fixed_dofs) == 0:
        return spla.spsolve(K.tocsc(), F)
    fixed_dofs = np.asarray(fixed_dofs, dtype=np.int64)
    fixed_vals = np.asarray(fixed_vals, float)
    uf, idx = np.unique(fixed_dofs, return_index=True)
    if len(uf) != len(fixed_dofs):
        vals = fixed_vals[idx]
        if not np.allclose(fixed_vals, vals[np.searchsorted(uf, fixed_dofs)]):
            raise ValueError("a prescribed dof has two different values")
        fixed_dofs, fixed_vals = uf, vals
    free = np.ones(n, bool)
    free[fixed_dofs] = False
    rf = np.where(free)[0]
    rhs = F[rf]
    if len(fixed_dofs):
        rhs = rhs - K[rf][:, fixed_dofs] @ fixed_vals
    u = np.zeros(n)
    u[fixed_dofs] = fixed_vals
    u[rf] = spla.spsolve(K[rf][:, rf].tocsc(), rhs)
    return u


def invariants(sxx, syy, sxy):
    """Max shear, von Mises (plane strain, szz = nu(sxx+syy)), mean principal etc."""
    tmax = np.sqrt(((sxx - syy) / 2.0) ** 2 + sxy ** 2)
    vm = np.sqrt(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * sxy ** 2)
    p1 = (sxx + syy) / 2.0 + tmax
    p2 = (sxx + syy) / 2.0 - tmax
    return tmax, vm, p1, p2
