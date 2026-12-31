"""2-D plane-strain compressible neo-Hookean hyperelasticity on Q4 quadrilaterals.

Strain-energy density (3-D plane strain, F_33 = 1):
    W(F) = (mu / 2) * (I1 - 3 - 2 * ln J) + (lam / 2) * (ln J)^2
where I1 = tr(F^T F) = F_11^2 + F_12^2 + F_21^2 + F_22^2 + 1 and J = det(F_2x2).

In the small-strain limit (F -> I + grad(u)), this reduces identically to the linear
elastic Lame model in ``fem2d.py``.  Volumetric locking for nearly incompressible soft
tissues (nu -> 0.5) is avoided by selective reduced integration (SRI): the mu term is
integrated with 2x2 Gauss quadrature and the lam*(ln J)^2 term with 1x1 centre quadrature.

Units: length [mm], modulus [kPa] -> stress [kPa], force per unit thickness [kPa*mm].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .fem2d import _GP, dnat, lame, pressure_load

_GP1 = np.array([[0.0, 0.0]])


def _precompute_gp(nodes, elems, gp_coords, weights):
    """Pre-compute reference shape-function gradients dN/dX and integration weights."""
    X = nodes[elems]                                     # (M, 4, 2)
    G = len(gp_coords)
    M = len(elems)
    dNdX = np.zeros((G, M, 4, 2))
    wJ0 = np.zeros((G, M))
    for g, ((xi, eta), w) in enumerate(zip(gp_coords, weights)):
        dn = dnat(xi, eta)                               # (4, 2)
        J0 = np.einsum("ia,mib->mab", dn, X)             # (M, 2, 2): J0_ab = dX_b / dxi_a
        det0 = J0[:, 0, 0] * J0[:, 1, 1] - J0[:, 0, 1] * J0[:, 1, 0]
        if np.any(det0 <= 0):
            raise ValueError(f"{int((det0 <= 0).sum())} inverted/degenerate elements (detJ0<=0)")
        inv = np.empty_like(J0)
        inv[:, 0, 0] = J0[:, 1, 1]
        inv[:, 1, 1] = J0[:, 0, 0]
        inv[:, 0, 1] = -J0[:, 0, 1]
        inv[:, 1, 0] = -J0[:, 1, 0]
        inv /= det0[:, None, None]
        # dN_i / dX_a = sum_b inv_ab * dN_i / dxi_b
        dNdX[g] = np.einsum("mab,ib->mia", inv, dn)
        wJ0[g] = w * det0
    return dNdX, wJ0


def _inv2x2(F):
    """Inverse and determinant of a batch of 2x2 matrices F (..., 2, 2)."""
    J = F[..., 0, 0] * F[..., 1, 1] - F[..., 0, 1] * F[..., 1, 0]
    Finv = np.empty_like(F)
    Finv[..., 0, 0] = F[..., 1, 1]
    Finv[..., 1, 1] = F[..., 0, 0]
    Finv[..., 0, 1] = -F[..., 0, 1]
    Finv[..., 1, 0] = -F[..., 1, 0]
    Finv /= J[..., None, None]
    return Finv, J


class NeoHookean2D:
    """Vectorised Total-Lagrangian Q4 neo-Hookean solver with SRI."""

    def __init__(self, nodes, elems):
        self.nodes = np.ascontiguousarray(nodes, dtype=float)
        self.elems = np.ascontiguousarray(elems, dtype=np.int64)
        self.N = len(self.nodes)
        self.M = len(self.elems)
        self.ndof = 2 * self.N

        self.dNdX4, self.wJ0_4 = _precompute_gp(self.nodes, self.elems, _GP, [1.0, 1.0, 1.0, 1.0])
        self.dNdX1, self.wJ0_1 = _precompute_gp(self.nodes, self.elems, _GP1, [4.0])
        self.vol = self.wJ0_4.sum(axis=0)

        self.ed = np.stack([2 * self.elems, 2 * self.elems + 1], axis=-1).reshape(self.M, 8)
        rows = np.repeat(self.ed[:, :, None], 8, axis=2).ravel()
        cols = np.repeat(self.ed[:, None, :], 8, axis=1).ravel()
        key = rows.astype(np.int64) * self.ndof + cols
        self.uk, self.inv = np.unique(key, return_inverse=True)
        self.ur = (self.uk // self.ndof).astype(np.int32)
        self.uc = (self.uk % self.ndof).astype(np.int32)

    def _def_grad(self, u, dNdX):
        """Deformation gradient F_{iA} = delta_{iA} + sum_a u_{ai} dN_a/dX_A -> (G, M, 2, 2)."""
        ue = u[self.ed].reshape(self.M, 4, 2)            # (M, 4, 2)
        F = np.einsum("mai,gmaA->gmiA", ue, dNdX)
        F[..., 0, 0] += 1.0
        F[..., 1, 1] += 1.0
        return F

    def _assemble_part(self, u, dNdX, wJ0, coeff, mode):
        """Internal force (ndof,) and tangent stiffness Ke (M, 8, 8) for dev or vol part."""
        F = self._def_grad(u, dNdX)                      # (G, M, 2, 2)
        Finv, J = _inv2x2(F)
        if np.any(J <= 1e-6):
            return None, None, float(J.min())
        FinvT = np.swapaxes(Finv, -1, -2)                # (G, M, 2, 2): (F^{-T})_{iA} = (F^{-1})_{Ai}
        c = coeff[None, :, None, None]                   # (1, M, 1, 1)

        if mode == "dev":
            # W_dev = (mu/2) * (I1 - 3 - 2 ln J)
            # P = mu * (F - F^{-T})
            # dP_{iA}/dF_{jB} = mu * (delta_{ij} delta_{AB} + F^{-T}_{iB} F^{-T}_{jA})
            P = c * (F - FinvT)
            # Element internal force: f_{ai} = sum_g wJ0 * P_{iA} * dN_a/dX_A
            fe = np.einsum("gm,gmiA,gmaA->mai", wJ0, P, dNdX)
            # Material + geometric tangent in Total Lagrangian form:
            # K_{ai,bj} = sum_g wJ0 * dN_a/dX_A * A_{iAjB} * dN_b/dX_B
            # Term 1: mu * delta_{ij} * (dN_a/dX_A * dN_b/dX_A)
            # Term 2: mu * (dN_a/dX_A * F^{-T}_{jA}) * (dN_b/dX_B * F^{-T}_{iB})
            # Let g_{amj} = dN_a/dX_A * F^{-T}_{jA}  (spatial gradient dN_a/dx_j)
            w_mu = wJ0 * coeff[None, :]                  # (G, M)
            dNdX_dot = np.einsum("gm,gmaA,gmbA->mab", w_mu, dNdX, dNdX)   # (M, 4, 4)
            grad_x = np.einsum("gmaA,gmjA->gmaj", dNdX, FinvT)            # (G, M, 4, 2)
            Ke = np.zeros((self.M, 4, 2, 4, 2))
            Ke[:, :, 0, :, 0] += dNdX_dot
            Ke[:, :, 1, :, 1] += dNdX_dot
            Ke += np.einsum("gm,gmaj,gmbi->maibj", w_mu, grad_x, grad_x)
        else:
            # W_vol = (lam/2) * (ln J)^2
            # P = lam * ln(J) * F^{-T}
            # dP_{iA}/dF_{jB} = lam * (F^{-T}_{iA} F^{-T}_{jB} - ln(J) * F^{-T}_{iB} F^{-T}_{jA})
            lnJ = np.log(J)                              # (G, M)
            P = (coeff[None, :] * lnJ)[:, :, None, None] * FinvT
            fe = np.einsum("gm,gmiA,gmaA->mai", wJ0, P, dNdX)
            grad_x = np.einsum("gmaA,gmiA->gmai", dNdX, FinvT)            # (G, M, 4, 2)
            w_lam = wJ0 * coeff[None, :]                 # (G, M)
            Ke = (
                np.einsum("gm,gmai,gmbj->maibj", w_lam, grad_x, grad_x)
                - np.einsum("gm,gmaj,gmbi->maibj", w_lam * lnJ, grad_x, grad_x)
            )

        return fe.reshape(self.M, 8), Ke.reshape(self.M, 8, 8), float(J.min())

    def internal_force_and_tangent(self, u, lam, mu):
        """Return (f_int, K_T, min_J). If inverted (min_J <= 1e-6), returns (None, None, min_J)."""
        lam = np.broadcast_to(np.asarray(lam, float), (self.M,))
        mu = np.broadcast_to(np.asarray(mu, float), (self.M,))
        fe_d, Ke_d, jmin_d = self._assemble_part(u, self.dNdX4, self.wJ0_4, mu, "dev")
        if fe_d is None:
            return None, None, jmin_d
        fe_v, Ke_v, jmin_v = self._assemble_part(u, self.dNdX1, self.wJ0_1, lam, "vol")
        if fe_v is None:
            return None, None, jmin_v
        fe = fe_d + fe_v
        Ke = Ke_d + Ke_v
        f_int = np.zeros(self.ndof)
        np.add.at(f_int, self.ed.ravel(), fe.ravel())
        data = np.bincount(self.inv, weights=Ke.ravel(), minlength=len(self.uk))
        K = sp.csr_matrix((data, (self.ur, self.uc)), shape=(self.ndof, self.ndof))
        return f_int, K, min(jmin_d, jmin_v)

    def stresses_and_strains(self, u, lam, mu):
        """Cauchy stress (4, M, 3) [sxx, syy, sxy] and Green-Lagrange strain (4, M, 3) [Exx, Eyy, 2Exy].

        Volumetric stress uses the 1-point centre ln(J) for consistency with SRI.
        """
        lam = np.broadcast_to(np.asarray(lam, float), (self.M,))
        mu = np.broadcast_to(np.asarray(mu, float), (self.M,))

        F4 = self._def_grad(u, self.dNdX4)               # (4, M, 2, 2)
        _, J4 = _inv2x2(F4)
        F1 = self._def_grad(u, self.dNdX1)               # (1, M, 2, 2)
        _, J1 = _inv2x2(F1)

        # Left Cauchy-Green b = F F^T
        b = np.einsum("gmiA,gmjA->gmij", F4, F4)
        # Deviatoric Cauchy stress from W_dev: (mu / J) * (b - I)
        s_dev = (mu[None, :] / J4)[:, :, None, None] * (b - np.eye(2)[None, None, :, :])
        # Volumetric Cauchy stress from W_vol (1-pt): (lam * ln(J1) / J1) * I
        p_vol = (lam[None, :] * np.log(J1) / J1)[0]      # (M,)
        sxx = s_dev[..., 0, 0] + p_vol[None, :]
        syy = s_dev[..., 1, 1] + p_vol[None, :]
        sxy = s_dev[..., 0, 1]
        sig = np.stack([sxx, syy, sxy], axis=-1)

        # Green-Lagrange strain E = 0.5 * (F^T F - I)
        C = np.einsum("gmiA,gmiB->gmAB", F4, F4)
        Exx = 0.5 * (C[..., 0, 0] - 1.0)
        Eyy = 0.5 * (C[..., 1, 1] - 1.0)
        Gxy = C[..., 0, 1]                               # engineering shear 2*E_xy
        eps = np.stack([Exx, Eyy, Gxy], axis=-1)
        return sig, eps


def _nl_bars(nodes, u, n1, n2, EA, alpha):
    """Geometrically nonlinear 2-D truss bars with eigen-contraction alpha.

    Axial force N = EA * ((l - L0) / L0 + alpha), where l = |x2 - x1| is current length.
    Returns (f_int_bars (ndof,), K_bars (ndof, ndof)).
    """
    ndof = 2 * len(nodes)
    n1 = np.asarray(n1, dtype=np.int64)
    n2 = np.asarray(n2, dtype=np.int64)
    EA = np.asarray(EA, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    d0 = nodes[n2] - nodes[n1]
    L0 = np.linalg.norm(d0, axis=1)
    x = nodes + u.reshape(-1, 2)
    d = x[n2] - x[n1]
    l = np.linalg.norm(d, axis=1)
    t = d / l[:, None]                                   # current unit tangent (B, 2)
    N = EA * ((l - L0) / L0 + alpha)                     # axial tension (B,)

    # Internal force: node 1 gets -N*t, node 2 gets +N*t
    fe = N[:, None] * np.concatenate([-t, t], axis=1)    # (B, 4)
    dofs = np.stack([2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1], axis=-1)
    f_bar = np.zeros(ndof)
    np.add.at(f_bar, dofs.ravel(), fe.ravel())

    # Tangent stiffness: k_2x2 = (EA / L0) * t t^T + (N / l) * (I - t t^T)
    tt = t[:, :, None] * t[:, None, :]
    I2 = np.eye(2)[None, :, :]
    k2 = (EA / L0)[:, None, None] * tt + (N / l)[:, None, None] * (I2 - tt)
    B = len(n1)
    ke = np.zeros((B, 4, 4))
    ke[:, :2, :2] = k2
    ke[:, 2:, :2] = -k2
    ke[:, :2, 2:] = -k2
    ke[:, 2:, 2:] = k2
    rows = np.repeat(dofs[:, :, None], 4, axis=2).ravel()
    cols = np.repeat(dofs[:, None, :], 4, axis=1).ravel()
    K_bar = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(ndof, ndof))
    return f_bar, K_bar


def run_case_hyperelastic(
    mesh,
    nh: NeoHookean2D,
    E,
    nu,
    *,
    iop_mmhg,
    far_strain,
    erm=None,
    x_center=None,
    n_steps=6,
    tol=1e-7,
    max_iter=20,
    follower_pressure=True,
):
    """Solve one load case with compressible neo-Hookean large-deformation FEM.

    Uses incremental load stepping with full Newton-Raphson + backtracking line search.
    Returns dict(u, sig, eps, converged, n_steps_used, min_J).
    """
    from .scenarios import MMHG_TO_KPA

    lam, mu = lame(E, nu)
    xc = mesh.x_center if x_center is None else x_center
    edge = np.concatenate([mesh.left_nodes, mesh.right_nodes])
    xe = nh.nodes[edge, 0]
    fixed_dofs = np.concatenate([2 * edge, 2 * mesh.bottom_nodes, 2 * mesh.bottom_nodes + 1])
    fixed_vals_full = np.concatenate([
        far_strain * (xe - xc),
        far_strain * (nh.nodes[mesh.bottom_nodes, 0] - xc),
        np.zeros(len(mesh.bottom_nodes)),
    ])
    free = np.ones(nh.ndof, bool)
    free[fixed_dofs] = False
    rf = np.where(free)[0]

    # Pre-compute ERM bar connectivity if present
    erm_bars = None
    if erm is not None:
        x = nh.nodes[mesh.top_nodes, 0]
        a, xc_e = float(erm["half_mm"]), float(erm.get("x_mm", xc))
        taper = float(erm.get("taper", 0.2))
        inside = np.where(np.abs(x - xc_e) <= a)[0]
        n1 = mesh.top_nodes[inside[:-1]]
        n2 = mesh.top_nodes[inside[1:]]
        xm = 0.5 * (x[inside[:-1]] + x[inside[1:]])
        r = np.abs(xm - xc_e) / a
        w = np.where(r > 1.0 - taper, 0.5 * (1.0 + np.cos(np.pi * (r - (1.0 - taper)) / taper)), 1.0)
        erm_bars = (n1, n2, float(erm["EA"]) * w, float(erm["alpha"]))

    p_full = iop_mmhg * MMHG_TO_KPA
    u = np.zeros(nh.ndof)
    s = 0.0
    ds = 1.0 / max(1, int(n_steps))
    steps_done = 0
    min_J = 1.0

    def _ext_force(u_cur, load_fac):
        F = np.zeros(nh.ndof)
        if p_full != 0.0:
            coords = nh.nodes + u_cur.reshape(-1, 2) if follower_pressure else nh.nodes
            Ft = pressure_load(coords, mesh.top_nodes, load_fac * p_full)
            F[2 * mesh.top_nodes] = Ft[:, 0]
            F[2 * mesh.top_nodes + 1] = Ft[:, 1]
        return F

    while s < 1.0 - 1e-12:
        s_next = min(1.0, s + ds)
        u_try = u.copy()
        u_try[fixed_dofs] = s_next * fixed_vals_full

        ok = False
        for it in range(max_iter):
            f_int, K, jmin = nh.internal_force_and_tangent(u_try, lam, mu)
            if f_int is None:
                break
            if erm_bars is not None:
                n1, n2, EA_w, alpha_full = erm_bars
                fb, Kb = _nl_bars(nh.nodes, u_try, n1, n2, EA_w, s_next * alpha_full)
                f_int = f_int + fb
                K = K + Kb
            F_ext = _ext_force(u_try, s_next)
            res = F_ext - f_int
            rnorm = float(np.linalg.norm(res[rf]))
            fnorm = max(float(np.linalg.norm(F_ext[rf])), float(np.linalg.norm(f_int[rf])), 1e-12)
            if rnorm <= tol * fnorm or rnorm < 1e-11:
                min_J = jmin
                ok = True
                break
            du_f = spla.spsolve(K[rf][:, rf].tocsc(), res[rf])
            if not np.all(np.isfinite(du_f)):
                break

            # Backtracking line search to ensure J > 0 and residual decrease
            step = 1.0
            accepted = False
            for _ in range(8):
                u_cand = u_try.copy()
                u_cand[rf] += step * du_f
                f_c, _, j_c = nh.internal_force_and_tangent(u_cand, lam, mu)
                if f_c is not None:
                    if erm_bars is not None:
                        fb_c, _ = _nl_bars(nh.nodes, u_cand, n1, n2, EA_w, s_next * alpha_full)
                        f_c = f_c + fb_c
                    F_c = _ext_force(u_cand, s_next)
                    r_c = float(np.linalg.norm((F_c - f_c)[rf]))
                    if r_c < rnorm * (1.0 + 1e-3) or step < 0.02:
                        u_try = u_cand
                        accepted = True
                        break
                step *= 0.5
            if not accepted:
                break

        if ok:
            u = u_try
            s = s_next
            steps_done += 1
            if it <= 5 and ds < 1.0 / max(1, int(n_steps)):
                ds = min(ds * 1.5, 1.0 / max(1, int(n_steps)))
        else:
            ds *= 0.5
            if ds < 1e-4:
                raise RuntimeError(f"Neo-Hookean Newton solver failed to converge at load factor s={s:.4f}")

    sig, eps = nh.stresses_and_strains(u, lam, mu)
    return dict(u=u, sig=sig, eps=eps, converged=True, n_steps_used=steps_done, min_J=min_J)
