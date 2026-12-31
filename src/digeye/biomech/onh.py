"""Axisymmetric Q4 finite-element model of the Optic Nerve Head (ONH) / Lamina Cribrosa.

Inspired by the canonical Sigal et al. (2004, 2005) glaucoma biomechanics models.
Models five coupled anatomical regions in cylindrical (r, z) coordinates:
    0: PNT    - Prelaminar neural tissue (retina + optic cup)
    1: LC     - Lamina cribrosa (porous collagenous plate spanning the scleral canal)
    2: PPS    - Peripapillary sclera (stiff shell carrying IOP hoop tension)
    3: ON     - Retrolaminar optic nerve
    4: PIA    - Pia mater sheath around the optic nerve

Loads:
    * IOP  (mmHg) acting on the anterior retinal / optic-cup surface
    * CSFP (mmHg) acting on the retrolaminar subarachnoid / posterior LC boundary
      (trans-lamina cribrosa pressure difference TLP = IOP - CSFP)
    * Far-field scleral hoop expansion at r = R_outer driven by IOP

Units: length [mm], modulus [kPa] -> stress [kPa], force [kPa*mm^2 = mN].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .fem2d import _GP, dnat, lame, solve
from .scenarios import MMHG_TO_KPA

REGION_NAMES = ("PNT", "LC", "PPS", "ON", "PIA")
REGION_IDS = {name: i for i, name in enumerate(REGION_NAMES)}

# Order-of-magnitude literature priors (Sigal et al. 2005, 2011; kPa)
DEFAULT_ONH_MATERIALS = {
    "PNT": dict(E=30.0,   nu=0.49),    # prelaminar neural tissue
    "LC":  dict(E=300.0,  nu=0.49),    # lamina cribrosa (human ~100-500 kPa)
    "PPS": dict(E=3000.0, nu=0.48),    # peripapillary sclera (~1-6 MPa)
    "ON":  dict(E=30.0,   nu=0.49),    # retrolaminar optic nerve
    "PIA": dict(E=3000.0, nu=0.48),    # pia mater
}


def _mmT(a):
    return a[:, :, None] * a[:, None, :]


class AxisymmetricElasticity2D:
    """Axisymmetric Q4 linear elasticity in (r, z) with B-bar volumetric integration."""

    def __init__(self, nodes, elems):
        self.nodes = np.ascontiguousarray(nodes, dtype=float)   # (N, 2): [r, z]
        self.elems = np.ascontiguousarray(elems, dtype=np.int64)
        self.N = len(self.nodes)
        self.M = len(self.elems)
        self.ndof = 2 * self.N
        X = self.nodes[self.elems]                              # (M, 4, 2)

        A_dev = np.zeros((self.M, 8, 8))
        bv_bar = np.zeros((self.M, 8))
        w_gp = np.zeros((4, self.M))
        B_gp = np.zeros((4, self.M, 4, 8))                      # [err, ezz, ett, grz]

        for g, (xi, eta) in enumerate(_GP):
            N_sf = 0.25 * np.array([
                (1.0 - xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 - eta),
                (1.0 + xi) * (1.0 + eta),
                (1.0 - xi) * (1.0 + eta),
            ])
            dn = dnat(xi, eta)
            J = np.einsum("ia,mib->mab", dn, X)
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            if np.any(det <= 0):
                raise ValueError(f"{int((det <= 0).sum())} inverted/degenerate axisymmetric elements")
            inv = np.empty_like(J)
            inv[:, 0, 0] = J[:, 1, 1]
            inv[:, 1, 1] = J[:, 0, 0]
            inv[:, 0, 1] = -J[:, 0, 1]
            inv[:, 1, 0] = -J[:, 1, 0]
            inv /= det[:, None, None]
            dndx = np.einsum("mab,ib->mia", inv, dn)            # (M, 4, 2): [dN/dr, dN/dz]

            r_gp = np.einsum("i,mi->m", N_sf, X[:, :, 0])       # (M,) > 0 at interior Gauss points
            w = 2.0 * np.pi * r_gp * det                        # axisymmetric volume weight
            w_gp[g] = w

            B = np.zeros((self.M, 4, 8))
            B[:, 0, 0::2] = dndx[:, :, 0]                       # err = du_r / dr
            B[:, 1, 1::2] = dndx[:, :, 1]                       # ezz = du_z / dz
            B[:, 2, 0::2] = N_sf[None, :] / r_gp[:, None]       # ett = u_r / r
            B[:, 3, 0::2] = dndx[:, :, 1]                       # grz = du_r/dz + du_z/dr
            B[:, 3, 1::2] = dndx[:, :, 0]

            bv_bar += w[:, None] * (B[:, 0] + B[:, 1] + B[:, 2])
            A_dev += w[:, None, None] * (
                _mmT(B[:, 0]) + _mmT(B[:, 1]) + _mmT(B[:, 2]) + 0.5 * _mmT(B[:, 3])
            )
            B_gp[g] = B

        self.vol = w_gp.sum(axis=0)
        self.w_gp = w_gp
        self.centroids = X.mean(axis=1)
        bv_bar /= self.vol[:, None]
        self.A_dev = A_dev
        self.A_vol = bv_bar[:, :, None] * bv_bar[:, None, :] * self.vol[:, None, None]
        self.B_gp = B_gp

        self.ed = np.stack([2 * self.elems, 2 * self.elems + 1], axis=-1).reshape(self.M, 8)
        rows = np.repeat(self.ed[:, :, None], 8, axis=2).ravel()
        cols = np.repeat(self.ed[:, None, :], 8, axis=1).ravel()
        key = rows.astype(np.int64) * self.ndof + cols
        self.uk, self.inv = np.unique(key, return_inverse=True)
        self.ur = (self.uk // self.ndof).astype(np.int32)
        self.uc = (self.uk % self.ndof).astype(np.int32)

    def assemble(self, lam, mu):
        lam = np.broadcast_to(np.asarray(lam, float), (self.M,))
        mu = np.broadcast_to(np.asarray(mu, float), (self.M,))
        Ke = 2.0 * mu[:, None, None] * self.A_dev + lam[:, None, None] * self.A_vol
        data = np.bincount(self.inv, weights=Ke.ravel(), minlength=len(self.uk))
        return sp.csr_matrix((data, (self.ur, self.uc)), shape=(self.ndof, self.ndof))

    def strains(self, u):
        """B-bar strains at 4 Gauss points -> (4, M, 4) [err, ezz, ett, grz]."""
        ue = u[self.ed]
        e = np.einsum("gmij,mj->gmi", self.B_gp, ue)
        tr = e[..., 0] + e[..., 1] + e[..., 2]
        tr_bar = (self.w_gp * tr).sum(axis=0) / self.vol
        d = (tr_bar - tr) / 3.0
        e[..., 0] += d
        e[..., 1] += d
        e[..., 2] += d
        return e

    def stresses(self, u, lam, mu):
        """Cauchy stress at 4 Gauss points -> (4, M, 4) [srr, szz, stt, srz] (kPa)."""
        e = self.strains(u)
        tr = e[..., 0] + e[..., 1] + e[..., 2]
        mu = np.asarray(mu, float)
        lam = np.asarray(lam, float)
        srr = 2.0 * mu * e[..., 0] + lam * tr
        szz = 2.0 * mu * e[..., 1] + lam * tr
        stt = 2.0 * mu * e[..., 2] + lam * tr
        srz = mu * e[..., 3]
        return np.stack([srr, szz, stt, srz], axis=-1)


def axisymmetric_pressure_load(nodes, surf_nodes, p, direction=1.0):
    """Consistent nodal forces (len(surf), 2) for pressure p along a polyline in (r, z).

    With r increasing along the polyline and z pointing down:
      direction=+1.0 pushes downward/inward (IOP on anterior surface)
      direction=-1.0 pushes upward (CSFP on posterior surface)
    """
    P = nodes[surf_nodes]
    seg = P[1:] - P[:-1]
    L = np.linalg.norm(seg, axis=1)
    t = seg / L[:, None]
    # Outward-upward normal n = (t_z, -t_r); pressure pushes along -n = (-t_z, t_r)
    n_push = direction * np.stack([-t[:, 1], t[:, 0]], axis=1)
    r0 = P[:-1, 0]
    r1 = P[1:, 0]
    # Exact linear-element integral of 2*pi*r * N_i(s) ds along segment of length L
    w0 = 2.0 * np.pi * L * (2.0 * r0 + r1) / 6.0
    w1 = 2.0 * np.pi * L * (r0 + 2.0 * r1) / 6.0
    F = np.zeros((len(P), 2))
    F[:-1] += p * w0[:, None] * n_push
    F[1:] += p * w1[:, None] * n_push
    return F


class ONHMesh:
    """Structured axisymmetric Q4 mesh of the Optic Nerve Head (r, z)."""

    def __init__(
        self,
        *,
        r_canal=0.85,
        r_outer=4.50,
        t_retina=0.28,
        cup_depth=0.20,
        r_cup=0.55,
        t_lc=0.30,
        t_sclera=0.85,
        h_on=1.40,
        t_pia=0.06,
        n_r_canal=24,
        n_r_pia=2,
        n_r_pps=32,
        n_z_pnt=6,
        n_z_lc=8,
        n_z_on=10,
    ):
        self.r_canal = r_canal
        self.r_outer = r_outer
        self.t_sclera = t_sclera

        # Radial coordinates: [0 .. r_canal], [r_canal .. r_canal+t_pia], [r_canal+t_pia .. r_outer]
        r1 = np.linspace(0.0, r_canal, n_r_canal + 1)
        r2 = np.linspace(r_canal, r_canal + t_pia, n_r_pia + 1)[1:]
        # Graded radial spacing in PPS (finer near scleral canal)
        s_pps = np.linspace(0.0, 1.0, n_r_pps + 1)[1:]
        r3 = r_canal + t_pia + (r_outer - r_canal - t_pia) * (s_pps ** 1.4)
        r_vec = np.concatenate([r1, r2, r3])
        self.nr = len(r_vec) - 1

        # Z-profiles at each radial column:
        #   z0(r): anterior retinal/cup surface
        #   z1(r): anterior LC / anterior sclera surface
        #   z2(r): posterior LC / posterior sclera surface
        #   z3(r): posterior ON boundary (only active for r <= r_canal + t_pia; PPS ends at z2)
        cup_profile = cup_depth * np.exp(-0.5 * (r_vec / max(r_cup, 0.15)) ** 4)
        z0 = cup_profile
        z1 = np.full_like(r_vec, t_retina)
        # Smooth transition from LC thickness to sclera thickness across canal edge
        w_scl = 1.0 / (1.0 + np.exp(-(r_vec - r_canal) / 0.08))
        z2 = z1 + (1.0 - w_scl) * t_lc + w_scl * t_sclera
        z3 = z2 + h_on

        # Build full logical grid (nz_nodes, nr_nodes), then drop elements in the
        # subarachnoid/orbital space (r > r_canal + t_pia and below z2)
        iz_pnt = np.linspace(0.0, 1.0, n_z_pnt + 1)
        iz_lc = np.linspace(0.0, 1.0, n_z_lc + 1)[1:]
        iz_on = np.linspace(0.0, 1.0, n_z_on + 1)[1:]

        Z_rows = []
        for f in iz_pnt:
            Z_rows.append((1.0 - f) * z0 + f * z1)
        for f in iz_lc:
            Z_rows.append((1.0 - f) * z1 + f * z2)
        for f in iz_on:
            Z_rows.append((1.0 - f) * z2 + f * z3)
        Z = np.stack(Z_rows, axis=0)                            # (nz+1, nr+1)
        R = np.broadcast_to(r_vec[None, :], Z.shape).copy()

        self.row_z1 = n_z_pnt
        self.row_z2 = n_z_pnt + n_z_lc
        self.col_canal = n_r_canal
        self.col_pia = n_r_canal + n_r_pia

        nz = Z.shape[0] - 1
        nr = Z.shape[1] - 1

        # Active elements & region assignment
        active = np.ones((nz, nr), bool)
        active[self.row_z2:, self.col_pia:] = False             # orbital space behind PPS

        # Map active grid nodes to compact node indices
        used_node = np.zeros((nz + 1, nr + 1), bool)
        for j in range(nz):
            for i in range(nr):
                if active[j, i]:
                    used_node[j:j + 2, i:i + 2] = True
        nid = np.full((nz + 1, nr + 1), -1, dtype=np.int64)
        nid[used_node] = np.arange(int(used_node.sum()), dtype=np.int64)

        self.nodes = np.stack([R[used_node], Z[used_node]], axis=1)
        self.nid = nid

        elems = []
        regions = []
        for j in range(nz):
            for i in range(nr):
                if not active[j, i]:
                    continue
                # Positive detJ in (r, z): d(r)/d(xi) > 0, d(z)/d(eta) > 0
                elems.append([nid[j, i], nid[j, i + 1], nid[j + 1, i + 1], nid[j + 1, i]])
                if j < self.row_z1:
                    reg = REGION_IDS["PNT"]
                elif j < self.row_z2:
                    reg = REGION_IDS["LC"] if i < self.col_canal else REGION_IDS["PPS"]
                else:
                    reg = REGION_IDS["ON"] if i < self.col_canal else REGION_IDS["PIA"]
                regions.append(reg)

        self.elems = np.asarray(elems, dtype=np.int64)
        self.elem_region = np.asarray(regions, dtype=np.int64)

        # Boundary node sets
        self.axis_nodes = nid[:, 0][nid[:, 0] >= 0]
        self.top_nodes = nid[0, :]
        self.outer_nodes = nid[: self.row_z2 + 1, -1]
        self.outer_bot_node = int(nid[self.row_z2, -1])
        # Posterior ON bottom nodes
        self.on_bot_nodes = nid[-1, : self.col_pia + 1]
        # Subarachnoid space boundary: pia outer edge (j = row_z2 .. nz, i = col_pia)
        # plus posterior LC surface (j = row_z2, i = 0 .. col_canal) for direct CSFP
        self.post_lc_nodes = nid[self.row_z2, : self.col_canal + 1]
        self.pia_outer_nodes = nid[self.row_z2:, self.col_pia]
        # Far-field posterior sclera nodes (r >= 2.0 * r_canal) for closed-globe normal support
        pps_bot_cols = np.where(r_vec >= 2.0 * r_canal)[0]
        self.pps_far_bot_nodes = nid[self.row_z2, pps_bot_cols]
        self.lc_center_ant_node = int(nid[self.row_z1, 0])
        self.lc_center_post_node = int(nid[self.row_z2, 0])
        self.canal_edge_node = int(nid[self.row_z1, self.col_canal])


def run_onh_case(
    mesh: ONHMesh,
    fem: AxisymmetricElasticity2D,
    *,
    iop_mmhg=15.0,
    csfp_mmhg=10.0,
    materials=None,
    globe_radius_mm=12.0,
):
    """Solve one axisymmetric ONH glaucoma load case."""
    mats = {k: dict(v) for k, v in DEFAULT_ONH_MATERIALS.items()}
    if materials:
        for k, v in materials.items():
            mats[k].update(v)

    E = np.array([mats[REGION_NAMES[r]]["E"] for r in mesh.elem_region], dtype=float)
    nu = np.array([mats[REGION_NAMES[r]]["nu"] for r in mesh.elem_region], dtype=float)
    lam, mu = lame(E, nu)
    K = fem.assemble(lam, mu)

    F = np.zeros(fem.ndof)
    # 1. IOP pushing down on anterior retinal/cup surface
    F_iop = axisymmetric_pressure_load(fem.nodes, mesh.top_nodes, iop_mmhg * MMHG_TO_KPA, direction=+1.0)
    F[2 * mesh.top_nodes] += F_iop[:, 0]
    F[2 * mesh.top_nodes + 1] += F_iop[:, 1]

    # 2. CSFP pushing up on posterior LC surface (trans-lamina pressure difference)
    if csfp_mmhg != 0.0:
        F_csf = axisymmetric_pressure_load(fem.nodes, mesh.post_lc_nodes, csfp_mmhg * MMHG_TO_KPA, direction=-1.0)
        F[2 * mesh.post_lc_nodes] += F_csf[:, 0]
        F[2 * mesh.post_lc_nodes + 1] += F_csf[:, 1]

    # 3. Far-field scleral hoop strain at r = r_outer
    E_scl = mats["PPS"]["E"]
    nu_scl = mats["PPS"]["nu"]
    eps_scl = (iop_mmhg * MMHG_TO_KPA * globe_radius_mm / (2.0 * mesh.t_sclera)) * (1.0 - nu_scl) / E_scl
    u_r_outer = eps_scl * mesh.r_outer

    z_fix_nodes = np.unique(np.concatenate([mesh.outer_nodes, mesh.pps_far_bot_nodes]))
    fixed_dofs = np.concatenate([
        2 * mesh.axis_nodes,                              # r = 0: u_r = 0
        2 * mesh.outer_nodes,                             # r = r_outer: u_r = eps_scl * r_outer
        2 * z_fix_nodes + 1,                              # far-field sclera u_z = 0 (closed globe shell)
    ])
    fixed_vals = np.concatenate([
        np.zeros(len(mesh.axis_nodes)),
        np.full(len(mesh.outer_nodes), u_r_outer),
        np.zeros(len(z_fix_nodes)),
    ])
    u = solve(K, F, fixed_dofs, fixed_vals)
    sig = fem.stresses(u, lam, mu)
    eps = fem.strains(u)
    return dict(u=u, sig=sig, eps=eps, E=E, nu=nu, iop_mmhg=iop_mmhg, csfp_mmhg=csfp_mmhg)


def summarise_onh(mesh: ONHMesh, fem: AxisymmetricElasticity2D, sol):
    """Extract clinically meaningful glaucoma biomechanics metrics from an ONH solution."""
    u = sol["u"].reshape(-1, 2)
    sig = sol["sig"].mean(axis=0)                         # (M, 4): [srr, szz, stt, srz]
    eps = sol["eps"].mean(axis=0)                         # (M, 4): [err, ezz, ett, grz]

    # Principal in-plane strains & max shear stress
    e_avg = 0.5 * (eps[:, 0] + eps[:, 1])
    e_rad = np.sqrt((0.5 * (eps[:, 0] - eps[:, 1])) ** 2 + (0.5 * eps[:, 3]) ** 2)
    eps1 = np.maximum(e_avg + e_rad, eps[:, 2])           # max of in-plane and hoop strain
    tmax = np.sqrt((0.5 * (sig[:, 0] - sig[:, 1])) ** 2 + sig[:, 3] ** 2)

    m_lc = mesh.elem_region == REGION_IDS["LC"]
    m_pnt = mesh.elem_region == REGION_IDS["PNT"]
    r_c = fem.centroids[:, 0]
    m_ins = m_lc & (r_c >= 0.8 * mesh.r_canal)            # LC-sclera insertion zone

    # LC posterior displacement relative to scleral canal edge (BMO)
    lc_disp_um = (u[mesh.lc_center_ant_node, 1] - u[mesh.canal_edge_node, 1]) * 1000.0
    canal_exp_um = u[mesh.canal_edge_node, 0] * 1000.0

    return dict(
        iop_mmhg=float(sol["iop_mmhg"]),
        csfp_mmhg=float(sol["csfp_mmhg"]),
        tlp_mmhg=float(sol["iop_mmhg"] - sol["csfp_mmhg"]),
        lc_post_disp_um=float(lc_disp_um),
        canal_expansion_um=float(canal_exp_um),
        lc_eps1_mean_pct=float(eps1[m_lc].mean() * 100.0),
        lc_eps1_peak_pct=float(eps1[m_lc].max() * 100.0),
        lc_shear_mean_Pa=float(tmax[m_lc].mean() * 1e3),
        lc_shear_peak_Pa=float(tmax[m_lc].max() * 1e3),
        lc_insertion_shear_Pa=float(tmax[m_ins].max() * 1e3) if m_ins.any() else 0.0,
        pnt_eps1_peak_pct=float(eps1[m_pnt].max() * 100.0),
    )
