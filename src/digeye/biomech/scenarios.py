"""Load cases for the layered posterior-pole patch (plane strain, small strain).

Physical picture
----------------
* IOP (p) presses on the ILM.  The retina itself is far too soft to carry the load: the
  pressure is transmitted through the layers to the choroid/sclera.  What the IOP *does*
  to the retina is decided by the stiff shell behind it: the sclera inflates by a membrane
  strain eps_s = p R (1-nu_s) / (2 t_s E_s).  We apply that strain as the far-field
  in-plane stretch on the lateral faces and the outer scleral surface ("attached retina
  follows the sclera"), and block normal motion of the outer sclera (closed shell).
* Axial elongation (myopia) is represented by extra in-plane stretch added to eps_s.
* An epiretinal membrane / attached hyaloid is a stiff, contracting sheet glued to the
  ILM: modelled with truss bars on the ILM nodes (axial stiffness EA, eigen-contraction alpha).
"""
from __future__ import annotations

import numpy as np

from .fem2d import add_bars, invariants, lame, pressure_load, solve

MMHG_TO_KPA = 0.13332236842105263


def scleral_membrane_strain(p_mmhg, E_scl_kpa=3000.0, nu_s=0.48, R=12.0, t=1.0):
    """Thin-shell membrane strain of the globe at IOP p (in-plane, equibiaxial)."""
    sigma = p_mmhg * MMHG_TO_KPA * R / (2.0 * t)        # kPa
    return sigma * (1.0 - nu_s) / E_scl_kpa


def run_case(mesh, fem, E, nu, *, iop_mmhg, far_strain, erm=None, x_center=None):
    """Solve one load case.

    mesh / fem : LayeredMesh and its Elasticity2D
    E, nu      : per-element modulus [kPa] and Poisson ratio
    iop_mmhg   : pressure on the ILM
    far_strain : in-plane strain imposed on both lateral faces and the outer sclera
    erm        : None or dict(x_mm=center, half_mm=half-width, EA=kPa*mm, alpha=contraction, taper=0.2)
    returns dict(u, sig (4,M,3) kPa, eps (4,M,3))
    """
    lam, mu = lame(E, nu)
    F = np.zeros(fem.ndof)
    Ft = pressure_load(fem.nodes, mesh.top_nodes, iop_mmhg * MMHG_TO_KPA)
    F[2 * mesh.top_nodes] = Ft[:, 0]
    F[2 * mesh.top_nodes + 1] = Ft[:, 1]

    xc = mesh.x_center if x_center is None else x_center
    edge = np.concatenate([mesh.left_nodes, mesh.right_nodes])
    xe = fem.nodes[edge, 0]
    fixed_dofs = np.concatenate([2 * edge, 2 * mesh.bottom_nodes, 2 * mesh.bottom_nodes + 1])
    fixed_vals = np.concatenate([far_strain * (xe - xc),
                                 far_strain * (fem.nodes[mesh.bottom_nodes, 0] - xc),
                                 np.zeros(len(mesh.bottom_nodes))])

    if erm is not None:
        x = fem.nodes[mesh.top_nodes, 0]
        a, xc_e = float(erm["half_mm"]), float(erm.get("x_mm", xc))
        taper = float(erm.get("taper", 0.2))
        inside = np.where(np.abs(x - xc_e) <= a)[0]
        n1 = mesh.top_nodes[inside[:-1]]
        n2 = mesh.top_nodes[inside[1:]]
        xm = 0.5 * (x[inside[:-1]] + x[inside[1:]])
        r = np.abs(xm - xc_e) / a                               # 0 centre .. 1 edge
        w = np.where(r > 1.0 - taper, 0.5 * (1.0 + np.cos(np.pi * (r - (1.0 - taper)) / taper)), 1.0)
        K, F = add_bars(fem.assemble(lam, mu), F, fem.nodes, n1, n2, float(erm["EA"]) * w, float(erm["alpha"]))
    else:
        K = fem.assemble(lam, mu)
    u = solve(K, F, fixed_dofs, fixed_vals)
    return dict(u=u, sig=fem.stresses(u, lam, mu), eps=fem.strains(u))


# ---------------------------------------------------------------------- summaries
def _mask(mesh, rows, ecols):
    return np.isin(mesh.elem_row, np.arange(rows[0], rows[1])) & np.isin(mesh.elem_col, ecols)


def element_cols_in_window(mesh, xwin_mm):
    colsel = np.zeros(mesh.nx + 1, bool)          # node columns 0..nx (the window may include the last one)
    colsel[mesh.window_cols(xwin_mm)] = True
    return np.where(colsel[:-1] & colsel[1:])[0]


def summarise(mesh, fem, E, nu, sol, xwin_mm=1.5):
    """Scalar quantities of interest for one solved case (computed in the central window)."""
    proto = mesh.proto
    keys = proto.layers
    ecols = element_cols_in_window(mesh, xwin_mm)
    if len(ecols) < 4:                                             # mesh narrower than the window
        ecols = np.arange(max(4, mesh.nx // 6), mesh.nx - max(4, mesh.nx // 6))
    sig, eps = sol["sig"], sol["eps"]                              # (4,M,3)
    sxx, syy, sxy = sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0)
    tmax, vm, p1, p2 = invariants(sxx, syy, sxy)
    exx, eyy = eps[..., 0].mean(0), eps[..., 1].mean(0)
    out = {}
    t_ret0 = mesh.retina_thickness()[ecols]
    t_ret1 = mesh.retina_thickness(sol["u"])[ecols]
    out["thick_retina_um"] = float(t_ret0.mean() * 1000.0)
    out["thick_retina_pct"] = float(np.mean((t_ret1 - t_ret0) / t_ret0) * 100.0)
    tmin = mesh.min_thick_px * mesh.ax
    for i, k in enumerate(keys):
        t0 = mesh.layer_thickness(i)[ecols]
        t1 = mesh.layer_thickness(i, sol["u"])[ecols]
        keep = t0 >= tmin                                         # collapsed portions carry no thickness signal
        t0k, t1k = t0[keep], t1[keep]
        m = _mask(mesh, mesh.layer_rows[i], ecols) & ~mesh.elem_is_fluid & ~mesh.elem_degenerate
        out[f"thick_{k}_um"] = float(t0k.mean() * 1000.0) if keep.any() else float("nan")
        out[f"thick_{k}_pct"] = float(np.mean((t1k - t0k) / t0k) * 100.0) if keep.any() else float("nan")
        if m.any():
            out[f"exx_{k}_pct"] = float(np.mean(exx[m]) * 100.0)
            out[f"taumax_{k}_Pa"] = float(np.mean(tmax[m]) * 1e3)
            out[f"taumax_{k}_peak_Pa"] = float(np.max(tmax[m]) * 1e3)
            out[f"syy_{k}_Pa"] = float(np.mean(syy[m]) * 1e3)
    for name, rows in (("choroid", mesh.choroid_rows), ("sclera", mesh.sclera_rows)):
        t0 = mesh.virtual_thickness(rows)[ecols]
        t1 = mesh.virtual_thickness(rows, sol["u"])[ecols]
        out[f"thick_{name}_pct"] = float(np.mean((t1 - t0) / t0) * 100.0)
    # interlaminar shear: mean / peak |tau_xy| in the element rows touching each boundary
    for b in range(proto.n_boundaries):
        ab, be = mesh.interface_shear(b, sig[..., 2])
        v = np.concatenate([a[ecols] for a in (ab, be) if a is not None])
        out[f"if{b}_tau_Pa"] = float(np.mean(v) * 1e3)
        out[f"if{b}_tau_peak_Pa"] = float(np.max(v) * 1e3)
    # inner vs outer in-plane strain (differential strain is what drives interlaminar shear)
    inner = np.zeros(mesh.M, bool)
    for rows in mesh.rows_of(proto.inner):
        inner |= _mask(mesh, rows, ecols)
    outer = np.zeros(mesh.M, bool)
    for rows in mesh.rows_of(proto.outer):
        outer |= _mask(mesh, rows, ecols)
    inner &= ~mesh.elem_is_fluid
    outer &= ~mesh.elem_is_fluid
    out["exx_inner_pct"] = float(np.mean(exx[inner]) * 100.0) if inner.any() else float("nan")
    out["exx_outer_pct"] = float(np.mean(exx[outer]) * 100.0) if outer.any() else float("nan")
    out["dstrain_inner_minus_outer_pct"] = out["exx_inner_pct"] - out["exx_outer_pct"]
    # cystoid fluid: stress in solid elements that share a face with a fluid element, pressure inside
    fl = mesh.elem_is_fluid
    out["cyst_wall_taumax_Pa"] = 0.0
    out["cyst_wall_taumax_peak_Pa"] = 0.0
    out["cyst_wall_taumax_p95_Pa"] = 0.0
    out["cyst_wall_taumax_p99_Pa"] = 0.0
    out["cyst_wall_taumax_n"] = 0
    out["cyst_pressure_Pa"] = 0.0
    out["cyst_area_pct"] = 0.0
    if fl.any():
        F = mesh.to_grid(fl.astype(np.float32)) > 0.5                 # (R, nx)
        N = np.zeros_like(F)
        N[1:, :] |= F[:-1, :]
        N[:-1, :] |= F[1:, :]
        N[:, 1:] |= F[:, :-1]
        N[:, :-1] |= F[:, 1:]
        nb = np.where((~fl) & ~mesh.elem_degenerate & N.ravel())[0]       # collapsed-layer slivers carry strains of hundreds of %
        if len(nb):
            # the single-element peak is a stress concentration at a re-entrant corner and grows with mesh
            # refinement; the 95th / 99th percentiles over the cyst-wall elements are the robust measures
            out["cyst_wall_taumax_Pa"] = float(np.mean(tmax[nb]) * 1e3)
            out["cyst_wall_taumax_peak_Pa"] = float(np.max(tmax[nb]) * 1e3)
            out["cyst_wall_taumax_p95_Pa"] = float(np.percentile(tmax[nb], 95) * 1e3)
            out["cyst_wall_taumax_p99_Pa"] = float(np.percentile(tmax[nb], 99) * 1e3)
            out["cyst_wall_taumax_n"] = int(len(nb))
        out["cyst_pressure_Pa"] = float(np.mean(-(sxx[fl] + syy[fl]) / 2.0) * 1e3)
        e_fl = eps[:, fl, :].mean(axis=0)
        out["cyst_area_pct"] = float(np.mean(e_fl[:, 0] + e_fl[:, 1]) * 100.0)
    j = int(np.argmin(np.abs(mesh.X[0] - mesh.x_center)))
    out["ilm_v_um"] = float(sol["u"][2 * mesh.top_nodes[j] + 1] * 1000.0)
    out["ilm_u_um"] = float(sol["u"][2 * mesh.top_nodes[j]] * 1000.0)
    out["fluid_fraction"] = float(fl.mean())
    out["spike_cols"] = int(getattr(mesh, "n_spiked_cols", 0))
    return out


def field_maps(mesh, fem, sol):
    """Element-wise fields as (R, nx) maps for plotting."""
    sig, eps = sol["sig"], sol["eps"]
    sxx, syy, sxy = sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0)
    tmax, vm, p1, p2 = invariants(sxx, syy, sxy)
    disp = sol["u"].reshape(-1, 2)
    n = mesh.elems
    g = mesh.to_grid
    return dict(
        layer=g(mesh.elem_layer), fluid=g(mesh.elem_is_fluid.astype(float)),
        sxx=g(sxx), syy=g(syy), sxy=g(sxy), tmax=g(tmax), vm=g(vm), p1=g(p1), p2=g(p2),
        exx=g(eps[..., 0].mean(0)), eyy=g(eps[..., 1].mean(0)), gxy=g(eps[..., 2].mean(0)),
        ux=g(disp[n, 0].mean(1)), uy=g(disp[n, 1].mean(1)),
    )
