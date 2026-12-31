"""Verification tests for the axisymmetric ONH / Lamina Cribrosa glaucoma model."""
from __future__ import annotations

import numpy as np

from digeye.biomech.fem2d import lame, solve
from digeye.biomech.onh import (
    AxisymmetricElasticity2D,
    ONHMesh,
    axisymmetric_pressure_load,
    run_onh_case,
    summarise_onh,
)


def test_axisymmetric_uniform_hydrostatic():
    """Uniform hydrostatic compression p on a cylinder: srr = szz = stt = -p, srz = 0."""
    nr, nz = 6, 6
    rs = np.linspace(1.0, 2.0, nr + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    R, Z = np.meshgrid(rs, zs)
    nodes = np.stack([R.ravel(), Z.ravel()], axis=1)
    elems = []
    for j in range(nz):
        for i in range(nr):
            n0 = j * (nr + 1) + i
            elems.append([n0, n0 + 1, n0 + nr + 2, n0 + nr + 1])
    elems = np.array(elems, dtype=np.int64)
    fem = AxisymmetricElasticity2D(nodes, elems)

    E, nu = 100.0, 0.45
    lam, mu = lame(E, nu)
    K = fem.assemble(lam, mu)

    p = 2.0  # kPa
    top = np.arange(nr + 1)
    left = np.arange(nz + 1) * (nr + 1)
    right = np.arange(nz + 1) * (nr + 1) + nr
    bot = nz * (nr + 1) + np.arange(nr + 1)

    F = np.zeros(fem.ndof)
    Ft = axisymmetric_pressure_load(nodes, top, p, direction=+1.0)
    F[2 * top] += Ft[:, 0]
    F[2 * top + 1] += Ft[:, 1]
    Fr = axisymmetric_pressure_load(nodes, right, p, direction=+1.0)
    F[2 * right] += Fr[:, 0]
    F[2 * right + 1] += Fr[:, 1]
    Fl = axisymmetric_pressure_load(nodes, left, p, direction=-1.0)
    F[2 * left] += Fl[:, 0]
    F[2 * left + 1] += Fl[:, 1]

    fixed_dofs = 2 * bot + 1
    fixed_vals = np.zeros(len(fixed_dofs))
    u = solve(K, F, fixed_dofs, fixed_vals)
    sig = fem.stresses(u, lam, mu)
    err = max(
        np.max(np.abs(sig[..., 0] + p)),
        np.max(np.abs(sig[..., 1] + p)),
        np.max(np.abs(sig[..., 2] + p)),
        np.max(np.abs(sig[..., 3])),
    )
    print(f"[1] Axisymmetric hydrostatic hollow cylinder check: max stress err = {err:.3e} kPa")
    assert err < 0.03  # <1.5% on coarse 6x6 mesh due to 1/r term in 2x2 Gauss quadrature


def test_onh_glaucoma_physics():
    mesh = ONHMesh()
    fem = AxisymmetricElasticity2D(mesh.nodes, mesh.elems)
    print(f"[2] ONH mesh: {fem.N} nodes, {fem.M} elements")

    # Baseline normal eye: IOP=15, CSFP=10 (TLP=5)
    s_norm = summarise_onh(mesh, fem, run_onh_case(mesh, fem, iop_mmhg=15.0, csfp_mmhg=10.0))
    # High IOP glaucoma: IOP=35, CSFP=10 (TLP=25)
    s_hiop = summarise_onh(mesh, fem, run_onh_case(mesh, fem, iop_mmhg=35.0, csfp_mmhg=10.0))
    # Low-CSFP (normal-tension glaucoma): IOP=15, CSFP=5 (TLP=10)
    s_ntg = summarise_onh(mesh, fem, run_onh_case(mesh, fem, iop_mmhg=15.0, csfp_mmhg=5.0))
    # Compliant sclera (E_PPS = 1000 vs 3000 kPa)
    s_soft_scl = summarise_onh(
        mesh, fem, run_onh_case(mesh, fem, iop_mmhg=30.0, csfp_mmhg=10.0, materials={"PPS": dict(E=1000.0)})
    )
    s_stiff_scl = summarise_onh(
        mesh, fem, run_onh_case(mesh, fem, iop_mmhg=30.0, csfp_mmhg=10.0, materials={"PPS": dict(E=6000.0)})
    )

    for label, s in [
        ("Normal (IOP=15, CSFP=10)", s_norm),
        ("High IOP (IOP=35, CSFP=10)", s_hiop),
        ("Low CSFP (IOP=15, CSFP=5)", s_ntg),
        ("Soft sclera (IOP=30, E_s=1MPa)", s_soft_scl),
        ("Stiff sclera (IOP=30, E_s=6MPa)", s_stiff_scl),
    ]:
        print(
            f"  {label:32s} | TLP={s['tlp_mmhg']:4.1f} | "
            f"LC disp={s['lc_post_disp_um']:+6.1f} um | "
            f"canal exp={s['canal_expansion_um']:+5.1f} um | "
            f"LC eps1 peak={s['lc_eps1_peak_pct']:5.2f}% | "
            f"LC ins shear={s['lc_insertion_shear_Pa']:6.1f} Pa"
        )

    assert s_hiop["lc_post_disp_um"] > s_norm["lc_post_disp_um"]
    assert s_hiop["lc_eps1_peak_pct"] > s_norm["lc_eps1_peak_pct"]
    assert s_ntg["lc_post_disp_um"] > s_norm["lc_post_disp_um"]
    assert s_soft_scl["canal_expansion_um"] > s_stiff_scl["canal_expansion_um"]
    assert s_soft_scl["lc_eps1_peak_pct"] > s_stiff_scl["lc_eps1_peak_pct"]


if __name__ == "__main__":
    test_axisymmetric_uniform_hydrostatic()
    test_onh_glaucoma_physics()
    print("ALL ONH GLAUCOMA TESTS PASSED")
