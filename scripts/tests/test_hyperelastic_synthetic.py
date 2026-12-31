"""Synthetic verification tests for NeoHookean2D hyperelastic solver."""
from __future__ import annotations

import time
import numpy as np

from digeye.biomech.fem2d import Elasticity2D, lame
from digeye.biomech.hyperelastic2d import NeoHookean2D, run_case_hyperelastic
from digeye.biomech.materials import load_table, material_vectors
from digeye.biomech.mesh import LayeredMesh
from digeye.biomech.scenarios import run_case, scleral_membrane_strain, summarise
from digeye.schema import DUKE8


def _unit_square_mesh(nx=4, ny=4):
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.stack([X.ravel(), Y.ravel()], axis=1)
    elems = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            elems.append([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1])
    return nodes, np.array(elems, dtype=np.int64)


def test_tangent_finite_difference():
    nodes, elems = _unit_square_mesh(2, 2)
    nh = NeoHookean2D(nodes, elems)
    lam, mu = lame(20.0, 0.45)
    rng = np.random.default_rng(42)
    u = rng.uniform(-0.08, 0.08, size=nh.ndof)
    f0, K, jmin = nh.internal_force_and_tangent(u, lam, mu)
    assert jmin > 0.5
    K_dense = K.toarray()
    eps = 1e-7
    K_fd = np.zeros_like(K_dense)
    for j in range(nh.ndof):
        up = u.copy()
        up[j] += eps
        um = u.copy()
        um[j] -= eps
        fp, _, _ = nh.internal_force_and_tangent(up, lam, mu)
        fm, _, _ = nh.internal_force_and_tangent(um, lam, mu)
        K_fd[:, j] = (fp - fm) / (2.0 * eps)
    rel_err = np.linalg.norm(K_dense - K_fd) / np.linalg.norm(K_fd)
    print(f"[1] Tangent FD check: rel_err = {rel_err:.3e}")
    assert rel_err < 1e-6, f"Tangent mismatch: {rel_err}"


def test_uniaxial_large_stretch_analytic():
    """Plane-strain uniaxial tension: impose lambda_1 = 1.30, free lateral (syy = 0).

    Analytic condition syy = 0:
        mu * (lambda_2^2 - 1) + lam * ln(lambda_1 * lambda_2) = 0
    Then sxx = (mu * (lambda_1^2 - 1) + lam * ln(J)) / J.
    """
    from scipy.optimize import brentq
    import scipy.sparse.linalg as spla

    nodes, elems = _unit_square_mesh(4, 4)
    nh = NeoHookean2D(nodes, elems)
    E, nu = 50.0, 0.45
    lam, mu = lame(E, nu)
    lam1 = 1.30

    lam2 = brentq(lambda l2: mu * (l2 ** 2 - 1.0) + lam * np.log(lam1 * l2), 0.3, 1.5)
    J_ana = lam1 * lam2
    sxx_ana = (mu * (lam1 ** 2 - 1.0) + lam * np.log(J_ana)) / J_ana

    left = np.where(np.isclose(nodes[:, 0], 0.0))[0]
    right = np.where(np.isclose(nodes[:, 0], 1.0))[0]
    bot = np.where(np.isclose(nodes[:, 1], 0.0))[0]
    fixed_dofs = np.concatenate([2 * left, 2 * right, 2 * bot + 1])
    fixed_vals = np.concatenate([
        np.zeros(len(left)),
        np.full(len(right), lam1 - 1.0),
        np.zeros(len(bot)),
    ])
    free = np.ones(nh.ndof, bool)
    free[fixed_dofs] = False
    rf = np.where(free)[0]

    u = np.zeros(nh.ndof)
    for s in np.linspace(0.2, 1.0, 5):
        u[fixed_dofs] = s * fixed_vals
        for _ in range(15):
            f_int, K, _ = nh.internal_force_and_tangent(u, lam, mu)
            res = -f_int[rf]
            if np.linalg.norm(res) < 1e-10:
                break
            u[rf] += spla.spsolve(K[rf][:, rf].tocsc(), res)

    sig, _ = nh.stresses_and_strains(u, lam, mu)
    sxx_fem = float(sig[..., 0].mean())
    syy_fem = float(sig[..., 1].mean())
    err = abs(sxx_fem - sxx_ana) / abs(sxx_ana)
    print(f"[2] Uniaxial 30% stretch: sxx FEM={sxx_fem:.4f} kPa, analytic={sxx_ana:.4f} kPa (err={err:.2e}), syy={syy_fem:.2e}")
    assert err < 1e-5
    assert abs(syy_fem) < 1e-5


def test_small_strain_matches_linear_and_large_erm():
    """Compare NeoHookean2D vs Elasticity2D on a synthetic flat retina (small IOP & large ERM)."""
    W, H = 320, 200
    thick_px = np.array([8, 16, 9, 7, 18, 4, 9], float)  # 7 layers ~ 275 um
    top = 50.0
    yb = (top + np.concatenate([[0], np.cumsum(thick_px)]))[:, None].repeat(W, 1)
    yy = np.arange(H)[:, None]
    lab = (yb[:, None, :] + 0.5 <= yy[None, :, :]).sum(axis=0).astype(np.uint8)

    mesh = LayeredMesh(yb, DUKE8, lab)
    table = load_table()
    E, nu = material_vectors(table, mesh.elem_layer, DUKE8)
    fem_lin = Elasticity2D(mesh.nodes, mesh.elems)
    fem_nh = NeoHookean2D(mesh.nodes, mesh.elems)

    eps_s = scleral_membrane_strain(15.0)
    sol_lin = run_case(mesh, fem_lin, E, nu, iop_mmhg=15.0, far_strain=eps_s)
    t0 = time.perf_counter()
    sol_nh = run_case_hyperelastic(mesh, fem_nh, E, nu, iop_mmhg=15.0, far_strain=eps_s, n_steps=2)
    dt_iop = time.perf_counter() - t0
    s_lin = summarise(mesh, fem_lin, E, nu, sol_lin)
    s_nh = summarise(mesh, fem_lin, E, nu, sol_nh)
    diff_thick = abs(s_lin["thick_retina_pct"] - s_nh["thick_retina_pct"])
    print(
        f"[3] Small-strain IOP 15 mmHg ({dt_iop:.2f}s): "
        f"thick_ret lin={s_lin['thick_retina_pct']:.3f}% vs nh={s_nh['thick_retina_pct']:.3f}% "
        f"(diff={diff_thick:.3f}%), ILM v lin={s_lin['ilm_v_um']:.3f} vs nh={s_nh['ilm_v_um']:.3f} um"
    )
    assert diff_thick < 0.08

    # High-strain ERM traction (alpha = 10%)
    erm = dict(half_mm=0.6, EA=150.0, alpha=0.10, taper=0.2)
    sol_erm_lin = run_case(mesh, fem_lin, E, nu, iop_mmhg=15.0, far_strain=eps_s, erm=erm)
    t0 = time.perf_counter()
    sol_erm_nh = run_case_hyperelastic(mesh, fem_nh, E, nu, iop_mmhg=15.0, far_strain=eps_s, erm=erm, n_steps=6)
    dt_erm = time.perf_counter() - t0
    se_lin = summarise(mesh, fem_lin, E, nu, sol_erm_lin)
    se_nh = summarise(mesh, fem_lin, E, nu, sol_erm_nh)
    print(
        f"[4] Large ERM alpha=10% ({dt_erm:.2f}s, steps={sol_erm_nh['n_steps_used']}, minJ={sol_erm_nh['min_J']:.3f}): "
        f"RNFL peak tau lin={se_lin['taumax_RNFL_peak_Pa']:.1f} Pa vs nh={se_nh['taumax_RNFL_peak_Pa']:.1f} Pa | "
        f"if0 peak shear lin={se_lin['if0_tau_peak_Pa']:.1f} vs nh={se_nh['if0_tau_peak_Pa']:.1f} Pa"
    )
    assert sol_erm_nh["converged"]


if __name__ == "__main__":
    test_tangent_finite_difference()
    test_uniaxial_large_stretch_analytic()
    test_small_strain_matches_linear_and_large_erm()
    print("ALL HYPERELASTIC TESTS PASSED")
