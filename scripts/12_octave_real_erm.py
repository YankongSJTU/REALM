"""Real-case ERM biomechanics on OCTAVE (Kermany et al., IOVS 2025):
Reads real ERM-annotated 3D OCT volumes directly from OCTAVE.zip, extracts the
exact pixel-level ERM attachment mask & local membrane thickness on the peak-ERM
B-scan of 10 eyes, builds body-fitted meshes (Retina + RPE + virtual Choroid/Sclera
+ real Fluid override), and compares Linear vs Neo-Hookean hyperelastic FEM.

Outputs:
  results/figures/fig_octave_real_erm.png
  results/tables/octave_real_erm.md
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digeye.biomech.fem2d import Elasticity2D, add_bars, invariants, lame, pressure_load, solve
from digeye.biomech.hyperelastic2d import NeoHookean2D, _nl_bars
from digeye.biomech.mesh import LayeredMesh, fill_boundaries
from digeye.biomech.scenarios import MMHG_TO_KPA, scleral_membrane_strain
from digeye.schema import Protocol

OCTAVE_ZIP = Path(r"E:\eyes\data\octave\OCTAVE.zip")
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Spectralis 496 x 1024 B-scan (~3.87 um axial, ~5.86 um lateral for 6 mm scan)
OCTAVE2 = Protocol(
    name="octave2",
    boundaries=("ILM", "RET/RPE", "RPE/BM"),
    layers=("RET", "OS_RPE"),
    long=("Neurosensory Retina", "RPE"),
    inner=("RET",),
    outer=("OS_RPE",),
    px_axial_um=3.87,
    px_lateral_um=5.86,
    slice_pitch_um=240.0,
    n_sub=(8, 2),
)

# Whole-retina / RPE / virtual tissue elastic priors [kPa]
MAT_E = {0: 15.0, 1: 20.0, OCTAVE2.choroid_id: 50.0, OCTAVE2.sclera_id: 3000.0, OCTAVE2.fluid_id: 0.2}
MAT_NU = {0: 0.49, 1: 0.48, OCTAVE2.choroid_id: 0.45, OCTAVE2.sclera_id: 0.48, OCTAVE2.fluid_id: 0.4999}


def extract_boundaries_and_erm(lbl2d: np.ndarray):
    """Extract (3, W) boundaries [ILM, RET/RPE, RPE/BM], fluid mask, and per-column ERM thickness (px)."""
    H, W = lbl2d.shape
    yb = np.full((3, W), np.nan, dtype=np.float32)
    erm_thick_px = np.zeros(W, dtype=np.float32)
    valid = np.zeros(W, dtype=bool)

    for x in range(W):
        col = lbl2d[:, x]
        ret = np.where((col == 6) | (col == 3))[0]      # RET or FLU
        rpe = np.where(col == 5)[0]
        erm = np.where(col == 12)[0]
        if len(ret) >= 5 and len(rpe) >= 2:
            y0 = float(ret[0])
            y1 = float(rpe[0])
            y2 = float(rpe[-1] + 1)
            if y1 > y0 + 3.0 and y2 > y1 + 1.0:
                yb[0, x] = y0
                yb[1, x] = y1
                yb[2, x] = y2
                valid[x] = True
                erm_thick_px[x] = float(len(erm))

    # Trim leading/trailing artifact columns
    idx = np.where(valid)[0]
    j0, j1 = int(idx[0]) + 10, int(idx[-1]) - 10
    yb = fill_boundaries(yb)
    lab_fluid = np.where(lbl2d == 3, OCTAVE2.fluid_id, 0).astype(np.uint8)
    return yb, lab_fluid, erm_thick_px, j0, j1


def solve_linear_real_erm(mesh, fem, E, nu, seg_EA, alpha, iop_mmhg=15.0):
    lam, mu = lame(E, nu)
    eps_s = scleral_membrane_strain(iop_mmhg)
    F = np.zeros(fem.ndof)
    Ft = pressure_load(fem.nodes, mesh.top_nodes, iop_mmhg * MMHG_TO_KPA)
    F[2 * mesh.top_nodes] = Ft[:, 0]
    F[2 * mesh.top_nodes + 1] = Ft[:, 1]

    xc = mesh.x_center
    edge = np.concatenate([mesh.left_nodes, mesh.right_nodes])
    fixed_dofs = np.concatenate([2 * edge, 2 * mesh.bottom_nodes, 2 * mesh.bottom_nodes + 1])
    fixed_vals = np.concatenate([
        eps_s * (fem.nodes[edge, 0] - xc),
        eps_s * (fem.nodes[mesh.bottom_nodes, 0] - xc),
        np.zeros(len(mesh.bottom_nodes)),
    ])

    K = fem.assemble(lam, mu)
    active = seg_EA > 0
    if active.any():
        n1 = mesh.top_nodes[:-1][active]
        n2 = mesh.top_nodes[1:][active]
        K, F = add_bars(K, F, fem.nodes, n1, n2, seg_EA[active], alpha)
    u = solve(K, F, fixed_dofs, fixed_vals)
    return dict(u=u, sig=fem.stresses(u, lam, mu), eps=fem.strains(u))


def solve_nh_real_erm(mesh, nh, E, nu, seg_EA, alpha, iop_mmhg=15.0, n_steps=6):
    lam, mu = lame(E, nu)
    eps_s = scleral_membrane_strain(iop_mmhg)
    xc = mesh.x_center
    edge = np.concatenate([mesh.left_nodes, mesh.right_nodes])
    fixed_dofs = np.concatenate([2 * edge, 2 * mesh.bottom_nodes, 2 * mesh.bottom_nodes + 1])
    fixed_vals_full = np.concatenate([
        eps_s * (nh.nodes[edge, 0] - xc),
        eps_s * (nh.nodes[mesh.bottom_nodes, 0] - xc),
        np.zeros(len(mesh.bottom_nodes)),
    ])
    free = np.ones(nh.ndof, bool)
    free[fixed_dofs] = False
    rf = np.where(free)[0]

    active = seg_EA > 0
    n1 = mesh.top_nodes[:-1][active]
    n2 = mesh.top_nodes[1:][active]
    EA_act = seg_EA[active]
    p_full = iop_mmhg * MMHG_TO_KPA

    u = np.zeros(nh.ndof)
    s = 0.0
    ds = 1.0 / n_steps
    min_J = 1.0

    def _ext(u_cur, fac):
        F = np.zeros(nh.ndof)
        coords = nh.nodes + u_cur.reshape(-1, 2)
        Ft = pressure_load(coords, mesh.top_nodes, fac * p_full)
        F[2 * mesh.top_nodes] = Ft[:, 0]
        F[2 * mesh.top_nodes + 1] = Ft[:, 1]
        return F

    while s < 1.0 - 1e-12:
        s_next = min(1.0, s + ds)
        u_try = u.copy()
        u_try[fixed_dofs] = s_next * fixed_vals_full
        ok = False
        for it in range(20):
            f_int, K, jmin = nh.internal_force_and_tangent(u_try, lam, mu)
            if f_int is None:
                break
            if len(n1):
                fb, Kb = _nl_bars(nh.nodes, u_try, n1, n2, EA_act, s_next * alpha)
                f_int = f_int + fb
                K = K + Kb
            F_ext = _ext(u_try, s_next)
            res = F_ext - f_int
            rnorm = float(np.linalg.norm(res[rf]))
            fnorm = max(float(np.linalg.norm(F_ext[rf])), float(np.linalg.norm(f_int[rf])), 1e-12)
            if rnorm <= 1e-7 * fnorm or rnorm < 1e-11:
                min_J = jmin
                ok = True
                break
            du_f = spla.spsolve(K[rf][:, rf].tocsc(), res[rf])
            if not np.all(np.isfinite(du_f)):
                break
            step = 1.0
            accepted = False
            for _ in range(8):
                u_c = u_try.copy()
                u_c[rf] += step * du_f
                f_c, _, _ = nh.internal_force_and_tangent(u_c, lam, mu)
                if f_c is not None:
                    if len(n1):
                        fb_c, _ = _nl_bars(nh.nodes, u_c, n1, n2, EA_act, s_next * alpha)
                        f_c = f_c + fb_c
                    r_c = float(np.linalg.norm((_ext(u_c, s_next) - f_c)[rf]))
                    if r_c < rnorm * (1.0 + 1e-3) or step < 0.02:
                        u_try = u_c
                        accepted = True
                        break
                step *= 0.5
            if not accepted:
                break
        if ok:
            u = u_try
            s = s_next
        else:
            ds *= 0.5
            if ds < 1e-4:
                raise RuntimeError(f"Failed to converge at s={s:.4f}")

    sig, eps = nh.stresses_and_strains(u, lam, mu)
    return dict(u=u, sig=sig, eps=eps, min_J=min_J)


def main():
    zf = zipfile.ZipFile(OCTAVE_ZIP)
    erms = sorted(
        n.split("/")[-1][:-4]
        for n in zf.namelist()
        if "Dataset001_OCTAVE/labelsTr/OCTAVE_ERM" in n and n.endswith(".tif")
    )[:10]

    rows = []
    showcase = None

    for idx, case in enumerate(erms):
        img = tifffile.imread(io.BytesIO(zf.read(f"OCTAVE/nnUNet_raw/Dataset001_OCTAVE/imagesTr/{case}_0000.tif")))
        lbl = tifffile.imread(io.BytesIO(zf.read(f"OCTAVE/nnUNet_raw/Dataset001_OCTAVE/labelsTr/{case}.tif")))
        best_s = int(np.argmax((lbl == 12).sum(axis=(1, 2))))
        yb, lab_fl, erm_px, j0, j1 = extract_boundaries_and_erm(lbl[best_s])

        # Downsample laterally by 4 (~23.4 um/col, ~230 cols) for fast, crisp hyperelastic solves
        mesh = LayeredMesh(yb, OCTAVE2, lab_fl, x_step=4, j0=j0, j1=j1, n_choroid=4, n_sclera=4)
        E = np.array([MAT_E[int(k)] for k in mesh.elem_layer], dtype=float)
        nu = np.array([MAT_NU[int(k)] for k in mesh.elem_layer], dtype=float)

        # Real ERM thickness on each top segment -> local EA = E_erm * t_erm
        # E_erm = 5000 kPa (collagenous epiretinal membrane); t_erm in mm
        erm_col_mm = erm_px[mesh.cols] * OCTAVE2.px_axial_um / 1000.0
        seg_t_mm = 0.5 * (erm_col_mm[:-1] + erm_col_mm[1:])
        seg_EA = 5000.0 * seg_t_mm                        # kPa * mm (0 where no ERM!)
        erm_cov_pct = float((seg_t_mm > 0).mean() * 100.0)
        erm_mean_um = float(seg_t_mm[seg_t_mm > 0].mean() * 1000.0) if (seg_t_mm > 0).any() else 0.0
        ret_thick_um = float(mesh.retina_thickness().mean() * 1000.0)

        fem_lin = Elasticity2D(mesh.nodes, mesh.elems)
        fem_nh = NeoHookean2D(mesh.nodes, mesh.elems)

        m_ret = (mesh.elem_layer == 0) & ~mesh.elem_is_fluid
        # Exclude 10% lateral boundary buffer when reporting peak stress
        ec = mesh.elem_col
        m_int = m_ret & (ec >= int(0.1 * mesh.nx)) & (ec <= int(0.9 * mesh.nx))

        res_case = dict(
            case=case, slice=best_s, erm_cov_pct=erm_cov_pct,
            erm_mean_um=erm_mean_um, ret_thick_um=ret_thick_um,
        )
        for alpha in (0.05, 0.10):
            sol_l = solve_linear_real_erm(mesh, fem_lin, E, nu, seg_EA, alpha)
            sol_n = solve_nh_real_erm(mesh, fem_nh, E, nu, seg_EA, alpha, n_steps=6)
            tl, _, _, _ = invariants(sol_l["sig"][..., 0].mean(0), sol_l["sig"][..., 1].mean(0), sol_l["sig"][..., 2].mean(0))
            tn, _, _, _ = invariants(sol_n["sig"][..., 0].mean(0), sol_n["sig"][..., 1].mean(0), sol_n["sig"][..., 2].mean(0))
            tag = int(alpha * 100)
            res_case[f"lin_{tag}"] = float(tl[m_int].max() * 1e3)
            res_case[f"nh_{tag}"] = float(tn[m_int].max() * 1e3)
            res_case[f"minJ_{tag}"] = float(sol_n["min_J"])
            if case == "OCTAVE_ERM_101" and alpha == 0.10:
                showcase = (case, best_s, img[best_s], lbl[best_s], mesh, sol_n, tn)

        rd10 = (res_case["nh_10"] - res_case["lin_10"]) / res_case["lin_10"] * 100.0
        print(
            f"[{idx+1:2d}/10] {case} (s={best_s:2d}) | ERM cov={erm_cov_pct:4.1f}% ({erm_mean_um:4.1f} um) | "
            f"a=10% peak tau: lin={res_case['lin_10']:6.0f} vs nh={res_case['nh_10']:6.0f} Pa ({rd10:+5.1f}%, minJ={res_case['minJ_10']:.3f})",
            flush=True,
        )
        rows.append(res_case)

    # ---- Plot 3-panel figure ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=180)
    case_s, sl_s, img_s, lbl_s, mesh_s, sol_s, tn_s = showcase

    # Panel A: Real OCTAVE ERM B-scan + real ERM/RET/RPE overlay
    ax = axes[0]
    ax.imshow(img_s, cmap="gray", aspect="auto")
    # Highlight ERM (red) and RPE (gold)
    erm_ov = np.zeros((*lbl_s.shape, 4))
    erm_ov[lbl_s == 12] = [0.95, 0.25, 0.25, 0.85]
    erm_ov[lbl_s == 5] = [0.95, 0.78, 0.15, 0.65]
    erm_ov[lbl_s == 3] = [0.20, 0.65, 0.95, 0.80]
    ax.imshow(erm_ov, aspect="auto")
    ax.set_ylim(380, 80)
    ax.set_title(f"A. Real OCTAVE Case ({case_s}, slice {sl_s})\nRed: real ERM | Gold: RPE")
    ax.set_xlabel("A-scan (px)")
    ax.set_ylabel("Depth (px)")

    # Panel B: Neo-Hookean max shear stress on deformed real geometry (retina + RPE)
    ax = axes[1]
    u_def = sol_s["u"].reshape(-1, 2)
    coords = mesh_s.nodes + 3.0 * u_def                   # 3x displacement exaggeration
    m_show = mesh_s.elem_layer <= 1
    from matplotlib.collections import PolyCollection
    polys = coords[mesh_s.elems[m_show]]
    pc = PolyCollection(polys, array=tn_s[m_show], cmap="inferno", edgecolor="none")
    pc.set_clim(0.0, np.percentile(tn_s[m_show], 98))
    ax.add_collection(pc)
    ax.set_xlim(coords[:, 0].min(), coords[:, 0].max())
    y_ret = coords[mesh_s.elems[m_show], 1]
    ax.set_ylim(y_ret.max() + 0.15, y_ret.min() - 0.15)
    ax.set_xlabel("Lateral $x$ (mm)")
    ax.set_ylabel("Depth $y$ (mm)")
    ax.set_title("B. Neo-Hookean $\\tau_{\\max}$ (kPa, $\\alpha=10\\%$, 3$\\times$ disp)")
    cb = fig.colorbar(pc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("Max Shear Stress $\\tau_{\\max}$ (kPa)")

    # Panel C: 10-eye cohort Linear vs Neo-Hookean
    ax = axes[2]
    x_pos = np.arange(len(rows))
    w = 0.36
    ax.bar(x_pos - w / 2, [r["lin_10"] / 1e3 for r in rows], width=w, color="#4E79A7", label="Linear ($\\alpha=10\\%$)")
    ax.bar(x_pos + w / 2, [r["nh_10"] / 1e3 for r in rows], width=w, color="#E15759", label="Neo-Hookean ($\\alpha=10\\%$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r["case"].replace("OCTAVE_ERM_", "E") for r in rows], fontsize=8)
    ax.set_xlabel("Real OCTAVE ERM Eyes ($n=10$)")
    ax.set_ylabel("Peak Retinal Shear Stress $\\tau_{\\max}$ (kPa)")
    ax.set_title("C. 10 Real ERM Eyes: Linear vs Neo-Hookean")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_octave_real_erm.png", dpi=200)
    plt.close(fig)

    # ---- Markdown table ----
    lines = [
        "# Real ERM Cohort Biomechanics (OCTAVE, n = 10 eyes)",
        "",
        "| Case | Slice | ERM Coverage (%) | ERM Thick ($\\mu$m) | Retina Thick ($\\mu$m) | Linear $\\alpha=10\\%$ Peak $\\tau$ (Pa) | Neo-Hookean $\\alpha=10\\%$ Peak $\\tau$ (Pa) | Rel. Diff | $\\min J$ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        rd = (r["nh_10"] - r["lin_10"]) / r["lin_10"] * 100.0
        lines.append(
            f"| {r['case']} | {r['slice']} | {r['erm_cov_pct']:.1f} | {r['erm_mean_um']:.1f} | "
            f"{r['ret_thick_um']:.1f} | {r['lin_10']:.0f} | {r['nh_10']:.0f} | {rd:+.1f}% | {r['minJ_10']:.3f} |"
        )
    mean_lin = np.mean([r["lin_10"] for r in rows])
    mean_nh = np.mean([r["nh_10"] for r in rows])
    mean_rd = (mean_nh - mean_lin) / mean_lin * 100.0
    lines.append(
        f"| **Mean (n=10)** | — | **{np.mean([r['erm_cov_pct'] for r in rows]):.1f}** | "
        f"**{np.mean([r['erm_mean_um'] for r in rows]):.1f}** | **{np.mean([r['ret_thick_um'] for r in rows]):.1f}** | "
        f"**{mean_lin:.0f}** | **{mean_nh:.0f}** | **{mean_rd:+.1f}%** | **{np.min([r['minJ_10'] for r in rows]):.3f}** |"
    )
    (TAB_DIR / "octave_real_erm.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved fig_octave_real_erm.png and octave_real_erm.md")


if __name__ == "__main__":
    main()
