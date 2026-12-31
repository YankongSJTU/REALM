"""Run and plot:
  (1) Neo-Hookean hyperelastic vs linear elasticity comparison (ERM traction & axial stretch)
  (2) Axisymmetric Optic Nerve Head (ONH) / Lamina Cribrosa glaucoma parametric study

Outputs:
  results/figures/fig_hyperelastic_vs_linear.png
  results/figures/fig_onh_glaucoma.png
  results/tables/hyperelastic_vs_linear.md
  results/tables/onh_glaucoma.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digeye.biomech.fem2d import Elasticity2D
from digeye.biomech.hyperelastic2d import NeoHookean2D, run_case_hyperelastic
from digeye.biomech.materials import load_table, material_vectors
from digeye.biomech.mesh import LayeredMesh
from digeye.biomech.onh import (
    AxisymmetricElasticity2D,
    ONHMesh,
    REGION_IDS,
    run_onh_case,
    summarise_onh,
)
from digeye.biomech.scenarios import run_case, scleral_membrane_strain, summarise
from digeye.schema import DUKE8

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def run_hyperelastic_study():
    W, H = 200, 200
    thick_px = np.array([8, 16, 9, 7, 18, 4, 9], float)  # 7 layers ~ 275 um
    top = 50.0
    yb = (top + np.concatenate([[0], np.cumsum(thick_px)]))[:, None].repeat(W, 1)
    yy = np.arange(H)[:, None]
    lab = (yb[:, None, :] + 0.5 <= yy[None, :, :]).sum(axis=0).astype(np.uint8)

    mesh = LayeredMesh(yb, DUKE8, lab, n_sub=[2] * 7)
    table = load_table(ROOT / "configs" / "materials.yaml")
    E, nu = material_vectors(table, mesh.elem_layer, DUKE8)
    fem_lin = Elasticity2D(mesh.nodes, mesh.elems)
    fem_nh = NeoHookean2D(mesh.nodes, mesh.elems)
    eps_s = scleral_membrane_strain(15.0)
    xwin = 0.8

    # 1. ERM contraction sweep: alpha = 2% .. 12%
    alphas = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
    erm_rows = []
    for a in alphas:
        erm = dict(half_mm=0.5, EA=150.0, alpha=a, taper=0.2)
        s_lin = summarise(mesh, fem_lin, E, nu, run_case(mesh, fem_lin, E, nu, iop_mmhg=15.0, far_strain=eps_s, erm=erm), xwin_mm=xwin)
        sol_nh = run_case_hyperelastic(mesh, fem_nh, E, nu, iop_mmhg=15.0, far_strain=eps_s, erm=erm, n_steps=6)
        s_nh = summarise(mesh, fem_lin, E, nu, sol_nh, xwin_mm=xwin)
        print(f"  ERM alpha={a*100:4.1f}%: lin={s_lin['taumax_RNFL_peak_Pa']:.0f} Pa, nh={s_nh['taumax_RNFL_peak_Pa']:.0f} Pa", flush=True)
        erm_rows.append(dict(
            alpha_pct=a * 100.0,
            rnfl_tau_lin=s_lin["taumax_RNFL_peak_Pa"],
            rnfl_tau_nh=s_nh["taumax_RNFL_peak_Pa"],
            if0_lin=s_lin["if0_tau_peak_Pa"],
            if0_nh=s_nh["if0_tau_peak_Pa"],
            min_J=sol_nh["min_J"],
        ))

    # 2. Axial stretch sweep: far_strain = 2% .. 20%
    stretches = [0.02, 0.05, 0.10, 0.15, 0.20]
    str_rows = []
    for st in stretches:
        s_lin = summarise(mesh, fem_lin, E, nu, run_case(mesh, fem_lin, E, nu, iop_mmhg=15.0, far_strain=st), xwin_mm=xwin)
        sol_nh = run_case_hyperelastic(mesh, fem_nh, E, nu, iop_mmhg=15.0, far_strain=st, n_steps=5)
        s_nh = summarise(mesh, fem_lin, E, nu, sol_nh, xwin_mm=xwin)
        print(f"  Stretch {st*100:4.1f}%: lin_dh={s_lin['thick_retina_pct']:.2f}%, nh_dh={s_nh['thick_retina_pct']:.2f}%", flush=True)
        str_rows.append(dict(
            stretch_pct=st * 100.0,
            thick_lin=s_lin["thick_retina_pct"],
            thick_nh=s_nh["thick_retina_pct"],
            rnfl_tau_lin=s_lin["taumax_RNFL_Pa"],
            rnfl_tau_nh=s_nh["taumax_RNFL_Pa"],
        ))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    ax = axes[0]
    a_x = [r["alpha_pct"] for r in erm_rows]
    ax.plot(a_x, [r["rnfl_tau_lin"] / 1e3 for r in erm_rows], "o--", color="#4E79A7", lw=2, label="Linear: RNFL peak $\\tau_{\\max}$")
    ax.plot(a_x, [r["rnfl_tau_nh"] / 1e3 for r in erm_rows], "o-", color="#E15759", lw=2.2, label="Neo-Hookean: RNFL peak $\\tau_{\\max}$")
    ax.plot(a_x, [r["if0_lin"] / 1e3 for r in erm_rows], "s--", color="#76B7B2", lw=1.6, label="Linear: ILM-RNFL interface shear")
    ax.plot(a_x, [r["if0_nh"] / 1e3 for r in erm_rows], "s-", color="#F28E2B", lw=1.8, label="Neo-Hookean: ILM-RNFL interface shear")
    rel_12 = (erm_rows[-1]["rnfl_tau_nh"] - erm_rows[-1]["rnfl_tau_lin"]) / erm_rows[-1]["rnfl_tau_lin"] * 100.0
    ax.annotate(
        f"+{rel_12:.1f}% vs linear\nat $\\alpha=12\\%$",
        xy=(12.0, erm_rows[-1]["rnfl_tau_nh"] / 1e3),
        xytext=(7.2, erm_rows[-1]["rnfl_tau_nh"] / 1e3 * 0.92),
        arrowprops=dict(arrowstyle="->", color="#E15759", lw=1.2),
        fontsize=9, color="#B03032", fontweight="bold",
    )
    ax.set_xlabel("ERM Contraction Strain $\\alpha$ (%)")
    ax.set_ylabel("Peak Shear Stress (kPa)")
    ax.set_title("A. ERM Traction: Linear vs Neo-Hookean")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=True)

    ax = axes[1]
    s_x = [r["stretch_pct"] for r in str_rows]
    ax.plot(s_x, [r["rnfl_tau_lin"] / 1e3 for r in str_rows], "o--", color="#4E79A7", lw=2, label="Linear: RNFL mean $\\tau_{\\max}$")
    ax.plot(s_x, [r["rnfl_tau_nh"] / 1e3 for r in str_rows], "o-", color="#E15759", lw=2.2, label="Neo-Hookean: RNFL mean $\\tau_{\\max}$")
    ax2 = ax.twinx()
    ax2.plot(s_x, [r["thick_lin"] for r in str_rows], "^--", color="#59A14F", lw=1.6, alpha=0.85, label="Linear: Retina $\\Delta h$ (%)")
    ax2.plot(s_x, [r["thick_nh"] for r in str_rows], "^-", color="#2F6B28", lw=1.8, alpha=0.85, label="Neo-Hookean: Retina $\\Delta h$ (%)")
    ax.set_xlabel("Imposed Far-Field Axial Stretch (%)")
    ax.set_ylabel("RNFL Mean Max Shear Stress (kPa)", color="#B03032")
    ax2.set_ylabel("Retinal Thickness Change (%)", color="#2F6B28")
    ax.set_title("B. Large Axial Stretch: Stress & Thinning")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hyperelastic_vs_linear.png", dpi=200)
    plt.close(fig)

    # Markdown table
    lines = [
        "# Neo-Hookean Hyperelastic vs Linear Elasticity Comparison",
        "",
        "## 1. ERM Traction (IOP = 15 mmHg, EA = 150 kPa·mm, half-width = 0.6 mm)",
        "",
        "| ERM $\\alpha$ (%) | Linear RNFL peak $\\tau$ (Pa) | Neo-Hookean RNFL peak $\\tau$ (Pa) | Rel. Diff (%) | Linear ILM-RNFL shear (Pa) | Neo-Hookean ILM-RNFL shear (Pa) | $\\min J$ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in erm_rows:
        rd = (r["rnfl_tau_nh"] - r["rnfl_tau_lin"]) / r["rnfl_tau_lin"] * 100.0
        lines.append(
            f"| {r['alpha_pct']:.0f} | {r['rnfl_tau_lin']:.1f} | {r['rnfl_tau_nh']:.1f} | {rd:+.1f}% | "
            f"{r['if0_lin']:.1f} | {r['if0_nh']:.1f} | {r['min_J']:.3f} |"
        )
    lines += [
        "",
        "## 2. Far-Field Axial Stretch (IOP = 15 mmHg)",
        "",
        "| Stretch (%) | Linear $\\Delta h$ (%) | Neo-Hookean $\\Delta h$ (%) | Linear RNFL mean $\\tau$ (Pa) | Neo-Hookean RNFL mean $\\tau$ (Pa) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in str_rows:
        lines.append(
            f"| {r['stretch_pct']:.0f} | {r['thick_lin']:.2f} | {r['thick_nh']:.2f} | "
            f"{r['rnfl_tau_lin']:.1f} | {r['rnfl_tau_nh']:.1f} |"
        )
    (TAB_DIR / "hyperelastic_vs_linear.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved hyperelastic study figure & table.")


def run_onh_study():
    mesh = ONHMesh()
    fem = AxisymmetricElasticity2D(mesh.nodes, mesh.elems)

    # 1. IOP x CSFP sweep
    iops = [15.0, 20.0, 25.0, 30.0, 35.0, 45.0]
    csfps = [5.0, 10.0, 15.0]
    pressure_rows = []
    for csf in csfps:
        for iop in iops:
            s = summarise_onh(mesh, fem, run_onh_case(mesh, fem, iop_mmhg=iop, csfp_mmhg=csf))
            pressure_rows.append(s)

    # 2. Sclera vs LC stiffness sweep at IOP=30, CSFP=10
    E_scls = [1000.0, 2000.0, 3000.0, 4500.0, 6000.0]
    E_lcs = [100.0, 300.0, 500.0]
    stiff_grid = np.zeros((len(E_lcs), len(E_scls)))
    for i, elc in enumerate(E_lcs):
        for j, es in enumerate(E_scls):
            s = summarise_onh(
                mesh, fem,
                run_onh_case(mesh, fem, iop_mmhg=30.0, csfp_mmhg=10.0, materials={"PPS": dict(E=es), "LC": dict(E=elc)}),
            )
            stiff_grid[i, j] = s["lc_eps1_peak_pct"]

    # High-IOP field for panel A (mirrored across r=0)
    sol_hi = run_onh_case(mesh, fem, iop_mmhg=35.0, csfp_mmhg=10.0)
    eps = sol_hi["eps"].mean(axis=0)
    e_avg = 0.5 * (eps[:, 0] + eps[:, 1])
    e_rad = np.sqrt((0.5 * (eps[:, 0] - eps[:, 1])) ** 2 + (0.5 * eps[:, 3]) ** 2)
    eps1_pct = np.maximum(e_avg + e_rad, eps[:, 2]) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=180)

    # Panel A: ONH cross-section (mirrored) showing 1st principal strain at IOP=35, CSFP=10
    ax = axes[0]
    coords_def = mesh.nodes + 5.0 * sol_hi["u"].reshape(-1, 2)   # 5x exaggerated deformation
    polys_r = coords_def[mesh.elems]                             # (M, 4, 2)
    polys_l = polys_r.copy()
    polys_l[:, :, 0] *= -1.0
    all_polys = np.concatenate([polys_r, polys_l], axis=0)
    all_vals = np.concatenate([eps1_pct, eps1_pct], axis=0)
    pc = PolyCollection(all_polys, array=all_vals, cmap="magma", edgecolor="none")
    pc.set_clim(0.0, 3.5)
    ax.add_collection(pc)
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(2.2, -0.15)                                      # z points down
    ax.set_aspect("equal")
    ax.set_xlabel("Radial Position $r$ (mm)")
    ax.set_ylabel("Depth $z$ (mm)")
    ax.set_title("A. ONH 1st Principal Strain (IOP=35, 5$\\times$ disp)")
    cb = fig.colorbar(pc, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label("1st Principal Strain (%)")
    # Region annotations
    ax.text(0.0, 0.14, "Optic Cup / PNT", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax.text(0.0, 0.43, "LC", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(1.65, 0.72, "PPS\n(Sclera)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax.text(0.0, 1.35, "Optic Nerve", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    # Panel B: IOP & CSFP -> LC posterior displacement
    ax = axes[1]
    colors = {5.0: "#E15759", 10.0: "#4E79A7", 15.0: "#59A14F"}
    for csf in csfps:
        sub = [r for r in pressure_rows if r["csfp_mmhg"] == csf]
        ax.plot(
            [r["iop_mmhg"] for r in sub],
            [r["lc_post_disp_um"] for r in sub],
            "o-", color=colors[csf], lw=2.0, label=f"CSFP = {csf:.0f} mmHg",
        )
    ax.axvline(21.0, color="gray", ls=":", lw=1.2)
    ax.text(21.6, 12.0, "IOP = 21\nmmHg", fontsize=8, color="gray")
    ax.set_xlabel("Intraocular Pressure IOP (mmHg)")
    ax.set_ylabel("LC Posterior Displacement ($\\mu$m)")
    ax.set_title("B. Trans-Lamina Pressure (IOP $-$ CSFP)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    # Panel C: Sclera vs LC stiffness -> peak LC strain
    ax = axes[2]
    lc_colors = ["#E15759", "#4E79A7", "#59A14F"]
    for i, elc in enumerate(E_lcs):
        ax.plot(
            [e / 1000.0 for e in E_scls],
            stiff_grid[i],
            "s-", color=lc_colors[i], lw=2.0, label=f"$E_{{\\mathrm{{LC}}}}$ = {elc:.0f} kPa",
        )
    ax.set_xlabel("Peripapillary Sclera Modulus $E_{\\mathrm{PPS}}$ (MPa)")
    ax.set_ylabel("Peak LC 1st Principal Strain (%)")
    ax.set_title("C. Scleral Stiffness Dominates LC Strain (IOP=30)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_onh_glaucoma.png", dpi=200)
    plt.close(fig)

    # Markdown table
    lines = [
        "# Optic Nerve Head (ONH) / Lamina Cribrosa Glaucoma Model Summary",
        "",
        "| IOP (mmHg) | CSFP (mmHg) | TLP (mmHg) | LC Posterior Disp ($\\mu$m) | Canal Expansion ($\\mu$m) | LC Peak $\\varepsilon_1$ (%) | LC Insertion Shear (Pa) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in pressure_rows:
        if r["iop_mmhg"] in (15.0, 25.0, 35.0, 45.0):
            lines.append(
                f"| {r['iop_mmhg']:.0f} | {r['csfp_mmhg']:.0f} | {r['tlp_mmhg']:.0f} | "
                f"{r['lc_post_disp_um']:.1f} | {r['canal_expansion_um']:.1f} | "
                f"{r['lc_eps1_peak_pct']:.2f} | {r['lc_insertion_shear_Pa']:.0f} |"
            )
    (TAB_DIR / "onh_glaucoma.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved ONH glaucoma study figure & table.")


if __name__ == "__main__":
    run_hyperelastic_study()
    run_onh_study()
