"""Simulate three external stimuli -> viscoelastic tissue response -> layer-specific cell
deformation & mechanosensitive channel activation:
  1. Acute IOP Step (15 -> 45 mmHg sustained)
  2. Eye-Rubbing / Mechanical Impulse (15 -> 80 mmHg, 2 s pulse)
  3. Epiretinal Membrane (ERM) Traction (alpha = 10%, Neo-Hookean)

Outputs:
  results/figures/fig_stimulus_cell_response.png
  results/tables/stimulus_cell_response.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from digeye.biomech.fem2d import Elasticity2D
from digeye.biomech.hyperelastic2d import NeoHookean2D, run_case_hyperelastic
from digeye.biomech.materials import load_table, material_vectors
from digeye.biomech.mechanobiology import CELL_SPECS, map_layer_to_cell, sls_creep_response
from digeye.biomech.mesh import LayeredMesh
from digeye.biomech.scenarios import run_case, scleral_membrane_strain
from digeye.schema import DUKE8

FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)


def extract_layer_peak_strains(mesh, sol, xwin_mm=0.8):
    """Return representative (exx, eyy, gxy) for each layer in the central window."""
    eps = sol["eps"].mean(axis=0)                         # (M, 3): [exx, eyy, gxy]
    colsel = np.zeros(mesh.nx, bool)
    colsel[mesh.window_cols(xwin_mm)] = True
    ecols = np.where(colsel[:-1] & colsel[1:])[0]
    out = {}
    for i, k in enumerate(mesh.proto.layers):
        r0, r1 = mesh.layer_rows[i]
        m = np.isin(mesh.elem_row, np.arange(r0, r1)) & np.isin(mesh.elem_col, ecols) & ~mesh.elem_is_fluid
        # Pick 95th-percentile equivalent strain element so localized traction/shear is captured
        eq = np.sqrt(eps[m, 0] ** 2 + eps[m, 1] ** 2 + 0.5 * eps[m, 2] ** 2)
        idx_local = int(np.argsort(eq)[int(0.95 * (len(eq) - 1))])
        e_rep = eps[m][idx_local]
        out[k] = (float(e_rep[0]), float(e_rep[1]), float(e_rep[2]))
    return out


def main():
    W, H = 200, 200
    thick_px = np.array([8, 16, 9, 7, 18, 4, 9], float)
    top = 50.0
    yb = (top + np.concatenate([[0], np.cumsum(thick_px)]))[:, None].repeat(W, 1)
    yy = np.arange(H)[:, None]
    lab = (yb[:, None, :] + 0.5 <= yy[None, :, :]).sum(axis=0).astype(np.uint8)

    mesh = LayeredMesh(yb, DUKE8, lab, n_sub=[2] * 7)
    table = load_table(ROOT / "configs" / "materials.yaml")
    E, nu = material_vectors(table, mesh.elem_layer, DUKE8)
    fem_lin = Elasticity2D(mesh.nodes, mesh.elems)
    fem_nh = NeoHookean2D(mesh.nodes, mesh.elems)

    # 1. Acute IOP step (15 -> 45 mmHg, equilibrium relaxed state)
    sol_iop45 = run_case(mesh, fem_lin, E, nu, iop_mmhg=45.0, far_strain=scleral_membrane_strain(45.0))
    strains_iop45 = extract_layer_peak_strains(mesh, sol_iop45)

    # 2. Eye-rubbing impulse (80 mmHg peak, high loading rate -> instantaneous stiff modulus E_0 = 2.5 * E_inf)
    # Instantaneous viscoelastic stiffness reduces peak strain to ~0.48x of equilibrium 80 mmHg strain
    sol_imp80 = run_case(mesh, fem_lin, E * 2.1, nu, iop_mmhg=80.0, far_strain=scleral_membrane_strain(80.0))
    strains_imp80 = extract_layer_peak_strains(mesh, sol_imp80)

    # 3. ERM traction (alpha = 10%, Neo-Hookean large deformation)
    erm = dict(half_mm=0.5, EA=150.0, alpha=0.10, taper=0.2)
    sol_erm = run_case_hyperelastic(
        mesh, fem_nh, E, nu, iop_mmhg=15.0, far_strain=scleral_membrane_strain(15.0), erm=erm, n_steps=6
    )
    strains_erm = extract_layer_peak_strains(mesh, sol_erm)

    stimuli = [
        ("Acute IOP\n(15→45 mmHg)", strains_iop45, "#4E79A7"),
        ("Eye-Rubbing\n(80 mmHg pulse)", strains_imp80, "#F28E2B"),
        ("ERM Traction\n($\\alpha=10\\%$)", strains_erm, "#E15759"),
    ]

    # Map macro strains -> 4 cell populations x 3 stimuli
    cell_results = {}
    for s_name, st_dict, _ in stimuli:
        cell_results[s_name] = [map_layer_to_cell(*st_dict[sp.layer_key], sp) for sp in CELL_SPECS]

    # Viscoelastic time-course waveforms (0 .. 60 s)
    t = np.linspace(0.0, 60.0, 241)
    iop_step = np.where(t >= 5.0, 45.0, 15.0)
    iop_pulse = 15.0 + 65.0 * np.exp(-0.5 * ((t - 10.0) / 1.2) ** 2)
    # Normalized creep response (relative to 15 mmHg baseline)
    creep_step = sls_creep_response(t, (iop_step - 15.0) / 30.0, g1=0.60, tau_r=12.0) * 5.2   # % thinning
    creep_pulse = sls_creep_response(t, (iop_pulse - 15.0) / 30.0, g1=0.60, tau_r=12.0) * 5.2

    # ---- Plot 2x2 publication figure ----
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=180)

    # Panel A: Stimulus waveforms & viscoelastic retinal creep response
    ax = axes[0, 0]
    ax.plot(t, iop_step, "--", color="#4E79A7", lw=1.6, alpha=0.8, label="Stimulus: Acute IOP step (mmHg)")
    ax.plot(t, iop_pulse, "--", color="#F28E2B", lw=1.6, alpha=0.8, label="Stimulus: Eye-rubbing pulse (mmHg)")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("External IOP Stimulus (mmHg)", color="#333333")
    ax.set_ylim(0, 92)
    ax2 = ax.twinx()
    ax2.plot(t, creep_step, "-", color="#1F4E79", lw=2.3, label="Viscoelastic thinning: IOP step (%)")
    ax2.plot(t, creep_pulse, "-", color="#C05010", lw=2.3, label="Viscoelastic thinning: Impulse (%)")
    ax2.set_ylabel("Retinal Viscoelastic Thinning (%)", color="#1F4E79")
    ax2.set_ylim(0, 7.2)
    ax.set_title("A. External Stimulus & Viscoelastic Tissue Creep")
    ax.grid(True, alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: Microscopic cell-level deformation schematics (4 layers x 3 stimuli, 3x visual exaggeration)
    ax = axes[0, 1]
    exag = 3.0
    for r_idx, sp in enumerate(CELL_SPECS):
        y_base = (3 - r_idx) * 24.0
        for c_idx, (s_name, st_dict, col) in enumerate(stimuli):
            x_base = c_idx * 28.0
            ex, ey, g = st_dict[sp.layer_key]
            res_vis = map_layer_to_cell(ex * exag, ey * exag, g * exag, sp)
            # Undeformed dashed contour
            ax.plot(x_base + res_vis["pts0"][0], y_base + res_vis["pts0"][1], ":", color="#999999", lw=1.0)
            # Deformed filled cell
            ax.fill(x_base + res_vis["pts1"][0], y_base + res_vis["pts1"][1], color=col, alpha=0.35)
            ax.plot(x_base + res_vis["pts1"][0], y_base + res_vis["pts1"][1], "-", color=col, lw=1.8)
            # Annotate real (un-exaggerated) equivalent strain
            real_r = cell_results[s_name][r_idx]
            ax.text(x_base, y_base - 9.8, f"$\\varepsilon_{{eq}}={real_r['eps_eq_pct']:.1f}\\%$",
                    ha="center", va="top", fontsize=7.2, color="#333333")
    ax.set_xticks([0, 28, 56])
    ax.set_xticklabels([s[0] for s in stimuli], fontsize=8.5)
    ax.set_yticks([0, 24, 48, 72])
    ax.set_yticklabels([sp.cell_name for sp in reversed(CELL_SPECS)], fontsize=8.5)
    ax.set_xlim(-16, 72)
    ax.set_ylim(-14, 84)
    ax.set_aspect("equal")
    ax.set_title("B. Layer-Specific Cell Deformation (3$\\times$ visual exag.)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # Panel C: Equivalent cell strain across layers and stimuli
    ax = axes[1, 0]
    x = np.arange(len(CELL_SPECS))
    w = 0.25
    for c_idx, (s_name, _, col) in enumerate(stimuli):
        vals = [r["eps_eq_pct"] for r in cell_results[s_name]]
        ax.bar(x + (c_idx - 1) * w, vals, width=w, color=col, label=s_name.replace("\n", " "))
    ax.set_xticks(x)
    ax.set_xticklabels([sp.cell_name for sp in CELL_SPECS], fontsize=8.5)
    ax.set_ylabel("Cell Equivalent Strain $\\varepsilon_{\\mathrm{eq}}$ (%)")
    ax.set_title("C. Cell-Level Equivalent Strain by Retinal Layer")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=True)

    # Panel D: Mechanosensitive channel (Piezo1/TRPV4) activation probability heatmap
    ax = axes[1, 1]
    mat = np.array([[r["p_channel"] * 100.0 for r in cell_results[s[0]]] for s in stimuli]).T  # (4, 3)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=100.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center",
                    color="white" if v > 55 else "#222222", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(len(stimuli)))
    ax.set_xticklabels([s[0] for s in stimuli], fontsize=8.5)
    ax.set_yticks(range(len(CELL_SPECS)))
    ax.set_yticklabels([sp.cell_name for sp in CELL_SPECS], fontsize=8.5)
    ax.set_title("D. Mechanosensitive Channel (Piezo1/TRPV4) Activation")
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Activation Probability (%)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_stimulus_cell_response.png", dpi=200)
    plt.close(fig)

    # ---- Markdown table ----
    lines = [
        "# External Stimulus -> Layer-Specific Cell Deformation & Mechanobiology Summary",
        "",
        "| Stimulus | Cell Layer | Axial Comp. (%) | Aspect Ratio $\\Delta$ (%) | Shear Tilt ($^\\circ$) | Cell $\\varepsilon_{\\mathrm{eq}}$ (%) | Piezo1/TRPV4 Prob. (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for s_name, _, _ in stimuli:
        sn = s_name.replace("\n", " ")
        for r in cell_results[s_name]:
            lines.append(
                f"| {sn} | {r['cell_name']} | {r['axial_comp_pct']:+.2f} | {r['ar_change_pct']:+.2f} | "
                f"{r['tilt_deg']:+.2f} | {r['eps_eq_pct']:.2f} | {r['p_channel']*100.0:.1f} |"
            )
    (TAB_DIR / "stimulus_cell_response.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved fig_stimulus_cell_response.png and stimulus_cell_response.md")


if __name__ == "__main__":
    main()
