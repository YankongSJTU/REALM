# -*- coding: utf-8 -*-
"""Assemble paper/supplementary_medIA_v0.md from the result tables (2026-12-28).
Run locally after syncing results/tables and results/review_* from the cluster."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
RV = ROOT / "results" / "review_fe_fixed"
RP = ROOT / "results" / "review_post"


def md(path):
    p = Path(path)
    return p.read_text(encoding="utf-8").strip() if p.exists() else f"(pending: {p.name})"


def table_only(text, skip_header_lines=0):
    lines = [ln for ln in text.splitlines() if ln.startswith("|")]
    return "\n".join(lines) if lines else text


S = []
S.append("# Supplementary Material")
S.append("")
S.append("*REALM: retinal end-to-end automated layered mechanics — a cross-dataset validated segmentation-to-simulation pipeline and a task-based measure of how much segmentation accuracy matters — supplementary tables and figures (draft v0.7, 2026-12-31).*")
S.append("")
S.append("## S1. Finite-deformation solver and real membrane geometry")
S.append("")
S.append("The batch analyses are linear and small-strain. A compressible plane-strain neo-Hookean solver with selective reduced integration, analytic tangent and adaptive Newton–Raphson (Bonet & Wood, 1997) was used to check where linearity fails. Verification: tangent versus finite differences 3.6 × 10⁻¹⁰; 30 % uniaxial stretch versus the analytic solution 2.2 × 10⁻¹³; 0.049 % agreement with the linear model at 15 mmHg. On the foveal B-scan of Subject_01 (membrane half-width 0.6 mm, EA = 150 kPa·mm):")
S.append("")
S.append("*Table S1. Linear versus neo-Hookean response of the foveal B-scan (Subject_01).*")
S.append("")
S.append(table_only(md(T / "hyperelastic_vs_linear.md")))
S.append("")
S.append("On the 10 OCTAVE volumes with a pixel-level membrane annotation (membrane attachment and local thickness taken from the annotation; EA(x) = E_ERM·t_ERM(x), thickness 16.6–49.7 µm, coverage 96.4–100 %; peak-ERM slice of each volume, α = 10 %):")
S.append("")
S.append("*Table S2. Real OCTAVE epiretinal membranes: linear versus neo-Hookean peak RNFL shear (Pa).*")
S.append("")
S.append(table_only(md(T / "octave_real_erm.md")))
S.append("")
S.append("*Fig. S1. Linear versus neo-Hookean response (`fig_hyperelastic_vs_linear`). Fig. S2. Real OCTAVE epiretinal membranes (`fig_octave_real_erm`).*")
S.append("")
S.append("## S2. Axisymmetric optic-nerve-head model")
S.append("")
S.append("Parametric axisymmetric geometry (1,155 nodes) with five regions — prelaminar neural tissue, lamina cribrosa, peripapillary sclera, optic-nerve and pia — linear elastic, under IOP on the intraocular surface and cerebrospinal-fluid pressure (CSFP) in the subarachnoid space; outputs are the posterior displacement of the lamina, the expansion of the scleral canal, the peak first principal strain of the lamina and the shear at the laminar insertion. Material priors: lamina 300 kPa (sweep 100–500), peripapillary sclera 3 MPa, neural tissue 30 kPa; the model's default geometry is used for the two laminar rows of Table 10 of the main text.")
S.append("")
S.append("*Table S3. Lamina cribrosa response to IOP and CSFP (default geometry).*")
S.append("")
S.append(table_only(md(T / "onh_glaucoma.md")))
S.append("")
S.append("*Fig. S3. Axisymmetric optic nerve head model under IOP 35 / CSFP 10 mmHg (`fig_onh_glaucoma`).*")
S.append("")
S.append("## S3. Stimulus → viscoelastic response → cell deformation")
S.append("")
S.append("A standard-linear-solid viscoelastic response is driven by the layer-resolved strain history of the 2-D model; cell-level deformation (axial compression, aspect-ratio change, shear tilt, equivalent strain) is derived from the layer strain with layer-specific cell aspect ratios, and a Piezo1/TRPV4-type channel-activation probability is estimated from the equivalent strain with a sigmoid transfer function. These quantities are order-of-magnitude illustrations of a mechanobiological read-out, not calibrated; they are not used in the main text.")
S.append("")
S.append("*Table S4. Cell-level deformation under the acute IOP and traction stimuli (first rows shown; full table in the project results).*")
S.append("")
S.append("\n".join(ln for ln in md(T / "stimulus_cell_response.md").splitlines() if not ln.startswith("# ")))
S.append("")
S.append("*Fig. S4. Stimulus → viscoelastic response → cell deformation → channel activation (`fig_stimulus_cell_response`).*")
S.append("")
S.append("References cited only in this Supplement: Eshelby JD. The determination of the elastic field of an ellipsoidal inclusion, and related problems. Proc R Soc Lond A. 1957;241:376–396. · Coste B, Mathur J, Schmidt M, et al. Piezo1 and Piezo2 are essential components of distinct mechanically activated cation channels. Science. 2010;330:55–60. · Fung YC. Biomechanics: Mechanical Properties of Living Tissues. 2nd ed. New York: Springer; 1993.")
S.append("")
S.append("## S4. Interface-frame shear versus |τ_xy|")
S.append("")
S.append("Interlaminar shear in the main text is |τ_xy| in the image frame. Rotating the stress tensor into the interface frame (normal n, tangent t of the undeformed boundary row) gives τ_nt = n·σ·t. Foveal B-scans of three eyes, ERM traction 10 %, central ±1.5 mm, mean over the two element rows adjacent to each interface (Pa):")
S.append("")
S.append("*Table S5. Mean interlaminar shear per interface under ERM 10 %: interface-frame τ_nt versus image-frame |τ_xy|.*")
S.append("")
S.append("| boundary | S01 τ_nt | S01 |τ_xy| | S02 τ_nt | S02 |τ_xy| | S08 τ_nt | S08 |τ_xy| |")
S.append("|---|---|---|---|---|---|---|")
try:
    import pandas as pd
    d = pd.read_csv(RV / "C_edge_and_taunt.csv")
    e = d[d.variant.str.contains("ERM10")].set_index("subject")
    names = ["ILM", "NFL/GCL-IPL", "GCL-IPL/INL", "INL/OPL", "OPL/ONL", "ISM/ISE", "ISE/OS", "RPE/BM"]
    for b, nm in enumerate(names):
        cells = []
        for s in ("Subject_01", "Subject_02", "Subject_08"):
            cells += [f"{e.loc[s, f'b{b}_taunt_mean']:.0f}", f"{e.loc[s, f'b{b}_tauxy_mean']:.0f}"]
        S.append(f"| {b} {nm} | " + " | ".join(cells) + " |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("τ_nt is 15–30 % smaller than |τ_xy| at the two inner interfaces, where the interface is inclined and the normal-stress difference is large, and within 3 % at the four outer interfaces; the maxima over the window differ by less than 20 %. Under IOP and stretch (not shown) the two agree within 3 % everywhere except at the ILM on the foveal slope.")
S.append("")
S.append("## S5. Cross-vendor probe on GAMMA (Topcon; no layer reference)")
S.append("")
S.append("GAMMA (Wu et al., 2023; Topcon DRI OCT Triton, 200 subjects with a glaucoma grade but no layer annotation; three volumes used—one normal, one early and one mid-advanced glaucoma eye) has no layer reference, so the zero-shot transfer to a second scanner can only be inspected. *Fig. S5* (`fig_gamma_crossvendor`) overlays the boundaries predicted by three Duke fold models on example B-scans; the lines do not follow the Topcon layer structure consistently (Table 5c of the main text gives the quantitative zero-shot probe on the Bioptigen IOVS-2012 release; GAMMA cannot be scored). The figure documents a qualitative negative result, not a validation.")
S.append("")
S.append("*Fig. S5. Cross-vendor probe on GAMMA: zero-shot boundaries from three Duke fold models on example B-scans (`fig_gamma_crossvendor`). No layer reference exists for this dataset; the figure documents a qualitative negative result.*")
S.append("")
S.append("## S6. Mesh dependence of the peak cyst-wall stress, fixed-radius measures, and the segmentation artefacts behind the first analysis")
S.append("")
S.append("Eight B-scans with the largest cyst-wall shear (two per eye: 02, 04, 08, 09; predicted geometry after the spike guard, degenerate elements excluded) were re-meshed with uniform h-refinement (lateral spacing / 2 and / 4, element rows × 2 and × 4; same geometry) and, before the guard was introduced, with Gaussian rounding of the fluid mask (σ = 1, 2, 3 px at level 0). Table S6a gives the raw statistics after the guard; Table S6b the first-round values before it (spikes and collapsed-layer elements included), kept for transparency.")
S.append("")
S.append("*Table S6a. Cyst-wall shear statistics under 10 % stretch and ERM 10 % versus refinement level, after the spike guard (Pa; mean over the eight B-scans).*")
S.append("")
S.append("| case | level | DOFs | n cyst-wall elements | mean | P95 | P99 | peak |")
S.append("|---|---|---|---|---|---|---|---|")
d = pd.read_csv(RV / "D_convergence.csv")
if "error" in d:
    d = d[d.error.isna()]
for _, r in d.groupby(["case", "level"]).agg(dof=("dof", "mean"), n=("cw_n", "mean"), mean=("cw_mean", "mean"), p95=("cw_p95", "mean"), p99=("cw_p99", "mean"), peak=("cw_peak", "mean")).reset_index().iterrows():
    S.append(f"| {r['case']} | {int(r['level'])} | {int(r['dof']):,} | {int(r['n'])} | {r['mean']:.0f} | {r['p95']:.0f} | {r['p99']:.0f} | {r['peak']:.0f} |")
S.append("")
S.append("*Table S6b. First-round values (before the spike guard; collapsed-layer elements included): level 0 / 1 / 2, stretch 10 %.*")
S.append("")
S.append("| statistic | level 0 (33k DOFs) | level 1 (109k) | level 2 (388k) | Gaussian rounding σ = 1 / 2 / 3 px at level 0 (peak) |")
S.append("|---|---|---|---|---|")
S.append("| mean | 413 | 510 | 463 | 412 / 412 / 416 |")
S.append("| P95 | 666 | 986 | 1106 | 1103 / 1103 / 1167 |")
S.append("| P99 | 1089 | 4112 | 3495 | 3239 / 3277 / 3376 |")
S.append("| peak | 2335 | 8992 | 7238 | 2339 / 2302 / 2313 |")
S.append("")
S.append("*Table S6c. Fixed-physical-radius neighbourhood averages of the in-plane maximum shear (area-weighted mean over the non-degenerate retinal solid elements within r of each cyst-wall element; max / P95 / mean over the cyst-wall elements of that average), same eight B-scans, stretch 10 %, after the guard.*")
S.append("")
S.append("| r | statistic | level 0 | level 1 | level 2 | change 0 → 2 |")
S.append("|---|---|---|---|---|---|")
try:
    g = pd.read_csv(RV / "G_neighbourhood_convergence.csv"); g = g[g.case == "Axial stretch +10%"]
    gg = g.groupby("level")[["dof", "nb50_mean", "nb50_p95", "nb50_max", "nb100_mean", "nb100_p95", "nb100_max"]].mean()
    for r_, pre in (("50 µm", "nb50"), ("100 µm", "nb100")):
        for stat, lab in (("max", "largest"), ("p95", "P95"), ("mean", "mean")):
            a, b_, c = gg.loc[0, f"{pre}_{stat}"], gg.loc[1, f"{pre}_{stat}"], gg.loc[2, f"{pre}_{stat}"]
            S.append(f"| {r_} | {lab} | {a:.0f} | {b_:.0f} | {c:.0f} | {100 * (c / a - 1):+.0f} % |")
    S.append("")
    S.append("*Table S6d. Per eye (largest B-scan): largest 50-µm and 100-µm averages at the three levels, and the raw single-element peak.*")
    S.append("")
    top = d[d.case == "Axial stretch +10%"].sort_values("cw_peak", ascending=False).groupby(["subject", "level"]).head(1).set_index(["subject", "level"])
    tn = g.sort_values("nb50_max", ascending=False).groupby(["subject", "level"]).head(1).set_index(["subject", "level"])
    S.append("| eye | 50-µm largest L0 / L1 / L2 (Pa) | 100-µm largest L0 / L1 / L2 | raw peak L0 / L1 / L2 |")
    S.append("|---|---|---|---|")
    for subj in sorted(set(x[0] for x in tn.index)):
        row = [subj[-2:]]
        for col in ("nb50_max", "nb100_max"):
            row.append(" / ".join(f"{tn.loc[(subj, lv), col]:.0f}" for lv in (0, 1, 2)))
        row.append(" / ".join(f"{top.loc[(subj, lv), 'cw_peak']:.0f}" for lv in (0, 1, 2)))
        S.append("| " + " | ".join(row) + " |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("The raw single-element peak still grows under refinement (×1.5 over two levels, at genuine concave cyst corners); the fixed-radius averages are converged to within 3 % (mean) and 18–24 % (largest value) over two levels, and to 2 % for the eye with the roundest cysts.")
S.append("")
S.append("*Fig. S6. Deformed mesh and in-plane maximum shear around the cyst-wall element with the largest shear (eyes 02 and 08; production mesh and 2× refined) (`fig_mesh_zoom`); raw statistics, fixed-radius averages, the two eyes at every level, and the geometry-source experiment (`fig_mesh_convergence`).*")
S.append("")
S.append("**The artefacts behind the first analysis.** *Table S6e* inspects the B-scans that carried the largest first-round peaks: fluid Dice in that B-scan, number of connected fluid components in the grader's and the predicted mask, the boundary error, the layer and the geometry of the element that carried the peak, and whether it is a collapsed-layer (degenerate) element. *Fig. S7* (`qc_fluid_column`) overlays grader (green) and predicted (yellow = agreement, red = predicted only) fluid and the boundaries: in Subject_02 slice 50 the predicted inner boundaries (cyan) drop to the image margin over six A-scans — the 'fluid column' and the tissue bridge of the first analysis.")
S.append("")
S.append("*Table S6e. Artifacts: the element that carried the largest cyst-wall peak in the first-round B-scans (predicted geometry before the guard).*")
S.append("")
S.append("| eye / slice | fluid Dice | fluid components grader / predicted | boundary error (px) | first-round peak (Pa) | peak element: layer | degenerate | height (µm) | width (µm) |")
S.append("|---|---|---|---|---|---|---|---|---|")
try:
    i_ = pd.read_csv(RV / "I_fluid_column_check.csv")
    for _, r in i_.iterrows():
        S.append(f"| {r['subject'][-2:]} / {int(r['slice'])} | {r['fluid_dice']:.2f} | {int(r['n_components_gt'])} / {int(r['n_components_pred'])} | {r['boundary_mad_px']:.1f} | {r['cw_peak_Pa']:.0f} | {int(r['peak_elem_layer'])} | {bool(r['peak_elem_degenerate'])} | {r['peak_elem_height_um']:.2f} | {r['peak_elem_width_um']:.1f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Fig. S7. Grader (green) versus predicted fluid (yellow = agreement, red = predicted only) and boundaries (green = grader 1, cyan dashed = predicted) on the B-scans with the largest first-round peaks (`qc_fluid_column`).*")
S.append("")
S.append("## S7. Geometry source: manual boundaries as stored, smoothed, refined; predicted boundaries")
S.append("")
S.append("All 110 annotated B-scans, ERM 10 % and stretch 10 %; means over B-scans. Manual boundaries are stored as integer rows (MATLAB 1-based) and carry a per-A-scan jitter of 0.3 px (mean absolute second difference of the three inner boundaries) against 0.15 px for the predicted boundaries.")
S.append("")
S.append("*Table S7. Manual (grader 1) boundaries as stored, Gaussian-smoothed along x (σ = 1, 2 px) and 2× refined, versus predicted boundaries.*")
S.append("")
S.append("| case | geometry | DOFs | inner-boundary roughness (px) | thickening (%) | ILM-interface peak (Pa) | NFL/GCL peak (Pa) | cyst-wall mean (Pa) | cyst-wall peak (Pa) | inner − outer strain (points) | RNFL (%) | GCC (%) | ONL+IS (%) |")
S.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
try:
    f = pd.read_csv(RV / "F_manual_smoothing.csv")
    fm = f.groupby(["case", "source"])[["dof", "rough_inner_px", "thick", "if0_peak", "if1_peak", "cw_mean", "cw_peak", "dstrain", "thick_RNFL", "thick_GCC", "thick_ONL"]].mean()
    for case in ("Axial stretch +10%", "ERM traction 10%"):
        for src in ("gt", "gt_smooth1", "gt_smooth2", "gt_ref1", "pred", "pred_ref1"):
            r = fm.loc[(case, src)]
            S.append(f"| {case} | {src} | {int(r['dof']):,} | {r['rough_inner_px']:.2f} | {r['thick']:+.2f} | {r['if0_peak']:.0f} | {r['if1_peak']:.0f} | {r['cw_mean']:.0f} | {r['cw_peak']:.0f} | {r['dstrain']:+.2f} | {r['thick_RNFL']:+.2f} | {r['thick_GCC']:+.2f} | {r['thick_ONL']:+.2f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Table S7a. Geometry swap (110 annotated B-scans): manual (grader 1, as stored) and predicted boundaries (after the spike guard) combined with each other's fluid mask.*")
S.append("")
S.append("| case | boundaries + fluid | thickening (%) | peak interlaminar shear (Pa) | cyst-wall mean (Pa) | cyst-wall P95 (Pa) | cyst-wall P99 (Pa) | cyst-wall peak (Pa) | inner − outer strain (points) |")
S.append("|---|---|---|---|---|---|---|---|---|")
try:
    sw = pd.read_csv(RV / "E_geometry_swap.csv")
    for case in ("Axial stretch +10%", "ERM traction 10%"):
        for src, lab in (("gt_b+gt_f", "manual + manual"), ("gt_b+pred_f", "manual + predicted"), ("pred_b+gt_f", "predicted + manual"), ("pred_b+pred_f", "predicted + predicted")):
            r = sw[(sw.case == case) & (sw.source == src)].mean(numeric_only=True)
            S.append(f"| {case} | {lab} | {r['thick']:+.2f} | {r['if_peak']:.0f} | {r['cw_mean']:.0f} | {r['cw_p95']:.0f} | {r['cw_p99']:.0f} | {r['cw_peak']:.0f} | {r['dstrain']:+.2f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("Swapping the fluid masks changes the traction-averaged outputs (thickening, peak interlaminar shear, inner–outer strain) by less than 7 %, but the cyst-wall peak by 11–20 % and its P95/P99 by 4–17 %: the local wall stress depends on the fluid outline as much as on the layer boundaries, and the manual-versus-predicted difference of the wall stress (P95 413 vs 261 Pa under ERM; 472 vs 502 Pa under stretch) is a systematic segmentation effect that the ensemble variance does not capture.")

S.append("")
S.append("*Table S7b. Dissection of the roughness effect under ERM 10 % (110 annotated B-scans): manual boundaries as stored, smoothed (all / ILM only / inner four / outer four), predicted boundaries, and predicted boundaries rounded to integer rows. Bar statistics: inclination of the membrane bars (mean, 90th percentile), mean cos²θ (tangential-stiffness factor).*")
S.append("")
S.append("| geometry | thickening (%) | ILM-interface peak (Pa) | NFL/GCL peak (Pa) | inner-layer strain (%) | inner − outer strain (points) | bar inclination mean / P90 (°) | mean cos²θ |")
S.append("|---|---|---|---|---|---|---|---|")
try:
    h = pd.read_csv(RV / "H_roughness_mechanics.csv").groupby("source")[["thick", "if0_peak", "if1_peak", "exx_in", "dstrain", "bar_theta_mean_deg", "bar_theta_p90_deg", "bar_cos2"]].mean()
    for src, lab in (("gt", "manual, as stored"), ("gt_smooth_all", "manual, all smoothed"), ("gt_smooth_ilm", "manual, ILM smoothed only"), ("gt_smooth_inner", "manual, inner four smoothed"), ("gt_smooth_outer", "manual, outer four smoothed"), ("pred", "predicted"), ("pred_round", "predicted, rounded to integer rows")):
        r = h.loc[src]
        S.append(f"| {lab} | {r['thick']:+.2f} | {r['if0_peak']:.0f} | {r['if1_peak']:.0f} | {r['exx_in']:+.2f} | {r['dstrain']:+.2f} | {r['bar_theta_mean_deg']:.1f} / {r['bar_theta_p90_deg']:.1f} | {r['bar_cos2']:.2f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("Smoothing only the ILM reproduces the full effect of smoothing all boundaries; the membrane bars differ only in the tail of their inclination, so a reduced tangential bar stiffness cannot account for the 40 % change; the inner layers compress less under the stepped ILM, consistent with a numerically over-stiff first element row.")

S.append("")
S.append("## S8. Robust spreads, small-strain subset and rank-preserving prior")
S.append("")
S.append("*Table S8. Half-IQR spreads of the FE outputs (mean over the 110 B-scans) with the independent and the rank-preserving material prior, and the small-strain subset of the material draws.*")
S.append("")
robust = md(T / "seg_uncertainty_robust.md")
S.append("\n".join(ln for ln in robust.splitlines() if not ln.startswith("# ")))
S.append("")
S.append("*Table S9. Single-boundary conformal perturbations: mean 95 % half-width per boundary over the delineated A-scans inside the FE analysis window (px) and fraction of the 110 B-scans in which the half-width exceeded the adjacent layer thickness in more than half of the columns (the mesher's ordering rule then clips the move). Over all delineated A-scans of the 10 eyes the per-boundary half-widths are 3.5 / 5.2 / 7.3 / 9.8 / 10.1 / 4.0 / 4.1 / 3.6 px (Sect. 4.5); the window means average only the A-scans inside the analysis window of the FE model and are therefore slightly smaller.*")
S.append("")
S.append("| boundary | mean half-width (px) | B-scans with > 50 % of columns exceeding the layer thickness |")
S.append("|---|---|---|")
try:
    c = pd.read_csv(ROOT / "results" / "uq" / "conf_clipped.csv")
    ex = c.groupby(["subject", "slice", "boundary"]).frac_cols_exceeds_layer.first()
    for b, nm in enumerate(["ILM", "NFL/GCL-IPL", "GCL-IPL/INL", "INL/OPL", "OPL/ONL", "ISM/ISE", "ISE/OS", "RPE/BM"]):
        hw = c[c.boundary == b].half_width_mean.mean()
        S.append(f"| {b} {nm} | {hw:.1f} | {100 * (ex.xs(b, level='boundary') > 0.5).mean():.0f} % |")
except Exception as ex_:  # noqa: BLE001
    S.append(f"(pending: {ex_})")
S.append("")
S.append("## S9. Protocol checks for the DME-versus-JHU comparison under ERM traction (reviewer round 2)")
S.append("")
S.append("*Table S14a. Roughness of the three inner boundaries (mean |second difference| along x over the delineated columns; px and µm).*")
S.append("")
S.append("| set | roughness (px), mean ± SD | roughness (µm) |")
S.append("|---|---|---|")
try:
    a = pd.read_csv(ROOT / "results" / "review_protocol" / "A_roughness.csv").groupby("set")[["rough_px", "rough_um"]].agg(["mean", "std"])
    for s_ in ("JHU manual spline", "Duke manual (grader 1)", "Duke predicted"):
        r = a.loc[s_]
        S.append(f"| {s_} | {r[('rough_px', 'mean')]:.3f} ± {r[('rough_px', 'std')]:.3f} | {r[('rough_um', 'mean')]:.2f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Table S14b. JHU ERM 10 % (IOP 15 superposed): reference, boundaries smoothed, outer-layer priors set to the Duke values (IS / OS / RPE = 20 kPa, ν 0.48), both; and the foveal pit flattened. Mean over subjects of the B-scan means.*")
S.append("")
S.append("| group | variant | thickening vs 15 mmHg (%) | peak interlaminar shear (Pa) | inner − outer strain (points) | inner strain (%) |")
S.append("|---|---|---|---|---|---|")
try:
    b = pd.read_csv(ROOT / "results" / "review_protocol" / "B_jhu_variants.csv")
    e_ = pd.read_csv(ROOT / "results" / "review_protocol" / "E_foveal_pit.csv")
    for grp in ("HC", "MS"):
        for var, lab in (("ref", "reference"), ("smooth11um", "smoothed (σ = 11.3 µm)"), ("duke_outer", "Duke outer priors"), ("smooth11um_duke_outer", "both"), ("pit_flat", "foveal pit flattened")):
            src = e_ if var == "pit_flat" else b
            r = src[(src.group == grp) & (src.variant == var)].groupby("subject")[["thick_erm_incr", "if_peak", "dstrain", "exx_in"]].mean().mean()
            S.append(f"| {grp} | {lab} | {r['thick_erm_incr']:+.2f} | {r['if_peak']:.0f} | {r['dstrain']:+.2f} | {r['exx_in']:+.2f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Table S14c. Duke ERM 10 %: full analysis window versus a window narrowed to the JHU width (5.77 mm); smoothed-manual and predicted geometry.*")
S.append("")
S.append("| geometry | window | width (mm) | thickening vs 15 mmHg (%) | peak interlaminar shear (Pa) | inner − outer strain (points) | inner-layer thickness (µm) |")
S.append("|---|---|---|---|---|---|---|")
try:
    c = pd.read_csv(ROOT / "results" / "review_protocol" / "C_duke_window.csv")
    for geom, lab in (("gts", "smoothed manual"), ("oof", "predicted")):
        for var, lw in (("full", "full"), ("jhu_width", "JHU width")):
            r = c[(c.geometry == geom) & (c.variant == var)].groupby("subject")[["width_mm", "thick_erm_incr", "if_peak", "dstrain", "inner_thick_um"]].mean().mean()
            S.append(f"| {lab} | {lw} | {r['width_mm']:.2f} | {r['thick_erm_incr']:+.2f} | {r['if_peak']:.0f} | {r['dstrain']:+.2f} | {r['inner_thick_um']:.0f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("JHU inner-layer thickness (RNFL–OPL, window mean): 169 µm (HC), 158 µm (MS). Within groups the ERM thickening grows with inner-layer thickness (ρ = +0.50 JHU, +0.71 DME) and the inner–outer strain difference falls with it (ρ = −0.60 JHU) and, in the DME eyes, with the fluid fraction (ρ = −0.74).")
S.append("")
S.append("## S10. Boundary conventions: the two 'IS/OS' lines")
S.append("")
S.append("Where the Duke-trained boundaries sit relative to the manual lines of the two external datasets (native grid, mean ± SD over subjects / over volumes; bias = Duke − manual):")
S.append("")
S.append("*Table S10. Boundary-convention check on JHU (zero-shot, 35 subjects) and IOVS-2012 (healthy group).*")
S.append("")
S.append(md(RP / "A_jhu_convention.csv"))
S.append("")
S.append(md(RP / "A_iovs_convention.csv"))
S.append("")
S.append("## S11. Healthy 3-D volume (IOVS-2012, Bioptigen)")
S.append("")
S.append("*Table S11. Healthy 100-B-scan volume (predicted geometry, no fluid): four load cases.*")
S.append("")
S.append(md(T / "biomech3d_iovs.md"))
S.append("")
S.append("## S12. Mesh-rule statistics and 3-D smoothing")
S.append("")
S.append("*Table S12. Fraction of layer columns thinner than 1.5 px (merge rule) and of A-scans with adjacent boundaries closer than 0.25 px, by source, mean over the 10 eyes.*")
S.append("")
S.append(md(RP / "B_mesh_rules.csv"))
S.append("")
S.append("*Table S13. Fold predictions on the 11 annotated slices before and after the 3-D pipeline's [1,2,1] smoothing along the B-scan axis (px, mean ± SD over eyes).*")
S.append("")
S.append(md(RP / "C_3d_smoothing.csv"))
R5 = ROOT / "results" / "review_r5"
# ----------------------------------------------------------------------------- S13 (reviewer round 3)
S.append("## S13. Fixed-radius measures of the cyst-wall stress: the earlier all-tissue average and the wall-restricted average (reviewer round 3)")
S.append("")
S.append("Two fixed-radius averages of the in-plane maximum shear are compared on the same production meshes (predicted geometry after the spike guard, degenerate elements excluded). The *all-tissue* average (used in Table 11 of the previous revision) takes every retinal solid element with its centroid within r of a cyst-wall element; the *wall-restricted* average takes only the cyst-wall elements (fluid-adjacent, non-degenerate) within r, i.e. a fixed physical length of cyst wall; the *same-layer* average takes the elements of the centre element's own layer; the *elasticity-normalised* concentration is the area-weighted mean of the shear strain τ/G = γ_max over all retinal tissue within r. Table S16 dissects the all-tissue maximum of every eye; Tables S15 and S17 give the mesh convergence and the geometry swap / smoothing of the alternatives.")
S.append("")
S.append("*Table S15. Mesh convergence of the alternative fixed-radius measures (8 B-scans with the largest cyst-wall shear; means over the 8 B-scans; levels 0 / 1 / 2 = production mesh, / 2 and / 4 lateral spacing with element rows × 2 and × 4).*")
S.append("")
try:
    L = pd.read_csv(R5 / "L_alt_convergence.csv")
    S.append("| load case | level | DOFs | all-tissue 50 µm, largest (Pa) | wall 50 µm, largest (Pa) | wall 50 µm, mean (Pa) | same-layer 50 µm, largest (Pa) | τ/G within 50 µm, largest (%) | wall 100 µm, largest (Pa) | P95 (Pa) | single-element peak (Pa) |")
    S.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for (c, lv), g in L.groupby(["case", "level"]):
        S.append(f"| {c} | {lv} | {g.dof.mean():.0f} | {g.all50_max.mean():.0f} | {g.wall50_max.mean():.0f} | {g.wall50_mean.mean():.0f} | {g.layer50_max.mean():.0f} | {g.gam50_max.mean():.1f} | {g.wall100_max.mean():.0f} | {g.cw_p95.mean():.0f} | {g.cw_peak.mean():.0f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Table S16. Per-eye dissection (10 % stretch; largest among the 11 annotated B-scans of each eye). All-tissue 50-µm average of Table 11 of the previous revision: value, position of its centre element (mm from the window centre), layer of the centre element, its own shear stress, the most stressed element of the disc and its layer, area composition of the disc, share of the disc area that is cyst wall; wall-restricted 50-µm and 100-µm averages (largest); Spearman ρ of each eye-level largest value with the fluid fraction (n = 10).*")
S.append("")
try:
    K = pd.read_csv(R5 / "K_wall_stress_dissect.csv")
    from scipy.stats import spearmanr as _sp
    st = K[K.case == "Axial stretch +10%"]
    fl = st.groupby("subject").fluid_fraction.mean().to_dict()
    S.append("| eye | fluid (%) | all-tissue 50 µm (Pa) | x (mm) | centre layer | centre τ (Pa) | disc max τ (Pa) | disc-max layer | disc composition (area) | wall share | wall 50 µm (Pa) | wall 100 µm (Pa) | τ/G 50 µm (%) |")
    S.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for subj, g in st.groupby("subject"):
        r = g.loc[g.allN_max.idxmax()]
        S.append(f"| {subj[-2:]} | {100 * fl[subj]:.1f} | {r.allN_max:.0f} | {r.allN_x_mm:+.2f} | {r.allN_layer} | {r.allN_centre_pa:.0f} | {r.allN_discmax_pa:.0f} | {r.allN_discmax_layer} | {r.allN_comp} | {r.allN_wall_share:.2f} | {g.wall50_max.max():.0f} | {g.wall100_max.max():.0f} | {g.gam50_max.max():.0f} |")
    e = st.groupby("subject").agg(fluid=("fluid_fraction", "mean"), **{c: (c, "max") for c in ("allN_max", "all50_max", "wall50_max", "wall100_max", "layer50_max", "gam50_max", "cw_p95", "cw_peak")})
    rhos = "; ".join(f"{lab} ρ = {_sp(e[c], e.fluid).correlation:+.2f} (p = {_sp(e[c], e.fluid).pvalue:.2f}), range {e[c].min():.0f}–{e[c].max():.0f}" for c, lab in
                     (("allN_max", "all-tissue 50 µm"), ("all50_max", "all-tissue 50 µm, window centres"), ("wall50_max", "wall 50 µm"), ("wall100_max", "wall 100 µm"), ("layer50_max", "same-layer 50 µm"), ("gam50_max", "τ/G"), ("cw_p95", "P95"), ("cw_peak", "peak")))
    S.append("")
    S.append(f"Spearman ρ with the fluid fraction (largest value per eye, n = 10): {rhos}. The all-tissue disc at its maximum contains the RNFL (E = 50 kPa) in every eye but one, and its most stressed element lies in the RNFL; the wall-restricted measures vary three-fold and are uncorrelated with the fluid fraction.")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("*Table S17. Geometry swap and smoothing (110 annotated B-scans; means over B-scans): predicted boundaries with predicted fluid (reference), predicted boundaries with the grader's fluid, grader-1 boundaries with predicted fluid, grader-1 boundaries with grader-1 fluid, and predicted boundaries smoothed along x (Gaussian σ = 1 px) with predicted fluid. The grader-1 boundaries are used as stored.*")
S.append("")
try:
    C = pd.read_csv(R5 / "C_swap_alt.csv")
    S.append("| load case | geometry | thickening (%) | inner − outer strain (points) | peak interlaminar shear (Pa) | cyst-wall mean (Pa) | P95 (Pa) | single-element peak (Pa) | cyst-wall elements (n) | wall 50 µm, largest (Pa) | wall 50 µm, mean (Pa) |")
    S.append("|---|---|---|---|---|---|---|---|---|---|---|")
    lab = {"pred_b+pred_f": "predicted boundaries + predicted fluid (reference)", "pred_b+gt_f": "predicted boundaries + grader-1 fluid", "gt_b+pred_f": "grader-1 boundaries + predicted fluid",
           "gt_b+gt_f": "grader-1 boundaries + grader-1 fluid", "predsmooth_b+pred_f": "predicted boundaries smoothed (σ = 1 px) + predicted fluid"}
    for (c, src), g in C.groupby(["case", "source"]):
        S.append(f"| {c} | {lab.get(src, src)} | {g.thick.mean():+.2f} | {g.dstrain.mean():+.2f} | {g.if_peak.mean():.0f} | {g.cw_mean.mean():.0f} | {g.cw_p95.mean():.0f} | {g.cw_peak.mean():.0f} | {g.cw_n.mean():.0f} | {g.wall50_max.mean():.0f} | {g.wall50_mean.mean():.0f} |")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
S.append("Within-group Spearman correlations behind Sect. 4.7 (`scripts/34_within_group.py`, `W_within_group.csv`): per eye, ERM thickening increment vs inner-layer thickness ρ = +0.71 (DME, smoothed manual geometry, p = 0.02) and +0.50 (JHU, n = 35, p = 0.002); inner − outer strain difference vs inner-layer thickness ρ = −0.60 (JHU) and −0.50 (DME); vs fluid fraction ρ = −0.81 (DME, signed; +0.81 for the magnitude); peak interlaminar shear of the predicted geometry vs thickness −0.68 and vs fluid fraction −0.79 (DME), vs thickness −0.51 (JHU).")
S.append("")
# ----------------------------------------------------------------------------- S14 (reviewer round 3)
S.append("## S14. Statistics of the spike guard (reviewer round 3)")
S.append("")
S.append("Every excursion of more than 12 px from the 41-column running median (the guard's criterion) was detected on the predicted boundaries of the fold models and of the five ensemble members, and on the manual boundaries of both graders; runs of at most 10 columns are what the guard replaces. Runs inside the delineated range were classified against grader 1: *spike* = the grader's line is more than 12 px away over the run (a prediction error), *feature* = the grader's line agrees (a real narrow feature that the guard flattens as well), *no reference* = no grader's line for that boundary at those columns; runs outside the delineated range never enter the 2-D window. For the manual tracings, *both graders* marks an excursion that the other grader also shows.")
S.append("")
S.append("*Table S18. Spike-guard statistics.*")
S.append("")
try:
    Sr = pd.read_csv(R5 / "S_spike_guard_runs.csv")
    Sr["depth_bin"] = pd.cut(Sr.depth, [12, 20, 30, 50, 1e9], labels=["12–20", "20–30", "30–50", ">50"], right=False)
    Sr["run_bin"] = pd.cut(Sr.run, [1, 6, 11], labels=["1–5", "6–10"], right=False)
    _ann = pd.read_csv(ROOT / "results" / "biomech" / "oof" / "summaries.csv")[["subject", "slice"]].drop_duplicates()
    ann_keys = set(zip(_ann.subject, _ann.slice.astype(int)))
    is_ann = pd.Series([(s, z) in ann_keys for s, z in zip(Sr.subject, Sr.slice)], index=Sr.index)
    def _row(name, q, div=1):
        cls = {k: int(v / div) for k, v in q.cls.value_counts().items()}
        return (f"| {name} | {len(q) / div:.0f} | {int(q.groupby(['model', 'subject', 'slice']).ngroups) / div:.0f} | "
                + " / ".join(str(int(v / div)) for v in q.depth_bin.value_counts().sort_index().values) + " | "
                + " / ".join(str(int(v / div)) for v in q.run_bin.value_counts().sort_index().values) + " | "
                f"{cls.get('spike', 0)} / {cls.get('feature', 0)} / {cls.get('no_ref', 0)} / {cls.get('margin', 0)} | "
                + ", ".join(f"{k}: {int(v / div)}" for k, v in q.groupby('boundary').size().items()) + f" | {100 * q.to_margin.mean():.0f} % |")
    S.append("| set | replaced runs | B-scans with ≥ 1 run | depth 12–20 / 20–30 / 30–50 / >50 px | run length 1–5 / 6–10 | class spike / feature / no reference / margin | by boundary (0 = ILM … 7 = RPE/BM) | to the image margin |")
    S.append("|---|---|---|---|---|---|---|---|")
    gm = (Sr.model == "fold") & Sr.guarded
    S.append(_row("fold model, annotated B-scans, delineated range (2-D window)", Sr[gm & is_ann & Sr.in_delineated]))
    S.append(_row("fold model, all 61 B-scans, ±200 columns (3-D window)", Sr[gm & Sr.in_3d_window]))
    S.append(_row("ensemble members (mean per member), annotated B-scans, delineated range", Sr[Sr.model.str.startswith("member") & Sr.guarded & is_ann & Sr.in_delineated], div=5))
    m = Sr[Sr.model.str.startswith("manual") & Sr.in_delineated]
    m = m[m.guarded]
    S.append(f"| manual tracings, both graders (grader–B-scan pairs), delineated range | {len(m)} | {int(m.groupby(['model', 'subject', 'slice']).ngroups)} | "
             + " / ".join(str(v) for v in m.depth_bin.value_counts().sort_index().values) + " | "
             + " / ".join(str(v) for v in m.run_bin.value_counts().sort_index().values) + f" | both graders {int((m.cls == 'both_graders').sum())} / one grader {int((m.cls == 'one_grader').sum())} | "
             + ", ".join(f"{k}: {v}" for k, v in m.groupby("boundary").size().items()) + f" | {100 * m.to_margin.mean():.0f} % |")
    sp = Sr[gm & is_ann & Sr.in_delineated & (Sr.cls == "spike")]; ft = Sr[gm & is_ann & Sr.in_delineated & (Sr.cls == "feature")]
    S.append("")
    S.append(f"Fold model, annotated B-scans, delineated range: the spikes have a median depth of {sp.depth.median():.0f} px (maximum {sp.depth.max():.0f}) and lie a median {sp.err_px.median():.0f} px from the grader's line; the features have a median depth of {ft.depth.median():.0f} px (maximum {ft.depth.max():.0f}), lie {ft.err_px.median():.1f} px from the grader's line and occur in {int(ft.groupby(['subject', 'slice']).ngroups)} of the 110 B-scans. With the mesher's own preprocessing (boundary fill and 5-point despike before the guard) 21 of the 110 annotated B-scans have at least one replaced run inside the analysis window (76 runs: 43 spikes, 18 features, 15 without a reference; depth 12–20 / 20–50 / > 50 px in 29 / 29 / 18 runs). A refined rule that replaces a run only when both neighbours are back within 12 px of the median (a spike that returns) was evaluated on the 122 detected runs of the delineated range: it still removes 12 of the 19 features while losing 16 of the 76 spikes, so it was not adopted; the guard is a blunt instrument, and the manual geometry is not guarded.")
except Exception as ex:  # noqa: BLE001
    S.append(f"(pending: {ex})")
S.append("")
out = ROOT / "paper" / "supplementary_medIA_v0.md"
out.write_text("\n".join(S) + "\n", encoding="utf-8")
print("written", out, len(S), "lines")
