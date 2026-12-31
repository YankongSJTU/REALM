"""Task-based evaluation: how much does segmentation uncertainty matter to the finite-element output?

Propagation experiments on the 110 annotated Duke B-scans (10 eyes), same mesh, loads and solver as the
standard analysis (04_biomech_demo.py), four load cases (IOP 15 / 45 mmHg, stretch +10 %, ERM traction 10 %):

  seg    segmentation-induced spread: the 10 Duke fold models (U-Net ConvNeXt-S) give 10 plausible
         segmentations (boundaries + fluid) of every B-scan; each is meshed and solved, and the
         between-fold SD of each output is the segmentation-induced uncertainty.
  mat    material-induced spread, independent prior: the manual (grader-1) geometry is solved with
         materials drawn log-uniformly / uniformly from the tabulated prior ranges of
         configs/materials.yaml (48 draws, every layer independent, loads fixed).
  matc   the same with a rank-preserving prior (sample_materials(ordered=True)): the drawn stiffnesses
         are assigned to the retinal layers in their nominal order, so no draw inverts the
         physiological ranking (e.g. OPL stiffer than RNFL).
Every row stores the drawn E / nu per tissue and the maximum normal strain of the retinal elements in
the window, so the small-strain subset can be analysed afterwards.

Usage (cpu partition): python 17_seg_uncertainty.py --mode seg|mat|matc [--workers 8] [--draws 48]
                    python 17_seg_uncertainty.py --aggregate       (tables from the saved rows)
Outputs: results/seg_uncertainty/{seg,mat,matc}_rows.csv, results/tables/seg_uncertainty.md,
         results/tables/seg_uncertainty_robust.md
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.materials import load_table, material_vectors_from, sample_materials  # noqa: E402
from digeye.biomech.pipeline import mesh_from_slice, nominal_materials, standard_cases  # noqa: E402
from digeye.biomech.scenarios import element_cols_in_window, run_case, summarise  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
TAB = load_table(ROOT / "configs" / "materials.yaml")
CASE_NAMES = ("IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")
CASES = [c for c in standard_cases() if c["name"] in CASE_NAMES]
QOIS = ["thick_retina_pct", "thick_rel15_pct", "if_peak", "cyst_wall_taumax_peak_Pa", "cyst_wall_taumax_p95_Pa", "cyst_wall_taumax_p99_Pa",
        "dstrain_inner_minus_outer_pct", "exx_inner_pct"]
MARGIN = 12
SMALL_STRAIN = 20.0            # % ; 99th percentile of max(|eps_xx|, |eps_yy|) over the solid retinal elements of the window


def load_gt(name):
    eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
    ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
    return eye, ann


def window(eye, s):
    cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
    return (int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN) if len(cols) else None


def strain_metrics(mesh, sol, ecols):
    """Normal-strain magnitude max(|eps_xx|, |eps_yy|) of the non-degenerate SOLID retinal elements of the window:
    maximum (dominated by the singular tissue bridges), 99th percentile and mean.  The p99 and the mean are the
    small-strain validity criteria used in the tables; the maximum is kept for continuity."""
    ret = (np.isin(mesh.elem_row, np.arange(mesh.boundary_row[0], mesh.boundary_row[-1]))
           & np.isin(mesh.elem_col, ecols) & ~mesh.elem_degenerate & ~mesh.elem_is_fluid)
    e = sol["eps"][:, ret, :].mean(axis=0)
    v = np.maximum(np.abs(e[:, 0]), np.abs(e[:, 1])) * 100.0
    return dict(max_strain_pct=float(v.max()), p99_strain_pct=float(np.percentile(v, 99)), mean_strain_pct=float(v.mean()))


def solve(mesh, fem, E, nu):
    rows = {}
    ecols = element_cols_in_window(mesh, 1.5)
    for case in CASES:
        sol = run_case(mesh, fem, E, nu, **case["kw"])
        sm = summarise(mesh, fem, E, nu, sol)
        sm["if_peak"] = max(v for k, v in sm.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
        vals = {q: sm[q] for q in QOIS if q in sm}
        vals.update(strain_metrics(mesh, sol, ecols))
        rows[case["name"]] = vals
    t15 = rows["IOP 15 mmHg"]["thick_retina_pct"]
    for c in rows:
        rows[c]["thick_rel15_pct"] = rows[c]["thick_retina_pct"] - t15   # change relative to the 15-mmHg state
    return rows


def run_seg(task):
    name, s = task
    eye, _ = load_gt(name)
    xwin = window(eye, s)
    out = []
    for j in range(10):
        pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{j}" / "pred" / f"{name}.npz")
        mesh, fem = mesh_from_slice(pr["boundaries"][s], pr["labels"][s] == PROTO.fluid_id, PROTO, x_step=1, xwin=xwin, spike_guard_kw={})
        E, nu = nominal_materials(mesh, PROTO)
        for case, vals in solve(mesh, fem, E, nu).items():
            out.append(dict(subject=name, slice=int(s), case=case, draw=j, **vals))
    return out


def run_mat(task):
    name, s, draws, seed, ordered = task
    eye, _ = load_gt(name)
    rng = np.random.default_rng(seed + 1000 * s + 7919 * int(name.split("_")[1]))
    mesh, fem = mesh_from_slice(eye["boundaries"][0, s], eye["fluid"][0, s] > 0, PROTO, x_step=1, xwin=window(eye, s))
    out = []
    for d in range(draws):
        draw = sample_materials(TAB, PROTO, rng, ordered=ordered)
        E, nu = material_vectors_from(draw, mesh.elem_layer, PROTO)
        mats = {f"E_{k}": v["E"] for k, v in draw.items()}
        mats.update({f"nu_{k}": v["nu"] for k, v in draw.items()})
        for case, vals in solve(mesh, fem, E, nu).items():
            out.append(dict(subject=name, slice=int(s), case=case, draw=d, **mats, **vals))
    return out


def spread_table(seg, mat, matc):
    """SD-based table (as before) plus robust and small-strain-restricted spreads."""
    lines = ["# Task-based evaluation: segmentation-induced vs material-induced spread of FE outputs (Duke, 110 B-scans)", "",
             "Between-draw SD of each output, averaged over B-scans (seg: 10 fold-model segmentations of each B-scan, "
             "predicted geometry; mat: 96 material draws from the independent prior ranges, manual geometry; loads fixed; thinning under stretch and ERM is given relative to the 15-mmHg state). "
             "'rel' = SD / |mean| over B-scans and draws.", ""]
    hdr = ["load case", "output", "mean", "SD segmentation (px-level model spread)", "rel (%)", "SD materials (independent prior, 96 draws)",
           "rel (%)", "SD seg / SD mat"]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for case in CASE_NAMES:
        for q in QOIS:
            if q == "thick_rel15_pct" and case == "IOP 15 mmHg":
                continue
            if q == "thick_retina_pct" and case != "IOP 15 mmHg":
                continue
            s_ = seg[seg.case == case].groupby(["subject", "slice", "draw"])[q].mean().groupby(level=[0, 1]).std()
            m_ = mat[mat.case == case].groupby(["subject", "slice", "draw"])[q].mean().groupby(level=[0, 1]).std()
            mean = seg[seg.case == case][q].mean()
            lines.append(f"| {case} | {q} | {mean:.4g} | {s_.mean():.4g} | {100 * s_.mean() / abs(mean) if mean else float('nan'):.2f} | "
                         f"{m_.mean():.4g} | {100 * m_.mean() / abs(mean) if mean else float('nan'):.1f} | "
                         f"{s_.mean() / m_.mean() if m_.mean() else float('nan'):.3f} |")
    return "\n".join(lines) + "\n"


def _iqr_over_draws(df, case, q, keep=None):
    """Half the inter-quartile range over draws, averaged over B-scans (df rows restricted to one load case)."""
    per_draw = df.groupby(["subject", "slice", "draw"])[q].mean()
    if keep is not None:
        per_draw = per_draw[per_draw.index.isin(keep)]
    g = per_draw.groupby(level=[0, 1])
    if len(g) == 0:
        return float("nan"), float("nan")
    return float(((g.quantile(0.75) - g.quantile(0.25)) / 2).mean()), float(g.median().median())


def robust_table(seg, mat, matc):
    """Median / IQR dispersion in physical units, the small-strain subset of the material draws, and the
    rank-preserving prior.  Dispersion = half the inter-quartile range over draws, averaged over B-scans."""
    lines = ["# Robust spreads: half-IQR over draws (mean over the 110 B-scans), small-strain subset and rank-preserving prior", "",
             "IQR/2 = (q75 - q25) / 2 over the draws of each B-scan, averaged over B-scans; 'rel' = IQR/2 / |median of the segmentation experiment|. "
             f"'small-strain' restricts the material draws to those whose 99th percentile of max(|eps_xx|, |eps_yy|) over the solid retinal elements is <= {SMALL_STRAIN:g} % in the "
             "elements of the window for that load case ('kept' = number of draws kept per B-scan, mean over B-scans). 'ranked' = rank-preserving prior (matc).", "",
             "| load case | output | median (seg) | seg IQR/2 | mat IQR/2 (all draws) | rel | mat IQR/2 (p99 strain <= 20 %) | rel | n kept (of 96) | ranked IQR/2 | rel |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for case in CASE_NAMES:
        for q in QOIS:
            if (q == "thick_rel15_pct" and case == "IOP 15 mmHg") or (q == "thick_retina_pct" and case != "IOP 15 mmHg"):
                continue
            sc = seg[seg.case == case]
            seg_iqr, med = _iqr_over_draws(sc, case, q)
            mc = mat[mat.case == case]
            mat_iqr, _ = _iqr_over_draws(mc, case, q)
            ms = mc.groupby(["subject", "slice", "draw"])["p99_strain_pct"].min()
            keep = ms[ms <= SMALL_STRAIN].index
            kept_n = 0.0
            if len(keep):
                k = pd.MultiIndex.from_tuples(list(keep), names=["subject", "slice", "draw"])
                cnt = pd.Series(1, index=k).groupby(level=[0, 1]).size()
                pairs = pd.MultiIndex.from_frame(mc[["subject", "slice"]].drop_duplicates())
                kept_n = float(cnt.reindex(pairs).fillna(0).mean())
            ss_iqr, _ = _iqr_over_draws(mc, case, q, keep=keep)
            rc = matc[matc.case == case]
            rk_iqr, _ = _iqr_over_draws(rc, case, q)
            rel = lambda v: f"{100 * v / abs(med):.1f}" if med else "nan"  # noqa: E731
            lines.append(f"| {case} | {q} | {med:.4g} | {seg_iqr:.4g} | {mat_iqr:.4g} | {rel(mat_iqr)} | "
                         f"{ss_iqr:.4g} | {rel(ss_iqr)} | {kept_n:.0f} | {rk_iqr:.4g} | {rel(rk_iqr)} |")
    return chr(10).join(lines) + chr(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="seg", choices=["seg", "mat", "matc"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--draws", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / "seg_uncertainty"
    out.mkdir(parents=True, exist_ok=True)
    names = [f"Subject_{i:02d}" for i in range(1, 11)]
    if not a.aggregate:
        if a.mode == "seg":
            tasks = [(n, int(s)) for n in names for s in load_gt(n)[1]]
        else:
            tasks = [(n, int(s), a.draws, a.seed, a.mode == "matc") for n in names for s in load_gt(n)[1]]
        rows = []
        fn = run_seg if a.mode == "seg" else run_mat
        with Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
                rows.extend(r)
                if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                    print(f"  {i + 1}/{len(tasks)} B-scans", flush=True)
        pd.DataFrame(rows).to_csv(out / f"{a.mode}_rows.csv", index=False)
    need = ["seg", "mat"] + (["matc"] if (out / "matc_rows.csv").exists() else [])
    if not all((out / f"{m}_rows.csv").exists() for m in need):
        return
    seg, mat = pd.read_csv(out / "seg_rows.csv"), pd.read_csv(out / "mat_rows.csv")
    matc = pd.read_csv(out / "matc_rows.csv") if "matc" in need else mat
    tdir = ROOT / "results" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    t1 = spread_table(seg, mat, matc)
    t2 = robust_table(seg, mat, matc)
    (tdir / "seg_uncertainty.md").write_text(t1)
    (tdir / "seg_uncertainty_robust.md").write_text(t2)
    (out / "summary.md").write_text(t1)
    (out / "summary_robust.md").write_text(t2)
    print(t1)
    print(t2)


if __name__ == "__main__":
    main()
