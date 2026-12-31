"""Does the simulation add information beyond standard OCT biomarkers?

Per eye (10 Duke eyes, 11 annotated B-scans each, predicted geometry) we compare the model's
traction readouts -- peak cyst-wall shear under 10 % axial stretch and under 10 % ERM
contraction, and the manuscript's peak interlaminar shear (max over the eight interfaces of
`if*_tau_peak_Pa`, the same quantity as in Tables 6/9) under 10 % ERM contraction -- with what
OCT alone gives: central and mean retinal thickness, fluid fraction.  If the readouts were a
function of the OCT biomarkers the twin would be redundant; the Spearman correlations and the
spread between eyes at matched biomarker values say how far that is from true.  The same
within-group correlations decide whether the DME-vs-JHU difference in Table 9 can be an
oedema effect.

Usage:  python -I scripts/23_biomech_increment.py results/biomech/oof/summaries.csv results/tables
                                   [results/jhu_biomech/summaries.csv]
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr


def peak_interface(df):
    """Peak interlaminar shear per B-scan, identical to scripts/09_tables.py and 16_jhu_biomech.py."""
    cols = [c for c in df.columns if c.startswith("if") and c.endswith("_tau_peak_Pa")]
    return df[cols].max(axis=1)


def per_eye(df):
    df = df.assign(if_peak=peak_interface(df))
    rows = []
    for subj, g in df.groupby("subject"):
        c = g[g.central == 1]
        s10 = g[g.case == "Axial stretch +10%"]
        e10 = g[g.case == "ERM traction 10%"]
        i15 = g[g.case == "IOP 15 mmHg"]
        rows.append(dict(
            eye=subj,
            thick_central_um=float(i15[i15.central == 1].thick_retina_um.iloc[0]),
            thick_mean_um=float(i15.thick_retina_um.mean()),
            fluid_fraction=float(g.fluid_fraction.mean()),
            wall_shear_stretch_mean_Pa=float(s10.cyst_wall_taumax_Pa.mean()),
            wall_shear_stretch_peak_Pa=float(s10.cyst_wall_taumax_peak_Pa.max()),
            wall_shear_erm_peak_Pa=float(e10.cyst_wall_taumax_peak_Pa.max()),
            interlaminar_erm_mean_Pa=float(e10.if_peak.mean()),
            interlaminar_erm_peak_Pa=float(e10.if_peak.max()),
        ))
    return pd.DataFrame(rows).set_index("eye")


def main(csv, out, jhu=None):
    df = pd.read_csv(csv)
    eyes = per_eye(df)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    eyes.round(3).to_csv(out / "biomech_increment_per_eye.csv")

    reads = ["wall_shear_stretch_mean_Pa", "wall_shear_stretch_peak_Pa",
             "wall_shear_erm_peak_Pa", "interlaminar_erm_mean_Pa", "interlaminar_erm_peak_Pa"]
    marks = ["thick_central_um", "thick_mean_um", "fluid_fraction"]
    corr = pd.DataFrame({r: {m: spearmanr(eyes[m], eyes[r]).statistic for m in marks} for r in reads})
    pval = pd.DataFrame({r: {m: spearmanr(eyes[m], eyes[r]).pvalue for m in marks} for r in reads})
    corr.round(2).to_csv(out / "biomech_increment_spearman_rho.csv")
    pval.round(3).to_csv(out / "biomech_increment_spearman_p.csv")

    print(eyes.round(2).to_string())
    print("\nSpearman rho (n = 10 eyes) between model readouts and OCT biomarkers")
    print(corr.round(2).to_string())
    print("\np-values")
    print(pval.round(3).to_string())
    spread = eyes[reads + marks].agg(["min", "max"])
    print("\nmin / max across eyes")
    print(spread.round(3).to_string())
    # matched-biomarker pairs: the eyes with the closest fluid fraction
    f = eyes.fluid_fraction.sort_values().to_dict()
    order = list(f)
    pairs = sorted(((abs(f[a] - f[b]), a, b) for i, a in enumerate(order) for b in order[i + 1:]))[:3]
    print("\nclosest fluid-fraction pairs (fluid fraction, peak wall shear under stretch)")
    for d, a, b in pairs:
        print(f"  {a} {f[a]:.3f} {eyes.wall_shear_stretch_peak_Pa[a]:8.0f} Pa | {b} {f[b]:.3f} "
              f"{eyes.wall_shear_stretch_peak_Pa[b]:8.0f} Pa | ratio "
              f"{max(eyes.wall_shear_stretch_peak_Pa[a], eyes.wall_shear_stretch_peak_Pa[b]) / min(eyes.wall_shear_stretch_peak_Pa[a], eyes.wall_shear_stretch_peak_Pa[b]):.1f}")

    # within-group check for the Table 9 comparison: does ERM-induced interlaminar shear rise with
    # thickness inside the JHU group as well?  (same quantity, same sign -> the DME/JHU gap is not oedema)
    if jhu:
        j = pd.read_csv(jhu).assign(if_peak=lambda d: peak_interface(d))
        e = j[j.case == "ERM traction 10%"]
        m = e.groupby("subject").if_peak.mean()
        th = j[j.case == "IOP 15 mmHg"].groupby("subject").thick_retina_um.mean()
        r = spearmanr(th[m.index], m)
        print(f"\nJHU (n = {len(m)}): Spearman rho(thickness, ERM interlaminar shear) = {r.statistic:.2f} (p = {r.pvalue:.4f}); "
              f"group mean {m.mean():.0f} Pa")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "results/tables",
         sys.argv[3] if len(sys.argv) > 3 else None)
