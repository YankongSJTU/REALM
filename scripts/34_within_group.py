"""Within-group Spearman correlations of the ERM readouts with OCT biomarkers (reviewer round 3, S3: signed or
absolute?  which geometry?).  Per eye (mean over the 11 annotated B-scans) and per B-scan, for the Duke smoothed
manual geometry (gts, Table 9), the Duke predicted geometry (oof, Table 11) and JHU (HC + MS).
Usage: python scripts/34_within_group.py   -> results/review_r5/W_within_group.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "review_r5"
KEYS = {"Duke gts (Table 9 geometry)": ("results/biomech/gts/summaries.csv", ["thick_RNFL_um", "thick_GCC_um", "thick_INL_um", "thick_OPL_um"]),
        "Duke oof (predicted, Table 11)": ("results/biomech/oof/summaries.csv", ["thick_RNFL_um", "thick_GCC_um", "thick_INL_um", "thick_OPL_um"]),
        "JHU HC+MS": ("results/jhu_biomech/summaries.csv", ["thick_RNFL_um", "thick_GCC_um", "thick_INL_um", "thick_OPL_um"])}


def per_slice(path, keys):
    s = pd.read_csv(ROOT / path)
    base = s[s.case == "IOP 15 mmHg"].set_index(["subject", "slice"])
    erm = s[s.case == "ERM traction 10%"].set_index(["subject", "slice"])
    idx = base.index.intersection(erm.index)
    d = pd.DataFrame(index=idx)
    d["thick_incr"] = erm.loc[idx, "thick_retina_pct"] - base.loc[idx, "thick_retina_pct"]
    d["dstrain"] = erm.loc[idx, "dstrain_inner_minus_outer_pct"]
    d["if_peak"] = erm.loc[idx, [c for c in erm.columns if c.startswith("if") and c.endswith("_tau_peak_Pa")]].max(axis=1)
    d["inner_thick"] = base.loc[idx, keys].sum(axis=1)
    d["total_thick"] = base.loc[idx, "thick_retina_um"]
    d["fluid"] = erm.loc[idx, "fluid_fraction"] if "fluid_fraction" in erm.columns else np.nan
    return d.reset_index()


rows = []
for name, (path, keys) in KEYS.items():
    d = per_slice(path, keys)
    for level, g in (("per eye", d.groupby("subject").mean(numeric_only=True)), ("per B-scan", d)):
        for q in ("thick_incr", "dstrain", "if_peak"):
            for m in ("inner_thick", "total_thick", "fluid"):
                if g[m].isna().all():
                    continue
                r1, r2 = spearmanr(g[q], g[m]), spearmanr(g[q].abs(), g[m])
                rows.append(dict(set=name, level=level, n=len(g), output=q, biomarker=m, rho_signed=r1.correlation, p_signed=r1.pvalue, rho_abs=r2.correlation, p_abs=r2.pvalue))
df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "W_within_group.csv", index=False)
pd.set_option("display.width", 250)
print(df[df.output == "dstrain"].round(3).to_string(index=False))
print(df[(df.output == "thick_incr") & (df.biomarker == "inner_thick")].round(3).to_string(index=False))
print(df[(df.output == "if_peak") & (df.biomarker != "inner_thick")].round(3).to_string(index=False))
