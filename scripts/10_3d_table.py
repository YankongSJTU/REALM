"""Markdown tables of the 3-D volumetric results (Duke DME eyes: median / max over eyes; other volumes: one table each).
Cyst-wall statistics and the largest normal strain are those of summaries.csv: central window, collapsed-layer elements
excluded (reviewer round 3: the former fields.npz-based window strain is no longer recomputed here)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
all_files = sorted((ROOT / "results" / "biomech3d").glob("*_pred/summaries.csv"))
files = [f for f in all_files if f.parent.name.startswith("Subject_")]          # Duke DME eyes only
if not files:
    print("(no 3-D results yet)")
    sys.exit(0)
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
if "cyst_wall_taumax_p95_Pa" not in df.columns:
    print("(summaries without the round-3 columns)")
    sys.exit(0)
g = df.groupby("case").agg(n=("subject", "nunique"), nelem=("nelem", "first"), ndof=("ndof", "first"),
                           thin_mean=("thick_retina_pct", "mean"), thin_sd=("thick_retina_pct", "std"),
                           shear_mean=("if1_tau_peak_Pa", "mean"), shear_max=("if1_tau_peak_Pa", "max"),
                           cyst_mean=("cyst_wall_taumax_Pa", "median"), cyst_p95_med=("cyst_wall_taumax_p95_Pa", "median"), cyst_p95_max=("cyst_wall_taumax_p95_Pa", "max"),
                           cyst_peak_med=("cyst_wall_taumax_peak_Pa", "median"), cyst_peak_max=("cyst_wall_taumax_peak_Pa", "max"),
                           strain_med=("max_strain_pct", "median"), strain_max=("max_strain_pct", "max"), strain_p99=("max_strain_p99_pct", "median"),
                           strain_all=("max_strain_all_pct", "median"), iters=("iters", "mean")).reset_index()
lines = [f"{len(files)} eyes, {int(g['nelem'].iloc[0]):,} hexahedra / {int(g['ndof'].iloc[0]):,} DOFs each, predicted "
         f"geometry (all 61 B-scans segmented), AMG-preconditioned CG ({g['iters'].mean():.0f} iterations on average). Cyst-wall statistics over the "
         f"non-degenerate cyst-wall elements of the central window; the largest normal strain is a single-element value inside the central window.",
         "", "| load case | retinal thickness change (%) mean ± SD | peak interlaminar shear at NFL/GCL·IPL (Pa) mean / max | "
         "cyst-wall shear, mean (Pa; median over eyes) | cyst-wall P95 (Pa) median / max | cyst-wall single-element peak (Pa) median / max | "
         "largest normal strain, window (%, median over eyes) | window P99 (%, median) | volume-wide max (%, median) |",
         "|---|---|---|---|---|---|---|---|---|"]
for _, r in g.iterrows():
    lines.append(f"| {r['case']} | {r['thin_mean']:+.2f} ± {r['thin_sd']:.2f} | {r['shear_mean']:.0f} / {r['shear_max']:.0f} | "
                 f"{r['cyst_mean']:.0f} | {r['cyst_p95_med']:.0f} / {r['cyst_p95_max']:.0f} | {r['cyst_peak_med']:.0f} / {r['cyst_peak_max']:.0f} | "
                 f"{r['strain_med']:.0f} | {r['strain_p99']:.0f} | {r['strain_all']:.0f} |")
text = "\n".join(lines)
(OUT / "biomech3d.md").write_text(text + "\n")
print(text)
# non-Duke volumes (e.g. the healthy IOVS-2012 volume) get their own table: one volume, no averaging
other = [f for f in all_files if f not in files]
if other:
    rows = []
    for f in other:
        d = pd.read_csv(f)
        for _, r in d.iterrows():
            rows.append(dict(volume=f.parent.name.replace("_pred", ""), case=r["case"], nelem=int(r["nelem"]), ndof=int(r["ndof"]),
                             iters=int(r["iters"]), thick=r["thick_retina_pct"], shear_peak=r["if1_tau_peak_Pa"], cyst_peak=r["cyst_wall_taumax_peak_Pa"],
                             strain_max=r["max_strain_pct"], strain_p99=r["max_strain_p99_pct"],
                             exx_inner=r["exx_inner_pct"], dstrain=r["dstrain_inner_minus_outer_pct"]))
    o = pd.DataFrame(rows)
    lines = ["| volume | load case | elements | DOFs | CG iterations | retinal thickness change (%) | peak interlaminar shear at NFL/GCL·IPL (Pa) | "
             "cyst-wall peak (Pa) | largest normal strain, window (%) | window P99 (%) | inner strain (%) | inner − outer strain (points) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in o.iterrows():
        lines.append(f"| {r['volume']} | {r['case']} | {r['nelem']:,} | {r['ndof']:,} | {r['iters']} | {r['thick']:+.2f} | {r['shear_peak']:.0f} | "
                     f"{r['cyst_peak']:.0f} | {r['strain_max']:.1f} | {r['strain_p99']:.1f} | {r['exx_inner']:+.2f} | {r['dstrain']:+.2f} |")
    text = "\n".join(lines)
    (OUT / "biomech3d_iovs.md").write_text(text + "\n")
    print()
    print(text)
