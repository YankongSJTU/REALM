"""Markdown tables for the report: scenario summaries (2-D), GT vs predicted geometry, Sobol."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def peak_interface(df):
    cols = [c for c in df.columns if c.startswith("if") and c.endswith("_tau_peak_Pa")]
    return df[cols].max(axis=1)


def scenario_table(geometry):
    p = ROOT / "results" / "biomech" / geometry / "summaries.csv"
    if not p.exists():
        return "(pending)"
    df = pd.read_csv(p)
    df["if_peak"] = peak_interface(df)
    g = df.groupby(["family", "dose", "case"]).agg(
        n=("subject", "nunique"),
        thin_mean=("thick_retina_pct", "mean"), thin_sd=("thick_retina_pct", "std"),
        t_um=("thick_retina_um", "mean"),
        shear_mean=("if_peak", "mean"), shear_max=("if_peak", "max"),
        cyst_mean=("cyst_wall_taumax_peak_Pa", "mean"), cyst_max=("cyst_wall_taumax_peak_Pa", "max"),
        din=("dstrain_inner_minus_outer_pct", "mean")).reset_index()
    lines = ["| load case | retinal thickness change (%) mean ± SD over 10 eyes | peak interlaminar shear (Pa): mean / max | cyst-wall shear (Pa): mean / max | inner−outer strain difference (%-points) |",
             "|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r['case']} | {r['thin_mean']:+.2f} ± {r['thin_sd']:.2f} | {r['shear_mean']:.0f} / {r['shear_max']:.0f} | "
                     f"{r['cyst_mean']:.0f} / {r['cyst_max']:.0f} | {r['din']:+.2f} |")
    return "\n".join(lines)


def layer_table(geometry, cases=("IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")):
    p = ROOT / "results" / "biomech" / geometry / "summaries.csv"
    if not p.exists():
        return "(pending)"
    df = pd.read_csv(p)
    from digeye.schema import PROTOCOLS
    proto = PROTOCOLS["duke8"]
    keys = list(proto.layers) + ["choroid", "sclera"]
    lines = ["| layer | nominal E (kPa) | mean thickness (µm) | " + " | ".join(cases) + " |",
             "|---|---|---|" + "---|" * len(cases)]
    for k in keys:
        thick = df[df["case"] == "IOP 15 mmHg"][f"thick_{k}_um"] if k in proto.layers else None
        t0 = f"{thick.mean():.0f}" if thick is not None and thick.notna().any() else "—"
        vals = []
        for c in cases:
            v = df[df["case"] == c][f"thick_{k}_pct"]
            vals.append(f"{v.mean():+.2f} ± {v.std():.2f}" if v.notna().any() else "—")
        from digeye.biomech.materials import load_table
        tab = load_table()
        e = tab["layers"][k]["E"] if k in tab["layers"] else tab["tissues"][k.upper()]["E"]
        lines.append(f"| {k} | {e:g} | {t0} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    parts = []
    gts = ROOT / "results" / "biomech" / "gts" / "summaries.csv"
    blocks = [("oof", "predicted (deep-learning) geometry — the image-driven pipeline"),
              ("gts" if gts.exists() else "gt",
               "manual (grader-1) geometry" + (" — boundaries smoothed along x, sigma = 1 px (the reference used in the paper)" if gts.exists() else "")),
              ("gt", "manual (grader-1) geometry — boundaries as stored (integer rows; the per-A-scan jitter changes the traction response)")]
    for geometry, title in blocks:
        parts.append(f"\n**{title}**\n\n" + scenario_table(geometry) + "\n\n**Layer-wise thickness change (%) for "
                     f"{title}**\n\n" + layer_table(geometry) + "\n")
    text = "# Scenario tables (2-D model, nominal materials, 110 annotated B-scans of 10 eyes)\n" + "\n".join(parts)
    (OUT / "scenarios.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
