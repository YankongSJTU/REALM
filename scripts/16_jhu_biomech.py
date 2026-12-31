"""Healthy / MS retina biomechanical baseline on the JHU dataset (manual geometry, jhu9 protocol).

Runs the standard load cases (IOP 15 / 45 mmHg, axial stretch +10 %, ERM traction 10 %) on the central
B-scans of every JHU subject with the manual 9-boundary geometry (no fluid; 8 layers with the materials
of configs/materials.yaml) and compares the population means with the DME eyes (Duke, grader-1 geometry,
results/biomech/gt/summaries.csv).  Same mesh, materials, loads and solver as the Duke analysis (04).

Usage (cpu partition): python 16_jhu_biomech.py [--slices 11] [--workers 8]
Outputs: results/jhu_biomech/summaries.csv, results/tables/jhu_biomech.md
"""
import argparse
import dataclasses
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.biomech.pipeline import mesh_from_slice, nominal_materials, standard_cases  # noqa: E402
from digeye.biomech.scenarios import run_case, summarise  # noqa: E402

JHU = PROTOCOLS["jhu9"]
CASE_NAMES = ("IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")
CASES = [c for c in standard_cases() if c["name"] in CASE_NAMES]
CTX = {}


def init_worker(meta):
    CTX["meta"] = meta


def run_slice(task):
    sid, s = task
    m = CTX["meta"]["subjects"][sid]
    proto = dataclasses.replace(JHU, px_axial_um=m["scale_z_um"], px_lateral_um=m["scale_x_um"],
                                slice_pitch_um=m["distance_um"])
    d = np.load(ROOT / "data" / "processed_jhu" / f"{sid}.npz")
    bnd = d["boundaries"][s].astype(np.float32)                       # NaN outside the delineated range
    H, W = d["images"].shape[1:]
    mesh, fem = mesh_from_slice(bnd, np.zeros((H, W), bool), proto, x_step=1)
    E, nu = nominal_materials(mesh, proto)
    rows = []
    for case in CASES:
        sol = run_case(mesh, fem, E, nu, **case["kw"])
        sm = summarise(mesh, fem, E, nu, sol)
        rows.append(dict(subject=sid, group=m["group"], slice=int(s), central=int(s == 24), case=case["name"],
                         family=case["family"], dose=case["dose"], n_elems=mesh.M, width_mm=mesh.width, **sm))
    return rows


def peak_interface(df):
    cols = [c for c in df.columns if c.startswith("if") and c.endswith("_tau_peak_Pa")]
    return df[cols].max(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", type=int, default=11, help="central B-scans per subject (odd)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--aggregate", action="store_true", help="only rebuild summaries.csv and the table")
    a = ap.parse_args()
    out = ROOT / "results" / "jhu_biomech"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(ROOT / "data" / "processed_jhu" / "meta.json"))
    if not a.aggregate:
        half = a.slices // 2
        tasks = [(sid, s) for sid in sorted(meta["subjects"]) for s in range(24 - half, 24 + half + 1)]
        rows = []
        with Pool(a.workers, initializer=init_worker, initargs=(meta,)) as pool:
            for i, r in enumerate(pool.imap_unordered(run_slice, tasks, chunksize=2)):
                rows.extend(r)
                if (i + 1) % 50 == 0 or i + 1 == len(tasks):
                    print(f"  {i + 1}/{len(tasks)} B-scans", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(out / "summaries.csv", index=False)
    df = pd.read_csv(out / "summaries.csv")
    df["if_peak"] = peak_interface(df)
    # DME reference: Duke eyes, grader-1 geometry, same cases
    duke = pd.read_csv(ROOT / "results" / "biomech" / "gt" / "summaries.csv")
    duke = duke[duke.case.isin(CASE_NAMES)].copy()
    duke["if_peak"] = peak_interface(duke)
    duke["group"] = "DME"
    all_df = pd.concat([df, duke[["subject", "group", "slice", "case", "thick_retina_um", "thick_retina_pct", "if_peak",
                                  "exx_inner_pct", "exx_outer_pct", "dstrain_inner_minus_outer_pct", "fluid_fraction"]]],
                       ignore_index=True)
    lines = ["# Retinal biomechanics of healthy / MS eyes (JHU, manual 9-boundary geometry) vs DME eyes (Duke, grader-1 geometry)",
             "",
             f"Same layered plane-strain model, material priors, loads and solver for all groups; JHU: {a.slices} central "
             "B-scans per subject (no fluid), per-subject pixel sizes from the scanner header; Duke: 11 annotated B-scans "
             "per eye. mean ± SD over subjects (per-subject = mean over its B-scans).", ""]
    hdr = ["group", "n", "retinal thickness at 15 mmHg (µm)", "case", "thickness change (%)", "peak interlaminar shear (Pa) mean / max",
           "inner−outer strain difference (%-points)"]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for grp in ("HC", "MS", "DME"):
        g = all_df[all_df.group == grp]
        t0 = g[g.case == "IOP 15 mmHg"].groupby("subject")["thick_retina_um"].mean()
        for case in CASE_NAMES:
            d = g[g.case == case]
            ps = d.groupby("subject")["thick_retina_pct"].mean()
            ds = d.groupby("subject")["dstrain_inner_minus_outer_pct"].mean()
            lines.append(f"| {grp} | {d.subject.nunique()} | {t0.mean():.0f} ± {t0.std():.0f} | {case} | "
                         f"{ps.mean():+.2f} ± {ps.std():.2f} | {d['if_peak'].mean():.0f} / {d['if_peak'].max():.0f} | "
                         f"{ds.mean():+.2f} |")
    lines += ["", "## Layer-wise thickness change (%) in the JHU eyes (8 layers, nominal E in kPa)", ""]
    from digeye.biomech.materials import load_table
    tab = load_table()
    hdr = ["group", "layer", "E (kPa)", "mean thickness (µm)"] + list(CASE_NAMES)
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for grp in ("HC", "MS"):
        g = df[df.group == grp]
        for k in JHU.layers:
            t = g[g.case == "IOP 15 mmHg"].groupby("subject")[f"thick_{k}_um"].mean()
            cells = []
            for case in CASE_NAMES:
                v = g[g.case == case].groupby("subject")[f"thick_{k}_pct"].mean()
                cells.append(f"{v.mean():+.2f} ± {v.std():.2f}" if v.notna().any() else "—")
            lines.append(f"| {grp} | {k} | {tab['layers'][k]['E']:g} | {t.mean():.0f} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "jhu_biomech.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
