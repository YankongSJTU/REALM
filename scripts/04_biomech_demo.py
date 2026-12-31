"""Run the standard load cases (IOP, axial stretch, epiretinal traction) on every annotated
B-scan of every eye and save summaries (+ full fields for the foveal B-scan).

geometry: gt (grader-1 boundaries) | gt2 (grader 2) | gts / gt2s (the same with the manual boundaries smoothed along x,
sigma = 1 px: the per-A-scan jitter of integer-row tracings acts as geometric roughness, 24_review_fe_checks.py F) | oof | ensemble
Both geometry sources are meshed on the same analysis window (the delineated A-scan range minus a
margin), and fluid is only accepted inside the retina (see biomech.pipeline.mesh_from_slice).
Parallel over B-scans; per-subject parts are merged by a final (or --aggregate) call.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.pipeline import central_slice, mesh_from_slice, nominal_materials, standard_cases  # noqa: E402
from digeye.biomech.scenarios import field_maps, run_case, summarise  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
CASES = standard_cases()
MARGIN = 12                                   # A-scans trimmed at each end of the delineated range
CTX, EYE_CACHE = {}, {}


def init_worker(pred_exp, geometry):
    CTX["pred_exp"], CTX["geometry"] = pred_exp, geometry


def _get(name):
    key = (name, CTX["geometry"], CTX["pred_exp"])
    if key not in EYE_CACHE:
        eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        if CTX["geometry"] in ("gt", "gt2", "gts", "gt2s"):                     # grader 1 / grader 2 manual geometry
            g = 0 if CTX["geometry"].startswith("gt2") is False else 1          # ('s' suffix: boundaries smoothed along x, sigma 1 px)
            from scipy.ndimage import gaussian_filter1d
            smooth = CTX["geometry"].endswith("s")
            get = lambda s: ((gaussian_filter1d(np.nan_to_num(eye["boundaries"][g, s], nan=0.0), 1.0, axis=1) if smooth else eye["boundaries"][g, s]),
                             eye["fluid"][g, s] > 0)                           # noqa: E731
        else:
            k = int(name.split("_")[1]) - 1
            base = ROOT / "runs" / CTX["pred_exp"]
            if CTX["geometry"] == "oof":
                pr = np.load(base / f"fold{k}" / "pred" / f"{name}.npz")
            else:
                files = [base / f"fold{j}" / "pred" / f"{name}.npz" for j in range(10)]
                pr = dict(boundaries=np.median(np.stack([np.load(f)["boundaries"] for f in files if f.exists()]), axis=0))
            get = lambda s, pr=pr: (pr["boundaries"][s], pr["labels"][s] == PROTO.fluid_id)   # noqa: E731
        EYE_CACHE[key] = (eye, ann, get)
    return EYE_CACHE[key]


def annotated(name):
    eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
    return eye, np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]


def run_slice(task):
    name, s = task
    eye, ann, get = _get(name)
    central = central_slice(eye)
    bnd, fluid = get(s)
    # one analysis window for both geometry sources: the manually delineated A-scan range minus a
    # margin (predicted boundaries extend to the black image margin, where they are meaningless)
    cols = np.where(np.isfinite(eye["boundaries"][0, s]).all(axis=0))[0]
    xwin = (int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN) if len(cols) else None
    mesh, fem = mesh_from_slice(bnd, fluid, PROTO, x_step=1, xwin=xwin, spike_guard_kw={} if CTX["geometry"] in ("oof", "ensemble") else False)
    E, nu = nominal_materials(mesh, PROTO)
    rows, fields = [], None
    for ci, case in enumerate(CASES):
        sol = run_case(mesh, fem, E, nu, **case["kw"])
        sm = summarise(mesh, fem, E, nu, sol)
        rows.append(dict(subject=name, slice=int(s), central=int(s == central), case=case["name"],
                         family=case["family"], dose=case["dose"], **sm))
        if s == central:
            fm = field_maps(mesh, fem, sol)
            if fields is None:
                fields = dict(nodes=mesh.nodes.astype(np.float32), elems=mesh.elems.astype(np.int32),
                              elem_layer=mesh.elem_layer.astype(np.int16),
                              elem_is_fluid=mesh.elem_is_fluid.astype(np.uint8),
                              X=mesh.X.astype(np.float32), Y0=mesh.Y0.astype(np.float32),
                              boundary_row=mesh.boundary_row, xw_cols=mesh.window_cols(1.5),
                              image=eye["images"][s], gt_boundaries=eye["boundaries"][0, s].astype(np.float32),
                              used_boundaries=np.asarray(bnd, np.float32),
                              fluid_gt=eye["fluid"][0, s].astype(np.uint8), slice=int(s),
                              E=E.astype(np.float32), nu=nu.astype(np.float32))
            for key in ("tmax", "sxx", "syy", "sxy", "vm", "exx", "eyy", "gxy", "ux", "uy"):
                fields[f"c{ci}_{key}"] = fm[key].astype(np.float32)
            fields[f"c{ci}_u"] = sol["u"].astype(np.float32)
    return rows, fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", default="gt", choices=["gt", "gt2", "gts", "gt2s", "oof", "ensemble"])
    ap.add_argument("--pred_exp", default="unet_convnext_s")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--subjects", default="all")
    ap.add_argument("--aggregate", action="store_true", help="only merge the per-subject parts into summaries.csv")
    ap.add_argument("--no-aggregate", action="store_true", help="array tasks: write parts only")
    a = ap.parse_args()
    out = ROOT / "results" / "biomech" / a.geometry
    (out / "parts").mkdir(parents=True, exist_ok=True)
    names = [f"Subject_{i:02d}" for i in range(1, 11)]
    if not a.aggregate:
        if a.subjects != "all":
            names = [f"Subject_{int(x):02d}" for x in a.subjects.split(",")]
        tasks = [(n, int(s)) for n in names for s in annotated(n)[1]]
        per = {n: [] for n in names}
        with Pool(a.workers, initializer=init_worker, initargs=(a.pred_exp, a.geometry)) as pool:
            for i, (rows, fields) in enumerate(pool.imap_unordered(run_slice, tasks, chunksize=2)):
                per[rows[0]["subject"]].extend(rows)
                if fields is not None:
                    np.savez_compressed(out / f"{rows[0]['subject']}_central.npz",
                                        case_names=np.array([c["name"] for c in CASES]),
                                        case_family=np.array([c["family"] for c in CASES]),
                                        case_dose=np.array([c["dose"] for c in CASES], np.float32), **fields)
                if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                    print(f"  {i + 1}/{len(tasks)} B-scans", flush=True)
        for n in names:
            pd.DataFrame(per[n]).to_csv(out / "parts" / f"{n}.csv", index=False)
    if a.no_aggregate:
        return
    parts = sorted((out / "parts").glob("Subject_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(out / "summaries.csv", index=False)
    (out / "cases.json").write_text(json.dumps([{k: v for k, v in c.items() if k != "kw"} for c in CASES], indent=1))
    pd.set_option("display.width", 220)
    print(len(parts), "subjects aggregated")
    print(df.groupby("case")[["thick_retina_pct", "exx_inner_pct", "exx_outer_pct", "cyst_wall_taumax_peak_Pa"]].mean().round(3))


if __name__ == "__main__":
    main()
