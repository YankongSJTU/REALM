"""Sobol (Saltelli) global sensitivity analysis of the layer-resolved retinal patch model.

Which uncertain inputs actually drive the predicted biomechanics of a real DME retina?
14 inputs (IOP, scleral/choroidal properties, layer-strength contrast, compressibility,
cyst-fluid shear, ERM traction parameters, axial stretch) are sampled on a Saltelli design;
the model is re-solved for every sample on the foveal B-scan of each eye.
"""
import argparse
import json
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.materials import key_vectors, material_vectors  # noqa: E402
from digeye.biomech.pipeline import central_slice, default_table, mesh_from_slice  # noqa: E402
from digeye.biomech.scenarios import scleral_membrane_strain, summarise, run_case  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
# name, low, high, log-uniform
PARAMS = [
    # name, low, high, log-uniform  -- ranges = plausible uncertainty, not the full order-of-magnitude priors
    ("IOP_mmHg", 8.0, 40.0, False),
    ("sclera_E_x", 0.33, 2.0, True),          # posterior-sclera stiffness 1-6 MPa
    ("neural_E_x", 0.3, 3.0, True),           # common scale of all neural layers
    ("inner_outer_contrast", 0.5, 4.0, True),  # (RNFL+GCC) stiffness relative to INL/OPL/ONL
    ("outer_retina_E_x", 0.5, 4.0, True),     # ellipsoid + OS/RPE relative to neural scale
    ("neural_nu", 0.46, 0.4995, False),       # compressibility: poroelastic-consolidated .. incompressible
    ("choroid_E_x", 0.5, 2.0, True),
    ("choroid_nu", 0.40, 0.49, False),
    ("fluid_G_x", 0.05, 1.0, True),           # cyst-fluid shear modulus relative to neural tissue
    ("sclera_nu", 0.45, 0.495, False),
    ("ERM_alpha", 0.0, 0.08, False),          # membrane contraction
    ("ERM_EA", 20.0, 200.0, True),            # membrane axial stiffness (kPa*mm)
    ("ERM_half_width", 0.5, 2.0, False),      # membrane half-width (mm)
    ("axial_stretch", 0.0, 0.08, False),      # extra in-plane stretch (myopia)
]
QOIS = ["thick_retina_pct", "thick_RNFL_pct", "thick_ONL_ISM_pct", "if_tau_peak_Pa", "if_tau_mean_Pa",
        "cyst_wall_taumax_peak_Pa", "dstrain_inner_minus_outer_pct", "max_strain_pct", "exx_inner_pct"]
CTX = {}


def to_physical(u):
    x = np.empty_like(u)
    for j, (_, lo, hi, lg) in enumerate(PARAMS):
        x[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo))) if lg else lo + u[:, j] * (hi - lo)
    return x


def qoi_from_summary(s):
    ifc_peak = [v for k, v in s.items() if k.startswith("if") and k.endswith("_tau_peak_Pa")]
    ifc_mean = [v for k, v in s.items() if k.startswith("if") and k.endswith("_tau_Pa")]
    s = dict(s)
    s["if_tau_peak_Pa"] = max(ifc_peak)
    s["if_tau_mean_Pa"] = max(ifc_mean)
    return [s[q] for q in QOIS]


class Model:
    def __init__(self, name, x_step=2):
        eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
        self.slice = central_slice(eye)
        self.mesh, self.fem = mesh_from_slice(eye["boundaries"][0, self.slice], eye["fluid"][0, self.slice] > 0,
                                              PROTO, x_step=x_step)
        self.table = default_table()
        self.E0, self.nu0 = material_vectors(self.table, self.mesh.elem_layer, PROTO)
        keys, idx = key_vectors(self.mesh.elem_layer, PROTO)
        self.mask = {k: idx == i for i, k in enumerate(keys)}
        self.g = self.table["globe"]

    def run(self, xp):
        mesh = self.mesh
        E, nu = self.E0.copy(), self.nu0.copy()
        p = dict(zip([p[0] for p in PARAMS], xp))
        mid = self.mask["INL"] | self.mask["OPL"] | self.mask["ONL_ISM"]
        inner = self.mask["RNFL"] | self.mask["GCC"]
        outer = self.mask["ISE"] | self.mask["OS_RPE"]
        neural = mid | inner | outer
        E[mid] *= p["neural_E_x"]
        E[inner] *= p["neural_E_x"] * np.sqrt(p["inner_outer_contrast"])
        E[outer] *= p["neural_E_x"] * p["outer_retina_E_x"]
        E[self.mask["CHOROID"]] *= p["choroid_E_x"]
        E[self.mask["SCLERA"]] *= p["sclera_E_x"]
        E[self.mask["FLUID"]] = 6.0 * p["neural_E_x"] * p["fluid_G_x"]
        nu[neural] = p["neural_nu"]
        nu[self.mask["CHOROID"]] = p["choroid_nu"]
        nu[self.mask["SCLERA"]] = p["sclera_nu"]
        fs = scleral_membrane_strain(p["IOP_mmHg"], self.table["tissues"]["SCLERA"]["E"] * p["sclera_E_x"],
                                     p["sclera_nu"], self.g["radius_mm"], self.g["scleral_thickness_mm"])
        fs += p["axial_stretch"]
        erm = None
        if p["ERM_alpha"] > 2e-3:
            erm = dict(half_mm=p["ERM_half_width"], EA=p["ERM_EA"], alpha=p["ERM_alpha"])
        sol = run_case(mesh, self.fem, E, nu, iop_mmhg=p["IOP_mmHg"], far_strain=fs, erm=erm)
        s = summarise(mesh, self.fem, E, nu, sol, xwin_mm=min(1.5, mesh.width / 3))
        cols = mesh.window_cols(min(1.5, mesh.width / 3))
        colsel = np.zeros(mesh.nx, bool)
        colsel[cols] = True
        ecols = np.where(colsel[:-1] & colsel[1:])[0]
        ret = (np.isin(mesh.elem_row, np.arange(mesh.boundary_row[0], mesh.boundary_row[-1]))
               & np.isin(mesh.elem_col, ecols) & ~mesh.elem_degenerate)
        e = sol["eps"][:, ret, :].mean(axis=0)
        s["max_strain_pct"] = float(np.max(np.maximum(np.abs(e[:, 0]), np.abs(e[:, 1]))) * 100.0)
        return qoi_from_summary(s)


def init_worker(names, x_step):
    CTX["models"] = {n: Model(n, x_step) for n in names}


def work(task):
    name, block, u = task            # u: (n, P) in the unit cube
    m = CTX["models"][name]
    xp = to_physical(u)
    t0 = time.time()
    y = np.array([m.run(xp[i]) for i in range(len(xp))], dtype=np.float64)
    return name, block, y, time.time() - t0


def saltelli(n, P, seed):
    # two independent scrambles: consecutive blocks of one Sobol sequence repeat the first
    # coordinate (x0(k+2^m) = x0(k)), which would silently freeze the first parameter
    A = qmc.Sobol(d=P, scramble=True, seed=seed).random(n)
    B = qmc.Sobol(d=P, scramble=True, seed=seed + 1000003).random(n)
    # The two scrambled sequences are not independent row by row (per-input Pearson correlations of
    # up to +-0.95 between A[:, j] and B[:, j] at N = 1024, found 2026-12-28), so the k-th rows of A and
    # B are paired: the Saltelli estimator then sees AB_j ~ A_j and pushes S1 / ST towards zero
    # (sum of total-order indices 0.30-0.38 < 1).  A random re-pairing of the rows of B removes this.
    B = B[np.random.default_rng(seed + 7919).permutation(n)]
    blocks = {"A": A, "B": B}
    for j in range(P):
        ABj = A.copy()
        ABj[:, j] = B[:, j]
        blocks[f"AB{j}"] = ABj
    return blocks


LOG_QOIS = {"thick_retina_pct", "thick_RNFL_pct", "thick_ONL_ISM_pct", "if_tau_peak_Pa", "if_tau_mean_Pa",
            "cyst_wall_taumax_peak_Pa", "max_strain_pct"}


def transform_qoi(y):
    """(..., m) -> Sobol indices are computed on log10|y| for scale-type outputs (the model is
    close to a power law in its inputs, which makes the log scale additive and removes the
    heavy tail that would otherwise let a few extreme samples own the variance)."""
    out = np.array(y, dtype=float)
    for q, qn in enumerate(QOIS):
        if qn in LOG_QOIS:
            v = np.abs(out[..., q])
            out[..., q] = np.where(v > 1e-9, np.log10(np.where(v > 1e-9, v, 1.0)), np.nan)
    return out


def sobol_indices(yA, yB, yAB):
    """First-order and total indices (Saltelli 2010 estimators), NaN-aware.
    yA, yB: (N, m); yAB: (P, N, m) -> S1, ST with shape (P, m)."""
    N, m = yA.shape
    S1 = np.full((yAB.shape[0], m), np.nan)
    ST = np.full((yAB.shape[0], m), np.nan)
    for q in range(m):
        a, b, ab = yA[:, q], yB[:, q], yAB[:, :, q]
        if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(ab).all()):
            continue
        f0 = 0.5 * (a.mean() + b.mean())
        V = 0.5 * (np.mean((a - f0) ** 2) + np.mean((b - f0) ** 2))
        if V <= 0:
            continue
        ac, bc, abc = a - f0, b - f0, ab - f0
        S1[:, q] = (bc[None] * (abc - ac[None])).mean(axis=1) / V
        ST[:, q] = ((ac[None] - abc) ** 2).mean(axis=1) / (2.0 * V)
    return S1, ST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--x_step", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subjects", default="all")
    ap.add_argument("--aggregate", action="store_true", help="only merge the per-subject sample files")
    ap.add_argument("--no-aggregate", action="store_true", help="array tasks: write parts only")
    a = ap.parse_args()
    P = len(PARAMS)
    blocks = saltelli(a.n, P, a.seed)
    out = ROOT / "results" / "sensitivity"
    (out / "parts").mkdir(parents=True, exist_ok=True)
    if not a.aggregate:
        names = [f"Subject_{i:02d}" for i in range(1, 11)]
        if a.subjects != "all":
            names = [f"Subject_{int(x):02d}" for x in a.subjects.split(",")]
        tasks = []
        for name in names:
            for bn, arr in blocks.items():
                for ci, start in enumerate(range(0, a.n, a.chunk)):
                    tasks.append((name, (bn, ci), arr[start:start + a.chunk]))
        print(f"{len(names)} eyes x {len(blocks)} blocks x {a.n} samples = {len(names) * len(blocks) * a.n} solves "
              f"in {len(tasks)} tasks", flush=True)
        res = {n: {bn: np.full((a.n, len(QOIS)), np.nan) for bn in blocks} for n in names}
        t0 = time.time()
        done = 0
        with Pool(a.workers, initializer=init_worker, initargs=(names, a.x_step)) as pool:
            for name, (bn, ci), y, dt in pool.imap_unordered(work, tasks, chunksize=1):
                res[name][bn][ci * a.chunk:ci * a.chunk + len(y)] = y
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)} tasks, {time.time() - t0:.0f}s (last task {dt:.0f}s)", flush=True)
        for name in names:
            yAB = np.stack([res[name][f"AB{j}"] for j in range(P)])          # (P, N, m)
            np.savez_compressed(out / "parts" / f"{name}_samples.npz", yA=res[name]["A"], yB=res[name]["B"],
                                yAB=yAB, uA=blocks["A"], uB=blocks["B"])
        print(f"done in {(time.time() - t0) / 60:.1f} min")
        if a.no_aggregate:
            return
    # ---- aggregate whatever per-subject files exist
    rows = []
    for f in sorted((out / "parts").glob("*_samples.npz")):
        d = np.load(f)
        name = f.name.split("_samples")[0]
        yA, yB, yAB = d["yA"], d["yB"], d["yAB"]                             # raw outputs
        S1, ST = sobol_indices(transform_qoi(yA), transform_qoi(yB), transform_qoi(yAB))   # (P, m)
        xu = np.vstack([d["uA"], d["uB"]])
        yu = np.vstack([yA, yB])
        for j, (pn, *_) in enumerate(PARAMS):
            for q, qn in enumerate(QOIS):
                ok = np.isfinite(yu[:, q])
                rho = (spearmanr(xu[ok, j], yu[ok, q]).correlation
                       if ok.sum() > 10 and np.std(yu[ok, q]) > 0 else np.nan)
                rows.append(dict(subject=name, param=pn, qoi=qn, S1=S1[j, q], ST=ST[j, q], rho=rho))
    df = pd.DataFrame(rows)
    df.to_csv(out / "sobol_per_subject.csv", index=False)
    valid = []
    for f in sorted((out / "parts").glob("*_samples.npz")):
        d = np.load(f)
        ms = np.concatenate([d["yA"][:, QOIS.index("max_strain_pct")], d["yB"][:, QOIS.index("max_strain_pct")]])
        valid.append((f.name.split("_samples")[0], float((ms <= 20).mean()), float(np.median(ms)), float(ms.max())))
    pd.DataFrame(valid, columns=["subject", "frac_small_strain_le20pct", "median_max_strain_pct", "max_max_strain_pct"]).to_csv(
        out / "strain_validity.csv", index=False)
    print("small-strain validity: max(|eps_xx|, |eps_yy|) over the retinal elements (fluid included) of the window <= 20 %:")
    print(pd.DataFrame(valid, columns=["subject", "frac_ok", "median", "max"]).round(3).to_string(index=False))
    agg = df.groupby(["qoi", "param"])[["S1", "ST", "rho"]].mean().reset_index()
    agg.to_csv(out / "sobol_mean.csv", index=False)
    sums = agg.groupby("qoi")[["S1", "ST"]].sum()
    sums.to_csv(out / "sobol_index_sums.csv")
    print("sum of first- / total-order indices over the 14 inputs (ST must be >= 1):")
    print(sums.round(3).to_string())
    piv = agg.pivot(index="param", columns="qoi", values="ST").reindex([p[0] for p in PARAMS])
    pd.set_option("display.width", 220)
    print(f"{len(set(df.subject))} eyes aggregated; total-order Sobol indices on log10-scale outputs (mean over eyes):")
    print(piv.round(2))
    json.dump({"n": a.n, "params": [p[0] for p in PARAMS], "qois": QOIS, "log_scale_qois": sorted(LOG_QOIS),
               "ST_mean": piv.round(4).to_dict()}, open(out / "sobol_mean.json", "w"), indent=1)


if __name__ == "__main__":
    main()
