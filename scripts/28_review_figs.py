"""Figures requested by the reviewer (2026-12-28).

  fig_mesh_convergence.png   (a) cyst-wall shear statistics vs mesh refinement (8 B-scans, stretch 10 %);
                             (b) eyes 02 and 08 (same fluid fraction) at every refinement level;
                             (c) manual geometry as stored / smoothed vs predicted geometry (ERM 10 %)
  fig_mesh_zoom.png          mesh and maximum shear around the largest cyst-wall shear element, production mesh and 2x refined
  fig_uq_diag.png            (a) ensemble SD vs absolute error (all A-scans of the 10 held-out eyes); (b) reliability diagram
                             of Gaussian intervals from the ensemble and TTA SD and of the conformal intervals; (c) per-eye coverage
Usage: python scripts/28_review_figs.py [--parts abc]      -> results/figures/
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from digeye.biomech.fem2d import invariants  # noqa: E402
from digeye.biomech.materials import load_table, material_vectors  # noqa: E402
from digeye.biomech.pipeline import far_strain  # noqa: E402
from digeye.biomech.scenarios import run_case  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
TAB = load_table(ROOT / "configs" / "materials.yaml")
FIG = ROOT / "results" / "figures"
RV = ROOT / "results" / "review_fe_fixed"


def part_a():
    d = pd.read_csv(RV / "D_convergence.csv")
    if "error" in d:
        d = d[d.error.isna()]
    d = d[d.case == "Axial stretch +10%"]
    g = d.groupby("level").agg(dof=("dof", "mean"), mean=("cw_mean", "mean"), p95=("cw_p95", "mean"), p99=("cw_p99", "mean"), peak=("cw_peak", "mean"))
    n = pd.read_csv(RV / "L_alt_convergence.csv")                                   # wall-restricted fixed-radius averages (round 3)
    n = n[n.case == "Axial stretch +10%"]
    n["nb50_max"] = n["wall50_max"]
    gn = n.groupby("level").agg(dof=("dof", "mean"), nb50_mean=("wall50_mean", "mean"), nb50_max=("wall50_max", "mean"),
                                nb100_mean=("wall100_mean", "mean"), nb100_max=("wall100_max", "mean"), gam50=("gam50_max", "mean"),
                                all50=("all50_max", "mean"))
    f = pd.read_csv(RV / "F_manual_smoothing.csv")
    fm = f.groupby(["case", "source"])[["thick", "dstrain", "if0_peak", "if1_peak"]].mean()
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    x = g.dof.values
    for col, lab, mk in (("mean", "mean over cyst-wall elements", "o"), ("p95", "95th percentile", "s"), ("p99", "99th percentile", "^"), ("peak", "single-element peak", "D")):
        ax[0].plot(x, g[col].values, mk + "-", label=lab)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xticks(x); ax[0].set_xticklabels([f"{int(v/1000)}k" for v in x])
    ax[0].set_xlabel("DOFs of the B-scan mesh (production → 2× → 4× refined)"); ax[0].set_ylabel("cyst-wall shear under 10 % stretch (Pa)")
    ax[0].set_title("(a) raw statistics vs mesh refinement\n(8 B-scans with the largest cyst-wall shear)", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    x = gn.dof.values
    for col, lab, mk in (("nb50_mean", "mean over the wall, r = 50 µm", "o"), ("nb50_max", "largest, r = 50 µm", "D"), ("nb100_mean", "mean over the wall, r = 100 µm", "s"), ("nb100_max", "largest, r = 100 µm", "^")):
        ax[1].plot(x, gn[col].values, mk + "-", label=lab)
    ax[1].plot(x, gn.all50.values, "x--", color="0.5", label="largest, all tissue within 50 µm (earlier definition)")
    ax[1].set_xscale("log")
    ax[1].set_xticks(x); ax[1].set_xticklabels([f"{int(v/1000)}k" for v in x])
    ax[1].set_ylim(0, max(gn.nb50_max.max(), gn.nb100_max.max(), gn.all50.max()) * 1.15)
    ax[1].set_xlabel("DOFs"); ax[1].set_ylabel("mean shear over the cyst-wall elements within r (Pa)")
    ax[1].set_title("(b) fixed-radius averages over the cyst wall itself\n(same 8 B-scans; τ/G within 50 µm: " + " → ".join(f"{v:.0f}" for v in gn.gam50.values) + " %)", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8)
    top = d.sort_values("cw_peak", ascending=False).groupby(["subject", "level"]).head(1)
    topn = n.sort_values("nb50_max", ascending=False).groupby(["subject", "level"]).head(1)          # largest wall-restricted 50-µm average per eye and level
    levels = sorted(d.level.unique())
    w = 0.35
    subj = ("Subject_02", "Subject_08") if set(top.subject.unique()) >= {"Subject_02", "Subject_08"} else tuple(sorted(top.subject.unique())[:2])
    for j, (s_, col) in enumerate(zip(subj, ("C0", "C1"))):
        vals_p, vals_q, vals_n = [], [], []
        for lv in levels:
            r = top[(top.subject == s_) & (top.level == lv)]
            rn = topn[(topn.subject == s_) & (topn.level == lv)]
            vals_p.append(float(r.cw_peak.iloc[0]) if len(r) else np.nan)
            vals_q.append(float(r.cw_p95.iloc[0]) if len(r) else np.nan)
            vals_n.append(float(rn.nb50_max.iloc[0]) if len(rn) else np.nan)
        xx = np.arange(len(levels))
        ax[2].bar(xx - 0.3 + 0.15 * (3 * j), vals_n, 0.15, color=col, alpha=0.45, hatch="..", label=f"eye {s_[-2:]}, 50-µm wall average")
        ax[2].bar(xx - 0.15 + 0.3 * j, vals_q, 0.15, color=col, alpha=0.6, hatch="//", label=f"eye {s_[-2:]}, P95")
        ax[2].bar(xx + 0.3 * j, vals_p, 0.15, color=col, alpha=0.95, label=f"eye {s_[-2:]}, peak")
    for i, lv in enumerate(levels):
        a_, b_ = subj
        r2, r8 = top[(top.subject == a_) & (top.level == lv)], top[(top.subject == b_) & (top.level == lv)]
        n2, n8 = topn[(topn.subject == a_) & (topn.level == lv)], topn[(topn.subject == b_) & (topn.level == lv)]
        ax[2].text(i, max(float(r2.cw_peak.iloc[0]), float(r8.cw_peak.iloc[0])) * 1.3,
                   f"peak ×{float(r2.cw_peak.iloc[0]) / float(r8.cw_peak.iloc[0]):.1f}\nP95 ×{float(r2.cw_p95.iloc[0]) / float(r8.cw_p95.iloc[0]):.1f}\n50 µm ×{float(n2.nb50_max.iloc[0]) / float(n8.nb50_max.iloc[0]):.1f}",
                   ha="center", fontsize=7.5)
    ax[2].set_yscale("log"); ax[2].set_xticks(np.arange(len(levels))); ax[2].set_xticklabels([f"level {lv}" for lv in levels])
    ax[2].set_ylim(100, 1e6)
    ax[2].set_ylabel("cyst-wall shear under 10 % stretch, largest B-scan (Pa)")
    ax[2].set_title("(c) two eyes with the same fluid fraction (1.1 %)\nat every level", fontsize=10)
    ax[2].legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    order = [("gt", "manual\nas stored"), ("gt_smooth1", "manual\nsmoothed"), ("pred", "predicted")]
    xx = np.arange(len(order))
    m = [fm.loc[("ERM traction 10%", o), "dstrain"] for o, _ in order]
    p = [fm.loc[("ERM traction 10%", o), "if0_peak"] for o, _ in order]
    th = [fm.loc[("ERM traction 10%", o), "thick"] for o, _ in order]
    ax2 = ax[3]
    ax2.bar(xx - 0.25, m, 0.25, color="C3", label="inner − outer strain (points)")
    ax2.bar(xx, th, 0.25, color="C2", label="retinal thickening (%)")
    ax2.set_xticks(xx); ax2.set_xticklabels([o[1] for o in order])
    ax2.set_ylabel("inner − outer strain (points) / thickening (%)")
    ax3 = ax2.twinx()
    ax3.bar(xx + 0.25, np.array(p) / 1000, 0.25, color="C0", label="ILM-interface peak shear (kPa)")
    ax3.set_ylabel("ILM-interface peak shear (kPa)"); ax3.set_ylim(0, 11)
    ax2.set_ylim(-2.4, 0.3)
    ax2.set_title("(d) ERM 10 %: geometry source (110 B-scans)", fontsize=10)
    h1, l1 = ax2.get_legend_handles_labels(); h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    for a_ in ax[:3]:
        a_.spines[["top", "right"]].set_visible(False)
    ax2.spines[["top"]].set_visible(False); ax3.spines[["top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mesh_convergence.png", dpi=150)
    print("wrote fig_mesh_convergence.png")


def part_b():
    spec = importlib.util.spec_from_file_location("chk", ROOT / "scripts" / "24_review_fe_checks.py")
    chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
    summ = pd.read_csv(ROOT / "results" / "biomech" / "oof" / "summaries.csv")
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.5))
    kw = dict(iop_mmhg=15.0, far_strain=far_strain(15.0, TAB) + 0.10)
    cmap = plt.cm.viridis
    for row, subj in enumerate(("Subject_02", "Subject_08")):
        eye, pr = chk.oof_geometry(subj)
        s = int(summ[(summ.subject == subj) & (summ.case == "Axial stretch +10%")].sort_values("cyst_wall_taumax_peak_Pa").iloc[-1].slice)
        j0, j1 = chk.window_of(eye, s)
        for ax, level in zip(axs[row], (0, 1)):
            mesh, fem = chk.build_mesh(pr["boundaries"][s], pr["labels"][s] == PROTO.fluid_id, j0, j1, level=level)
            E, nu = material_vectors(TAB, mesh.elem_layer, PROTO)
            sol = run_case(mesh, fem, E, nu, **kw)
            sig = sol["sig"]
            tmax, _, _, _ = invariants(sig[..., 0].mean(0), sig[..., 1].mean(0), sig[..., 2].mean(0))
            fl = mesh.elem_is_fluid
            Fg = mesh.to_grid(fl.astype(np.float32)) > 0.5
            N = np.zeros_like(Fg)
            N[1:, :] |= Fg[:-1, :]; N[:-1, :] |= Fg[1:, :]; N[:, 1:] |= Fg[:, :-1]; N[:, :-1] |= Fg[:, 1:]
            nb = mesh.to_grid((~fl) & N.ravel())                      # solid elements touching a fluid element
            G = mesh.to_grid(tmax * 1e3)                              # Pa, (R, nx)
            imax = np.unravel_index(np.argmax(np.where(nb, G, 0)), G.shape)
            cw = tmax[nb.ravel()] * 1e3
            r0, r1 = max(0, imax[0] - 12), min(mesh.R, imax[0] + 12)
            c0, c1 = max(0, imax[1] - 45), min(mesh.nx, imax[1] + 45)
            X = mesh.X * 1e3
            Y = (mesh.Y0 + sol["u"].reshape(-1, 2)[:, 1].reshape(mesh.X.shape)) * 1e3      # deformed, um
            for r in range(r0, r1):
                for c in range(c0, c1):
                    quad = [(X[r, c], Y[r, c]), (X[r, c + 1], Y[r, c + 1]), (X[r + 1, c + 1], Y[r + 1, c + 1]), (X[r + 1, c], Y[r + 1, c])]
                    fc = "#9ecae1" if Fg[r, c] else cmap(min(G[r, c] / 6000.0, 1.0))
                    ax.add_patch(Polygon(quad, closed=True, facecolor=fc, edgecolor="black", linewidth=0.2))
            ax.set_xlim(X[r0, c0], X[r1, c1 - 1]); ax.set_ylim(Y[r1, c0], Y[r0, c0])   # y down
            ax.set_aspect("equal")
            ax.plot(X[imax[0]:imax[0] + 2, imax[1]], Y[imax[0]:imax[0] + 2, imax[1]], color="red", lw=1.5)
            ax.set_title(f"{subj[-2:]} · level {level} ({fem.ndof:,} DOFs): cyst-wall peak {cw.max():.0f} Pa, P99 {np.percentile(cw, 99):.0f} Pa", fontsize=10)
            ax.set_xlabel("x (µm, deformed)"); ax.set_ylabel("depth (µm, deformed)")
            print(f"{subj} level {level}: patches {(r1 - r0) * (c1 - c0)}, peak elem {imax}", flush=True)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 6000)); sm.set_array([])
    fig.colorbar(sm, ax=axs, label="max shear (σ1 − σ2)/2, Pa; fluid blue; red = peak element", shrink=0.6)
    fig.savefig(FIG / "fig_mesh_zoom.png", dpi=150, bbox_inches="tight")
    print("wrote fig_mesh_zoom.png")


def part_c():
    from digeye.seg.boundaries import fill_boundaries_safe  # noqa: E402
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    allerr, allsd, alltta = [], [], []
    for i in range(10):
        name = f"Subject_{i + 1:02d}"
        eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
        B = np.stack([np.load(ROOT / "runs" / "de_ens" / f"fold{i}_m{m}" / "pred" / f"{name}.npz")["boundaries"] for m in range(5)])
        yhat, s = B.mean(0), np.maximum(B.std(0, ddof=1), 0.1)
        T = np.stack([np.load(ROOT / "runs" / "de_ens" / f"fold{i}_m{m}" / "tta" / f"{name}.npz")["boundaries"].astype(np.float32) for m in range(5)])
        stta = np.maximum(np.nanmean(np.nanstd(T, axis=0), axis=0), 0.1)
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        for sl in ann:
            ok = np.isfinite(eye["boundaries"][0, sl])
            allerr.append(np.abs(eye["boundaries"][0, sl] - yhat[sl])[ok]); allsd.append(s[sl][ok]); alltta.append(stta[sl][ok])
    e, s, st = np.concatenate(allerr), np.concatenate(allsd), np.concatenate(alltta)
    hb = ax[0].hexbin(np.log10(s), np.log10(np.maximum(e, 0.05)), gridsize=45, bins="log", cmap="viridis", mincnt=1)
    ax[0].set_xlabel("log10 ensemble SD (px)"); ax[0].set_ylabel("log10 |error| (px)")
    ax[0].set_title(f"(a) ensemble SD vs error, {len(e):,} A-scans (Spearman {pd.Series(e).corr(pd.Series(s), method='spearman'):.2f})", fontsize=10)
    fig.colorbar(hb, ax=ax[0], label="A-scans per bin (log)")
    from scipy.stats import norm
    levels = np.linspace(0.5, 0.99, 26)
    for v, lab, col in ((s, "Gaussian from ensemble SD", "C0"), (st, "Gaussian from TTA SD", "C1")):
        cov = [np.mean(e <= norm.ppf(0.5 + l / 2) * v) for l in levels]
        ax[1].plot(levels, cov, color=col, label=lab)
    # conformal intervals: quantiles from the two calibration eyes (as in 19_uq_eval)
    spec = importlib.util.spec_from_file_location("uq", ROOT / "scripts" / "19_uq_eval.py")
    uq = importlib.util.module_from_spec(spec); spec.loader.exec_module(uq)
    for alpha, col in ((0.10, "C2"), (0.05, "C3")):
        covs, widths = [], []
        for i in range(10):
            name = f"Subject_{i + 1:02d}"
            eye = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
            B = np.stack([np.load(ROOT / "runs" / "de_ens" / f"fold{i}_m{m}" / "pred" / f"{name}.npz")["boundaries"] for m in range(5)])
            yhat, s_ = B.mean(0), np.maximum(B.std(0, ddof=1), 0.1)
            q = uq.conformal_quantiles(uq.residuals(i, 5, "ens"), alpha)
            half = np.stack([q[k] * s_[:, k] for k in range(8)], axis=1)
            fin = np.isfinite(eye["boundaries"][0])
            covs.append(np.mean(np.abs(eye["boundaries"][0] - yhat)[fin] <= half[fin]))
        ax[1].plot([1 - alpha], [np.mean(covs)], col + "s", ms=8, label=f"conformal {int(round((1-alpha)*100))} % (ensemble-scaled)")
        ax[2].bar(str(int(round((1 - alpha) * 100))) + " %", covs, color=col, alpha=0.6, width=0.6)
    ax[1].plot([0.5, 1], [0.5, 1], "k--", lw=0.8, label="nominal")
    ax[1].set_xlabel("nominal coverage"); ax[1].set_ylabel("empirical coverage"); ax[1].set_xlim(0.5, 1); ax[1].set_ylim(0, 1)
    ax[1].set_title("(b) reliability of the boundary intervals (all A-scans, 10 eyes)", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7, loc="upper left")
    # per-eye coverage bars (conformal 95 %) with min / max annotation
    ax[2].set_ylim(0.8, 1.0); ax[2].axhline(0.95, color="k", ls="--", lw=0.8)
    ax[2].set_ylabel("per-eye coverage"); ax[2].set_title("(c) conformal coverage per eye (bars: eyes 1–10)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig_uq_diag.png", dpi=150)
    print("wrote fig_uq_diag.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="abc")
    a = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if "a" in a.parts:
        part_a()
    if "b" in a.parts:
        part_b()
    if "c" in a.parts:
        part_c()
