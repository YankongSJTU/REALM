"""Uncertainty-aware boundaries and their propagation to the finite-element model (Duke, 10 held-out eyes).

Image-space evaluation of three uncertainty sources for the held-out eye of each fold:
  ens   deep ensemble (M members trained on 7 eyes, 18_deep_ensemble.py): mean boundary and between-member SD
  tta   test-time augmentation (K = 8 affine transforms per member): mean within-member SD
  conf  split-conformal intervals on the ensemble (and, when the calibration eyes' TTA predictions exist, on the
        TTA SD): |y - yhat| / max(s, floor), residual quantiles taken per boundary over all delineated A-scans of the
        two calibration eyes not used for training; nominal 90 % and 95 % coverage.  The guarantee is marginal per
        A-scan under exchangeability of A-scans (n ~ 11,000 residuals from 2 eyes), so per-eye, per-B-scan and
        per-boundary coverage are also reported.
Propagation to the FE model (4 load cases), all on the same analysis window:
  ens_m{m}   Monte-Carlo: each member's boundaries AND fluid labels are meshed and solved (between-member SD)
  fixb_m{m}  ensemble-mean boundaries, member m's fluid labels   -> fluid-only spread
  fixf_m{m}  member m's boundaries, ensemble-vote fluid          -> boundary-only spread
  conf_k{K}{+|-}  ensemble-mean boundaries with ONE boundary moved by its conformal 95 % half-width
             (all others and the fluid fixed) -> single-boundary conformal sensitivity; aggregated over the 8
             boundaries as the maximum |change| and as the root-sum-square (independent errors)
The former "alternating-sign bracket" (every boundary moved at once) was withdrawn on 2026-12-28: it produced
boundary crossings in 100 % of the B-scans and layers collapsed to < 1.5 px everywhere, so its half-range
measured the ordering fix, not the uncertainty.

Usage (cpu): python 19_uq_eval.py [--workers 8] [--members 5] [--alphas 0.10 0.05] [--skip_fe]
Outputs: results/uq/{image_rows,image_slice_rows,fe_rows,conf_clipped}.csv, results/tables/uq_boundaries.md,
         uq_fe.md, results/figures/fig_uq.png
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.pipeline import mesh_from_slice, nominal_materials, standard_cases  # noqa: E402
from digeye.biomech.scenarios import run_case, summarise  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402

PROTO = PROTOCOLS["duke8"]
CASE_NAMES = ("IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")
CASES = [c for c in standard_cases() if c["name"] in CASE_NAMES]
QOIS = ["thick_retina_pct", "thick_rel15_pct", "if_peak", "cyst_wall_taumax_peak_Pa", "cyst_wall_taumax_p95_Pa", "cyst_wall_taumax_p99_Pa",
        "dstrain_inner_minus_outer_pct", "exx_inner_pct"]
FLOOR = 0.1          # px; SD floor for the conformal scaling
MARGIN = 12
CTX = {}


def cal_eyes(i):
    return [(i + 1) % 10, (i + 2) % 10]


def load_gt(i):
    eye = dict(np.load(ROOT / "data" / "processed" / f"Subject_{i + 1:02d}.npz"))
    ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
    return eye, ann


def member_pred(i, m, name):
    d = np.load(ROOT / "runs" / "de_ens" / f"fold{i}_m{m}" / "pred" / f"{name}.npz")
    return d["boundaries"].astype(np.float32), d["labels"]


def tta_pred(i, m, name):
    f = ROOT / "runs" / "de_ens" / f"fold{i}_m{m}" / "tta" / f"{name}.npz"
    return np.load(f)["boundaries"].astype(np.float32) if f.exists() else None


def tta_sd(i, members, name):
    """Mean over members of the within-member SD over the K TTA copies, (S, 8, W)."""
    acc, n = None, 0
    for m in range(members):
        t = tta_pred(i, m, name)
        if t is None:
            continue
        v = np.nanstd(t, axis=0)
        acc = v if acc is None else acc + v
        n += 1
    return (acc / n) if n else None


def residuals(i, members, scale, member=None):
    """Conformal residuals |y - yhat| / max(scale, FLOOR) per boundary, pooled over all delineated A-scans of the
    two calibration eyes (yhat / scale = ensemble mean / SD, the mean TTA SD when scale == 'tta', or — with
    member=m — the m-th member's own prediction and its own TTA SD, scale == 'tta1')."""
    res = {k: [] for k in range(8)}
    for c in cal_eyes(i):
        name = f"Subject_{c + 1:02d}"
        ce = dict(np.load(ROOT / "data" / "processed" / f"{name}.npz"))
        yc = ce["boundaries"][0]
        Bc = np.stack([member_pred(i, m, name)[0] for m in range(members)])
        if scale == "tta1":
            mc = Bc[member]
            tt = tta_pred(i, member, name)
            sc = np.nanstd(tt, axis=0) if tt is not None else None
        else:
            mc = Bc.mean(0)
            sc = np.maximum(Bc.std(0, ddof=1), FLOOR) if scale == "ens" else tta_sd(i, members, name)
        if sc is None:
            return None
        sc = np.maximum(sc, FLOOR)
        for k in range(8):
            ok = np.isfinite(yc[:, k]) & np.isfinite(sc[:, k])
            res[k].extend((np.abs(yc[:, k][ok] - mc[:, k][ok]) / sc[:, k][ok]).tolist())
    return res


def conformal_quantiles(res, alpha):
    """Split-conformal quantile: ceil((n+1)(1-alpha))/n-th smallest residual (per boundary; a boundary
    without calibration residuals (not delineated on the calibration eyes) uses the pooled residual)."""
    pooled = np.sort(np.concatenate([np.asarray(v) for v in res.values() if len(v)]))
    out = {}
    for k, r in res.items():
        r = np.sort(np.asarray(r, dtype=np.float64)) if len(r) else pooled
        n = len(r)
        if n == 0:
            out[k] = float("nan")
            continue
        idx = min(max(int(np.ceil((n + 1) * (1 - alpha))) - 1, 0), n - 1)
        out[k] = float(r[idx])
    return out


def image_space(members, alphas):
    rows, srows = [], []
    from scipy.stats import spearmanr
    for i in range(10):
        eye, ann = load_gt(i)
        name = f"Subject_{i + 1:02d}"
        y = eye["boundaries"][0]                                                   # (S, 8, W), NaN outside delineation
        preds = [member_pred(i, m, name) for m in range(members)]
        B = np.stack([p[0] for p in preds])                                       # (M, S, 8, W)
        yhat = B.mean(0)
        s_ens = np.maximum(B.std(0, ddof=1), FLOOR)
        s_tta_raw = tta_sd(i, members, name)
        s_tta = np.maximum(s_tta_raw, FLOOR) if s_tta_raw is not None else None
        res = {"ens": residuals(i, members, "ens")}
        res["tta"] = residuals(i, members, "tta") if s_tta is not None else None
        # single member + its own TTA SD: the variant that really needs no ensemble
        res["tta1"] = None
        tta1 = {}
        if s_tta is not None:
            covs = {tag: [] for tag in ("cov_tconf1_90", "cov_tconf1_95")}
            widths = {tag: [] for tag in ("width_tconf1_90", "width_tconf1_95")}
            ok1 = True
            for m in range(members):
                r1 = residuals(i, members, "tta1", member=m)
                if r1 is None:
                    ok1 = False; break
                tt = tta_pred(i, m, name)
                s1 = np.maximum(np.nanstd(tt, axis=0), FLOOR)
                yh = preds[m][0]
                for alpha in alphas:
                    tag = int(round((1 - alpha) * 100)); q = conformal_quantiles(r1, alpha)
                    half = np.stack([q[k] * s1[:, k] for k in range(8)], axis=1)
                    finm = np.isfinite(y) & np.isfinite(half)
                    covs[f"cov_tconf1_{tag}"].append(float((np.abs(y - yh)[finm] <= half[finm]).mean()))
                    widths[f"width_tconf1_{tag}"].append(float(half[finm].mean()))
            if ok1:
                res["tta1"] = True
                for k_, v_ in covs.items():
                    tta1[k_] = float(np.mean(v_))
                for k_, v_ in widths.items():
                    tta1[k_] = float(np.mean(v_))
                fin1 = np.isfinite(y)
                mad1 = float(np.mean([np.abs(y - preds[m][0])[fin1].mean() for m in range(members)]))
                tta1["mad_member_tta_point"] = mad1
        fin = np.isfinite(y)
        e = np.abs(y - yhat)
        rho_ens = spearmanr(e[fin], s_ens[fin]).correlation
        mad_member = float(np.mean([np.abs(y - B[m])[fin].mean() for m in range(members)]))
        row = dict(tta1)
        row.update(dict(eye=name, mad_member=mad_member, mad_ensemble=float(e[fin].mean()),
                   spearman_error_vs_sd_ens=float(rho_ens), n_resid=len(res["ens"][0])))
        row["cov_gauss95_ens"] = float((e[fin] <= 1.96 * s_ens[fin]).mean())
        row["width_gauss95_ens"] = float((1.96 * s_ens[fin]).mean())
        row["mean_sd_ens"] = float(s_ens[fin].mean())
        if s_tta is not None:
            row["spearman_error_vs_sd_tta"] = float(spearmanr(e[fin], s_tta[fin]).correlation)
            row["cov_gauss95_tta"] = float((e[fin] <= 1.96 * s_tta[fin]).mean())
            row["width_gauss95_tta"] = float((1.96 * s_tta[fin]).mean())
            row["mean_sd_tta"] = float(s_tta[fin].mean())
        for src, sc in (("ens", s_ens), ("tta", s_tta)):
            if res[src] is None or sc is None:
                continue
            for alpha in alphas:
                tag = int(round((1 - alpha) * 100))
                q = conformal_quantiles(res[src], alpha)
                pre = "conf" if src == "ens" else "tconf"
                half = np.stack([q[k] * sc[:, k] for k in range(8)], axis=1)     # (S, 8, W)
                for k in range(8):
                    ok = np.isfinite(y[:, k])
                    if ok.any():
                        row[f"cov_{pre}{tag}_b{k}"] = float((e[:, k][ok] <= half[:, k][ok]).mean())
                        row[f"width_{pre}{tag}_b{k}"] = float(half[:, k][ok].mean())
                row[f"cov_{pre}{tag}"] = float((e[fin] <= half[fin]).mean())
                row[f"width_{pre}{tag}"] = float(half[fin].mean())
                # per-B-scan coverage of the annotated slices
                for s in ann:
                    m = fin[s]
                    if m.any():
                        srows.append(dict(eye=name, slice=int(s), src=src, alpha=tag, cov=float((e[s][m] <= half[s][m]).mean()),
                                          width=float(half[s][m].mean())))
        rows.append(row)
        print(f"{name}: MAD member {mad_member:.3f} -> ensemble {row['mad_ensemble']:.3f} px, rho ens {rho_ens:.2f}, "
              f"cov95 gauss ens {row['cov_gauss95_ens']:.2f} conf {row.get('cov_conf95', float('nan')):.2f} "
              f"tta-conf {row.get('cov_tconf95', float('nan')):.2f}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(srows)


def fe_task(task):
    i, s, members, alpha = task
    eye, _ = load_gt(i)
    name = f"Subject_{i + 1:02d}"
    y = eye["boundaries"][0]
    cols = np.where(np.isfinite(y[s]).all(axis=0))[0]
    xwin = (int(cols[0]) + MARGIN, int(cols[-1]) - MARGIN) if len(cols) else None
    preds = [member_pred(i, m, name) for m in range(members)]
    B = np.stack([p[0] for p in preds])
    fl_m = [p[1][s] == PROTO.fluid_id for p in preds]
    fl_vote = np.stack(fl_m).mean(0) >= 0.5
    yhat = B[:, s].mean(0)
    s_ens = np.maximum(B[:, s].std(0, ddof=1), FLOOR)
    out = [("base", yhat, fl_vote)]                                         # reference for the single-boundary changes
    for m in range(members):
        out.append((f"ens_m{m}", B[m, s], fl_m[m]))
        out.append((f"fixb_m{m}", yhat, fl_m[m]))
        out.append((f"fixf_m{m}", B[m, s], fl_vote))
    q = conformal_quantiles(CTX["res"][i], alpha)
    clip = []
    for k in range(8):
        d = q[k] * s_ens[k]
        for sign in "+-":
            b = yhat.copy()
            b[k] = yhat[k] + (d if sign == "+" else -d)
            out.append((f"conf_k{k}{sign}", b, fl_vote))
        # was the perturbation larger than the adjacent layers (so that the ordering fix had to clip it)?
        above = (yhat[k] - yhat[k - 1]) if k > 0 else np.full_like(d, np.inf)
        below = (yhat[k + 1] - yhat[k]) if k < 7 else np.full_like(d, np.inf)
        okc = np.isfinite(y[s]).all(axis=0)
        clip.append(dict(subject=name, slice=int(s), boundary=k, half_width_mean=float(d[okc].mean()) if okc.any() else float("nan"),
                         half_width_mean_allcols=float(d.mean()),
                         frac_cols_exceeds_layer=float(np.mean((d > np.minimum(above, below)) & np.isfinite(above) & np.isfinite(below)))))
    rows = []
    for source, bnd, fl in out:
        mesh, fem = mesh_from_slice(bnd, fl, PROTO, x_step=1, xwin=xwin, spike_guard_kw={})
        E, nu = nominal_materials(mesh, PROTO)
        per = {}
        for case in CASES:
            sol = run_case(mesh, fem, E, nu, **case["kw"])
            sm = summarise(mesh, fem, E, nu, sol)
            sm["if_peak"] = max(v for k, v in sm.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
            per[case["name"]] = sm
        t15 = per["IOP 15 mmHg"]["thick_retina_pct"]
        for case in CASES:
            sm = per[case["name"]]
            sm["thick_rel15_pct"] = sm["thick_retina_pct"] - t15
            rows.append(dict(subject=name, slice=int(s), case=case["name"], source=source, **{qq: sm[qq] for qq in QOIS if qq in sm}))
    return rows, clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.10, 0.05])
    ap.add_argument("--skip_fe", action="store_true")
    ap.add_argument("--table_only", action="store_true", help="rebuild the FE table and figure from results/uq/fe_rows.csv")
    a = ap.parse_args()
    if a.table_only:
        fe = pd.read_csv(ROOT / "results" / "uq" / "fe_rows.csv")
        df = pd.read_csv(ROOT / "results" / "uq" / "image_rows.csv")
        fe_table(fe, df, [0.10, 0.05])
        return
    out = ROOT / "results" / "uq"
    out.mkdir(parents=True, exist_ok=True)
    tdir = ROOT / "results" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    df, sdf = image_space(a.members, a.alphas)
    df.to_csv(out / "image_rows.csv", index=False)
    sdf.to_csv(out / "image_slice_rows.csv", index=False)
    names = list(PROTO.boundaries)
    lines = ["# Uncertainty-aware boundaries on the 10 held-out Duke eyes (deep ensemble, M = %d, 7 training eyes; "
             "2 calibration eyes, ~%s scaled residuals per boundary, for conformal intervals)" % (a.members, f"{int(df.n_resid.mean()):,}"), "",
             "| metric | mean over eyes | SD over eyes | min .. max over eyes |", "|---|---|---|---|"]
    for key, label in (("mad_member", "MAD of a single member (px)"), ("mad_ensemble", "MAD of the ensemble mean (px)"),
                       ("spearman_error_vs_sd_ens", "Spearman(error, ensemble SD)"), ("spearman_error_vs_sd_tta", "Spearman(error, TTA SD)"),
                       ("mean_sd_ens", "mean ensemble SD (px)"), ("mean_sd_tta", "mean TTA SD (px)"),
                       ("cov_gauss95_ens", "coverage, ensemble mean ± 1.96 SD (nominal 95 %)"),
                       ("cov_gauss95_tta", "coverage, mean ± 1.96 TTA SD (nominal 95 %)"),
                       ("width_gauss95_ens", "half-width, ± 1.96 SD (px)"), ("width_gauss95_tta", "half-width, ± 1.96 TTA SD (px)")):
        if key in df:
            lines.append(f"| {label} | {df[key].mean():.3f} | {df[key].std():.3f} | {df[key].min():.3f} .. {df[key].max():.3f} |")
    for pre, src in (("conf", "ensemble SD"), ("tconf", "TTA SD")):
        for alpha in a.alphas:
            tag = int(round((1 - alpha) * 100))
            if f"cov_{pre}{tag}" not in df:
                continue
            sb = sdf[(sdf.src == ("ens" if pre == "conf" else "tta")) & (sdf.alpha == tag)]
            lines.append(f"| coverage, conformal {tag} % scaled by {src} (all boundaries) | {df[f'cov_{pre}{tag}'].mean():.3f} | "
                         f"{df[f'cov_{pre}{tag}'].std():.3f} | {df[f'cov_{pre}{tag}'].min():.3f} .. {df[f'cov_{pre}{tag}'].max():.3f} |")
            lines.append(f"| B-scans with coverage >= {tag} % ({src} scale) | {100 * (sb['cov'] >= tag / 100).mean():.0f} % of {len(sb)} | "
                         f"per-B-scan {sb['cov'].min():.2f} .. {sb['cov'].max():.2f} | median {sb['cov'].median():.3f} |")
            lines.append(f"| half-width, conformal {tag} % ({src} scale) (px) | {df[f'width_{pre}{tag}'].mean():.2f} | {df[f'width_{pre}{tag}'].std():.2f} | "
                         f"{df[f'width_{pre}{tag}'].min():.2f} .. {df[f'width_{pre}{tag}'].max():.2f} |")
    lines += ["", "Per boundary: empirical coverage (min .. max over eyes) / mean half-width (px), conformal intervals on the ensemble SD", "",
              "| boundary | " + " | ".join(f"cov {int(round((1 - al) * 100))} % / width" for al in a.alphas) + " |",
              "|---|" + "---|" * len(a.alphas)]
    for k, n in enumerate(names):
        cells = [f"{df[f'cov_conf{int(round((1 - al) * 100))}_b{k}'].mean():.3f} ({df[f'cov_conf{int(round((1 - al) * 100))}_b{k}'].min():.2f}..{df[f'cov_conf{int(round((1 - al) * 100))}_b{k}'].max():.2f}) / "
                 f"{df[f'width_conf{int(round((1 - al) * 100))}_b{k}'].mean():.2f}" for al in a.alphas]
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (tdir / "uq_boundaries.md").write_text(text)
    print(text)
    if a.skip_fe:
        return
    # ---- FE propagation
    CTX["res"] = {i: residuals(i, a.members, "ens") for i in range(10)}
    tasks = [(i, int(s), a.members, 0.05) for i in range(10) for s in load_gt(i)[1]]
    rows, clips = [], []
    with Pool(a.workers) as pool:
        for n, (r, c) in enumerate(pool.imap_unordered(fe_task, tasks, chunksize=1)):
            rows.extend(r)
            clips.extend(c)
            if (n + 1) % 10 == 0 or n + 1 == len(tasks):
                print(f"  {n + 1}/{len(tasks)} B-scans", flush=True)
                pd.DataFrame(rows).to_csv(out / "fe_rows.csv", index=False)
    fe = pd.DataFrame(rows)
    fe.to_csv(out / "fe_rows.csv", index=False)
    pd.DataFrame(clips).to_csv(out / "conf_clipped.csv", index=False)
    fe_table(fe, df, a.alphas)


def fe_table(fe, df, alphas):
    grp = ["case", "subject", "slice"]
    ens = fe[fe.source.str.startswith("ens_")]
    fixb = fe[fe.source.str.startswith("fixb_")]
    fixf = fe[fe.source.str.startswith("fixf_")]
    sd_ens = ens.groupby(grp)[QOIS].std().groupby("case").mean()
    sd_fluid = fixb.groupby(grp)[QOIS].std().groupby("case").mean()
    sd_bnd = fixf.groupby(grp)[QOIS].std().groupby("case").mean()
    mean = ens.groupby(grp)[QOIS].mean().groupby("case").mean()
    # single-boundary conformal sensitivity: change of each output relative to the ensemble-mean geometry
    base = fe[fe.source == "base"].set_index(["subject", "slice", "case"])[QOIS]        # mean boundaries, vote fluid
    conf = fe[fe.source.str.startswith("conf_k")].copy()
    conf["k"] = conf.source.str.extract(r"conf_k(\d)").astype(int)
    conf = conf.set_index(["subject", "slice", "case"])
    delta = (conf[QOIS] - base.loc[conf.index]).abs()
    delta["k"] = conf["k"].values
    dk = delta.reset_index().groupby(["subject", "slice", "case", "k"])[QOIS].max()      # larger of the up / down move, per boundary
    cmax = dk.groupby(level=[0, 1, 2]).max().groupby("case").mean()                      # worst single boundary
    crss = np.sqrt((dk ** 2).groupby(level=[0, 1, 2]).sum()).groupby("case").mean()      # independent errors summed in quadrature
    seg = pd.read_csv(ROOT / "results" / "seg_uncertainty" / "seg_rows.csv")
    mat = pd.read_csv(ROOT / "results" / "seg_uncertainty" / "mat_rows.csv")
    sd_seg = seg.groupby(grp + ["draw"])[QOIS].mean().groupby(level=[0, 1, 2]).std().groupby("case").mean()
    sd_mat = mat.groupby(grp + ["draw"])[QOIS].mean().groupby(level=[0, 1, 2]).std().groupby("case").mean()
    mp = ROOT / "results" / "seg_uncertainty" / "matc_rows.csv"
    sd_matc = pd.read_csv(mp).groupby(grp + ["draw"])[QOIS].mean().groupby(level=[0, 1, 2]).std().groupby("case").mean() if mp.exists() else sd_mat
    lines = ["# Propagation of boundary uncertainty to the FE outputs (Duke, 110 B-scans, 4 load cases)", "",
             "Spread per output (mean over B-scans): SD over the 5 ensemble members (boundaries + fluid vary), split into the "
             "fluid-only part (mean boundaries, member fluid) and the boundary-only part (member boundaries, vote fluid); "
             "single-boundary conformal 95 % sensitivity (one boundary moved by its half-width, all else fixed): largest change "
             "over the 8 boundaries and root-sum-square; 10-fold-model proxy SD; material-prior SD (48 independent draws; ranked prior "
             "if available). Relative values in brackets of the output mean.", "",
             "| load case | output | mean | ensemble SD | fluid-only SD | boundary-only SD | conformal max | conformal RSS | 10-fold proxy SD | material SD | material SD (ranked) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for case in CASE_NAMES:
        for q in QOIS:
            if (q == "thick_rel15_pct" and case == "IOP 15 mmHg") or (q == "thick_retina_pct" and case != "IOP 15 mmHg"):
                continue
            m = mean.loc[case, q]
            rel = lambda v: f"{v:.3g} ({100 * v / abs(m):.0f} %)" if m else f"{v:.3g}"  # noqa: E731
            lines.append(f"| {case} | {q} | {m:.3g} | {rel(sd_ens.loc[case, q])} | {rel(sd_fluid.loc[case, q])} | {rel(sd_bnd.loc[case, q])} | "
                         f"{rel(cmax.loc[case, q])} | {rel(crss.loc[case, q])} | {rel(sd_seg.loc[case, q])} | {rel(sd_mat.loc[case, q])} | {rel(sd_matc.loc[case, q])} |")
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "tables" / "uq_fe.md").write_text(text)
    print(text)
    make_figure(df, sd_ens, cmax, crss, sd_bnd, sd_fluid, sd_seg, sd_mat, mean, alphas)


def make_figure(df, sd_ens, cmax, crss, sd_bnd, sd_fluid, sd_seg, sd_mat, mean, alphas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(PROTO.boundaries)
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.4))
    x = np.arange(8)
    for j, alpha in enumerate(alphas):
        tag = int(round((1 - alpha) * 100))
        ax[0].bar(x - 0.2 + 0.4 * j, [df[f"cov_conf{tag}_b{k}"].mean() for k in range(8)], 0.4, label=f"conformal {tag} %")
        ax[0].axhline(tag / 100, color=f"C{j}", ls="--", lw=0.8)
    ax[0].axhline(df["cov_gauss95_ens"].mean(), color="k", ls=":", lw=1.2,
                  label=f"Gaussian 95 % from ensemble SD (all boundaries): {df['cov_gauss95_ens'].mean():.2f}")
    ax[0].set_xticks(x), ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax[0].set_ylim(0.5, 1.0), ax[0].set_ylabel("empirical coverage of the grader line"), ax[0].set_title("boundary intervals: coverage", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].bar(x - 0.2, [df[f"width_conf95_b{k}"].mean() for k in range(8)], 0.4, label="conformal 95 %")
    ax[1].bar(x + 0.2, [df[f"width_conf90_b{k}"].mean() for k in range(8)], 0.4, label="conformal 90 %")
    ax[1].set_xticks(x), ax[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax[1].set_ylabel("mean half-width (px)"), ax[1].set_title("boundary intervals: width", fontsize=10), ax[1].legend(frameon=False, fontsize=8)
    sel = [("IOP 15 mmHg", "thick_retina_pct", "thinning, IOP 15"), ("Axial stretch +10%", "cyst_wall_taumax_peak_Pa", "cyst-wall shear, stretch 10 %"),
           ("ERM traction 10%", "if_peak", "peak interface shear, ERM 10 %"), ("ERM traction 10%", "cyst_wall_taumax_peak_Pa", "cyst-wall shear, ERM 10 %")]
    xx = np.arange(len(sel))
    for j, (sd, lab) in enumerate(((sd_ens, "ensemble SD"), (cmax, "single-boundary conformal 95 % (max)"),
                                   (sd_seg, "10-fold proxy SD"), (sd_mat, "material SD"))):
        vals = [100 * sd.loc[c, q] / abs(mean.loc[c, q]) for c, q, _ in sel]
        ax[2].bar(xx - 0.3 + 0.2 * j, vals, 0.2, label=lab)
    ax[2].set_yscale("log"), ax[2].set_xticks(xx), ax[2].set_xticklabels([s[2].replace(", ", chr(10)) for s in sel], fontsize=8)
    ax[2].set_ylabel("spread / |mean| (%)"), ax[2].set_title("propagation to FE outputs", fontsize=10), ax[2].legend(frameon=False, fontsize=7, loc="upper right")
    ax[2].set_ylim(0.3, 2000)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_uq.png", dpi=150)
    print("wrote results/figures/fig_uq.png")


if __name__ == "__main__":
    main()
