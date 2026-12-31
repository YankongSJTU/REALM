"""Spike-guard statistics (reviewer round 3, S2).

How often does the narrow-spike guard of the mesher (pipeline.spike_guard: running median over 41 columns,
excursions > 12 px of length <= 10 columns replaced) fire on the predicted boundaries -- fold models (the paper's
geometry) and the 5 ensemble members -- with what amplitude, where, and is what it removes a spike or a real
feature?  Classification of every replaced run:
  spike      the grader-1 boundary is > 12 px away over the run (the prediction is wrong there)      -> rightly removed
  feature    the grader-1 boundary agrees with the prediction over the run (real narrow anatomy)   -> wrongly removed
  margin     outside the delineated column range (black image margin; never enters the 2-D window)
  no_ref     inside the delineated range but the grader drew no line for that boundary there
Manual boundaries of both graders are scanned with the same detector: an excursion that grader 2 also shows is
real anatomy, one that only grader 1 shows is a tracing artefact.  A refined rule is evaluated as well: replace a
run only when both immediate neighbours are back within 12 px of the running median (a spike that returns),
not when one neighbour continues away from the median (the shoulder of a wider dip or step = real anatomy).

Usage (cluster, 1 CPU):  python scripts/33_spike_guard_stats.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "review_r5"
WINDOW, THRESH, MAX_RUN = 41, 12.0, 10
H = 496


def detect(x, window=WINDOW, thresh=THRESH):
    """(start, run, depth, sign, value, returns) of every excursion |x - running median| > thresh on the finite columns."""
    ok = np.isfinite(x)
    if ok.sum() < window:
        return []
    xs = np.where(ok, x, np.nan)
    half = window // 2
    med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(half, np.nan), xs, np.full(half, np.nan)]), window), axis=1)
    bad = ok & ~np.isnan(med) & (np.abs(x - med) > thresh)
    runs, i = [], 0
    while i < len(bad):
        if bad[i]:
            j = i
            while j + 1 < len(bad) and bad[j + 1]:
                j += 1
            d = x[i:j + 1] - med[i:j + 1]
            m = int(np.argmax(np.abs(d)))
            returns = bool(i > 0 and j + 1 < len(x) and abs(x[i - 1] - med[i]) <= thresh and abs(x[j + 1] - med[j]) <= thresh)
            runs.append((i, j - i + 1, float(abs(d[m])), int(np.sign(d[m])), float(x[i:j + 1][m]), returns))
            i = j + 1
        else:
            i += 1
    return runs


def scan(bnd, subject, model, s, delineated, ref=None, ref_runs=None):
    rows = []
    for k in range(bnd.shape[0]):
        for (c0, run, depth, sign, xval, returns) in detect(bnd[k]):
            r = dict(subject=subject, model=model, slice=s, boundary=k, col0=c0, run=run, depth=depth, sign=sign, value=xval,
                     guarded=bool(run <= MAX_RUN), in_delineated=bool(delineated[c0]) if delineated is not None else True,
                     to_margin=bool(xval < 10 or xval > H - 10), err_px=np.nan, cls="", returns=returns)
            if ref is not None and delineated[c0]:
                g = ref[k][c0:c0 + run]
                r["err_px"] = float(np.nanmean(np.abs(bnd[k][c0:c0 + run] - g))) if np.isfinite(g).any() else np.nan
            rows.append(r)
    if ref_runs is not None:                                                 # manual boundaries: does the other grader show it too?
        for r in rows:
            r["other_grader_agrees"] = bool([1 for (k, c0, ln) in ref_runs if k == r["boundary"] and c0 < r["col0"] + r["run"] and r["col0"] < c0 + ln])
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ann_list, centres, eye_range = [], [], {}, {}
    for kk in range(10):
        subj = f"Subject_{kk + 1:02d}"
        eye = dict(np.load(ROOT / "data" / "processed" / f"{subj}.npz"))
        gb = eye["boundaries"]                                               # (2, 61, 8, 768)
        ann = np.where(np.isfinite(gb[0]).any(axis=(1, 2)))[0]
        delineated = np.isfinite(gb[0, :, 0])                               # (61, 768) columns the grader delineated (per slice)
        any_slice = np.isfinite(gb[0, :, 0]).any(axis=0)                     # (768,) eye-level delineated range
        cols = np.where(any_slice)[0]
        centres[subj], eye_range[subj] = int(round(0.5 * (cols[0] + cols[-1]))), (int(cols[0]), int(cols[-1]))
        ann_list += [(subj, int(s)) for s in ann]
        for s in ann:
            s = int(s)
            r1 = [(k, *rr[:2]) for k in range(8) for rr in detect(gb[0, s, k])]
            r2 = [(k, *rr[:2]) for k in range(8) for rr in detect(gb[1, s, k])]
            rows += scan(gb[0, s], subj, "manual_grader1", s, delineated[s], ref_runs=r2)
            rows += scan(gb[1, s], subj, "manual_grader2", s, delineated[s], ref_runs=r1)
        pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{kk}" / "pred" / f"{subj}.npz")
        for s in range(pr["boundaries"].shape[0]):                           # all 61 slices: what the 3-D volume sees
            ref = gb[0, int(ann[np.argmin(np.abs(ann - s))])]               # nearest annotated slice as the reference
            rows += scan(pr["boundaries"][s], subj, "fold", int(s), delineated[s], ref=ref)
        for m in range(5):
            pm = np.load(ROOT / "runs" / "de_ens" / f"fold{kk}_m{m}" / "pred" / f"{subj}.npz")
            for s in ann:
                s = int(s)
                rows += scan(pm["boundaries"][s], subj, f"member{m}", s, delineated[s], ref=gb[0, s])
        print(subj, "done", flush=True)
    df = pd.DataFrame(rows)
    df["in_3d_window"] = [abs(c0 - centres[s]) <= 200 for s, c0 in zip(df.subject, df.col0)]
    df["in_delineated_eye"] = [eye_range[s][0] <= c0 <= eye_range[s][1] for s, c0 in zip(df.subject, df.col0)]
    is_pred = df.model.str.startswith(("fold", "member"))
    df.loc[is_pred & ~df.in_delineated_eye, "cls"] = "margin"
    df.loc[is_pred & df.in_delineated_eye & (df.err_px > 12), "cls"] = "spike"
    df.loc[is_pred & df.in_delineated_eye & (df.err_px <= 12), "cls"] = "feature"
    df.loc[is_pred & df.in_delineated_eye & df.err_px.isna(), "cls"] = "no_ref"
    man = df.model.str.startswith("manual") & df.guarded
    df.loc[man & df.other_grader_agrees.fillna(False), "cls"] = "both_graders"
    df.loc[man & ~df.other_grader_agrees.fillna(False), "cls"] = "one_grader"
    df.to_csv(OUT / "S_spike_guard_runs.csv", index=False)
    df["depth_bin"] = pd.cut(df.depth, [12, 20, 30, 50, 1e9], labels=["12-20", "20-30", "30-50", ">50"], right=False)
    df["run_bin"] = pd.cut(df.run, [1, 6, 11], labels=["1-5", "6-10"], right=False)
    pd.set_option("display.width", 250)
    ann = pd.Series([(s, int(z)) in set(ann_list) for s, z in zip(df.subject, df.slice)], index=df.index)
    print(f"\nannotated slices: {len(ann_list)}")
    for name, mask, div in (("fold model, annotated slices, 2-D window", (df.model == "fold") & ann & df.in_delineated, 1),
                            ("fold model, all 61 slices, 3-D window", (df.model == "fold") & df.in_3d_window, 1),
                            ("ensemble members, annotated slices, 2-D window", df.model.str.startswith("member") & ann & df.in_delineated, 5)):
        q = df[mask & df.guarded]
        print(f"\n{name}: {len(q) / div:.0f} replaced runs; slices with >= 1 run: {int(q.groupby(['model', 'subject', 'slice']).ngroups) / div:.0f}")
        print("   depth:", {k: int(v / div) for k, v in q.depth_bin.value_counts().sort_index().items()},
              "| run length:", {k: int(v / div) for k, v in q.run_bin.value_counts().sort_index().items()},
              f"| to image margin: {100 * q.to_margin.mean():.0f} %")
        print("   class:", {k: int(v / div) for k, v in q.cls.value_counts().items()}, "| by boundary:", {k: int(v / div) for k, v in q.groupby('boundary').size().items()})
        for c in ("spike", "feature", "no_ref"):
            qq = q[q.cls == c]
            if len(qq):
                print(f"   {c}: depth median {qq.depth.median():.0f} px (max {qq.depth.max():.0f}); err vs grader 1 median {qq.err_px.median():.1f} px;"
                      f" depth {qq.depth_bin.value_counts().sort_index().to_dict()}; slices {int(qq.groupby(['model', 'subject', 'slice']).ngroups) / div:.0f}")
    print("\n== refined rule: replace only runs whose both neighbours are back within 12 px of the running median ==")
    for name, mask, div in (("fold model, annotated, 2-D window", (df.model == "fold") & ann & df.in_delineated, 1),
                            ("fold model, 3-D window, inside the eye-level delineated range", (df.model == "fold") & df.in_3d_window & df.in_delineated_eye, 1),
                            ("ensemble members, annotated, 2-D window", df.model.str.startswith("member") & ann & df.in_delineated, 5)):
        q = df[mask & df.guarded]
        rp = q.returns
        print(f"{name}: runs {len(q) / div:.0f} -> refined replaces {int(rp.sum()) / div:.0f}; spikes kept {int((q.cls == 'spike')[rp].sum()) / div:.0f} of {int((q.cls == 'spike').sum()) / div:.0f};"
              f" features removed {int((q.cls == 'feature')[rp].sum()) / div:.0f} of {int((q.cls == 'feature').sum()) / div:.0f};"
              f" no_ref removed {int((q.cls == 'no_ref')[rp].sum()) / div:.0f} of {int((q.cls == 'no_ref').sum()) / div:.0f};"
              f" depth > 50 px removed {int((q.depth >= 50)[rp].sum()) / div:.0f} of {int((q.depth >= 50).sum()) / div:.0f};"
              f" slices {int(q[rp].groupby(['model', 'subject', 'slice']).ngroups) / div:.0f}")
    qm = df[df.model.str.startswith("manual") & df.guarded & df.in_delineated]
    print(f"manual tracings: replaced runs {len(qm)} -> refined {int(qm.returns.sum())}; both-grader features removed {int(((qm.cls == 'both_graders') & qm.returns).sum())} of {int((qm.cls == 'both_graders').sum())};"
          f" one-grader excursions removed {int(((qm.cls == 'one_grader') & qm.returns).sum())} of {int((qm.cls == 'one_grader').sum())}")
    q = df[df.model.str.startswith("manual") & df.in_delineated]
    print(f"\nmanual boundaries, inside the delineated range: excursions > 12 px: {len(q)} entries; run <= 10: {int(q.guarded.sum())}; "
          f"both graders {int((q.cls == 'both_graders').sum())}; one grader {int((q.cls == 'one_grader').sum())}; depth {q.depth_bin.value_counts().sort_index().to_dict()}; "
          f"by boundary {q.groupby('boundary').size().to_dict()}")
    print("manual replaced runs per (grader, eye, slice, boundary):")
    print(q[q.guarded].groupby(["model", "subject", "slice", "boundary"]).agg(n=("run", "size"), depth=("depth", "max"), both=("cls", lambda c: int((c == "both_graders").sum())), refined=("returns", "sum")).to_string())


def mesher_count():
    """The mesher's own count: guard applied after fill_boundaries_safe + 5-point despike on the full width, runs
    inside the 2-D window [j0, j1] of every annotated B-scan -> slices with >= 1 run (the 'spike_cols' of summaries.csv)."""
    from digeye.biomech.pipeline import spike_guard, despike_boundaries
    from digeye.seg.boundaries import fill_boundaries_safe
    R24 = importlib.import_module("24_review_fe_checks")
    n_slices, n_runs, n_entries, depth, cls, fdepth = 0, 0, 0, [], [], []
    for kk in range(10):
        subj = f"Subject_{kk + 1:02d}"
        eye = dict(np.load(ROOT / "data" / "processed" / f"{subj}.npz"))
        pr = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{kk}" / "pred" / f"{subj}.npz")
        for s in np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]:
            s = int(s); j0, j1 = R24.window_of(eye, s)
            b = despike_boundaries(fill_boundaries_safe(pr["boundaries"][s]), 5)
            b2, _, log = spike_guard(b)
            runs = [(k, c0, ln) for (k, c0, ln) in log if j0 <= c0 <= j1]
            if runs:
                n_slices += 1; n_runs += len(runs)
                for (k, c0, ln) in runs:
                    n_entries += ln; depth.append(float(np.abs(b[k, c0:c0 + ln] - b2[k, c0:c0 + ln]).max()))
                    g = eye["boundaries"][0, s, k, c0:c0 + ln]                     # grader-1 line over the run (NaN where none)
                    err = float(np.nanmean(np.abs(b[k, c0:c0 + ln] - g))) if np.isfinite(g).any() else np.nan
                    cls.append("no_ref" if np.isnan(err) else ("spike" if err > 12 else "feature")); fdepth.append(depth[-1])
    d = np.array(depth); cls = np.array(cls); fdepth = np.array(fdepth)
    print(f"mesher-equivalent: slices with >= 1 replaced run inside the 2-D window: {n_slices} of 110; runs {n_runs}; entries {n_entries}; "
          f"depth median {np.median(d):.0f} px; > 50 px: {int((d > 50).sum())}; > 12-20: {int(((d > 12) & (d <= 20)).sum())}; 20-50: {int(((d > 20) & (d <= 50)).sum())}")
    for c in ("spike", "feature", "no_ref"):
        q = fdepth[cls == c]
        print(f"   {c}: {len(q)} runs; depth median {np.median(q) if len(q) else 0:.0f} px (max {q.max() if len(q) else 0:.0f}); "
              f"depth bins 12-20 / 20-50 / >50: {int((q > 12).sum() - (q > 20).sum()) if len(q) else 0} / {int(((q > 20) & (q <= 50)).sum())} / {int((q > 50).sum())}")


if __name__ == "__main__":
    if "--mesher" in sys.argv:
        mesher_count()
    else:
        main()
