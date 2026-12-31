"""Post-processing checks for the review (no FE solve, a few minutes on one CPU).

  A  boundary-convention check: where do the Duke-trained boundaries 5 (ISM/ISE) and 6 (ISE/OS) sit relative to the
     JHU manual lines (6 = IS/OS, 7 = OS/RPE, 8 = RPE/BM) on the native grid; IOVS IS/OS from the saved CSV
  B  mesh-rule statistics on the out-of-fold predictions and on the grader-1 lines: fraction of layer-columns
     thinner than 1.5 px (merge rule) per layer; fraction of A-scans with adjacent boundaries < 0.25 px apart
  C  3-D smoothing: MAD of the fold predictions on the annotated slices before / after the [1,2,1] B-scan-axis
     smoother used by 07_biomech_3d.py (1 pass, slice pitch ~123 um)
  D  fluid Dice on Duke subjects 6-10 (ReLayNet comparison subset) and on all eyes: model vs grader 1, grader 2 vs grader 1
Usage: python scripts/27_review_post_checks.py     -> results/review_post/*.csv + printed summary
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import despike_boundaries, fill_boundaries_safe  # noqa: E402

FL = PROTOCOLS["duke8"].fluid_id

OUT = ROOT / "results" / "review_post"
OUT.mkdir(parents=True, exist_ok=True)
LAYERS = ["RNFL", "GCC", "INL", "OPL", "ONL_ISM", "ISE", "OS_RPE"]


def part_a():
    rows = []
    files = sorted((ROOT / "results" / "jhu_zeroshot").glob("pred_unet_convnext_s_native_*.npz"))
    for f in files:
        name = f.stem.replace("pred_unet_convnext_s_native_", "")
        ref = np.load(ROOT / "data" / "processed_jhu" / f"{name}.npz")
        b, y = np.load(f)["boundaries"], ref["boundaries"]
        for dk, jk, lab in ((5, 6, "Duke5 vs JHU IS/OS"), (6, 6, "Duke6 vs JHU IS/OS"), (5, 7, "Duke5 vs JHU OS/RPE"), (6, 7, "Duke6 vs JHU OS/RPE"),
                            (7, 8, "Duke7 vs JHU RPE/BM"), (4, 4, "Duke4 vs JHU OPL/ONL")):
            e, bias = [], []
            for s in range(y.shape[0]):
                ok = np.isfinite(y[s, jk])
                if ok.any():
                    d = b[s, dk][ok] - y[s, jk][ok]
                    e.append(np.abs(d).mean())
                    bias.append(d.mean())
            rows.append(dict(subject=name, pair=lab, mad=float(np.mean(e)), bias=float(np.mean(bias))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "A_jhu_convention_per_subject.csv", index=False)
    agg = df.groupby("pair")[["mad", "bias"]].agg(["mean", "std"]).round(2)
    agg.to_csv(OUT / "A_jhu_convention.csv")
    print("A. Duke-trained boundaries vs JHU manual lines (px, mean ± SD over 35 subjects; bias = Duke − JHU):")
    print(agg.to_string())
    io = pd.read_csv(ROOT / "results" / "iovs_zeroshot" / "mad_unet_convnext_s.csv")
    io = io[io.volume.str.startswith("Group")]
    per = io.groupby(["volume", "pair"]).apply(lambda g: np.average(g.mad_px, weights=g.n)).unstack()
    per.groupby(per.index.str[:6]).mean().round(2).to_csv(OUT / "A_iovs_convention.csv")
    print("\nA. IOVS-2012 (Bioptigen) manual lines vs Duke-trained boundaries (px, mean over volumes):")
    print(per.groupby(per.index.str[:6]).mean().round(2).to_string())


def rule_stats(b):
    """b: (S, 8, W) finite boundaries of the annotated slices -> per-layer thin-column fraction, tight-gap A-scan fraction."""
    th = b[:, 1:, :] - b[:, :-1, :]
    frac_thin = (th < 1.5).mean(axis=(0, 2))
    gap_tight = (th < 0.25).any(axis=1).mean()
    return frac_thin, gap_tight


def part_b():
    rows = []
    for k in range(10):
        name = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{name}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        pred = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{name}.npz")["boundaries"]
        for src, b_all in (("pred", pred), ("grader1", eye["boundaries"][0]), ("grader2", eye["boundaries"][1])):
            b = np.stack([fill_boundaries_safe(b_all[s]) for s in ann])
            cols = np.isfinite(b_all[ann]).all(axis=1)           # (S, W) fully delineated columns
            b = np.where(cols[:, None, :], b, np.nan)
            th = b[:, 1:, :] - b[:, :-1, :]
            row = dict(subject=name, source=src)
            for i, L in enumerate(LAYERS):
                row[f"thin_{L}"] = float(np.nanmean(th[:, i, :] < 1.5))
            row["tight_gap_Ascans"] = float(np.nanmean((th < 0.25).any(axis=1)))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "B_mesh_rules_per_eye.csv", index=False)
    summ = df.groupby("source").mean(numeric_only=True).drop(columns=[]).round(4)
    summ.to_csv(OUT / "B_mesh_rules.csv")
    print("\nB. mesh-rule statistics (fraction of layer-columns < 1.5 px; A-scans with a gap < 0.25 px), mean over eyes:")
    print(summ.to_string())


def part_c():
    rows = []
    for k in range(10):
        name = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{name}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        pred = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{name}.npz")["boundaries"].astype(np.float64)
        sm = pred.copy()
        sm[1:-1] = 0.25 * pred[:-2] + 0.5 * pred[1:-1] + 0.25 * pred[2:]
        sm = despike_boundaries(sm, 11)
        for s in ann:
            y = eye["boundaries"][0, s]
            for lab, b in (("raw", pred[s]), ("smoothed", sm[s])):
                ok = np.isfinite(y)
                d = np.abs(b[ok] - y[ok])
                rows.append(dict(subject=name, slice=int(s), variant=lab, mad=float(d.mean()), p95=float(np.percentile(d, 95))))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "C_3d_smoothing_per_slice.csv", index=False)
    agg = df.groupby(["subject", "variant"])[["mad", "p95"]].mean().groupby("variant").agg(["mean", "std"]).round(3)
    agg.to_csv(OUT / "C_3d_smoothing.csv")
    print("\nC. fold predictions on the annotated slices before / after the 3-D pipeline's [1,2,1] B-scan-axis smoothing (px):")
    print(agg.to_string())


def part_d():
    rows = []
    for k in range(10):
        name = f"Subject_{k + 1:02d}"
        eye = np.load(ROOT / "data" / "processed" / f"{name}.npz")
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        lab = np.load(ROOT / "runs" / "unet_convnext_s" / f"fold{k}" / "pred" / f"{name}.npz")["labels"]
        for s in ann:
            g1, g2 = eye["fluid"][0, s] > 0, eye["fluid"][1, s] > 0
            m = lab[s] == FL
            d = lambda a, b: float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))  # noqa: E731
            rows.append(dict(subject=name, group="6-10" if k >= 5 else "1-5", dice_model=d(m, g1), dice_g2=d(g2, g1),
                             fluid_px_g1=int(g1.sum()), fluid_px_model=int(m.sum())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "D_fluid_dice_per_slice.csv", index=False)
    agg = df.groupby("group")[["dice_model", "dice_g2"]].agg(["mean", "std"]).round(3)
    agg.loc["all"] = df[["dice_model", "dice_g2"]].agg(["mean", "std"]).round(3).values.ravel()
    agg.to_csv(OUT / "D_fluid_dice.csv")
    print("\nD. fluid Dice (full-slice, 2|A∩B|/(|A|+|B|)): model vs grader 1, grader 2 vs grader 1:")
    print(agg.to_string())


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
