"""Cross-validated evaluation of the layer/boundary segmentation (leave-one-subject-out).

For every held-out subject the prediction of its own fold is compared with both graders:
  * boundary error (mean absolute distance, px and um) per boundary
  * inter-observer error (grader 1 vs 2) and Duke's classical algorithm vs grader 1 as references
  * per-layer Dice and thickness error (um)
  * 10-fold ensemble (median over folds; in-sample for 9/10 models -> optimistic)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import dice, fill_boundaries_safe, labels_from_boundaries  # noqa: E402


def ann_slices(eye):
    return np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]


def mad(a, b, mask):
    if mask.sum() == 0:
        return np.nan
    d = np.abs(a[mask] - b[mask])
    return float(d.mean()), float(np.percentile(d, 95))


def evaluate_pairs(gt, pred_b, proto, auto=None):
    """Per-boundary errors for one B-scan; gt dict with boundaries (2,B,W)."""
    rows = []
    g1, g2 = gt["boundaries"][0], gt["boundaries"][1]
    for b in range(proto.n_boundaries):
        m1, m2 = np.isfinite(g1[b]), np.isfinite(g2[b])
        mc = m1 & m2
        r = dict(boundary=b, name=proto.boundaries[b], n=int(m1.sum()))
        r["mad_g1"], r["p95_g1"] = mad(pred_b[b], g1[b], m1)
        r["mad_g2"], _ = mad(pred_b[b], g2[b], m2)
        r["io"], _ = mad(g1[b], g2[b], mc)
        r["bias_g1"] = float((pred_b[b][m1] - g1[b][m1]).mean()) if m1.sum() else np.nan
        if auto is not None:
            ma = m1 & np.isfinite(auto[b])
            r["auto"], _ = mad(auto[b], g1[b], ma)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="unet_convnext_s")
    ap.add_argument("--folds", type=int, default=10)
    a = ap.parse_args()
    proto = PROTOCOLS["duke8"]
    proc = ROOT / "data" / "processed"
    runs = ROOT / "runs" / a.exp
    out = ROOT / "results" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    um = proto.px_axial_um

    per, ens_per, dice_rows = [], [], []
    for k in range(a.folds):
        name = f"Subject_{k + 1:02d}"
        gt = dict(np.load(proc / f"{name}.npz"))
        pr = np.load(runs / f"fold{k}" / "pred" / f"{name}.npz")
        # ensemble: median boundary over all fold models for this subject
        ens = []
        for j in range(a.folds):
            p = runs / f"fold{j}" / "pred" / f"{name}.npz"
            if p.exists():
                ens.append(np.load(p)["boundaries"])
        ens_b = np.median(np.stack(ens), axis=0) if ens else None
        H = gt["images"].shape[1]
        for s in ann_slices(gt):
            g = dict(boundaries=gt["boundaries"][:, s])
            for r in evaluate_pairs(g, pr["boundaries"][s], proto, gt["auto_layers"][s]):
                per.append(dict(subject=name, slice=int(s), **{kk: v for kk, v in r.items()}))
            if ens_b is not None:
                for r in evaluate_pairs(g, ens_b[s], proto):
                    ens_per.append(dict(subject=name, slice=int(s), mad_g1=r["mad_g1"], mad_g2=r["mad_g2"],
                                        boundary=r["boundary"]))
            # raw boundaries as `b` so that un-delineated columns (image margins) are IGNORE;
            # the filled version only supplies the labels of the delineated columns
            gl = labels_from_boundaries(gt["boundaries"][0, s], H, proto, fluid=gt["fluid"][0, s] > 0,
                                        filled=fill_boundaries_safe(gt["boundaries"][0, s]))
            d = dice(gl, pr["labels"][s], proto.n_classes)
            gb, pb = fill_boundaries_safe(gt["boundaries"][0, s]), pr["boundaries"][s]
            m = np.isfinite(gt["boundaries"][0, s]).all(axis=0)
            for i, key in enumerate(proto.layers):
                t_gt = (gb[i + 1] - gb[i])[m] * um
                t_pr = (pb[i + 1] - pb[i])[m] * um
                dice_rows.append(dict(subject=name, slice=int(s), layer=key,
                                      dice=d[i + 1], thick_gt=float(t_gt.mean()), thick_pred=float(t_pr.mean()),
                                      thick_mae=float(np.abs(t_pr - t_gt).mean()),
                                      thick_bias=float((t_pr - t_gt).mean())))
            dice_rows.append(dict(subject=name, slice=int(s), layer="FLUID", dice=d[proto.fluid_id],
                                  thick_gt=np.nan, thick_pred=np.nan, thick_mae=np.nan, thick_bias=np.nan))
    df = pd.DataFrame(per)
    edf = pd.DataFrame(ens_per)
    ddf = pd.DataFrame(dice_rows)
    df.to_csv(out / f"{a.exp}_per_slice.csv", index=False)
    ddf.to_csv(out / f"{a.exp}_per_slice_dice.csv", index=False)
    subj = df.groupby(["subject", "boundary"]).mean(numeric_only=True).reset_index()
    subj.to_csv(out / f"{a.exp}_per_subject.csv", index=False)

    def agg(frame, col):
        x = frame.groupby("boundary")[col].mean()
        sd = frame.groupby("subject")[col].mean()           # per-subject mean over boundaries
        return x, float(sd.mean()), float(sd.std(ddof=0))

    lines = []
    summ = {}
    for col, label in (("io", "inter-observer (g1 vs g2)"), ("auto", "Duke GTDP algorithm vs g1"),
                       ("mad_g1", "model vs grader 1"), ("mad_g2", "model vs grader 2")):
        if col not in df:
            continue
        x, m, sd = agg(subj, col)
        summ[col] = dict(per_boundary=x.round(3).to_dict(), mean=m, sd=sd,
                         mean_um=m * um, sd_um=sd * um)
        lines.append(f"{label:32s} {m:.3f} +- {sd:.3f} px  ({m * um:.1f} um) | per boundary: " +
                     " ".join(f"{v:.2f}" for v in x.values))
    if len(edf):
        es = edf.groupby(["subject", "boundary"]).mean(numeric_only=True).reset_index()
        _, m, sd = agg(es, "mad_g1")
        summ["ensemble_g1"] = dict(mean=m, sd=sd, mean_um=m * um, note="optimistic: 9/10 models saw the subject")
        lines.append(f"{'10-fold ensemble vs grader 1':32s} {m:.3f} +- {sd:.3f} px  ({m * um:.1f} um) [optimistic]")
    dl = ddf.groupby(["subject", "layer"]).mean(numeric_only=True).reset_index()
    for key, g in dl.groupby("layer", sort=False):
        summ[f"dice_{key}"] = dict(mean=float(g.dice.mean()), sd=float(g.dice.std(ddof=0)),
                                   thick_mae_um=float(g.thick_mae.mean()) if g.thick_mae.notna().any() else None,
                                   thick_bias_um=float(g.thick_bias.mean()) if g.thick_bias.notna().any() else None)
        extra = ""
        if g.thick_mae.notna().any():
            extra = f" | thickness MAE {g.thick_mae.mean():.1f} um (bias {g.thick_bias.mean():+.1f})"
        lines.append(f"Dice {key:10s} {g.dice.mean():.3f} +- {g.dice.std(ddof=0):.3f}{extra}")
    text = "\n".join(lines)
    print(text)
    (out / f"{a.exp}_summary.txt").write_text(text + "\n")
    json.dump(summ, open(out / f"{a.exp}_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
