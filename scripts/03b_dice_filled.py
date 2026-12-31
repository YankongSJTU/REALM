"""Layer Dice of the heatmap boundaries (layers filled between the sub-pixel boundary curves, the
geometry the FE mesh uses) versus the pixel labels of the segmentation head, with the inter-grader
Dice as a second reference.  Same eyes / slices / aggregation as 03_eval_cv.py.

usage: PYTHONPATH=src python scripts/03b_dice_filled.py [--exp unet_convnext_s]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import dice, fill_boundaries_safe, labels_from_boundaries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="unet_convnext_s")
    a = ap.parse_args()
    proto = PROTOCOLS["duke8"]
    proc, runs, out = ROOT / "data" / "processed", ROOT / "runs" / a.exp, ROOT / "results" / "eval"
    rows = []
    for k in range(10):
        name = f"Subject_{k + 1:02d}"
        gt = dict(np.load(proc / f"{name}.npz"))
        pr = np.load(runs / f"fold{k}" / "pred" / f"{name}.npz")
        H = gt["images"].shape[1]
        ann = np.where(np.isfinite(gt["boundaries"][0]).any(axis=(1, 2)))[0]
        for s in ann:
            g1b, g2b = gt["boundaries"][0, s], gt["boundaries"][1, s]
            # raw boundaries as `b` so that un-delineated columns (image margins) become IGNORE;
            # 03_eval_cv.py passed the filled version and therefore scored the margins too
            gl = labels_from_boundaries(g1b, H, proto, fluid=gt["fluid"][0, s] > 0, filled=fill_boundaries_safe(g1b))
            g2f = fill_boundaries_safe(g2b)                # grader 2 scored on grader-1 columns (gaps interpolated)
            g2l = labels_from_boundaries(g2f, H, proto, fluid=gt["fluid"][1, s] > 0)
            fluid_pr = pr["labels"][s] == proto.fluid_id
            pf = labels_from_boundaries(pr["boundaries"][s], H, proto, fluid=fluid_pr, filled=fill_boundaries_safe(pr["boundaries"][s]))
            # the same with the old (margin-inclusive) convention, to document the difference
            gl_old = labels_from_boundaries(fill_boundaries_safe(g1b), H, proto, fluid=gt["fluid"][0, s] > 0)
            d_cls_old = dice(gl_old, pr["labels"][s], proto.n_classes)
            d_cls, d_fill, d_io = dice(gl, pr["labels"][s], proto.n_classes), dice(gl, pf, proto.n_classes), dice(gl, g2l, proto.n_classes)
            # per-A-scan thickness error of the model and of grader 2 (same columns as 03_eval_cv)
            g1f, g2f, pf_f = fill_boundaries_safe(g1b), fill_boundaries_safe(g2b), fill_boundaries_safe(pr["boundaries"][s])
            mcol = np.isfinite(g1b).all(axis=0) & np.isfinite(g2b).all(axis=0)
            um = proto.px_axial_um
            # tail of the per-column boundary error distribution (all boundaries pooled): p95 and fraction > 3 px
            em = np.abs(pf_f[:, mcol] - g1f[:, mcol]).ravel()
            eg = np.abs(g2f[:, mcol] - g1f[:, mcol]).ravel()
            tail = dict(p95_model=float(np.percentile(em, 95)), p95_g2=float(np.percentile(eg, 95)),
                        frac3_model=float((em > 3).mean()), frac3_g2=float((eg > 3).mean()),
                        frac6_model=float((em > 6).mean()), frac6_g2=float((eg > 6).mean()))
            for i, key in enumerate(proto.layers):
                t_gt = (g1f[i + 1] - g1f[i])[mcol] * um
                rows.append(dict(subject=name, slice=int(s), layer=key, dice_cls=d_cls[i + 1], dice_fill=d_fill[i + 1], dice_g2=d_io[i + 1],
                                 dice_cls_margin=d_cls_old[i + 1],
                                 thick_mae_model=float(np.abs((pf_f[i + 1] - pf_f[i])[mcol] * um - t_gt).mean()),
                                 thick_mae_g2=float(np.abs((g2f[i + 1] - g2f[i])[mcol] * um - t_gt).mean()),
                                 pos_mae_model=float((np.abs(pf_f[i][mcol] - g1f[i][mcol]) + np.abs(pf_f[i + 1][mcol] - g1f[i + 1][mcol])).mean() / 2),
                                 pos_mae_g2=float((np.abs(g2f[i][mcol] - g1f[i][mcol]) + np.abs(g2f[i + 1][mcol] - g1f[i + 1][mcol])).mean() / 2), **tail))
            rows.append(dict(subject=name, slice=int(s), layer="FLUID", dice_cls=d_cls[proto.fluid_id],
                             dice_fill=d_fill[proto.fluid_id], dice_g2=d_io[proto.fluid_id], dice_cls_margin=d_cls_old[proto.fluid_id]))
        print(f"  {name} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{a.exp}_dice_filled_per_slice.csv", index=False)

    def table(frame, label):
        subj = frame.groupby(["subject", "layer"], sort=False).mean(numeric_only=True).reset_index()
        cols = ["dice_cls", "dice_cls_margin", "dice_fill", "dice_g2", "thick_mae_model", "thick_mae_g2", "pos_mae_model", "pos_mae_g2",
                "p95_model", "p95_g2", "frac3_model", "frac3_g2", "frac6_model", "frac6_g2"]
        per_layer = subj.groupby("layer", sort=False)[cols].mean()
        sd = subj.groupby("layer", sort=False)[["dice_cls", "dice_fill", "dice_g2"]].std(ddof=0)
        lay = per_layer.drop(index="FLUID")
        lines = [f"[{label}] mean over subjects (SD in brackets); thickness error per A-scan and mean boundary position error, um"]
        for key in per_layer.index:
            c, f, g = per_layer.loc[key, ["dice_cls", "dice_fill", "dice_g2"]]
            extra = (f"   thickness MAE model {per_layer.loc[key, 'thick_mae_model']:.1f} / grader 2 {per_layer.loc[key, 'thick_mae_g2']:.1f}"
                     f"   position MAE model {per_layer.loc[key, 'pos_mae_model']:.1f} / grader 2 {per_layer.loc[key, 'pos_mae_g2']:.1f}") if key != "FLUID" else ""
            lines.append(f"  {key:8s} class-head {c:.3f} ({sd.loc[key, 'dice_cls']:.3f}) [margins incl. {per_layer.loc[key, 'dice_cls_margin']:.3f}]   "
                         f"boundary-filled {f:.3f} ({sd.loc[key, 'dice_fill']:.3f})   grader 2 {g:.3f} ({sd.loc[key, 'dice_g2']:.3f})" + extra)
        if (per_layer.index != "FLUID").any():
            l = lay
            lines.append(f"  thickness MAE (layer mean) model {l.thick_mae_model.mean():.1f} um vs grader 2 {l.thick_mae_g2.mean():.1f} um; "
                         f"position MAE model {l.pos_mae_model.mean():.1f} px vs grader 2 {l.pos_mae_g2.mean():.1f} px")
            lines.append(f"  boundary-error tail: p95 model {l.p95_model.mean():.2f} px vs grader 2 {l.p95_g2.mean():.2f} px; "
                         f"columns > 3 px: model {100 * l.frac3_model.mean():.1f} % vs grader 2 {100 * l.frac3_g2.mean():.1f} %; "
                         f"> 6 px: model {100 * l.frac6_model.mean():.1f} % vs grader 2 {100 * l.frac6_g2.mean():.1f} %")
        lines.append(f"  layer mean  class-head {lay.dice_cls.mean():.3f} [margins incl. {lay.dice_cls_margin.mean():.3f}]   boundary-filled {lay.dice_fill.mean():.3f}   grader 2 {lay.dice_g2.mean():.3f}")
        lines.append(f"  incl. fluid class-head {per_layer.dice_cls.mean():.3f}   boundary-filled {per_layer.dice_fill.mean():.3f}   grader 2 {per_layer.dice_g2.mean():.3f}")
        return "\n".join(lines), per_layer.round(3)

    t_all, tab_all = table(df, "all 10 eyes, leave-one-patient-out")
    t_610, _ = table(df[df.subject.str[-2:].astype(int) >= 6], "subjects 6-10 (ReLayNet test split)")
    text = t_all + "\n" + t_610
    print(text)
    (out / f"{a.exp}_dice_filled_summary.txt").write_text(text + "\n")
    md = ["# Layer Dice on Duke DME: segmentation-head pixel labels vs. heatmap-boundary-filled labels", "",
          "Mean over subjects (leave-one-patient-out, 110 B-scans, grader 1 reference); grader 2 = inter-grader reference.", "",
          "| layer | class head | boundary-filled | grader 2 |", "|---|---|---|---|"]
    for key in tab_all.index:
        md.append(f"| {key} | {tab_all.loc[key, 'dice_cls']:.3f} | {tab_all.loc[key, 'dice_fill']:.3f} | {tab_all.loc[key, 'dice_g2']:.3f} |")
    lay = tab_all.drop(index="FLUID")
    md += ["", f"Layer mean: class head {lay.dice_cls.mean():.3f}, boundary-filled {lay.dice_fill.mean():.3f}, grader 2 {lay.dice_g2.mean():.3f}; "
           f"incl. fluid {tab_all.dice_cls.mean():.3f} / {tab_all.dice_fill.mean():.3f} / {tab_all.dice_g2.mean():.3f}.", "",
           "Reference (Roy et al. 2017, subjects 6-10): ReLayNet 0.90 over layers (expert 2: 0.84); Chiu et al. 2015 (all eyes, 6 mm): KR+GTDP 0.78, inter-manual 0.79 (incl. fluid).",
           "", "Generated by `scripts/03b_dice_filled.py`."]
    (ROOT / "results" / "tables" / "dice_filled.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
