"""Zero-shot test of the Duke-trained fold models on the JHU MS/HC dataset (no re-training).

GPU run:   python 14b_jhu_zeroshot.py --archs unet_r34 unet_convnext_s --variants native duke
                                   --folds 0 1 2 3 4 5 6 7 8 9 --out results/jhu_zeroshot
CPU only:  python 14b_jhu_zeroshot.py --summarize --out results/jhu_zeroshot

Every fold model predicts all 35 JHU volumes (TTA flip, heatmap boundaries).  Errors are computed
only on the A-scans the graders actually delineated, on the 7 Duke boundaries that have a JHU
counterpart (see schema.DUKE8_TO_JHU9); layer Dice uses the 6 comparable layers (DUKE8_LAYERS_TO_JHU9).
``native`` keeps the JHU pixel grid (1024 A-scans at 5.5-6.2 um); ``duke`` resamples the B-scans
laterally to the Duke pixel size so retinal features have the same pixel scale as in training.
"""
import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS, DUKE8_TO_JHU9, DUKE8_LAYERS_TO_JHU9  # noqa: E402
from digeye.seg.boundaries import labels_from_boundaries, fill_boundaries_safe  # noqa: E402

ENCODERS = {"unet_r34": "resnet34", "unet_convnext_s": "tu-convnext_small", "unet_swin_t": "tu-swin_tiny_patch4_window7_224"}
FIELDS = ["arch", "variant", "fold", "subject", "group", "slice", "type", "key", "name", "value", "n"]


def import_trainer():
    spec = importlib.util.spec_from_file_location("t2", ROOT / "scripts" / "02_train_fold.py")
    t2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2)
    return t2


def resize_swin_pos_embed(src, tgt_shape):
    """Swin v1 absolute position embedding (1, n_prefix + h0*w0, C) resampled to a new input size.
    The Duke models were built for 496 x 768 (grid 124 x 192); prefix tokens are copied, the grid is bicubic."""
    import torch
    import torch.nn.functional as F
    n0, n1, C = src.shape[1], tgt_shape[1], src.shape[2]
    h0, w0 = 496 // 4, 768 // 4
    prefix = n0 - h0 * w0
    grid0 = src[:, prefix:, :].reshape(1, h0, w0, C).permute(0, 3, 1, 2)
    n1_grid = n1 - prefix
    h1, w1 = 496 // 4, n1_grid // (496 // 4)
    assert h1 * w1 == n1_grid, (n0, n1, prefix)
    grid1 = F.interpolate(grid0, size=(h1, w1), mode="bicubic", align_corners=False)
    out = torch.cat([src[:, :prefix, :], grid1.permute(0, 2, 3, 1).reshape(1, n1_grid, C)], dim=1)
    return out


def load_fold_model(trainer, arch, ck, img_size, proto):
    """Fold checkpoint of a Duke model, rebuilt for the given image size (Swin needs the size at construction)."""
    import torch
    model = trainer.build_model("unet", ENCODERS[arch], 1, proto.n_classes + proto.n_boundaries, False,
                                img_size=tuple(img_size))
    state = torch.load(ck, map_location="cpu", weights_only=True)
    ref = model.state_dict()
    for k in [k for k in state if k.endswith("absolute_pos_embed")]:
        if state[k].shape != ref[k].shape:
            state[k] = resize_swin_pos_embed(state[k], ref[k].shape)
    model.load_state_dict(state)
    return model


def load_eyes(proc_dir):
    eyes = []
    for f in sorted(Path(proc_dir).glob("*.npz")):
        d = np.load(f)
        eyes.append(dict(name=f.stem, images=d["images"], boundaries=d["boundaries"],
                         filled=d["filled"], valid=d["valid"]))
    return eyes


INTERP = {"area": "INTER_AREA", "cubic": "INTER_CUBIC", "linear": "INTER_LINEAR", "nearest": "INTER_NEAREST"}


def resample_eye(eye, f, method="area"):
    """Laterally resample to the Duke pixel size (f = jhu lateral px / duke lateral px)."""
    import cv2
    S, H, W = eye["images"].shape
    W2 = int(round(W * f / 32) * 32)
    interp = getattr(cv2, INTERP[method])
    img = np.stack([cv2.resize(im, (W2, H), interpolation=interp) for im in eye["images"]])
    x1 = (np.arange(W2) + 0.5) / f + 0.5                       # 1-based source coordinate of each column
    src = np.clip(np.round(x1 - 1).astype(int), 0, W - 1)
    return dict(name=eye["name"], images=img, boundaries=eye["boundaries"][:, :, src],
                filled=eye["filled"][:, :, src], valid=eye["valid"][:, :, src], width=W2)


def slice_metrics(pb, plab, rb, rl, rvalid):
    """pb (8, W) Duke boundaries, plab (H, W) Duke labels vs JHU rb (9, W), rl (H, W), rvalid (9, W)."""
    rows = []
    for dk, jk in DUKE8_TO_JHU9.items():
        m = np.isfinite(rb[jk]) & np.isfinite(pb[dk])
        if m.sum() >= 16:
            e = np.abs(pb[dk][m] - rb[jk][m])
            rows.append(("mad", dk, float(e.mean()), int(m.sum())))
            rows.append(("p95", dk, float(np.percentile(e, 95)), int(m.sum())))
    cols = rvalid.all(axis=0) & np.isfinite(pb).all(axis=0)
    if cols.sum() >= 16:
        p, r = plab[:, cols], rl[:, cols]
        for d_id, j_ids in DUKE8_LAYERS_TO_JHU9.items():
            A, B = p == d_id, np.isin(r, j_ids)
            rows.append(("dice", d_id - 1, float(2 * (A & B).sum() / max(A.sum() + B.sum(), 1)), int(cols.sum())))
    return rows


def name_of(typ, key, duke):
    return duke.layers[key] if typ == "dice" else duke.boundaries[key]


def run(a, out):
    import torch
    duke, jhup = PROTOCOLS["duke8"], PROTOCOLS["jhu9"]
    trainer = import_trainer()
    eyes = load_eyes(a.data)
    meta = json.load(open(Path(a.data) / "meta.json"))
    assert len(eyes) == len(meta["subjects"]), "meta.json does not match the npz files"
    if a.limit:
        eyes = eyes[:a.limit]
    csv_path = out / "per_slice.csv"
    done = set()
    if csv_path.exists() and not a.overwrite:
        with open(csv_path) as f:
            done = {(r["arch"], r["variant"], r["fold"]) for r in csv.DictReader(f)}
        print("already done:", sorted(done))
    fout = open(csv_path, "a", newline="")
    writer = csv.DictWriter(fout, FIELDS)
    if fout.tell() == 0:
        writer.writeheader()
    for arch in a.archs:
        for variant in a.variants:
            if variant == "native":
                veyes = eyes
            else:                                                      # duke | duke_cubic | duke_nearest | duke_linear
                method = variant.split("_", 1)[1] if "_" in variant else "area"
                veyes = [resample_eye(e, meta["subjects"][e["name"]]["scale_x_um"] / duke.px_lateral_um, method)
                         for e in eyes]
                print(f"variant {variant}: widths {sorted({e['width'] for e in veyes})}")
            H = veyes[0]["images"].shape[1]
            ref_lab = [np.stack([labels_from_boundaries(e["filled"][s], H, jhup) for s in range(len(e["images"]))])
                       for e in veyes]
            folds = [f for f in a.folds if (arch, variant, str(f)) not in done]
            ens_parts = {i: [] for i in range(len(veyes))}
            for fold in folds:
                ck = ROOT / "runs" / arch / f"fold{fold}" / "final.pt"
                model = load_fold_model(trainer, arch, ck, veyes[0]["images"].shape[1:], duke)
                model = model.cuda().to(memory_format=torch.channels_last)
                t0 = time.time()
                for ei, eye in enumerate(veyes):
                    pred = trainer.predict_slices(model, eye, duke, tta=True, from_heatmaps=True)
                    pb, plab = pred["boundaries"], pred["labels"]
                    ens_parts[ei].append(pb.astype(np.float16))
                    grp = meta["subjects"][eye["name"]]["group"]
                    for s in range(len(eye["images"])):
                        for typ, key, val, n in slice_metrics(pb[s], plab[s], eye["boundaries"][s], ref_lab[ei][s],
                                                              eye["valid"][s]):
                            writer.writerow(dict(arch=arch, variant=variant, fold=fold, subject=eye["name"], group=grp,
                                                 slice=s, type=typ, key=key, name=name_of(typ, key, duke),
                                                 value=val, n=n))
                fout.flush()
                print(f"{arch} {variant} fold {fold}: {len(veyes)} volumes, {time.time() - t0:.0f}s", flush=True)
                del model
                torch.cuda.empty_cache()
            if not folds:
                continue
            # 10-fold ensemble: mean boundary position over the folds (NaN if any fold is undefined)
            for ei, eye in enumerate(veyes):
                stack = np.stack(ens_parts[ei]).astype(np.float32)                         # (F, S, 8, W)
                ens = stack.mean(axis=0)
                ens[~np.isfinite(stack).all(axis=0)] = np.nan
                grp = meta["subjects"][eye["name"]]["group"]
                for s in range(len(eye["images"])):
                    plab = labels_from_boundaries(fill_boundaries_safe(ens[s]), H, duke)
                    for typ, key, val, n in slice_metrics(ens[s], plab, eye["boundaries"][s], ref_lab[ei][s],
                                                          eye["valid"][s]):
                        writer.writerow(dict(arch=arch, variant=variant, fold="ens", subject=eye["name"], group=grp,
                                             slice=s, type=typ, key=key, name=name_of(typ, key, duke),
                                             value=val, n=n))
                np.savez_compressed(out / f"pred_{arch}_{variant}_{eye['name']}.npz", boundaries=ens.astype(np.float16))
            fout.flush()
    fout.close()
    print("wrote", csv_path)


def duke_reference(arch):
    """Duke in-distribution error of the same models (vs grader 1) on the 7 mapped boundaries:
    ({boundary: (mean, sd over the 10 held-out eyes)}, overall mean)."""
    import pandas as pd
    p = ROOT / "results" / "eval" / f"{arch}_per_slice.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df = df[df.boundary.isin(DUKE8_TO_JHU9)]
    per = df.groupby(["subject", "boundary"])["mad_g1"].mean().reset_index()
    by_b = per.groupby("boundary")["mad_g1"].agg(["mean", "std"])
    return {int(k): (float(r["mean"]), float(r["std"])) for k, r in by_b.iterrows()}, \
        float(per.groupby("subject")["mad_g1"].mean().mean()), \
        float(per.groupby("subject")["mad_g1"].mean().std())


def summarize(a, out):
    import pandas as pd
    duke = PROTOCOLS["duke8"]
    df = pd.read_csv(out / "per_slice.csv")
    df["fold"] = df["fold"].astype(str)
    meta = json.load(open(Path(a.data) / "meta.json"))["subjects"]
    px = float(np.mean([m["scale_z_um"] for m in meta.values()]))
    lines = [f"# JHU MS/HC zero-shot test of the Duke-trained models ({px:.2f} um/px axial)", "",
             "Duke-trained U-Net fold models applied without any re-training to the 35 JHU volumes "
             "(14 HC, 21 MS, 49 B-scans each).  Errors on the delineated A-scans only; 7 of the 8 Duke "
             "boundaries have a JHU counterpart (Duke EZ bottom has none), 4 layers are identical and 2 are unions "
             "(ONL+IS, OS+RPE).  'single' = per-fold models averaged within subject; 'ens' = 10-fold ensemble.", ""]

    def per_subject(d, folds):
        ps = d.groupby(["arch", "variant", "fold", "subject", "group", "key", "name"], as_index=False)["value"].mean()
        if folds == "single":
            return ps[ps.fold != "ens"].groupby(["arch", "variant", "subject", "group", "key", "name"],
                                                as_index=False)["value"].mean()
        return ps[ps.fold == "ens"]

    for typ, title in (("mad", "Boundary MAD (px)"), ("p95", "Boundary |error| 95th percentile (px)"),
                       ("dice", "Layer Dice")):
        d = df[df.type == typ]
        if d.empty:
            continue
        for folds in ("single", "ens"):
            ps = per_subject(d, folds)
            if ps.empty:
                continue
            names = [n for n in (list(duke.layers) if typ == "dice" else list(duke.boundaries)) if n in set(ps["name"])]
            lines += [f"## {title} - {'single-fold models (fold-averaged)' if folds == 'single' else '10-fold ensemble'}",
                      "", "mean ± SD over subjects", ""]
            hdr = ["arch", "variant", "group"] + names + ["mean"]
            lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
            for (arch, variant, grp), g in ps.groupby(["arch", "variant", "group"]):
                sub = g.groupby("name")["value"].agg(["mean", "std"])
                vals = [sub.loc[n, "mean"] for n in names if n in sub.index]
                cells = [f"{sub.loc[n, 'mean']:.2f} ± {sub.loc[n, 'std']:.2f}" if n in sub.index else "-" for n in names]
                lines.append("| " + " | ".join([arch, variant, f"{grp} (n={g.subject.nunique()})"] + cells
                                               + [f"{np.mean(vals):.2f}"]) + " |")
            lines.append("")

    lines += ["## Headline: mean boundary error over the 7 comparable boundaries", "",
              "| arch | variant | model | HC | MS | all (px) | all (um) | Duke in-distribution (px) | Duke IO (px) |",
              "|---|---|---|---|---|---|---|---|---|"]
    d = df[df.type == "mad"]
    for arch in sorted(d.arch.unique()):
        ref = duke_reference(arch)
        for variant in sorted(d[d.arch == arch].variant.unique()):
            for folds in ("single", "ens"):
                g = per_subject(d[(d.arch == arch) & (d.variant == variant)], folds)
                if g.empty:
                    continue
                g = g.groupby(["subject", "group"], as_index=False)["value"].mean()
                hc, ms = g[g.group == "HC"]["value"], g[g.group == "MS"]["value"]
                ref_txt = f"{ref[1]:.2f} ± {ref[2]:.2f}" if ref else "n/a"
                io_txt = "1.67 (8 boundaries)" if ref else "n/a"
                lines.append(f"| {arch} | {variant} | {'single folds' if folds == 'single' else 'ensemble'} | "
                             f"{hc.mean():.2f} ± {hc.std():.2f} | {ms.mean():.2f} ± {ms.std():.2f} | "
                             f"{g['value'].mean():.2f} ± {g['value'].std():.2f} | {g['value'].mean() * px:.1f} | "
                             f"{ref_txt} | {io_txt} |")
    lines += ["", "Duke in-distribution = the same fold models on their held-out Duke eye vs grader 1, averaged over "
              "the 7 mapped boundaries (mean ± SD over the 10 eyes); Duke IO = Duke grader-1/grader-2 disagreement "
              "(all 8 boundaries)."]
    text = "\n".join(lines)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "jhu_zeroshot.md").write_text(text)
    (out / "summary.md").write_text(text)
    print(text)
    make_figure(a, out, meta, px)


def make_figure(a, out, meta, px):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arch = a.archs[0] if a.archs else "unet_r34"
    df = pd.read_csv(out / "per_slice.csv")
    df = df[(df.arch == arch) & (df.variant == "native") & (df.fold.astype(str) == "ens") & (df.type == "mad")]
    if df.empty:
        return
    per_sub = df.groupby("subject")["value"].mean()
    hc = per_sub[per_sub.index.str.startswith("hc")]
    ms = per_sub[per_sub.index.str.startswith("ms")]
    picks = [hc.idxmin(), (ms - ms.median()).abs().idxmin() if len(ms) else hc.idxmax()]
    fig, axes = plt.subplots(2, 2, figsize=(22, 11))
    cmap = plt.get_cmap("jet")
    s = 24
    for r, sid in enumerate(picks):
        eye = np.load(Path(a.data) / f"{sid}.npz")
        pred = np.load(out / f"pred_{arch}_native_{sid}.npz")["boundaries"].astype(np.float32)
        for c in range(2):
            ax = axes[r, c]
            ax.imshow(eye["images"][s], cmap="gray", vmin=0, vmax=255, aspect="auto", interpolation="nearest")
            for k in range(9):
                ax.plot(np.arange(1024), eye["boundaries"][s, k], lw=1.0, color=cmap(k / 8), alpha=0.9)
            for dk in DUKE8_TO_JHU9:
                ax.plot(np.arange(1024), pred[s, dk], lw=0.9, ls="--", color="w", alpha=0.9)
            ax.set_title(f"{sid} ({meta[sid]['group']}) B-scan {s}: JHU manual (colour) vs Duke-model ensemble "
                         f"(white dashed); subject MAD {per_sub[sid]:.2f} px", fontsize=10)
            if c == 1:
                ax.set_xlim(330, 730), ax.set_ylim(330, 40)
            else:
                ax.set_xlim(0, 1024), ax.set_ylim(496, 0)
    fig.suptitle(f"Zero-shot on JHU (U-Net {arch}, native pixel grid): 7 comparable boundaries, {px:.2f} um/px", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_jhu_zeroshot.png", dpi=110)
    print("wrote results/figures/fig_jhu_zeroshot.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed_jhu"))
    ap.add_argument("--out", default=str(ROOT / "results" / "jhu_zeroshot"))
    ap.add_argument("--archs", nargs="*", default=["unet_r34"])
    ap.add_argument("--variants", nargs="*", default=["native"])
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(10)))
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="only the first N subjects (debug)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        summarize(a, out)
    else:
        run(a, out)


if __name__ == "__main__":
    main()
