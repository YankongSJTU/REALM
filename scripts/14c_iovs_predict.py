"""Zero-shot 8-boundary segmentation of the Duke IOVS-2012 volumes (healthy-eye baseline) with the
Duke-DME-trained fold models, same Bioptigen system -> native pixel grid, no resampling.

GPU run:  python 14c_iovs_predict.py --archs unet_convnext_s --folds 0 1 2 3 4 5 6 7 8 9
Output:   data/pred_iovs/<volume>.npz   boundaries float32 (S, 8, W) 10-fold ensemble mean, labels uint8 (S, H, W),
                                      conf float32 (S, 8, W), ensemble SD (S, 8, W)
          results/iovs_zeroshot/mad.csv  error of the ensemble against the release's manual THREE boundaries
                                      (ILM <-> Duke 0, IS/OS <-> Duke 5/6, RPE <-> Duke 7) on the delineated A-scans
          results/figures/qc_iovs/<volume>.png  central B-scan with the 8 predicted and 3 manual boundaries
The lateral / axial pixel sizes only enter the evaluation figure; the network sees pixels.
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
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import labels_from_boundaries, fill_boundaries_safe  # noqa: E402

ENCODERS = {"unet_r34": "resnet34", "unet_convnext_s": "tu-convnext_small", "unet_swin_t": "tu-swin_tiny_patch4_window7_224"}
PAIRS = [("ILM", 0, 0), ("IS/OS_vs_EZtop", 1, 5), ("IS/OS_vs_EZbottom", 1, 6), ("RPE", 2, 7)]   # (name, manual idx, duke idx)


def import_trainer():
    spec = importlib.util.spec_from_file_location("t2", ROOT / "scripts" / "02_train_fold.py")
    t2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2)
    return t2


def resize_swin_pos_embed(src, tgt_shape):
    """Swin v1 absolute position embedding (1, n_prefix + h0*w0, C) resampled to a new input size
    (the Duke models were built for 496 x 768; same as 14b_jhu_zeroshot.py)."""
    import torch
    import torch.nn.functional as F
    n0, n1, C = src.shape[1], tgt_shape[1], src.shape[2]
    h0, w0 = 496 // 4, 768 // 4
    prefix = n0 - h0 * w0
    grid0 = src[:, prefix:, :].reshape(1, h0, w0, C).permute(0, 3, 1, 2)
    h1 = 496 // 4
    w1 = (n1 - prefix) // h1
    grid1 = F.interpolate(grid0, size=(h1, w1), mode="bicubic", align_corners=False)
    return torch.cat([src[:, :prefix, :], grid1.permute(0, 2, 3, 1).reshape(1, h1 * w1, C)], dim=1)


def load_fold_model(trainer, arch, ck, img_size, proto):
    import torch
    model = trainer.build_model("unet", ENCODERS[arch], 1, proto.n_classes + proto.n_boundaries, False, img_size=tuple(img_size))
    state = torch.load(ck, map_location="cpu", weights_only=True)
    ref = model.state_dict()
    for k in [k for k in state if k.endswith("absolute_pos_embed")]:
        if state[k].shape != ref[k].shape:
            state[k] = resize_swin_pos_embed(state[k], ref[k].shape)
    model.load_state_dict(state)
    return model


def qc_figure(path, img, pred, manual, name, lat_um, ax_um):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, H, W = img.shape
    s = S // 2
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(img[s], cmap="gray", aspect=ax_um / lat_um if lat_um else "auto")
    cmap = plt.get_cmap("jet")
    for b in range(pred.shape[1]):
        ax.plot(pred[s, b], color=cmap(b / 7), lw=0.8, label=f"pred {b}")
    manual = manual.copy(); manual[manual == 0] = np.nan
    for b, c in zip(range(manual.shape[1]), ["w", "lime", "m"]):
        if np.isfinite(manual[0, s, b]).any():
            ax.plot(manual[0, s, b], color=c, lw=1.2, ls="--")
    ax.set_xlim(W // 4, 3 * W // 4)
    ax.set_title(f"{name}: B-scan {s} — 8 predicted (coloured) vs 3 manual (white/lime/magenta dashed)")
    ax.legend(fontsize=6, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed_iovs"))
    ap.add_argument("--out", default=str(ROOT / "data" / "pred_iovs"))
    ap.add_argument("--res", default=str(ROOT / "results" / "iovs_zeroshot"))
    ap.add_argument("--qc", default=str(ROOT / "results" / "figures" / "qc_iovs"))
    ap.add_argument("--archs", nargs="*", default=["unet_convnext_s"])
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(10)))
    ap.add_argument("--subjects", nargs="*", default=None, help="only these volumes (debug)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    import torch
    duke = PROTOCOLS["duke8"]
    trainer = import_trainer()
    meta = json.load(open(Path(a.data) / "meta.json"))
    files = sorted(Path(a.data).glob("*.npz"))
    if a.subjects:
        files = [f for f in files if f.stem in a.subjects]
    out, res, qc = Path(a.out), Path(a.res), Path(a.qc)
    for d in (out, res, qc):
        d.mkdir(parents=True, exist_ok=True)
    for arch in a.archs:
        rows = []
        parts = {f.stem: [] for f in files}
        for fold in a.folds:
            ck = ROOT / "runs" / arch / f"fold{fold}" / "final.pt"
            if not ck.exists():
                print("missing checkpoint, skipping:", ck)
                continue
            d0 = np.load(files[0])
            model = load_fold_model(trainer, arch, ck, d0["images"].shape[1:], duke)
            model = model.cuda().to(memory_format=torch.channels_last)
            t0 = time.time()
            for f in files:
                eye = dict(images=np.load(f)["images"])
                pred = trainer.predict_slices(model, eye, duke, tta=True, from_heatmaps=True)
                parts[f.stem].append(pred["boundaries"].astype(np.float32))
            print(f"{arch} fold {fold}: {len(files)} volumes, {time.time() - t0:.0f}s", flush=True)
            del model
            torch.cuda.empty_cache()
        for f in files:
            stack = np.stack(parts[f.stem])                                   # (F, S, 8, W)
            ens = stack.mean(axis=0)
            ens[~np.isfinite(stack).all(axis=0)] = np.nan
            sd = stack.std(axis=0)
            d = np.load(f)
            H = d["images"].shape[1]
            lab = np.stack([labels_from_boundaries(fill_boundaries_safe(ens[s]), H, duke) for s in range(len(ens))]).astype(np.uint8)
            np.savez(out / f"{f.stem}.npz", boundaries=ens.astype(np.float32), sd=sd.astype(np.float32), labels=lab,
                     folds=np.array(a.folds), arch=np.array(arch))
            info = meta["subjects"][f.stem]
            man = d["manual3"].copy()
            man[man == 0] = np.nan                                     # volumes without manual delineations store zeros
            for s in range(len(ens)):
                for name, mi, dk in PAIRS:
                    m = np.isfinite(man[0, s, mi]) & np.isfinite(ens[s, dk])
                    if m.sum() >= 16:
                        e = np.abs(ens[s, dk][m] - man[0, s, mi][m])
                        rows.append(dict(arch=arch, volume=f.stem, group=info["group"], slice=s, pair=name, duke_boundary=dk,
                                         mad_px=float(e.mean()), p95_px=float(np.percentile(e, 95)), n=int(m.sum()),
                                         mad_um=float(e.mean() * meta["px_axial_um"])))
            qc_figure(qc / f"{f.stem}.png", d["images"], ens, man, f.stem, meta["px_lateral_um_nominal"], meta["px_axial_um"])
            print(f"  {f.stem}: ensemble of {len(parts[f.stem])} folds -> {out / (f.stem + '.npz')}", flush=True)
        if rows:
            with open(res / f"mad_{arch}.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            import pandas as pd
            t = pd.DataFrame(rows).groupby(["group", "pair"])["mad_um"].agg(["median", "mean", "count"]).round(2)
            print(t.to_string())
    print("done")


if __name__ == "__main__":
    main()
