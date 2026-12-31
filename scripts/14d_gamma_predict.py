"""Zero-shot 8-boundary segmentation of the GAMMA (Topcon Triton) macular volumes with the Duke-DME-trained
fold models -- feasibility test for a cross-device "glaucoma regime" geometry.

Two input variants:
  native : the Triton pixel grid (992 x 512, ~2.6 um axial / 5.86 um lateral, nominal)
  duke   : each B-scan resampled to the Duke pixel sizes (axial x 3.87/axial, lateral x 11.3/lateral) so the
           retina has the same pixel scale as in training; predictions are mapped back to the native grid
Output: data/pred_gamma/<id>_<variant>.npz   boundaries float32 (S, 8, W) native rows/cols (ensemble mean),
                                               conf, labels uint8 (S, H, W), sd (S, 8, W)
        results/figures/qc_gamma/<id>_<variant>.png   central B-scan with the 8 boundaries
GPU:  python 14d_gamma_predict.py --subjects 0001 0004 0008 --folds 0 1 2 --variants native duke
"""
import argparse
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


def import_14c():
    spec = importlib.util.spec_from_file_location("c14", ROOT / "scripts" / "14c_iovs_predict.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def resample_stack(imgs, f_ax, f_lat):
    """(S, H, W) uint8 -> (S, H2, W2): resize to the Duke pixel scale; returns the image and the exact factors."""
    import cv2
    S, H, W = imgs.shape
    W2 = int(round(W * f_lat / 32) * 32)
    H2 = int(round(H * f_ax / 32) * 32)
    interp = cv2.INTER_CUBIC if (f_ax > 1 or f_lat > 1) else cv2.INTER_AREA
    out = np.stack([cv2.resize(im, (W2, H2), interpolation=interp) for im in imgs])
    return out, H2 / H, W2 / W


def qc_figure(path, img, pred, name, lat_um, ax_um, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, H, W = img.shape
    s = S // 2
    th = pred[s, -1] - pred[s, 0]
    ok = np.isfinite(th)
    r0, r1 = (int(np.nanmin(pred[s])) - 60, int(np.nanmax(pred[s])) + 80) if ok.any() else (0, H)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(img[s], cmap="gray", aspect=(ax_um / lat_um) if lat_um else "auto", vmin=0, vmax=230)
    ax.set_xlim(W // 4, 3 * W // 4)
    ax.set_ylim(min(H, r1), max(0, r0))
    cmap = plt.get_cmap("jet")
    for b in range(pred.shape[1]):
        ax.plot(pred[s, b], color=cmap(b / 7), lw=0.9, label=f"{b}")
    ax.set_title(title)
    ax.legend(fontsize=6, ncol=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed_gamma"))
    ap.add_argument("--out", default=str(ROOT / "data" / "pred_gamma"))
    ap.add_argument("--qc", default=str(ROOT / "results" / "figures" / "qc_gamma"))
    ap.add_argument("--archs", nargs="*", default=["unet_convnext_s"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="*", default=["native", "duke"])
    ap.add_argument("--subjects", nargs="*", default=None)
    a = ap.parse_args()
    import torch
    duke = PROTOCOLS["duke8"]
    c14 = import_14c()
    trainer = c14.import_trainer()
    meta = json.load(open(Path(a.data) / "meta.json"))
    files = sorted(Path(a.data).glob("*.npz"))
    if a.subjects:
        files = [f for f in files if f.stem in a.subjects]
    out, qc = Path(a.out), Path(a.qc)
    for d in (out, qc):
        d.mkdir(parents=True, exist_ok=True)
    ax_um, lat_um = meta["px_axial_um_nominal"], meta["px_lateral_um_nominal"]
    for variant in a.variants:
        f_ax = duke.px_axial_um / ax_um if variant == "duke" else 1.0
        f_lat = duke.px_lateral_um / lat_um if variant == "duke" else 1.0
        for arch in a.archs:
            parts = {f.stem: [] for f in files}
            for fold in a.folds:
                ck = ROOT / "runs" / arch / f"fold{fold}" / "final.pt"
                if not ck.exists():
                    print("missing checkpoint, skipping:", ck)
                    continue
                model = None
                t0 = time.time()
                for f in files:
                    imgs = np.load(f)["images"]
                    x, fx, fw = (imgs, 1.0, 1.0) if variant == "native" else resample_stack(imgs, f_ax, f_lat)
                    if model is None:
                        model = c14.load_fold_model(trainer, arch, ck, x.shape[1:], duke)
                        model = model.cuda().to(memory_format=torch.channels_last)
                    pred = trainer.predict_slices(model, dict(images=x), duke, tta=True, bs=4 if variant == "duke" else 16,
                                                  from_heatmaps=True)
                    b = pred["boundaries"].astype(np.float32)                  # (S, 8, W2) resampled pixels
                    if variant == "duke":                                       # -> native grid (pixel-centre convention)
                        S_, _, W2 = b.shape
                        jn = (np.arange(imgs.shape[2]) + 0.5) / fw - 0.5
                        b = np.stack([np.interp(jn, np.arange(W2), b[s, k]) for s in range(S_) for k in range(8)]).reshape(S_, 8, -1)
                        b = (b + 0.5) / fx - 0.5
                    parts[f.stem].append(b.astype(np.float32))
                print(f"{arch} {variant} fold {fold}: {len(files)} volumes, {time.time() - t0:.0f}s", flush=True)
                del model
                torch.cuda.empty_cache()
            for f in files:
                stack = np.stack(parts[f.stem])
                ens = stack.mean(axis=0)
                ens[~np.isfinite(stack).all(axis=0)] = np.nan
                sd = stack.std(axis=0)
                d = np.load(f)
                H, W = d["images"].shape[1:]
                lab = np.stack([labels_from_boundaries(fill_boundaries_safe(ens[s]), H, duke) for s in range(len(ens))]).astype(np.uint8)
                np.savez(out / f"{f.stem}_{variant}.npz", boundaries=ens.astype(np.float32), sd=sd.astype(np.float32), labels=lab,
                         folds=np.array(a.folds), arch=np.array(arch), variant=np.array(variant))
                g = meta["subjects"][f.stem]["grade"]
                qc_figure(qc / f"{f.stem}_{variant}.png", d["images"], ens, f.stem, lat_um, ax_um,
                          f"GAMMA {f.stem} ({g}) {variant}, {len(a.folds)}-fold zero-shot, B-scan {len(ens) // 2}")
                print(f"  {f.stem} {variant}: -> {out / (f.stem + '_' + variant + '.npz')}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
