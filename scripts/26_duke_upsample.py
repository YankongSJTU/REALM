"""Symmetric sampling control (reviewer request): the JHU control showed that resampling JHU B-scans to the
coarser Duke pixel size degrades the zero-shot error; here the Duke held-out B-scans are resampled to a FINER
lateral grid (2x, cubic) at test time, predicted by the Duke fold models on the upsampled image and the
boundaries are read back at the original columns.  If the finer grid is intrinsically easier to localise, the
in-dataset error should drop; if the effect is a dataset property, it should not.

Usage (GPU): python 26_duke_upsample.py --archs unet_convnext_s unet_r34 [--factors 2]
Output: results/eval/duke_upsample.csv (per slice / boundary MAD vs grader 1, native and upsampled)
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("jz", ROOT / "scripts" / "14b_jhu_zeroshot.py")
jz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jz)
from digeye.schema import PROTOCOLS  # noqa: E402
PROTO = PROTOCOLS["duke8"]
from digeye.seg.boundaries import enforce_order, extract_boundaries  # noqa: E402
from digeye.seg.dataset import normalize_image  # noqa: E402


@torch.no_grad()
def predict_resized(model, img_u8, factor):
    x = normalize_image(img_u8)
    H, W = x.shape
    xu = cv2.resize(x, (W * factor, H), interpolation=cv2.INTER_CUBIC)
    xin = torch.from_numpy(xu[None, None]).cuda().to(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(xin)
        out = out + torch.flip(model(torch.flip(xin, dims=[3])), dims=[3])
    hm = torch.sigmoid(out[:, PROTO.n_classes:].float())[0].cpu().numpy()
    b, cf = extract_boundaries(hm)
    b = enforce_order(b)
    return b[:, ::factor]                                                  # back to the original A-scan positions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="*", default=["unet_convnext_s", "unet_r34"])
    ap.add_argument("--factors", nargs="*", type=int, default=[2])
    a = ap.parse_args()
    trainer = jz.import_trainer()
    eyes = trainer.load_eyes(ROOT / "data" / "processed")
    rows = []
    for arch in a.archs:
        for k in range(10):
            eye = eyes[k]
            native = np.load(ROOT / "runs" / arch / f"fold{k}" / "pred" / f"{eye['name']}.npz")["boundaries"]
            model = jz.load_fold_model(trainer, arch, ROOT / "runs" / arch / f"fold{k}" / "final.pt", (496, 768 * max(a.factors)), PROTO)
            model = model.cuda().to(memory_format=torch.channels_last)
            model.eval()
            ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
            for s in ann:
                y = eye["boundaries"][0, s]
                preds = {"native": native[s]}
                for f in a.factors:
                    preds[f"up{f}x"] = predict_resized(model, eye["images"][s], f)
                for var, b in preds.items():
                    for k2 in range(8):
                        ok = np.isfinite(y[k2])
                        d = np.abs(b[k2][ok] - y[k2][ok])
                        rows.append(dict(arch=arch, subject=eye["name"], slice=int(s), variant=var, boundary=k2,
                                         mad=float(d.mean()), p95=float(np.percentile(d, 95)), n=int(ok.sum())))
            print(f"{arch} fold {k}: done", flush=True)
            del model
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    (ROOT / "results" / "eval").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "eval" / "duke_upsample.csv", index=False)
    sub = df.groupby(["arch", "subject", "variant", "boundary"])["mad"].mean().groupby(level=[0, 1, 2]).mean().groupby(level=[0, 2])
    print(sub.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
