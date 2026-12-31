"""Predict layers, boundaries and fluid with a REALM checkpoint (no training; CPU or GPU).

Usage:  PYTHONPATH=src python scripts/02c_predict.py --ckpt realm_unet_convnext_s_fold0.pt --data data/processed
                                      [--subjects Subject_01 ...] [--out runs/released/fold0/pred] [--device auto] [--protocol duke8]
Input:  data/processed/<name>.npz as written by 01_prepare_data.py (images (S, H, W) uint8; boundaries / fluid optional).
Output: <out>/<name>.npz with boundaries (S, 8, W) float32 (sub-pixel rows from the heatmap head), conf, labels (S, H, W) uint8
        and fluid_prob -- the same layout as 02_train_fold.py, so 03_eval_cv.py, 04_biomech_demo.py and 20_webviewer_data.py
        can read it from runs/<exp>/fold<k>/pred/.
The released checkpoint is fold 0 of the Duke DME leave-one-patient-out cross-validation (U-Net, ConvNeXt-S encoder,
label head + boundary-heatmap head); research use only, see demo/README.md.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import enforce_order, extract_boundaries  # noqa: E402
from digeye.seg.dataset import normalize_image  # noqa: E402


@torch.no_grad()
def predict(model, images, proto, device, bs=8, tta=True):
    model.eval()
    S, H, W = images.shape
    C = proto.n_classes
    b = np.full((S, proto.n_boundaries, W), np.nan, np.float32)
    conf = np.zeros_like(b)
    lab = np.zeros((S, H, W), np.uint8)
    fprob = np.zeros((S, H, W), np.float32)
    for i in range(0, S, bs):
        x = torch.from_numpy(np.stack([normalize_image(images[s]) for s in range(i, min(i + bs, S))])[:, None]).to(device)
        out = model(x)
        if tta:
            out = out + torch.flip(model(torch.flip(x, dims=[3])), dims=[3])
        seg = F.softmax(out[:, :C].float(), dim=1)
        lab[i:i + bs] = seg.argmax(1).cpu().numpy().astype(np.uint8)
        fprob[i:i + bs] = seg[:, proto.fluid_id].cpu().numpy()
        hm = torch.sigmoid(out[:, C:]).float().cpu().numpy()
        for j in range(hm.shape[0]):
            bb, cf = extract_boundaries(hm[j])
            b[i + j], conf[i + j] = enforce_order(bb), cf
    return dict(boundaries=b, conf=conf, labels=lab, fluid_prob=(fprob * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--subjects", nargs="*", default=None, help="default: every <name>.npz in --data")
    ap.add_argument("--out", default=str(ROOT / "runs" / "released" / "fold0" / "pred"))
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--protocol", default="duke8")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    proto = PROTOCOLS[a.protocol]
    tr = importlib.import_module("02_train_fold")
    model = tr.build_model(a.arch, a.encoder, 1, proto.n_classes + proto.n_boundaries, False)     # label head + one heatmap per boundary
    state = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    files = sorted(Path(a.data).glob("*.npz")) if not a.subjects else [Path(a.data) / f"{s}.npz" for s in a.subjects]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in files:
        d = np.load(f)
        pred = predict(model, d["images"], proto, device, bs=a.batch)
        np.savez_compressed(Path(a.out) / f.name, **pred)
        nb = np.isfinite(pred["boundaries"]).all(axis=(1, 2)).mean()
        print(f"{f.stem}: {d['images'].shape[0]} B-scans, fluid {100 * (pred['labels'] == proto.fluid_id).mean():.2f} % of pixels, "
              f"boundaries defined in {100 * nb:.0f} % of the B-scans -> {Path(a.out) / f.name}", flush=True)


if __name__ == "__main__":
    main()
