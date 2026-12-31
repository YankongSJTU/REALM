"""Deep ensembles for boundary uncertainty (Duke, leave-one-patient-out with a calibration split).

For every held-out eye i, two further eyes c1(i) = i+1, c2(i) = i+2 (mod 10) serve as the conformal
calibration set and M independently initialised / augmented U-Net ConvNeXt-S models are trained on the
remaining 7 eyes (same recipe as 02_train_fold.py: 3000 iterations, batch 16, AdamW 3e-4, OneCycle,
bf16, heatmap head).  Each member predicts its held-out eye (test) and the two calibration eyes:
  pred/<eye>.npz : boundaries (S, 8, W) flip-TTA point prediction, labels (S, H, W), conf
  tta/<eye>.npz  : K = 8 test-time augmentations (flip x rotation +-2 deg x scale 0.98 / 1.02) of the
                   held-out eye, boundaries (K, S, 8, W) mapped back to the original frame (+ labels)
Usage (GPU, one array task per member): python 18_deep_ensemble.py --fold i --member m [--members 5]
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
import cv2  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import enforce_order, extract_boundaries  # noqa: E402
from digeye.seg.dataset import DukeSliceDataset, normalize_image  # noqa: E402
from digeye.seg.losses import MultiTaskLoss  # noqa: E402

PROTO = PROTOCOLS["duke8"]
TTA = [(fl, ang, sc) for fl in (0, 1) for ang in (-2.0, 2.0) for sc in (0.98, 1.02)]      # K = 8, mild perturbations


def import_trainer():
    spec = importlib.util.spec_from_file_location("t2", ROOT / "scripts" / "02_train_fold.py")
    t2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2)
    return t2


def cal_eyes(i):
    return [(i + 1) % 10, (i + 2) % 10]


@torch.no_grad()
def predict_transform(model, img_u8, flip, angle, scale):
    """Prediction on an affine-augmented copy of one B-scan, mapped back to the original frame."""
    x = normalize_image(img_u8)
    H, W = x.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    xw = cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
    xin = torch.from_numpy(xw[None, None]).cuda().to(memory_format=torch.channels_last)
    if flip:
        xin = torch.flip(xin, dims=[3])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(xin)
    if flip:
        out = torch.flip(out, dims=[3])
    C = PROTO.n_classes
    seg = F.softmax(out[:, :C].float(), dim=1)[0].argmax(0).cpu().numpy().astype(np.uint8)
    hm = torch.sigmoid(out[:, C:]).float()[0].cpu().numpy()
    b = enforce_order(extract_boundaries(hm)[0])
    Minv = cv2.invertAffineTransform(M)
    lab = cv2.warpAffine(seg, Minv, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    bo = np.full_like(b, np.nan)
    xs = np.arange(W, dtype=np.float64)
    for k in range(b.shape[0]):
        ok = np.isfinite(b[k])
        if not ok.any():
            continue
        X = Minv[0, 0] * xs[ok] + Minv[0, 1] * b[k][ok] + Minv[0, 2]
        Y = Minv[1, 0] * xs[ok] + Minv[1, 1] * b[k][ok] + Minv[1, 2]
        o = np.argsort(X)
        X, Y = X[o], Y[o]
        inside = (xs >= X[0]) & (xs <= X[-1])
        bo[k, inside] = np.interp(xs[inside], X, Y)
    return bo, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--member", type=int, required=True)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "runs" / "de_ens"))
    a = ap.parse_args()
    trainer = import_trainer()
    eyes = trainer.load_eyes(ROOT / "data" / "processed")
    cal = cal_eyes(a.fold)
    seed = 1000 * a.fold + 17 * a.member
    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir = Path(a.out) / f"fold{a.fold}_m{a.member}"
    (out_dir / "pred").mkdir(parents=True, exist_ok=True)
    (out_dir / "tta").mkdir(parents=True, exist_ok=True)
    if (out_dir / "tta" / f"{eyes[a.fold]['name']}.npz").exists() and (out_dir / "done").exists():
        print("already done", out_dir)
        return
    tr_items = [(j, int(s)) for j in range(10) if j not in (a.fold, *cal)
                for s in np.where(np.isfinite(eyes[j]["boundaries"][0]).any(axis=(1, 2)))[0]]
    t0 = time.time()
    ds = DukeSliceDataset(eyes, tr_items, PROTO, train=True, graders=(0, 1), sigma=1.0, seed=seed)
    print(f"fold {a.fold} member {a.member}: {len(tr_items)} training slices from 7 eyes, cal {cal}, "
          f"held-out {eyes[a.fold]['name']}, prep {time.time() - t0:.0f}s", flush=True)

    def worker_init(wid):
        ds.rng = np.random.default_rng(seed * 1000 + wid + torch.initial_seed() % 100000)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True,
                        persistent_workers=True, worker_init_fn=worker_init, prefetch_factor=4)
    model = trainer.build_model("unet", a.encoder, 1, PROTO.n_classes + PROTO.n_boundaries, True).cuda()
    model = model.to(memory_format=torch.channels_last)
    loss_fn = MultiTaskLoss(PROTO, w_hm=1.0).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=50)
    it, t0 = 0, time.time()
    model.train()
    while it < a.iters:
        for batch in loader:
            if it >= a.iters:
                break
            img = batch["image"].cuda(non_blocking=True).to(memory_format=torch.channels_last)
            lab = batch["label"].cuda(non_blocking=True)
            hm = batch["hm"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(img)
                loss, parts = loss_fn(out.float(), lab, hm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            it += 1
            if it % 500 == 0:
                print(f"it {it:5d} loss {loss.item():.4f} ce {parts['ce'].item():.4f} dice {parts['dice'].mean().item():.4f} "
                      f"hm {parts['hm'].item():.4f} {time.time() - t0:.0f}s", flush=True)
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, out_dir / "final.pt")
    model.eval()
    # point predictions (flip TTA on logits, as everywhere else) for the test and calibration eyes
    for ei in (a.fold, *cal):
        pred = trainer.predict_slices(model, eyes[ei], PROTO, tta=True, from_heatmaps=True)
        np.savez_compressed(out_dir / "pred" / f"{eyes[ei]['name']}.npz", boundaries=pred["boundaries"].astype(np.float32),
                            labels=pred["labels"])
    # K test-time augmentations of the held-out eye
    ann = np.where(np.isfinite(eyes[a.fold]["boundaries"][0]).any(axis=(1, 2)))[0]
    bs, ls = [], []
    for fl, ang, sc in TTA:
        b_all = np.full((len(eyes[a.fold]["images"]), PROTO.n_boundaries, eyes[a.fold]["images"].shape[2]), np.nan, np.float32)
        l_all = np.zeros((len(eyes[a.fold]["images"]),) + eyes[a.fold]["images"].shape[1:], np.uint8)
        for s in ann:
            b_all[s], l_all[s] = predict_transform(model, eyes[a.fold]["images"][s], fl, ang, sc)
        bs.append(b_all)
        ls.append(l_all)
    np.savez_compressed(out_dir / "tta" / f"{eyes[a.fold]['name']}.npz", boundaries=np.stack(bs).astype(np.float16),
                        labels=np.stack(ls))
    json.dump(dict(args=vars(a), cal=cal, held_out=eyes[a.fold]["name"], train_items=len(tr_items), seed=seed),
              open(out_dir / "log.json", "w"), indent=1)
    (out_dir / "done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"done fold {a.fold} member {a.member} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
