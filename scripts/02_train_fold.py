"""Train one leave-one-subject-out fold (Duke DME, 8 boundaries + fluid) and predict every eye.

Usage: python 02_train_fold.py --fold 0 [--exp unet_convnext_s --encoder tu-convnext_small] [--iters 3000] ...
The main model of the project is U-Net + ConvNeXt-S (runs/unet_convnext_s); ResNet-34 (runs/unet_r34)
is kept as the baseline it is compared with.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import segmentation_models_pytorch as smp  # noqa: E402

from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.seg.boundaries import enforce_order, extract_boundaries, labels_from_boundaries  # noqa: E402
from digeye.seg.dataset import DukeSliceDataset, normalize_image  # noqa: E402
from digeye.seg.losses import MultiTaskLoss  # noqa: E402


def load_eyes(proc_dir):
    eyes = []
    for f in sorted(Path(proc_dir).glob("Subject_*.npz")):
        d = np.load(f)
        eyes.append(dict(name=f.stem, images=d["images"], boundaries=d["boundaries"], fluid=d["fluid"]))
    return eyes


def build_model(arch, encoder, in_ch, classes, pretrained, img_size=None):
    kw = dict(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
              in_channels=in_ch, classes=classes)
    model = {"unet": smp.Unet, "unetpp": smp.UnetPlusPlus, "manet": smp.MAnet,
             "segformer": smp.Segformer, "unet_timm": smp.Unet}[arch](**kw)
    if encoder.startswith("tu-swin") and img_size is not None:
        # Swin v1 uses fixed-size window masks and absolute position embeddings: rebuild the timm backbone for
        # the training image size (timm interpolates the pretrained position embedding to the new grid)
        from segmentation_models_pytorch.encoders import TimmUniversalEncoder
        model.encoder = TimmUniversalEncoder(encoder[3:], pretrained, in_ch, img_size=tuple(img_size))
    return model


def boundaries_from_labels(lab2d, nb):
    """Boundary rows from a hard layer label map in the stored-row convention of the references and the
    heatmap head: the first row of class k+1 minus 1 (pixels with row >= b + 0.5 belong to the layer below
    boundary b, so first = b + 1; NaN where the class is absent in that A-scan).  Until 2026-12-28 this
    returned first - 0.5, a +0.5 px offset that entered the no-heatmap ablation."""
    out = np.full((nb, lab2d.shape[1]), np.nan, np.float32)
    for k in range(nb):
        m = lab2d >= (k + 1)
        has = m.any(axis=0)
        first = np.argmax(m, axis=0)
        out[k, has] = first[has] - 1.0
    return out


@torch.no_grad()
def predict_slices(model, eye, proto, slices=None, tta=True, bs=16, from_heatmaps=True):
    """Sub-pixel boundaries, label maps and fluid probability for the given B-scans (all if
    None).  Boundaries come from the heatmap head (soft-argmax) or, when that head was not
    trained (ablation), from the transitions of the segmentation head.  Main process only."""
    model.eval()
    S = eye["images"].shape[0]
    slices = list(range(S)) if slices is None else list(slices)
    nb = proto.n_boundaries
    b = np.full((S, nb, eye["images"].shape[2]), np.nan, np.float32)
    conf = np.zeros_like(b)
    lab = np.zeros((S,) + eye["images"].shape[1:], np.uint8)
    fprob = np.zeros((S,) + eye["images"].shape[1:], np.float32)
    C = proto.n_classes
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(slices), bs):
            idx = slices[i:i + bs]
            img = torch.from_numpy(np.stack([normalize_image(eye["images"][s]) for s in idx])[:, None])
            img = img.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            out = model(img)
            if tta:
                out = out + torch.flip(model(torch.flip(img, dims=[3])), dims=[3])
            seg = F.softmax(out[:, :C].float(), dim=1)
            fluid = seg.argmax(1).cpu().numpy() == proto.fluid_id
            fprob[idx] = seg[:, proto.fluid_id].cpu().numpy()
            lab[idx] = seg.argmax(1).cpu().numpy().astype(np.uint8)
            if from_heatmaps:
                hm = torch.sigmoid(out[:, C:]).float().cpu().numpy()
                for j, s in enumerate(idx):
                    bb, cf = extract_boundaries(hm[j])
                    b[s], conf[s] = enforce_order(bb), cf
            else:
                lay = seg.clone()
                lay[:, proto.fluid_id] = 0                                   # layers only
                hard = lay.argmax(1).cpu().numpy()
                for j, s in enumerate(idx):
                    bb = enforce_order(np.nan_to_num(boundaries_from_labels(hard[j], nb), nan=0.0))
                    valid = np.isfinite(boundaries_from_labels(hard[j], nb)).all(axis=0)
                    bb[:, ~valid] = np.nan
                    b[s] = bb
                    conf[s] = 1.0
    return dict(boundaries=b, conf=conf, labels=lab, fluid_prob=(fprob * 255).astype(np.uint8))


def boundary_mad(pred_b, ref_b):
    """Mean |error| in px over all boundaries and finite reference A-scans, plus per-boundary means."""
    per = []
    allv = []
    for k in range(ref_b.shape[0]):
        m = np.isfinite(ref_b[k])
        if m.any():
            e = np.abs(pred_b[k][m] - ref_b[k][m])
            per.append(e.mean())
            allv.append(e)
    return (float(np.concatenate(allv).mean()) if allv else float("nan")), per


def evaluate(model, eyes, subjects, proto, grader=0, from_heatmaps=True):
    """Held-out boundary error on the annotated slices of the given eye indices."""
    errs = {g: [] for g in (0, 1)}
    for ei in subjects:
        ann = np.where(np.isfinite(eyes[ei]["boundaries"][0]).any(axis=(1, 2)))[0]
        pred = predict_slices(model, eyes[ei], proto, ann, tta=True, from_heatmaps=from_heatmaps)
        for g in errs:
            for s in ann:
                m, _ = boundary_mad(pred["boundaries"][s], eyes[ei]["boundaries"][g, s])
                if np.isfinite(m):
                    errs[g].append(m)
    return float(np.mean(errs[grader])), {g: float(np.mean(v)) for g, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--exp", default="unet_convnext_s")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--in_ch", type=int, default=1)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_hm", type=float, default=1.0)
    ap.add_argument("--val_every", type=int, default=100)
    ap.add_argument("--patients", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(ROOT / "runs"))
    a = ap.parse_args()

    torch.manual_seed(a.seed + a.fold)
    np.random.seed(a.seed + a.fold)
    proto = PROTOCOLS["duke8"]
    out_dir = Path(a.out) / a.exp / f"fold{a.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    eyes = load_eyes(a.data)
    hold = a.fold
    tr_items = [(e, s) for e, eye in enumerate(eyes) if e != hold
                for s in np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]]
    t0 = time.time()
    ds = DukeSliceDataset(eyes, tr_items, proto, train=True, graders=(0, 1), sigma=a.sigma, seed=a.seed + a.fold)

    def worker_init(wid):
        ds.rng = np.random.default_rng((a.seed + a.fold) * 1000 + wid + torch.initial_seed() % 100000)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                        pin_memory=True, persistent_workers=True, worker_init_fn=worker_init,
                        prefetch_factor=4)
    print(f"fold {a.fold}: {len(tr_items)} annotated train slices, hold-out {eyes[hold]['name']}, "
          f"prep {time.time() - t0:.1f}s", flush=True)

    model = build_model(a.arch, a.encoder, a.in_ch, proto.n_classes + proto.n_boundaries, bool(a.pretrained),
                        img_size=eyes[0]["images"].shape[1:]).cuda()
    model = model.to(memory_format=torch.channels_last)
    loss_fn = MultiTaskLoss(proto, w_hm=a.w_hm).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=50)
    log = dict(args=vars(a), fold=a.fold, val=[], best=1e9, best_iter=-1)
    it, best_state, bad = 0, None, 0
    model.train()
    t0 = time.time()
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
            if it % 50 == 0:
                print(f"it {it:5d} loss {loss.item():.4f} ce {parts['ce'].item():.4f} "
                      f"dice {parts['dice'].mean().item():.4f} hm {parts['hm'].item():.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if it % a.val_every == 0 or it == a.iters:
                # monitoring only: the held-out subject is never used for model selection
                mad, per = evaluate(model, eyes, [hold], proto, from_heatmaps=a.w_hm > 0)
                log["val"].append(dict(iter=it, mad=mad, mad_g1=per[0], mad_g2=per[1]))
                if mad < log["best"]:
                    log["best"], log["best_iter"] = mad, it
                print(f"  VAL it {it}: MAD(g1) {mad:.3f}px  g2 {per[1]:.3f}px  (min so far {log['best']:.3f} "
                      f"@{log['best_iter']})", flush=True)
                model.train()
                json.dump(log, open(out_dir / "log.json", "w"), indent=1)
    # fixed schedule -> the final model is the fold model (no test-set selection bias)
    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(final_state, out_dir / "final.pt")
    (out_dir / "pred").mkdir(exist_ok=True)
    for e, eye in enumerate(eyes):
        pred = predict_slices(model, eye, proto, tta=True, from_heatmaps=a.w_hm > 0)
        np.savez_compressed(out_dir / "pred" / f"{eye['name']}.npz", **pred)
    json.dump(log, open(out_dir / "log.json", "w"), indent=1)
    print(f"done fold {a.fold}: final MAD {log['val'][-1]['mad']:.3f}px, oracle-best {log['best']:.3f}px "
          f"@{log['best_iter']}", flush=True)


if __name__ == "__main__":
    main()
