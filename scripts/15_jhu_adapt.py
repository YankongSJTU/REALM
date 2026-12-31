"""Train / adapt the U-Net on the JHU MS-HC dataset and compare with the zero-shot Duke models.

Modes
  finetune  Duke fold model fine-tuned on the standard JHU training split (ReLayNet split)
  scratch   ImageNet initialisation, trained on the same split
  loso      leave-one-subject-out over all 35 JHU subjects (one fold per array task, --fold k)
The standard split is train hc09-hc14 + ms13-ms21 (15 subjects), validation (monitoring only)
hc09, ms13, ms14, test hc01-hc08 + ms01-ms12 (20 subjects).

The Duke8 heads are kept, so JHU's 9 boundaries are mapped onto the 8 Duke boundaries:
    Duke 0-4 (ILM .. OPL/ONL) <- JHU 0-4, Duke "EZ top" <- JHU IS/OS, Duke "EZ bottom" <- JHU OS/RPE,
    Duke RPE/BM <- JHU RPE/BM   =>  layers RNFL, GCC, INL, OPL, ONL+IS, OS, RPE (fluid head unused).
The zero-shot run (14b) compared Duke "EZ top" with IS/OS and had no counterpart for "EZ bottom";
the summaries therefore report the mean over the 7 zero-shot-comparable boundaries as well as over 8.

GPU:  python 15_jhu_adapt.py --mode finetune --eval_before [--iters 1500 --lr 1e-4]
      python 15_jhu_adapt.py --mode scratch [--iters 3000 --lr 3e-4]
      python 15_jhu_adapt.py --mode loso --fold 7 [--iters 3000 --lr 3e-4]
CPU:  python 15_jhu_adapt.py --summarize [--mode loso]    (tables from results/jhu_adapt|jhu_loso + zero-shot csv)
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
from digeye.seg.boundaries import labels_from_boundaries  # noqa: E402
from digeye.seg.dataset import DukeSliceDataset  # noqa: E402
from digeye.seg.losses import MultiTaskLoss  # noqa: E402

JHU_TO_DUKE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5, 7: 6, 8: 7}          # JHU boundary -> Duke boundary
DUKE_TO_JHU = {v: k for k, v in JHU_TO_DUKE.items()}
ZERO_SHOT_KEYS = [0, 1, 2, 3, 4, 5, 7]                                  # Duke boundaries the zero-shot run compared
# reference labels are built from the Duke-mapped boundaries, so layer k of the prediction is compared with label k:
# 1 RNFL, 2 GCL+IPL, 3 INL, 4 OPL, 5 ONL+IS (OPL/ONL -> IS/OS), 6 OS (IS/OS -> OS/RPE), 7 RPE (OS/RPE -> RPE/BM)
LAYER_MAP = {k: (k,) for k in range(1, 8)}
TRAIN = [f"hc{i:02d}" for i in range(9, 15)] + [f"ms{i:02d}" for i in range(13, 22)]
VAL = ["hc09", "ms13", "ms14"]
TEST = [f"hc{i:02d}" for i in range(1, 9)] + [f"ms{i:02d}" for i in range(1, 13)]
FIELDS = ["mode", "subject", "group", "slice", "type", "key", "name", "value", "n"]
LABELS = {"zero-shot": "零样本（Duke 10 折集成）", "finetune": "Duke 模型 + JHU 训练集微调",
          "scratch": "仅 JHU 训练集从头训练（标准划分）", "loso": "JHU 留一受试者交叉验证（34 人训练 / 1 人测试）"}


def import_trainer():
    spec = importlib.util.spec_from_file_location("t2", ROOT / "scripts" / "02_train_fold.py")
    t2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t2)
    return t2


def load_jhu_eyes(proc_dir, proto):
    """JHU npz -> eye dicts in the Duke training format (one 'grader', Duke-mapped boundaries)."""
    eyes = []
    cols = [DUKE_TO_JHU[k] for k in range(proto.n_boundaries)]
    for f in sorted(Path(proc_dir).glob("*.npz")):
        d = np.load(f)
        S, H, W = d["images"].shape
        eyes.append(dict(name=f.stem, images=d["images"],
                         boundaries=d["filled"][:, cols, :].astype(np.float32)[None],         # full width
                         ref=d["boundaries"][:, cols, :].astype(np.float32)[None],            # NaN outside delineation
                         fluid=np.zeros((1, S, H, W), np.uint8),
                         group="HC" if f.stem.startswith("hc") else "MS"))
    return eyes


def slice_metrics(pb, plab, ref, rl):
    rows = []
    for dk in range(ref.shape[0]):
        m = np.isfinite(ref[dk]) & np.isfinite(pb[dk])
        if m.sum() >= 16:
            e = np.abs(pb[dk][m] - ref[dk][m])
            rows.append(("mad", dk, float(e.mean()), int(m.sum())))
    cols = np.isfinite(ref).all(axis=0) & np.isfinite(pb).all(axis=0)
    if cols.sum() >= 16:
        p, r = plab[:, cols], rl[:, cols]
        for d_id, j_ids in LAYER_MAP.items():
            A, B = p == d_id, np.isin(r, j_ids)
            rows.append(("dice", d_id - 1, float(2 * (A & B).sum() / max(A.sum() + B.sum(), 1)), int(cols.sum())))
    return rows


def predict_rows(trainer, model, eyes, idx, duke, jhup, mode, subjects):
    """Per-B-scan boundary MAD and layer Dice of the given subjects against the Duke-mapped JHU reference."""
    H = eyes[0]["images"].shape[1]
    rows = []
    for n in subjects:
        eye = eyes[idx[n]]
        pred = trainer.predict_slices(model, eye, duke, tta=True, from_heatmaps=True)
        for s in range(eye["images"].shape[0]):
            rl = labels_from_boundaries(eye["boundaries"][0, s], H, jhup)
            for typ, key, val, nn in slice_metrics(pred["boundaries"][s], pred["labels"][s], eye["ref"][0, s], rl):
                name = duke.layers[key] if typ == "dice" else duke.boundaries[key]
                rows.append(dict(mode=mode, subject=n, group=eye["group"], slice=s, type=typ, key=key, name=name,
                                 value=val, n=nn))
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def val_mad(trainer, model, eyes, idx, duke, jhup, subjects):
    """Monitoring only: mean |error| over the 8 boundaries and the validation subjects' B-scans."""
    rows = predict_rows(trainer, model, eyes, idx, duke, jhup, "val", subjects)
    v = [r["value"] for r in rows if r["type"] == "mad"]
    return float(np.mean(v)) if v else float("nan")


def run(a):
    import torch
    from torch.utils.data import DataLoader
    duke, jhup = PROTOCOLS["duke8"], PROTOCOLS["jhu9"]
    trainer = import_trainer()
    eyes = load_jhu_eyes(a.data, duke)
    idx = {e["name"]: i for i, e in enumerate(eyes)}
    names = [e["name"] for e in eyes]
    loso = a.mode == "loso"
    if loso:
        held = names[a.fold]
        train, val, test = [n for n in names if n != held], [], [held]
        out_dir, ck_dir = ROOT / "results" / "jhu_loso", ROOT / "runs" / "jhu_loso" / f"fold{a.fold}"
        tag = f"fold{a.fold}"
    else:
        train, val, test = TRAIN, VAL, TEST
        out_dir, ck_dir = ROOT / "results" / "jhu_adapt", ROOT / "runs" / "jhu_adapt" / a.mode
        tag = a.mode
    assert all(n in idx for n in train + val + test), "processed_jhu is incomplete"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)

    tr_items = [(idx[n], s) for n in train for s in range(eyes[0]["images"].shape[0])]
    t0 = time.time()
    ds = DukeSliceDataset(eyes, tr_items, duke, train=True, graders=(0,), sigma=1.0, seed=a.seed + (a.fold if loso else 0))
    print(f"{tag}: {len(tr_items)} training B-scans from {len(train)} subjects, test {test}, prep {time.time() - t0:.0f}s",
          flush=True)

    def worker_init(wid):
        ds.rng = np.random.default_rng((a.seed + (a.fold if loso else 0)) * 1000 + wid + torch.initial_seed() % 100000)
    loader = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, pin_memory=True,
                        persistent_workers=True, worker_init_fn=worker_init, prefetch_factor=4)
    torch.manual_seed(a.seed + (a.fold if loso else 0))
    model = trainer.build_model("unet", a.encoder, 1, duke.n_classes + duke.n_boundaries, a.mode in ("scratch", "loso"))
    if a.eval_only:                                                       # re-evaluate a saved checkpoint
        a.init, a.iters = str((ck_dir / "final.pt").relative_to(ROOT)), 0
    if a.init and (a.mode == "finetune" or a.eval_only):                  # scratch / loso = ImageNet weights only
        model.load_state_dict(torch.load(ROOT / a.init, map_location="cpu", weights_only=True))
    model = model.cuda().to(memory_format=torch.channels_last)
    log = dict(args=vars(a), train=train, val_subjects=val, test=test, val=[], val_before=None)
    if a.iters > 0:
        loss_fn = MultiTaskLoss(duke, w_hm=1.0).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1,
                                                    anneal_strategy="cos", div_factor=10, final_div_factor=50)
    if a.val_every > 0 and val:
        mad0 = val_mad(trainer, model, eyes, idx, duke, jhup, val)
        log["val_before"] = mad0
        print(f"validation MAD before training: {mad0:.3f} px", flush=True)
    if a.eval_before:                                                     # same test subjects, un-adapted model
        rows = predict_rows(trainer, model, eyes, idx, duke, jhup, a.mode + "_before", test)
        write_rows(out_dir / f"{tag}_before_per_slice.csv", rows)
        print(f"test MAD before training: {np.mean([r['value'] for r in rows if r['type'] == 'mad']):.3f} px", flush=True)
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
            if it % 250 == 0:
                print(f"it {it:5d} loss {loss.item():.4f} ce {parts['ce'].item():.4f} dice {parts['dice'].mean().item():.4f} "
                      f"hm {parts['hm'].item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if a.val_every > 0 and val and (it % a.val_every == 0 or it == a.iters):
                mad = val_mad(trainer, model, eyes, idx, duke, jhup, val)
                log["val"].append(dict(iter=it, mad=mad))
                print(f"  VAL it {it}: MAD {mad:.3f}px", flush=True)
                model.train()
    if not a.eval_only:
        torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ck_dir / "final.pt")
    rows = predict_rows(trainer, model, eyes, idx, duke, jhup, a.mode, test)
    write_rows(out_dir / f"{tag}_per_slice.csv", rows)
    json.dump(log, open(out_dir / f"{tag}_log.json", "w"), indent=1)
    m = np.mean([r["value"] for r in rows if r["type"] == "mad"])
    print(f"done {tag}: test MAD {m:.3f}px over {len(test)} subject(s); wrote {out_dir / (tag + '_per_slice.csv')}",
          flush=True)


def summarize(a):
    import pandas as pd
    duke = PROTOCOLS["duke8"]
    frames = {}
    zs = pd.read_csv(ROOT / "results" / "jhu_zeroshot" / "per_slice.csv")
    zs = zs[(zs.arch == "unet_convnext_s") & (zs.variant == "native") & (zs.fold.astype(str) == "ens")]
    loso = a.mode == "loso"
    if loso:
        files = sorted((ROOT / "results" / "jhu_loso").glob("fold*_per_slice.csv"))
        if not files:
            sys.exit("no results/jhu_loso/fold*_per_slice.csv yet")
        zs = zs[zs.subject.isin(pd.concat([pd.read_csv(f) for f in files]).subject.unique())]
        frames["zero-shot"] = zs
        frames["loso"] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        out_dir = ROOT / "results" / "jhu_loso"
    else:
        zs = zs[zs.subject.isin(TEST)]
        frames["zero-shot"] = zs
        for mode in ("finetune", "scratch"):
            if (ROOT / "results" / "jhu_adapt" / f"{mode}_per_slice.csv").exists():
                frames[mode] = pd.read_csv(ROOT / "results" / "jhu_adapt" / f"{mode}_per_slice.csv")
        out_dir = ROOT / "results" / "jhu_adapt"
    subjects = sorted(frames["zero-shot"].subject.unique())
    n_hc = sum(s.startswith("hc") for s in subjects)
    title = (f"JHU leave-one-subject-out CV ({len(subjects)} subjects: {n_hc} HC + {len(subjects) - n_hc} MS) vs zero-shot "
             "Duke models") if loso else \
            ("JHU standard split: zero-shot vs fine-tuned vs from scratch (test = hc01-08 + ms01-12, 20 subjects)")
    lines = [f"# {title}", "",
             "mean ± SD over subjects (per-subject = mean over its 49 B-scans), px (3.87 um/px). 'mean7' = the 7 boundaries "
             "the zero-shot run could compare; 'mean8' = all Duke boundaries (EZ bottom = JHU OS/RPE only for trained models).", ""]
    hdr = ["model", "group"] + list(duke.boundaries) + ["mean7", "mean8"]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    dice_lines = ["| model | group | " + " | ".join(duke.layers) + " |", "|" + "---|" * (len(duke.layers) + 2)]
    summary = {}
    for key, df in frames.items():
        mad = df[df.type == "mad"]
        ps = mad.groupby(["subject", "group", "key", "name"], as_index=False)["value"].mean()
        for grp, g in list(ps.groupby("group")) + [("all", ps)]:
            sub = g.groupby("key")["value"].agg(["mean", "std"])
            cells = [f"{sub.loc[k, 'mean']:.2f} ± {sub.loc[k, 'std']:.2f}" if k in sub.index else "—" for k in range(8)]
            m7 = g[g.key.isin(ZERO_SHOT_KEYS)].groupby("subject")["value"].mean()
            m8 = g.groupby("subject")["value"].mean()
            summary[(key, grp)] = (m7, m8)
            lines.append("| " + " | ".join([LABELS[key], f"{grp} (n={g.subject.nunique()})"] + cells
                                           + [f"{m7.mean():.2f} ± {m7.std():.2f}", f"{m8.mean():.2f} ± {m8.std():.2f}"]) + " |")
        dice = df[df.type == "dice"]
        if not dice.empty:
            psd = dice.groupby(["subject", "group", "key", "name"], as_index=False)["value"].mean()
            for grp, g in list(psd.groupby("group")) + [("all", psd)]:
                sub = g.groupby("key")["value"].agg(["mean", "std"])
                cells = [f"{sub.loc[k, 'mean']:.3f} ± {sub.loc[k, 'std']:.3f}" if k in sub.index else "—" for k in range(7)]
                dice_lines.append("| " + " | ".join([LABELS[key], grp] + cells) + " |")
    text = "\n".join(lines) + "\n\n## Layer Dice\n\n" + "\n".join(dice_lines) + "\n\n" + \
        "Layer definitions. Trained models: each Duke layer is compared with the reference band between the same " \
        "Duke-mapped boundaries, i.e. ONL_ISM = OPL/ONL → IS/OS (ONL + inner segments), ISE = IS/OS → OS/RPE (outer " \
        "segments), OS_RPE = OS/RPE → RPE/BM (RPE). Zero-shot rows use the 14b definitions: ONL_ISM = ONL + IS union, " \
        "OS_RPE = OS + RPE union (Duke OS_RPE starts at the EZ bottom), no ISE counterpart.\n"
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / ("jhu_loso.md" if loso else "jhu_adapt.md")).write_text(text)
    (out_dir / "summary.md").write_text(text)
    print(text)
    if loso:
        make_figure(frames, summary, subjects)


def make_figure(frames, summary, subjects):
    """Per-subject boundary error: zero-shot Duke ensemble vs leave-one-subject-out model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = summary[("zero-shot", "all")][0].reindex(subjects)
    l = summary[("loso", "all")][0].reindex(subjects)
    order = np.argsort(z.values)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    x = np.arange(len(subjects))
    ax.bar(x - 0.2, z.values[order], 0.4, color="#9aa5b1", label="zero-shot: Duke 10-fold ensemble")
    ax.bar(x + 0.2, l.values[order], 0.4, color="#1f5fa8", label="leave-one-subject-out on JHU")
    for i, j in enumerate(order):
        ax.text(i - 0.2, z.values[j] + 0.03, "HC" if subjects[j].startswith("hc") else "MS", ha="center", fontsize=7.5,
                color="#444")
    ax.set_xticks(x)
    ax.set_xticklabels([subjects[j] for j in order], rotation=90, fontsize=8.5)
    ax.set_ylabel("mean boundary error (px, 7 comparable boundaries)", fontsize=9.5)
    ax.set_title(f"JHU per-subject error: zero-shot {z.mean():.2f} ± {z.std():.2f} px vs LOSO {l.mean():.2f} ± {l.std():.2f} px "
                 f"(mean ± SD over {len(subjects)} subjects)", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "fig_jhu_loso.png", dpi=150)
    print("wrote results/figures/fig_jhu_loso.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "processed_jhu"))
    ap.add_argument("--mode", default="finetune", choices=["finetune", "scratch", "loso"])
    ap.add_argument("--fold", type=int, default=0, help="loso: index of the held-out subject (sorted ids)")
    ap.add_argument("--encoder", default="tu-convnext_small")
    ap.add_argument("--init", default="runs/unet_convnext_s/fold0/final.pt")
    ap.add_argument("--iters", type=int, default=None, help="default 1500 finetune / 3000 scratch+loso")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 finetune / 3e-4 scratch+loso")
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--eval_before", action="store_true", help="also evaluate the un-adapted model on the test subjects")
    ap.add_argument("--eval_only", action="store_true", help="no training: evaluate runs/<mode>/final.pt")
    a = ap.parse_args()
    ft = a.mode == "finetune"
    a.iters = a.iters if a.iters is not None else (1500 if ft else 3000)
    a.lr = a.lr if a.lr is not None else (1e-4 if ft else 3e-4)
    summarize(a) if a.summarize else run(a)


if __name__ == "__main__":
    main()
