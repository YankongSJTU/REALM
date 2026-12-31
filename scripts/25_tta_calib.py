"""TTA predictions (K = 8) of every deep-ensemble member on its two CALIBRATION eyes (annotated slices), so that
TTA-scaled split-conformal intervals can be calibrated exactly like the ensemble-scaled ones (19_uq_eval.py).
Same format / location as the held-out TTA files written by 18_deep_ensemble.py:
runs/de_ens/fold<i>_m<m>/tta/<cal_eye>.npz  (boundaries (K, S, 8, W) float16, labels (K, S, H, W) uint8).

Usage (GPU, one array task per member):  python 25_tta_calib.py --task 0..49     (task = 5*fold + member)
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("ens", ROOT / "scripts" / "18_deep_ensemble.py")
ens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ens)
PROTO = ens.PROTO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "runs" / "de_ens"))
    a = ap.parse_args()
    fold, member = divmod(a.task, a.members)
    trainer = ens.import_trainer()
    eyes = trainer.load_eyes(ROOT / "data" / "processed")
    out_dir = Path(a.out) / f"fold{fold}_m{member}"
    ck = out_dir / "final.pt"
    if not ck.exists():
        print("missing checkpoint", ck)
        return
    model = trainer.build_model("unet", "tu-convnext_small", 1, PROTO.n_classes + PROTO.n_boundaries, False).cuda()   # weights come from final.pt
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    model = model.to(memory_format=torch.channels_last)
    model.eval()
    t0 = time.time()
    for ei in ens.cal_eyes(fold):
        eye = eyes[ei]
        dst = out_dir / "tta" / f"{eye['name']}.npz"
        if dst.exists():
            continue
        ann = np.where(np.isfinite(eye["boundaries"][0]).any(axis=(1, 2)))[0]
        bs, ls = [], []
        with torch.no_grad():
            for fl, ang, sc in ens.TTA:
                b_all = np.full((len(eye["images"]), PROTO.n_boundaries, eye["images"].shape[2]), np.nan, np.float32)
                l_all = np.zeros((len(eye["images"]),) + eye["images"].shape[1:], np.uint8)
                for s in ann:
                    b_all[s], l_all[s] = ens.predict_transform(model, eye["images"][s], fl, ang, sc)
                bs.append(b_all)
                ls.append(l_all)
        np.savez_compressed(dst, boundaries=np.stack(bs).astype(np.float16), labels=np.stack(ls))
        print(f"fold {fold} member {member}: TTA on calibration eye {eye['name']} ({len(ann)} slices) {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
