"""Re-run inference from saved fold checkpoints (e.g. after fixing post-processing).

python 02b_repredict.py --exp ablate_nohm --w_hm 0 --folds 0,1,2,3,4,5,6,7
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("t2", ROOT / "scripts" / "02_train_fold.py")
t2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t2)
from digeye.schema import PROTOCOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--w_hm", type=float, default=1.0)
    ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
    a = ap.parse_args()
    proto = PROTOCOLS["duke8"]
    eyes = t2.load_eyes(str(ROOT / "data" / "processed"))
    for k in [int(x) for x in a.folds.split(",")]:
        ck = ROOT / "runs" / a.exp / f"fold{k}" / "final.pt"
        if not ck.exists():
            print("missing", ck)
            continue
        model = t2.build_model(a.arch, a.encoder, 1, proto.n_classes + proto.n_boundaries, False)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model = model.cuda().to(memory_format=torch.channels_last)
        for eye in eyes:
            pred = t2.predict_slices(model, eye, proto, tta=True, from_heatmaps=a.w_hm > 0)
            np.savez_compressed(ROOT / "runs" / a.exp / f"fold{k}" / "pred" / f"{eye['name']}.npz", **pred)
        print(f"fold {k}: re-predicted 10 eyes (from_heatmaps={a.w_hm > 0})", flush=True)


if __name__ == "__main__":
    main()
