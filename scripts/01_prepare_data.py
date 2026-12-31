"""Convert the raw Duke .mat files (Chiu et al. 2015) into per-eye npz archives."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "2015_BOE_Chiu"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--protocol", default="duke8")
    a = ap.parse_args()
    proto = PROTOCOLS[a.protocol]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.raw).glob("Subject_*.mat"))
    assert files, f"no Subject_*.mat under {a.raw}"
    meta = {"protocol": proto.name, "boundaries": list(proto.boundaries), "layers": list(proto.layers),
            "px_axial_um": proto.px_axial_um, "px_lateral_um": proto.px_lateral_um,
            "slice_pitch_um": proto.slice_pitch_um, "subjects": {}}
    for f in files:
        t0 = time.time()
        m = sio.loadmat(str(f))
        img = m["images"]                                             # (H, W, S) uint8
        S, H, W = img.shape[2], img.shape[0], img.shape[1]
        b = np.stack([m["manualLayers1"], m["manualLayers2"]]).transpose(0, 3, 1, 2).astype(np.float32)   # (G,S,B,W)
        fl = np.stack([m["manualFluid1"], m["manualFluid2"]]).transpose(0, 3, 1, 2)                      # (G,S,H,W)
        auto = m["automaticLayersDME"].transpose(2, 0, 1).astype(np.float32)                             # (S,B,W)
        assert b.shape[2] == proto.n_boundaries, f"{f.name}: {b.shape[2]} boundaries, protocol has {proto.n_boundaries}"
        ann1 = np.isfinite(b[0]).any(axis=(1, 2))
        ann2 = np.isfinite(b[1]).any(axis=(1, 2))
        np.savez(out / f"{f.stem}.npz", images=np.ascontiguousarray(img.transpose(2, 0, 1)),
                 boundaries=b, fluid=(fl > 0).astype(np.uint8), fluid_raw=fl.astype(np.uint8), auto_layers=auto)
        meta["subjects"][f.stem] = {
            "n_slices": int(S), "shape": [int(S), int(H), int(W)],
            "annotated_slices_g1": np.where(ann1)[0].tolist(),
            "annotated_slices_g2": np.where(ann2)[0].tolist(),
            "fluid_voxels_g1": int((fl[0] > 0).sum()), "fluid_voxels_g2": int((fl[1] > 0).sum()),
            "fluid_values": sorted(np.unique(fl).tolist()),
            "nan_frac": float(np.isnan(b[0, ann1]).mean()),
        }
        print(f"{f.stem}: {S}x{H}x{W}, annotated {ann1.sum()}/{ann2.sum()} slices, "
              f"fluid vox {int((fl[0] > 0).sum())}, NaN frac in annotated slices {np.isnan(b[0, ann1]).mean():.3f}, "
              f"{time.time() - t0:.1f}s")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out / "meta.json")


if __name__ == "__main__":
    main()
