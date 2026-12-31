"""Convert the GAMMA challenge release (Sun Yat-sen Ophthalmic Center; Topcon DRI OCT Triton) into per-volume npz.

Source: https://gamma.grand-challenge.org/ (data via Baidu AI Studio), CC BY-NC-ND.  Task-1 training set:
200 subjects, each a fundus photograph and a 3-D macular OCT volume stored as 256 JPEG B-scans
(992 depth rows x 512 A-scans, 3 x 3 mm).  Only 100 subjects carry the glaucoma grade
(training/glaucoma_grading_training_GT.xlsx: non / early / mid_advanced).

Output per subject (data/processed_gamma/<id>.npz): images uint8 (256, 992, 512); grade (str) and one-hot
flags in meta.json.  Pixel sizes are NOMINAL (Topcon 3x3 mm macula protocol): lateral 3 mm / 512 = 5.86 um,
slice pitch 3 mm / 256 = 11.7 um, axial ~2.6 um/px (depth 2.6 mm / 992; to be calibrated anatomically from the
segmented normal eyes).  No layer boundaries are provided with the release.

Usage: python 01d_prepare_gamma.py [--raw data/raw/GAMMA/Glaucoma_grading/training] [--out data/processed_gamma]
                                   [--subjects 0001 0004 0008]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_volume(d):
    from PIL import Image
    files = sorted(d.glob("*_image.jpg"), key=lambda p: int(p.name.split("_")[0]))
    assert len(files) == 256, f"{d}: {len(files)} B-scans"
    return np.stack([np.asarray(Image.open(f).convert("L")) for f in files])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "GAMMA" / "Glaucoma_grading" / "training"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed_gamma"))
    ap.add_argument("--subjects", nargs="*", default=None, help="only these ids (debug)")
    ap.add_argument("--labeled_only", action="store_true", help="only the 100 subjects with a glaucoma grade")
    ap.add_argument("--axial_um", type=float, default=2.6)
    ap.add_argument("--lateral_um", type=float, default=3.0e3 / 512)
    ap.add_argument("--pitch_um", type=float, default=3.0e3 / 256)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    gt = pd.read_excel(raw / "glaucoma_grading_training_GT.xlsx")
    gt["id"] = gt["data"].map(lambda i: f"{int(i):04d}")
    grade = {}
    for _, r in gt.iterrows():
        grade[r["id"]] = "normal" if r["non"] == 1 else ("early" if r["early"] == 1 else "mid_advanced")
    dirs = sorted(p for p in (raw / "multi-modality_images").iterdir() if p.is_dir() and (p / p.name).is_dir())
    if a.subjects:
        dirs = [d for d in dirs if d.name in a.subjects]
    if a.labeled_only:
        dirs = [d for d in dirs if d.name in grade]
    assert dirs, f"no subject folders under {raw / 'multi-modality_images'}"
    meta = {"source": "GAMMA challenge (Sun Yat-sen Ophthalmic Center), Topcon DRI OCT Triton, 3x3 mm macula, 256 B-scans",
            "px_axial_um_nominal": a.axial_um, "px_lateral_um_nominal": a.lateral_um, "slice_pitch_um_nominal": a.pitch_um,
            "subjects": {}}
    mp = out / "meta.json"
    if mp.exists():                                              # keep earlier subjects when run per subset
        meta["subjects"].update(json.load(open(mp))["subjects"])
    for d in dirs:
        t0 = time.time()
        vol = load_volume(d / d.name)
        np.savez(out / f"{d.name}.npz", images=vol, grade=np.array(grade.get(d.name, "unlabeled")))
        meta["subjects"][d.name] = dict(grade=grade.get(d.name, "unlabeled"), n_slices=int(vol.shape[0]),
                                        shape=list(vol.shape), fundus=f"{d.name}.jpg")
        print(f"{d.name}: {vol.shape}, {grade.get(d.name, 'unlabeled')}, {time.time() - t0:.1f}s", flush=True)
    mp.write_text(json.dumps(meta, indent=1))
    print("wrote", mp, f"({len(meta['subjects'])} subjects)")


if __name__ == "__main__":
    main()
