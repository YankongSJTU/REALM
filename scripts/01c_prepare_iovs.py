"""Convert the Duke Chiu IOVS-2012 (AMD) release into per-volume npz archives for the healthy-eye baseline.

Source: https://people.duke.edu/~sf59/Chiu_IOVS_2011_dataset.htm (Chiu et al., IOVS 53(1):53, 2012),
Bioptigen SD-OCT (a different scanner from the Spectralis DME release of Chiu 2015).  Two studies:
  * "Automatic versus Manual Study": Group1-4 x Volume1-5, 11 B-scans each (512 x 1000), manual
    delineations by two graders of THREE boundaries (ILM, IS/OS, RPE) plus the automatic ones.
    Group 1 is the normal group; Groups 2-4 are AMD with increasing drusen / GA burden.
  * "Reproducibility Study": Patient1-5 x Degree00/90, 100 B-scans each (512 x 1000), automatic
    three-boundary segmentations only (no manual).
Per volume (data/processed_iovs/<name>.npz):
  images  uint8 (S, H, W)
  manual3 float32 (2, S, 3, W)  NaN outside the delineated A-scans (11-slice study only; zeros otherwise)
  auto3   float32 (S, 3, W)     automatic boundaries of the release
Pixel sizes (not stated on the release page): axial 3.87 um/px assumed (512 px ~ 2.0 mm; same value as the
Spectralis DME release but not verified for this Bioptigen export); lateral 11.3 um/px, calibrated from anatomy (umbo-to-parafoveal-peak distance of the
Group-1 normals equals the JHU healthy controls' at ~11.1 um/col; the DME release states 11.07-11.59);
slice pitch of the 100-B-scan volumes is nominal 110 um (raster length assumed = A-scan length), unknown
for the 11-B-scan study (NaN).  Override with --axial_um / --lateral_um / --pitch_um.

Usage: python 01c_prepare_iovs.py [--raw data/raw/2011_IOVS_Chiu/Chiu_IOVS_2011] [--out data/processed_iovs]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
MANUAL_NAMES = ("ILM", "IS/OS (EZ)", "RPE")


def convert(f, study, group):
    m = sio.loadmat(str(f))
    img = m["images"]                                                   # (H, W, S) uint8
    S, H, W = img.shape[2], img.shape[0], img.shape[1]
    auto3 = m["automaticLayers"].transpose(2, 0, 1).astype(np.float32)  # (S, 3, W)
    if "manualLayers1" in m:
        man = np.stack([m["manualLayers1"], m["manualLayers2"]]).transpose(0, 3, 1, 2).astype(np.float32)   # (2, S, 3, W)
    else:
        man = np.zeros((2, S, 3, W), np.float32)
    return dict(images=np.ascontiguousarray(img.transpose(2, 0, 1)), manual3=man, auto3=auto3,
                info=dict(study=study, group=group, n_slices=int(S), shape=[int(S), int(H), int(W)],
                          delineated_frac_g1=float(np.isfinite(man[0, :, 0]).mean()) if man.any() or np.isfinite(man).any() else 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "2011_IOVS_Chiu" / "Chiu_IOVS_2011"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed_iovs"))
    ap.add_argument("--axial_um", type=float, default=3.87)
    ap.add_argument("--lateral_um", type=float, default=11.3, help="calibrated: fovea-to-parafoveal-peak distance matches the JHU healthy controls at ~11.1 um/col (= DME release)")
    ap.add_argument("--pitch_um", type=float, default=110.0, help="nominal (unverified): raster length assumed equal to the A-scan length (1000 x 11.3 um) over 100 B-scans")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for f in sorted((raw / "Automatic versus Manual Study").glob("Group*_Volume*.mat")):
        g = int(f.stem[5])
        files.append((f, "automatic_vs_manual", "normal" if g == 1 else f"amd_group{g}"))
    for f in sorted((raw / "Reproducibility Study").glob("Patient*_Degree*.mat")):
        files.append((f, "reproducibility", "patient"))
    assert files, f"no .mat files under {raw}"
    meta = {"source": "Duke Chiu IOVS 2012 AMD dataset (Chiu et al., IOVS 53(1):53, 2012)",
            "manual_boundaries": list(MANUAL_NAMES), "px_axial_um": a.axial_um, "px_lateral_um_nominal": a.lateral_um, "px_lateral_source": "anatomical calibration (JHU healthy controls) + DME release",
            "slice_pitch_um_100scan_volumes": a.pitch_um, "slice_pitch_source": "nominal, unverified", "slice_pitch_um_11scan_study": None, "subjects": {}}
    for f, study, group in files:
        t0 = time.time()
        d = convert(f, study, group)
        np.savez(out / f"{f.stem}.npz", images=d["images"], manual3=d["manual3"], auto3=d["auto3"])
        info = d["info"]
        info["slice_pitch_um"] = a.pitch_um if info["n_slices"] == 100 else None
        meta["subjects"][f.stem] = info
        print(f"{f.stem}: {info['shape']}, {group}, delineated A-scans g1 {info['delineated_frac_g1']:.2f}, {time.time() - t0:.1f}s")
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out / "meta.json", f"({len(files)} volumes)")


if __name__ == "__main__":
    main()
