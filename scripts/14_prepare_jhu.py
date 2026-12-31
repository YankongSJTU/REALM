"""Convert the JHU MS/HC release (Spectralis .vol + manual delineations) into per-subject npz archives.

Usage: python 14_prepare_jhu.py [--raw data/raw/jhu/OCT_Manual_Delineations-2018_June_29]
                                [--out data/processed_jhu] [--mode gamma] [--qc results/figures/qc_jhu]

Per subject:  images uint8 (S, H, W);  boundaries float32 (S, 9, W) NaN outside the delineated
A-scans;  filled float32 (S, 9, W) nearest-extrapolated to the full width (what the JHU tools use);
valid bool (S, 9, W).  Values are MATLAB 1-based rows, the same convention as the Duke labels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from digeye.schema import PROTOCOLS  # noqa: E402
from digeye.data import jhu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "jhu" / "OCT_Manual_Delineations-2018_June_29"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed_jhu"))
    ap.add_argument("--mode", default="gamma", choices=["gamma", "lin", "log"])
    ap.add_argument("--qc", default=str(ROOT / "results" / "figures" / "qc_jhu"))
    ap.add_argument("--subjects", nargs="*", default=None, help="only these ids (debug)")
    a = ap.parse_args()
    proto = PROTOCOLS["jhu9"]
    raw, out, qc = Path(a.raw), Path(a.out), Path(a.qc)
    out.mkdir(parents=True, exist_ok=True)
    qc.mkdir(parents=True, exist_ok=True)
    demo = jhu.read_demographics(raw / "demographics-2018_June_29.csv")
    vols = sorted((raw / "vol").glob("*_spectralis_macula_v1_s1_R.vol"))
    assert vols, f"no .vol files under {raw / 'vol'}"
    meta = {"protocol": proto.name, "boundaries": list(proto.boundaries), "layers": list(proto.layers),
            "mode": a.mode, "row_convention": "MATLAB 1-based rows, same as Duke", "subjects": {}}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = np.linspace(0, 1, 9)
    cmap = plt.get_cmap("jet")

    for v in vols:
        t0 = time.time()
        sid = v.name.split("_")[0]
        if a.subjects and sid not in a.subjects:
            continue
        d = jhu.read_spectralis_vol(v)
        h = d["header"]
        assert (h["size_x"], h["size_z"], h["num_bscans"]) == (1024, 496, 49), (sid, h)
        dense, valid = jhu.read_jhu_delineation(raw / "delineation" / v.name.replace(".vol", ".mat"), h["size_x"])
        pick = list(jhu.JHU_COLS) if dense.shape[1] == 11 else list(range(proto.n_boundaries))
        assert len(pick) == proto.n_boundaries, (sid, dense.shape)
        filled, vm = dense[:, pick], valid[:, pick]
        assert np.isfinite(filled).all(), f"{sid}: undefined boundaries"
        assert (filled > 0).all() and (filled < 496).all(), f"{sid}: boundary outside the image"
        b = np.where(vm, filled, np.nan).astype(np.float32)
        img = jhu.vol_to_uint8(d["images"], a.mode)
        np.savez_compressed(out / f"{sid}.npz", images=img, boundaries=b, filled=filled.astype(np.float32), valid=vm)
        dm = demo.get(sid, {})
        meta["subjects"][sid] = {
            "group": "HC" if sid.startswith("hc") else "MS", "age": dm.get("Age"), "gender": dm.get("Gender"),
            "eye": dm.get("Eye", h["scan_position"]), "diagnosis": dm.get("Diagnosis"),
            "scale_x_um": h["scale_x"] * 1e3, "scale_z_um": h["scale_z"] * 1e3, "distance_um": h["distance"] * 1e3,
            "patient_id": h["id"], "shape": [49, 496, 1024], "zero_frac": float((img == 0).mean()),
            "delineated_frac": float(vm.mean()),
            "delineated_frac_all9": float(vm.all(axis=1).mean()),
            "delineation_source": "bd_pts" if dense.shape[1] == 9 else "control_pts",
        }
        print(f"{sid}: {img.shape}, zero {meta['subjects'][sid]['zero_frac']:.2f}, delineated "
              f"{meta['subjects'][sid]['delineated_frac']:.2f}, dx {h['scale_x'] * 1e3:.2f} um, "
              f"{time.time() - t0:.1f}s", flush=True)
        fig, axes = plt.subplots(2, 1, figsize=(16, 8))
        for ax, s in zip(axes, (12, 36)):
            ax.imshow(img[s], cmap="gray", vmin=0, vmax=255, aspect="auto")
            for k in range(9):
                ax.plot(np.arange(1024), filled[s, k], lw=0.9, color=cmap(cols[k]))
            ax.set_xlim(0, 1024), ax.set_ylim(496, 0)
            ax.set_title(f"{sid} B-scan {s}: 9 manual boundaries (nan = {np.isnan(b[s]).sum()} px outside delineation)")
        fig.tight_layout()
        fig.savefig(qc / f"{sid}.png", dpi=60)
        plt.close(fig)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out / "meta.json", "and", len(meta["subjects"]), "subjects")


if __name__ == "__main__":
    main()
