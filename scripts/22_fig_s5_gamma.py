"""Supplementary Fig. S5: montage of the GAMMA (Topcon Triton) cross-vendor zero-shot probe.

Tiles the central-B-scan QC figures of 14d_gamma_predict.py (results/figures/qc_gamma/<id>_<variant>.png)
into a 2 x 3 panel: rows = native Triton grid / resampled to the Duke pixel sizes, columns = subjects.
No layer reference exists for GAMMA, so this figure documents a qualitative negative result only.

Usage: python 22_fig_s5_gamma.py [--qc results/figures/qc_gamma] [--out results/figures/fig_gamma_crossvendor.png]
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def content_bbox(im, pad=6):
    """Bounding box of the non-white content (the QC figures are 12 x 5 in canvases with a centred image)."""
    a = np.asarray(im.convert("L"))
    ys, xs = np.where(a < 245)
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), min(im.width, xs.max() + pad), min(im.height, ys.max() + pad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qc", default=str(ROOT / "results" / "figures" / "qc_gamma"))
    ap.add_argument("--out", default=str(ROOT / "results" / "figures" / "fig_gamma_crossvendor.png"))
    ap.add_argument("--subjects", nargs="*", default=["0001", "0004", "0008"])
    ap.add_argument("--variants", nargs="*", default=["native", "duke"])
    ap.add_argument("--scale", type=float, default=0.5)
    a = ap.parse_args()
    qc, out = Path(a.qc), Path(a.out)
    rows = {"native": "native Triton grid", "duke": "resampled to Duke pixel sizes"}
    tiles = []
    for v in a.variants:
        for s in a.subjects:
            im = Image.open(qc / f"{s}_{v}.png").convert("RGB")
            im = im.crop(content_bbox(im))
            im = im.resize((int(im.width * a.scale), int(im.height * a.scale)), Image.LANCZOS)
            tiles.append((v, im))
    w = max(im.width for _, im in tiles)
    h = max(im.height for _, im in tiles)
    label_w, gap = 300, 12
    W = label_w + w * len(a.subjects) + gap * (len(a.subjects) - 1)
    H = h * len(a.variants) + gap * (len(a.variants) - 1)
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    for i, (v, im) in enumerate(tiles):
        r, c = divmod(i, len(a.subjects))
        x, y = label_w + c * (w + gap), r * (h + gap)
        canvas.paste(im, (x + (w - im.width) // 2, y))
        if c == 0:
            draw.text((10, y + h // 2 - 14), rows.get(v, v), fill="black", font=font)
    canvas.save(out, dpi=(200, 200))
    print("written", out, canvas.size)


if __name__ == "__main__":
    main()
