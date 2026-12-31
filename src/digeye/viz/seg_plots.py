"""Segmentation figures: qualitative overlays, boundary accuracy, thickness maps."""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .style import AXIS, CAT, FLUID, INK, INK2, MUTED, SURFACE, div_cmap, layer_colors, seq_cmap, setup, style_axes

SHORT = ["ILM", "NFL / GCL·IPL", "GCL·IPL / INL", "INL / OPL", "OPL / ONL", "ISM / ISE (EZ top)",
         "ISE / OS (EZ bottom)", "RPE / BM"]


def overlay_rgba(labels, proto, alpha=0.40):
    rgba = np.zeros(labels.shape + (4,), float)
    cols = layer_colors(proto)
    for i, key in enumerate(proto.layers):
        m = labels == i + 1
        rgba[m, :3] = to_rgb(cols[key])
        rgba[m, 3] = alpha
    return rgba


def draw_boundaries(ax, b, color, lw=0.7, ls="-"):
    xx = np.arange(b.shape[1])
    for k in range(b.shape[0]):
        ok = np.isfinite(b[k])
        if ok.any():
            ax.plot(xx[ok], b[k][ok], color=color, lw=lw, ls=ls, solid_capstyle="round")


def retina_window(b_list, pad_top=22, pad_bottom=45):
    b = np.concatenate([np.atleast_2d(np.asarray(x, float)).ravel() for x in b_list])
    b = b[np.isfinite(b)]
    return float(b.min() - pad_top), float(b.max() + pad_bottom)


def layer_legend(proto, fluid=True, ncol=4):
    cols = layer_colors(proto)
    h = [Patch(facecolor=cols[k], edgecolor="none", label=proto.long[i]) for i, k in enumerate(proto.layers)]
    if fluid:
        h.append(Line2D([0], [0], color=FLUID, lw=1.4, label="fluid (pred.)"))
    return h


def fig_segmentation_examples(items, proto, out, ncols=3):
    """items: list of dict(img, pred_labels, gt_b, name, slice, mad, pred_b)."""
    setup()
    n = len(items)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 2.35 * nrows + 0.9), squeeze=False)
    cols = layer_colors(proto)
    for ax, it in zip(axes.ravel(), items):
        img, lab, gb, pb = it["img"], it["pred_labels"], it["gt_b"], it["pred_b"]
        y0, y1 = retina_window([gb, pb])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
        ax.imshow(overlay_rgba(lab, proto), interpolation="nearest")
        fl = lab == proto.fluid_id
        if fl.any():
            ax.contour(np.arange(img.shape[1]), np.arange(img.shape[0]), fl.astype(float), levels=[0.5],
                       colors=FLUID, linewidths=0.9)
        draw_boundaries(ax, pb, INK, lw=0.5)
        draw_boundaries(ax, gb, "white", lw=0.6, ls=(0, (3, 2)))
        ok = np.isfinite(gb).any(axis=0)
        x0, x1 = max(0, np.where(ok)[0].min() - 12), min(img.shape[1] - 1, np.where(ok)[0].max() + 12)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{it['name']} · B-scan {it['slice']}\nmean boundary error {it['mad']:.2f} px", fontsize=8,
                     color=INK, loc="left", pad=3)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.legend(handles=layer_legend(proto), loc="lower center", ncol=5, fontsize=9, frameon=False)
    x0_mm = 0
    scale_px = 100
    ax0 = axes.ravel()[0]
    x0, x1 = ax0.get_xlim()
    y0, y1 = ax0.get_ylim()
    ax0.plot([x0 + 15, x0 + 15 + scale_px], [y1 - 12, y1 - 12], color="white", lw=2.5, solid_capstyle="butt")
    ax0.text(x0 + 15 + scale_px / 2, y1 - 16, f"{scale_px * proto.px_lateral_um / 1000:.2f} mm", color="white",
             ha="center", va="bottom", fontsize=7)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.04, hspace=0.22)
    fig.savefig(out)
    plt.close(fig)


def fig_boundary_accuracy(summ, proto, out):
    """summ: dict from 03_eval_cv.py (keys io, auto, mad_g1 with per_boundary {str(k): v}, dice_<layer>)."""
    setup()
    nb = proto.n_boundaries
    x = np.arange(nb)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw=dict(width_ratios=[1.45, 1]))
    series = []
    if "io" in summ:
        series.append(("inter-observer (grader 1 vs 2)", summ["io"]["per_boundary"], CAT[0]))
    if "auto" in summ:
        series.append(("Duke GTDP algorithm (2015)", summ["auto"]["per_boundary"], CAT[1]))
    series.append(("deep learning (this work)", summ["mad_g1"]["per_boundary"], CAT[2]))
    w, gap = 0.24, 0.03
    for i, (lab, vals, c) in enumerate(series):
        v = np.array([vals[str(k)] for k in range(nb)])
        xs = x + (i - (len(series) - 1) / 2) * (w + gap)
        ax.bar(xs, v, width=w, color=c, label=lab, zorder=3)
        if i == len(series) - 1:
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.06, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, rotation=18, ha="right")
    ax.set_ylabel("mean absolute boundary error (px)")
    lo = 0
    hi = max(max(s[1].values()) for s in series) * 1.25
    ax.set_ylim(lo, hi)
    ax.legend(loc="upper left", ncol=1)
    ax.set_title("Boundary accuracy on 110 held-out B-scans (leave-one-patient-out)", loc="left")
    style_axes(ax)

    keys = list(proto.layers)
    dv = [summ[f"dice_{k}"]["mean"] for k in keys]
    ds = [summ[f"dice_{k}"]["sd"] for k in keys]
    mae = [summ[f"dice_{k}"].get("thick_mae_um") for k in keys]
    xs = np.arange(len(keys))
    ax2.bar(xs, dv, width=0.55, color=CAT[0], zorder=3)
    ax2.errorbar(xs, dv, yerr=ds, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2, zorder=4)
    for xi, vi, mi in zip(xs, dv, mae):
        if mi is not None:
            ax2.text(xi, 0.03, f"±{mi:.0f} µm", ha="center", va="bottom", fontsize=7, color="white")
        ax2.text(xi, vi + ds[xi] + 0.012, f"{vi:.3f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([k.replace("_", " ") for k in keys], rotation=20, ha="right")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Dice (mean ± SD over patients)")
    ax2.set_title("Layer overlap; thickness error in µm", loc="left")
    style_axes(ax2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_thickness_maps(ann, gt_b, pr_b, proto, name, out, ncol=11):
    """gt_b / pr_b: (n_slices, B, W) boundary rows for the annotated slices of one eye."""
    setup()
    um = proto.px_axial_um
    keys = list(proto.layers)
    fig, axes = plt.subplots(len(keys), 3, figsize=(13.5, 1.25 * len(keys) + 0.8))
    xx = np.arange(gt_b.shape[2]) * proto.px_lateral_um / 1000.0
    yy = np.arange(len(ann))
    for i, key in enumerate(keys):
        tg = (gt_b[:, i + 1] - gt_b[:, i]) * um
        tp = (pr_b[:, i + 1] - pr_b[:, i]) * um
        valid = np.isfinite(tg)
        lo, hi = np.nanpercentile(np.where(valid, tg, np.nan), [1, 99])
        d = np.where(valid, tp - tg, np.nan)
        lim = max(2.0, np.nanpercentile(np.abs(d), 99))
        for j, (arr, cm, vmin, vmax, ttl) in enumerate((
                (np.where(valid, tg, np.nan), seq_cmap, lo, hi, "ground truth (grader 1)"),
                (np.where(valid, tp, np.nan), seq_cmap, lo, hi, "deep learning (held-out)"),
                (d, div_cmap, -lim, lim, "difference (model − GT)"))):
            ax = axes[i, j]
            arr = np.ma.masked_invalid(arr)
            pcm = ax.pcolormesh(xx, yy, arr, cmap=cm, vmin=vmin, vmax=vmax, shading="nearest", rasterized=True)
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(key.replace("_", " "), rotation=0, ha="right", va="center", fontsize=9)
            if i == 0:
                ax.set_title(ttl, loc="left", fontsize=9)
            if i < len(keys) - 1:
                ax.set_xticklabels([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            ax.tick_params(length=0, labelsize=7, colors=MUTED)
            cb = fig.colorbar(pcm, ax=ax, fraction=0.05, pad=0.02)
            cb.ax.tick_params(length=0, labelsize=6, colors=MUTED)
            cb.outline.set_visible(False)
            if i == 0:
                cb.ax.set_title("µm", fontsize=7, color=INK2)
    axes[-1, 0].set_xlabel("lateral position (mm)")
    axes[-1, 1].set_xlabel("lateral position (mm)")
    axes[-1, 2].set_xlabel("lateral position (mm)")
    fig.suptitle(f"{name}: en-face layer thickness maps (rows = 11 annotated B-scans, fovea in the middle)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)
