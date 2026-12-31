"""Biomechanics figures: pipeline schematic, scenario stress/strain fields, interlaminar
shear, dose-response, population overview, Sobol sensitivity."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, PowerNorm, to_rgb
from matplotlib.patches import Patch

from ..schema import PROTOCOLS
from ..seg.boundaries import labels_from_boundaries
from .seg_plots import SHORT, draw_boundaries, overlay_rgba
from .style import (AXIS, CAT, FLUID, INK, INK2, MUTED, SURFACE, div_cmap, layer_colors, seq_cmap, setup,
                    style_axes)

# virtual layers: neutral grays (not series colours)
CHOROID_C = "#d9d8d2"
SCLERA_C = "#b3b1aa"


def case_index(d, name):
    return [str(x) for x in d["case_names"]].index(name)


def load_central(geometry, name, root):
    return np.load(root / "results" / "biomech" / geometry / f"{name}_central.npz")


# ---------------------------------------------------------------------- geometry helpers
def deform(d, ci, ex=0.0):
    """Corner coordinates in um, optionally displaced with exaggeration ex."""
    X, Y0 = d["X"], d["Y0"]
    if ex == 0.0:
        return X * 1000.0, Y0 * 1000.0
    R1, nx1 = X.shape
    u = d[f"c{ci}_u"].reshape(R1, nx1, 2)
    return (X + ex * u[..., 0]) * 1000.0, (Y0 + ex * u[..., 1]) * 1000.0


def exaggeration(d, ci, ylo, yhi, frac=0.10):
    """Scale factor so the largest vertical displacement equals frac of the window height."""
    R1, nx1 = d["X"].shape
    u = d[f"c{ci}_u"].reshape(R1, nx1, 2)[..., 1] * 1000.0
    m = (d["Y0"] * 1000.0 >= ylo) & (d["Y0"] * 1000.0 <= yhi)
    umax = np.abs(u[m]).max() if m.any() else 0.0
    return float(frac * (yhi - ylo) / umax) if umax > 1e-6 else 0.0


def window(d, choroid_rows=5, extra_um=110.0):
    """Vertical display window (um): slightly above the ILM to a bit below the choroid."""
    br = d["boundary_row"]
    ylo = float(d["Y0"][0].min() * 1000.0 - 25.0)
    r = int(br[-1]) + choroid_rows
    yhi = float(d["Y0"][min(r, d["Y0"].shape[0] - 1)].max() * 1000.0 + extra_um)
    return ylo, yhi


def layer_fill_colors(proto):
    cols = layer_colors(proto)
    return [to_rgb(cols[k]) for k in proto.layers] + [to_rgb(CHOROID_C), to_rgb(SCLERA_C), to_rgb(FLUID)]


def x_limits(d, proto, pad_px=4):
    """Lateral display range (um) restricted to columns where the reference boundaries exist."""
    ok = np.isfinite(d["gt_boundaries"]).all(axis=0)
    cols = np.where(ok)[0]
    lat = proto.px_lateral_um
    return (cols[0] - pad_px) * lat, (cols[-1] + pad_px) * lat


def in_window(d, yhi, proto, xl=None):
    """Element mask (R, nx) of rows displayed by `window` and inside the lateral range xl."""
    y = d["Y0"][:-1, :-1] * 1000.0
    x = d["X"][:-1, :-1] * 1000.0
    xl0, xl1 = display_x(d, proto) if xl is None else xl
    return (y <= yhi) & (x >= xl0) & (x <= xl1)


def display_x(d, proto, half_mm=2.4, inset_px=14):
    """Lateral display range (um): centre of the annotated span +/- half_mm, kept inside it."""
    lo, hi = x_limits(d, proto, pad_px=0)
    xc = 0.5 * (lo + hi)
    return max(lo + inset_px * proto.px_lateral_um, xc - half_mm * 1000.0), min(hi - inset_px * proto.px_lateral_um, xc + half_mm * 1000.0)


def fmt_ex(ex):
    return f"{ex:.0f}" if ex >= 1.5 else f"{ex:.1f}"


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_mesh_panel(ax, d, proto, erm=None, choroid_rows=5, labels=True, sclera_squash=0.22):
    X, Y0 = d["X"] * 1000.0, d["Y0"] * 1000.0
    R1 = X.shape[0] - 1
    r_ch = int(d["boundary_row"][-1]) + choroid_rows
    y_cb = float(Y0[r_ch].max())                                     # choroid / sclera interface
    yb = float(Y0[-1].max())                                         # outer sclera (true)

    def sq(Y):                                                       # compress the sclera band for display
        return np.where(Y > y_cb, y_cb + (Y - y_cb) * sclera_squash, Y)

    Yt = sq(Y0)
    cmap = ListedColormap(layer_fill_colors(proto))
    ax.pcolormesh(X, Yt, d["elem_layer"].reshape(R1, X.shape[1] - 1), cmap=cmap, vmin=-0.5,
                  vmax=len(proto.layers) + 2.5, shading="flat", rasterized=True)
    br = d["boundary_row"]
    for r in br:
        ax.plot(X[r], Yt[r], color=SURFACE, lw=0.4)
    ax.plot(X[r_ch], Yt[r_ch], color=SURFACE, lw=0.6)
    x0, x1 = X[0, 0], X[0, -1]
    ilm = Yt[0]
    ybs = float(Yt[-1].max())                                        # displayed outer sclera
    for xq in np.linspace(x0 + 0.25, x1 - 0.25, 13):                 # IOP arrows (above everything)
        j = int(np.argmin(np.abs(X[0] - xq)))
        ax.annotate("", xy=(xq, ilm[j] - 92), xytext=(xq, ilm[j] - 150),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9))
    ax.text(x0, float(ilm.min()) - 142, "IOP", ha="left", va="top", fontsize=8, color=INK2)
    if erm is not None:                                              # contracting membrane on the ILM
        xc, a = erm["x_mm"] * 1000.0, erm["half_mm"] * 1000.0
        m = (X[0] >= xc - a) & (X[0] <= xc + a)
        ax.plot(X[0][m], ilm[m] - 6, color=INK, lw=3.2, solid_capstyle="butt")
        yl = float(ilm.min()) - 58                                  # above the highest point of the ILM
        for sgn in (-1, 1):
            ax.annotate("", xy=(xc, yl), xytext=(xc + sgn * 0.9 * a, yl),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=10))
        ax.text(xc, yl + 5, "contracting membrane (ERM / attached hyaloid)", ha="center", va="bottom", fontsize=7,
                color=INK2)
    ys = 0.5 * (y_cb + ybs)                                          # far-field strain arrows inside the sclera
    for xa, xb in ((x0 + 10, x0 + 95), (x1 - 10, x1 - 95)):
        ax.annotate("", xy=(xb, ys), xytext=(xa, ys), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=10))
    ax.text(0.5 * (x0 + x1), ys, "far-field scleral strain", ha="center", va="center", fontsize=7, color=INK)
    ax.plot([x0, x1], [ybs, ybs], color=INK, lw=1.2)
    for xq in np.linspace(x0, x1, 90)[1:-1]:
        ax.plot([xq, xq - 14], [ybs, ybs + 14], color=INK, lw=0.6)
    ax.text(x1 - 160, ybs - 26, "outer sclera fixed (closed globe)", ha="right", va="top", fontsize=7, color=INK2)
    if labels:
        names = [proto.long[i].replace("+", " + ") for i in range(len(proto.layers))] + ["choroid (virtual)", "sclera (virtual)"]
        yt = [0.5 * (Yt[br[i], -1] + Yt[br[i + 1], -1]) for i in range(len(proto.layers))]
        yt += [0.5 * (Yt[br[-1], -1] + Yt[r_ch, -1]), 0.5 * (y_cb + ybs)]
        minsp = (ybs - float(ilm.min())) / 30.0
        yl_ = list(yt)
        for i in range(1, len(yl_)):                                  # push apart, keep order
            if yl_[i] - yl_[i - 1] < minsp:
                yl_[i] = yl_[i - 1] + minsp
        for yt_, yl2, nm in zip(yt, yl_, names):
            ax.plot([x1 + 6, x1 + 36], [yt_, yl2], color=MUTED, lw=0.5)
            ax.text(x1 + 42, yl2, nm, va="center", fontsize=7, color=INK2)
    ax.set_xlim(x0 - 20, x1 + (700 if labels else 20))
    ax.set_ylim(ybs + 50, float(ilm.min()) - 165)
    clean(ax)
    return float(ilm.min()) - 25, yb


def thickness_change(d, ci, proto, xw=None):
    """Mean thickness change (%) of every layer + choroid + sclera in the analysis window."""
    cols = d["xw_cols"] if xw is None else xw
    R1, nx1 = d["X"].shape
    u = d[f"c{ci}_u"].reshape(R1, nx1, 2)[..., 1]
    Y0, br = d["Y0"], d["boundary_row"]
    out = []
    ranges = [(br[i], br[i + 1]) for i in range(len(proto.layers))] + [(br[-1], br[-1] + 5), (br[-1] + 5, R1 - 1)]
    for r0, r1 in ranges:
        t0 = (Y0[r1] - Y0[r0])[cols]
        t1 = t0 + (u[r1] - u[r0])[cols]
        out.append(np.mean((t1 - t0) / t0) * 100)
    return np.array(out)


# ---------------------------------------------------------------------- figures
def fig_pipeline(d, proto, out, names=("IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")):
    setup()
    R, nx = d["X"].shape[0] - 1, d["X"].shape[1] - 1
    fig = plt.figure(figsize=(22, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.2, 1.0], width_ratios=[1.3, 1.55, 1.0],
                          hspace=0.32, wspace=0.42)
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax2, ax3 = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[:, 2])
    H = d["image"].shape[0]
    ok = np.isfinite(d["gt_boundaries"]).all(axis=0)
    lab = labels_from_boundaries(d["used_boundaries"], H, proto, fluid=d["fluid_gt"] > 0)
    lab[:, ~ok] = 0                                                  # no annotation outside the valid range
    ax0.imshow(d["image"], cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
    ax0.imshow(overlay_rgba(lab, proto), interpolation="nearest")
    draw_boundaries(ax0, d["used_boundaries"], INK, lw=0.5)
    ax0.set_xlim(np.where(ok)[0].min() - 15, np.where(ok)[0].max() + 15)
    ax0.set_ylim(np.nanmax(d["gt_boundaries"]) + 45, np.nanmin(d["gt_boundaries"]) - 45)
    clean(ax0)
    ax0.set_title("① OCT B-scan → layer segmentation (7 layers + fluid)", loc="left", fontsize=9)
    xc_mm = float(d["X"][0].mean())
    draw_mesh_panel(ax1, d, proto, erm=dict(x_mm=xc_mm, half_mm=1.0))
    ax1.set_title("② Layered finite-element model, loads & boundary conditions", loc="left", fontsize=9)
    c_erm = case_index(d, "ERM traction 10%")
    ylo, yhi = window(d)
    ex = exaggeration(d, c_erm, ylo, yhi, 0.12)
    Xd, Yd = deform(d, c_erm, ex)
    tmax = d[f"c{c_erm}_tmax"].reshape(R, nx) * 1000.0
    xl0, xl1 = display_x(d, proto)
    ret = in_window(d, yhi, proto, (xl0, xl1)) & ((d["elem_layer"].reshape(R, nx) < proto.n_layers)
                                                  | (d["elem_layer"].reshape(R, nx) == proto.fluid_id))
    vmax = max(1.0, np.percentile(tmax[ret], 99.7))
    pcm = ax2.pcolormesh(Xd, Yd, np.where(ret, tmax, np.nan), cmap=seq_cmap, norm=PowerNorm(0.35, 0, vmax),
                         shading="flat", rasterized=True)
    for r in d["boundary_row"]:
        ax2.plot(Xd[r], Yd[r], color=INK, lw=0.3, alpha=0.6)
    ax2.set_xlim(xl0, xl1)
    ax2.set_ylim(yhi, ylo)
    clean(ax2)
    ax2.set_title(f"③ Max shear stress |τ|max (Pa), epiretinal traction α = 10 % · deformation ×{fmt_ex(ex)}",
                  loc="left", fontsize=9)
    cb = fig.colorbar(pcm, ax=ax2, fraction=0.035, pad=0.01)
    cb.ax.tick_params(length=0, labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)

    thick_labels = [k.replace("_", " ") for k in proto.layers] + ["choroid", "sclera"]
    ypos = np.arange(len(thick_labels))[::-1]
    h = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = thickness_change(d, case_index(d, n), proto)
        ax3.barh(ypos + (i - (len(names) - 1) / 2) * (h + 0.05), vals, height=h, color=CAT[i], label=n, zorder=3)
    ax3.axvline(0, color=AXIS, lw=0.8, zorder=2)
    ax3.set_yticks(ypos)
    ax3.set_yticklabels(thick_labels, fontsize=8)
    ax3.set_xlabel("layer thickness change (%)")
    ax3.set_title("④ Layer thickness change", loc="left", fontsize=9)
    y0_, y1_ = ax3.get_ylim()
    ax3.set_ylim(y0_ - 1.5, y1_)                                   # free band for the legend
    ax3.legend(loc="lower left", fontsize=7, ncol=1)
    style_axes(ax3, grid="x")
    fig.savefig(out)
    plt.close(fig)


def fig_scenario_fields(d, proto, out, rows=("IOP 15 mmHg", "IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%"),
                        cols=("syy", "tmax", "eyy", "exx")):
    setup()
    titles = {"syy": "compressive stress −σyy (Pa)", "tmax": "max shear stress |τ|max (Pa)",
              "eyy": "through-thickness strain εyy (%)", "exx": "in-plane strain εxx (%)"}
    short = {"IOP 15 mmHg": "IOP 15", "IOP 45 mmHg": "IOP 45", "Axial stretch +10%": "Stretch +10 %",
             "ERM traction 10%": "ERM 10 %"}
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(22, 3.0 * len(rows) + 0.6))
    R, nx = d["X"].shape[0] - 1, d["X"].shape[1] - 1
    ylo, yhi = window(d, 5, extra_um=0.0)
    lay = d["elem_layer"].reshape(R, nx)
    xl0, xl1 = display_x(d, proto)
    inwin = in_window(d, yhi, proto, (xl0, xl1))                 # retina + choroid rows inside the display range
    ret = inwin & ((lay < proto.n_layers) | (lay == proto.fluid_id))
    for i, rn in enumerate(rows):
        ci = case_index(d, rn)
        ex = exaggeration(d, ci, ylo, yhi, 0.10)
        Xd, Yd = deform(d, ci, ex)
        for j, cn in enumerate(cols):
            ax = axes[i, j]
            f = d[f"c{ci}_{cn}"].reshape(R, nx)
            if cn == "syy":
                f = -f * 1000.0                               # compression positive
                vmax = max(1.0, np.percentile(f[inwin], 99.5))
                pcm = ax.pcolormesh(Xd, Yd, np.where(inwin & (f > 0), f, np.nan), cmap=seq_cmap, vmin=0, vmax=vmax,
                                    shading="flat", rasterized=True)
            elif cn == "tmax":
                f = f * 1000.0
                vmax = max(1.0, np.percentile(f[ret], 99.7))
                pcm = ax.pcolormesh(Xd, Yd, np.where(ret, f, np.nan), cmap=seq_cmap, norm=PowerNorm(0.35, 0, vmax),
                                    shading="flat", rasterized=True)
            else:
                f = f * 100.0
                lim = max(0.05, np.percentile(np.abs(f[ret]), 99.0))
                pcm = ax.pcolormesh(Xd, Yd, np.where(inwin & (lay < proto.n_layers + 1), f, np.nan), cmap=div_cmap,
                                    vmin=-lim, vmax=lim, shading="flat", rasterized=True)
            for r in d["boundary_row"]:
                ax.plot(Xd[r], Yd[r], color=INK, lw=0.25, alpha=0.55)
            ax.set_xlim(xl0, xl1)
            ax.set_ylim(yhi, ylo)
            clean(ax)
            if i == 0:
                ax.set_title(titles[cn], loc="left", fontsize=10)
            if j == 0:
                ax.text(-0.012, 0.5, short.get(rn, rn), transform=ax.transAxes, rotation=90, va="center", ha="right",
                        fontsize=9, color=INK)
                ax.text(0.0, -0.22, f"deformation ×{fmt_ex(ex)}", transform=ax.transAxes, fontsize=7, color=MUTED)
            cb = fig.colorbar(pcm, ax=ax, fraction=0.04, pad=0.01)
            cb.ax.tick_params(length=0, labelsize=6, colors=MUTED)
            cb.outline.set_visible(False)
    fig.suptitle("Layer-resolved stress and strain in a DME eye (foveal B-scan) under four load cases "
                 "(vertical scale not to scale; thin dark contours = layer boundaries)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out)
    plt.close(fig)


def fig_interface_shear(d, proto, out, cases=("IOP 45 mmHg", "Axial stretch +10%", "ERM traction 10%")):
    setup()
    R, nx = d["X"].shape[0] - 1, d["X"].shape[1] - 1
    br = d["boundary_row"]
    x = d["X"][0, :-1] * 1000.0
    xl0, xl1 = x_limits(d, proto)
    m = (x >= xl0) & (x <= xl1)
    cols = layer_colors(proto)
    data = {}
    for cn in cases:
        ci = case_index(d, cn)
        sxy = np.abs(d[f"c{ci}_sxy"].reshape(R, nx)) * 1000.0
        for b, r in enumerate(br):
            rows = [sxy[q] for q in (r - 1, r) if 0 <= q < R]
            data[(cn, b)] = np.mean(rows, axis=0)
    fig, axes = plt.subplots(len(br), len(cases), figsize=(15, 1.25 * len(br) + 0.8), sharex=True)
    for b, r in enumerate(br):
        for j, cn in enumerate(cases):
            ax = axes[b, j]
            v = data[(cn, b)]
            ax.fill_between(x[m], 0, v[m], color=cols[proto.layers[min(b, len(proto.layers) - 1)]], alpha=0.85, lw=0)
            ymax = max(1.0, float(v[m].max()))
            ax.set_ylim(0, ymax * 1.32)
            ax.text(0.99, 0.9, f"peak {ymax:,.0f} Pa", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=INK2)
            if b == 0:
                ax.set_title(cn, loc="left", fontsize=9)
            if j == 0:
                ax.set_ylabel(SHORT[b].replace(" / ", "/"), rotation=0, ha="right", va="center", fontsize=7.5)
            style_axes(ax, grid=None)
            ax.tick_params(labelsize=7)
            ax.set_xlim(xl0, xl1)
    for j in range(len(cases)):
        axes[-1, j].set_xlabel("lateral position (µm)")
    fig.suptitle(f"Interlaminar shear stress |τxy(x)| at the {len(br)} interfaces (Pa; colour = layer above; "
                 "independent y-scales)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def fig_dose_response(df, out):
    setup()
    df = df.copy()
    df["if_peak"] = df[[c for c in df.columns if c.startswith("if") and c.endswith("_tau_peak_Pa")]].max(axis=1)
    base = df[df["case"] == "IOP 15 mmHg"].copy()
    fams = [("IOP", "IOP (mmHg)"), ("Stretch", "axial stretch (%)"), ("ERM", "ERM contraction (%)")]
    qois = [("thick_retina_pct", "retinal thickness change (%)"), ("if_peak", "peak interlaminar shear (Pa)")]
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for i, (fam, xlab) in enumerate(fams):
        sub = df[df["family"] == fam].copy()
        if fam != "IOP":
            b0 = base.copy()
            b0["dose"] = 0.0
            sub = pd.concat([sub, b0], ignore_index=True)
        for j, (q, ylab) in enumerate(qois):
            ax = axes[i, j]
            g = sub.groupby(["subject", "dose"])[q].mean().reset_index()
            for s, gg in g.groupby("subject"):
                ax.plot(gg["dose"], gg[q], color=MUTED, lw=1.0, marker="o", markersize=3, alpha=0.8, zorder=2)
            gm = g.groupby("dose")[q].mean().reset_index()
            ax.plot(gm["dose"], gm[q], color=CAT[0], lw=2.2, marker="o", markersize=5, zorder=4, label="mean of 10 eyes")
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab)
            ax.set_title(fam if j == 0 else "", loc="left")
            style_axes(ax)
            if i == 0 and j == 0:
                ax.plot([], [], color=MUTED, lw=1.0, marker="o", markersize=3, label="individual eye (11 B-scans)")
                ax.legend(loc="best")
    fig.suptitle("Dose-response of the layered retinal patch: thinning follows IOP / stretch, large interlaminar "
                 "shear appears only with traction", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out)
    plt.close(fig)


def fig_population(df, out):
    setup()
    cen = df[df["central"] == 1]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 3.8))
    names = sorted(cen["subject"].unique())
    x = np.arange(len(names))
    b15 = cen[cen["case"] == "IOP 15 mmHg"].set_index("subject")
    t = [b15.loc[n, "thick_retina_um"] for n in names]
    ff = [b15.loc[n, "fluid_fraction"] * 100 for n in names]
    ax.bar(x, t, width=0.55, color=CAT[0], zorder=3)
    for xi, ti, fi in zip(x, t, ff):
        ax.text(xi, ti + 8, f"{ti:.0f}", ha="center", va="bottom", fontsize=7, color=INK2)
        if fi > 0.5:
            ax.text(xi, 15, f"{fi:.0f}%", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("Subject_", "S") for n in names])
    ax.set_ylabel("foveal retinal thickness (µm)")
    ax.set_title("Foveal retinal thickness (µm); white number: cystoid-fluid area %", loc="left", fontsize=9)
    style_axes(ax)
    for cn, c in (("IOP 45 mmHg", CAT[0]), ("ERM traction 10%", CAT[2])):
        sub = cen[cen["case"] == cn]
        ax2.scatter(sub["fluid_fraction"] * 100, sub["cyst_wall_taumax_peak_Pa"], s=34, color=c, label=cn, zorder=3,
                    edgecolors=SURFACE, linewidths=1.0)
    ax2.set_yscale("log")
    ax2.set_ylim(30, 40000)
    ax2.set_yticks([100, 1000, 10000])
    ax2.set_yticklabels(["100", "1,000", "10,000"])
    ax2.minorticks_off()
    ax2.set_xlabel("cystoid-fluid fraction of the B-scan (%)")
    ax2.set_ylabel("peak shear stress at cyst walls (Pa, log scale)")
    ax2.set_title("Cyst walls concentrate shear (foveal B-scans)", loc="left", fontsize=9)
    ax2.legend()
    style_axes(ax2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


QLABELS = {"thick_retina_pct": "retinal thinning (log10 |%|)", "if_tau_peak_Pa": "peak interlaminar shear (log10 Pa)",
           "cyst_wall_taumax_peak_Pa": "cyst-wall shear (log10 Pa)", "ilm_v_um": "ILM displacement (µm)",
           "dstrain_inner_minus_outer_pct": "inner-outer strain difference (%-points)", "exx_inner_pct": "inner strain (%)",
           "thick_RNFL_pct": "RNFL thinning (log10)", "thick_ONL_ISM_pct": "ONL thinning (log10)",
           "if_tau_mean_Pa": "mean interface shear (log10 Pa)", "max_strain_pct": "max retinal strain (log10 %)"}
PLABELS = {"IOP_mmHg": "IOP", "sclera_E_x": "scleral stiffness", "neural_E_x": "neural stiffness",
           "inner_outer_contrast": "inner/outer stiffness contrast", "outer_retina_E_x": "outer-retina stiffness",
           "neural_nu": "neural compressibility (ν)", "choroid_E_x": "choroidal stiffness", "choroid_nu": "choroid ν",
           "fluid_G_x": "cyst-fluid shear stiffness", "sclera_nu": "scleral ν", "ERM_alpha": "ERM contraction",
           "ERM_EA": "ERM stiffness", "ERM_half_width": "ERM width", "axial_stretch": "axial stretch"}


def fig_sobol(mean_csv, out, qois=("thick_retina_pct", "if_tau_peak_Pa", "cyst_wall_taumax_peak_Pa",
                                 "dstrain_inner_minus_outer_pct"), n_solves=None):
    setup()
    agg = pd.read_csv(mean_csv)
    params = list(PLABELS)
    M = agg.pivot(index="param", columns="qoi", values="ST").reindex(params)[list(qois)]
    M = M.iloc[np.argsort(-M.mean(axis=1).values)]
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    pcm = ax.pcolormesh(np.arange(len(qois) + 1), np.arange(len(params) + 1), M.values, cmap=seq_cmap, vmin=0, vmax=1,
                        edgecolors=SURFACE, linewidth=2, rasterized=True)
    for i in range(len(params)):
        for j in range(len(qois)):
            v = M.values[i, j]
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else INK)
    ax.set_xticks(np.arange(len(qois)) + 0.5)
    import textwrap
    ax.set_xticklabels(["\n".join(textwrap.wrap(QLABELS[q], 16)) for q in qois], fontsize=9)
    ax.set_yticks(np.arange(len(params)) + 0.5)
    ax.set_yticklabels([PLABELS[p] for p in M.index], fontsize=9)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(pcm, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(length=0, labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("total-order Sobol index", fontsize=7, color=INK2)
    sub = f" ({n_solves} solves per eye)" if n_solves else ""
    ax.set_title("Which uncertain inputs drive the predicted biomechanics?\n"
                 f"Shading = total-order Sobol index (log-scale outputs){sub}", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------------- 3-D model
def fig_3d(path, proto, out, case="ERM traction 10%"):
    """Orthogonal sections + en-face interlaminar shear + oblique point cloud of the 3-D patch."""
    setup()
    from matplotlib.colors import PowerNorm
    d = np.load(path)
    ci = [str(x) for x in d["case_names"]].index(case)
    R, nz, nx = int(d["R"]), int(d["nz"]), int(d["nx"])
    X, Y0, Z = d["X"], d["Y0"], d["Z"]
    u = d[f"c{ci}_u"].reshape(R + 1, nz + 1, nx + 1, 3).transpose(1, 0, 2, 3)      # -> (k, r, j) like X, Y0, Z
    scale = 1000.0
    Xd, Yd, Zd = (X + u[..., 0]) * scale, (Y0 + u[..., 1]) * scale, (Z + u[..., 2]) * scale
    tmax = d[f"c{ci}_tmax"].reshape(R, nz, nx) * scale
    tauh = d[f"c{ci}_tauh"].reshape(R, nz, nx) * scale
    lay = d["elem_layer"].reshape(R, nz, nx)
    ret = (lay < proto.n_layers) | (lay == proto.fluid_id)
    br = d["boundary_row"]
    kc = int(d["kc"])
    jc = nx // 2
    vmax = max(1.0, np.percentile(tmax[ret], 99.7))
    norm = PowerNorm(0.35, 0, vmax)
    fig = plt.figure(figsize=(21, 13))
    gs = fig.add_gridspec(4, 6, height_ratios=[1.0, 1.0, 1.5, 0.1], hspace=0.5, wspace=0.9)
    ax = fig.add_subplot(gs[0, 0:3])
    C = np.where(ret[:, kc, :], tmax[:, kc, :], np.nan)
    pcm = ax.pcolormesh(Xd[kc], Yd[kc], C, cmap=seq_cmap, norm=norm, shading="flat", rasterized=True)
    for r in d["boundary_row"]:
        ax.plot(Xd[kc, r], Yd[kc, r], color=INK, lw=0.3, alpha=0.6)
    ax.set_title(f"a  Central B-scan: max shear |τ|max (Pa), {case}", loc="left", fontsize=9)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("depth (µm)")
    ylo3, yhi3 = float(Y0[:, 0, :].min() * scale - 25), float(Y0[:, br[-1], :].max() * scale + 220)
    ax.set_ylim(yhi3, ylo3)
    ax.set_xlim(Xd[kc, 0, 0], Xd[kc, 0, -1])
    clean_axes(ax)
    cb = fig.colorbar(pcm, ax=ax, fraction=0.035, pad=0.01)
    cb.outline.set_visible(False)
    ax = fig.add_subplot(gs[0, 3:5])
    C = np.where(ret[:, :, jc], tmax[:, :, jc], np.nan)                  # (R, nz)
    pcm = ax.pcolormesh(Zd[:, :, jc], Yd[:, :, jc], C.T, cmap=seq_cmap, norm=norm, shading="flat", rasterized=True)
    for r in d["boundary_row"]:
        ax.plot(Zd[:, r, jc], Yd[:, r, jc], color=INK, lw=0.3, alpha=0.6)
    ax.set_title("b  Section along the B-scan direction (z–y)", loc="left", fontsize=9)
    ax.set_xlabel("z (µm)")
    ax.set_ylim(yhi3, ylo3)
    clean_axes(ax)
    cb = fig.colorbar(pcm, ax=ax, fraction=0.035, pad=0.01)
    cb.outline.set_visible(False)
    # en-face interlaminar shear at two interfaces
    for q, (b, name) in enumerate(((0, "ILM (surface)"), (1, "NFL / GCL·IPL"))):
        ax = fig.add_subplot(gs[1, 2 * q:2 * q + 2])
        rows = [k for k in (br[b] - 1, br[b]) if 0 <= k < R]
        M = np.where(ret[rows].all(axis=0), tauh[rows].mean(axis=0), np.nan)      # (nz, nx)
        vm = max(1.0, np.nanpercentile(M, 99.9))
        pcm = ax.pcolormesh(Xd[0, 0, :-1], Zd[:-1, 0, 0], M, cmap=seq_cmap, norm=PowerNorm(0.35, 0, vm), shading="nearest",
                            rasterized=True)
        ax.set_title(f"{'c' if q == 0 else 'd'}  Interlaminar shear at the {name} interface (Pa)", loc="left", fontsize=9)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("z (µm)")
        clean_axes(ax)
        cb = fig.colorbar(pcm, ax=ax, fraction=0.04, pad=0.01)
        cb.outline.set_visible(False)
        ax.plot([Xd[0, 0, 0], Xd[0, 0, -1]], [Zd[0, 0, 0]] * 2, color=AXIS, lw=0.6)
    # oblique point cloud of the retina
    ax = fig.add_subplot(gs[2, 0:6])
    cx, cy, cz = X[:-1, :-1, :-1] * scale, Y0[:-1, :-1, :-1] * scale, Z[:-1, :-1, :-1] * scale
    cx = (cx + u[:-1, :-1, :-1, 0] * scale).transpose(1, 0, 2)[ret]          # -> (r, k, j) element order
    cy = (cy + u[:-1, :-1, :-1, 1] * scale).transpose(1, 0, 2)[ret]
    cz = (cz + u[:-1, :-1, :-1, 2] * scale).transpose(1, 0, 2)[ret]
    val = tmax[ret]
    layv = lay[ret]
    az, el, yex = np.deg2rad(-58), np.deg2rad(24), 2.2
    sx = cx * np.cos(az) - cz * np.sin(az)
    depth = cx * np.sin(az) + cz * np.cos(az)
    sy = -(cy - cy.min()) * yex + depth * np.sin(el)
    cols = np.array(layer_fill_colors(proto))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sx), size=min(140000, len(sx)), replace=False)
    order = np.argsort(-depth[pick])                                   # far first
    pk = pick[order]
    base = np.array([0.86, 0.86, 0.84])
    colv = seq_cmap(np.clip(norm(val[pk]), 0, 1))[:, :3]
    mix = 0.12                                                         # mostly layer identity, a stress tint
    rgb = np.clip(colv * mix + cols[np.minimum(layv[pk], len(cols) - 1)] * (1 - mix) * 0.6, 0, 1)
    ax.scatter(sx[pk], sy[pk], s=2.2, c=rgb, linewidths=0, rasterized=True)
    ax.set_title(f"e  Oblique view of the segmented retinal volume ({int(ret.sum()):,} elements; red = cystoid "
                 "fluid; light tint ∝ |τ|max)", loc="left", fontsize=9)
    clean(ax)
    sm = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=seq_cmap), ax=ax, fraction=0.03, pad=0.01)
    sm.outline.set_visible(False)
    sm.ax.set_title("|τ|max (Pa)", fontsize=8, color=INK2)
    handles = [Patch(facecolor=c, edgecolor="none", label=proto.long[i]) for i, c in enumerate(cols[:proto.n_layers])]
    handles.append(Patch(facecolor=FLUID, edgecolor="none", label="cystoid fluid"))
    lax = fig.add_subplot(gs[3, :])
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=4, fontsize=8.5)
    ax.axis("off")
    fig.suptitle(f"3-D layered finite-element model ({d['elems'].shape[0]:,} hexahedra, {int((d['nodes'].shape[0]) * 3):,} DOFs), "
                 f"{case}, {d['subject'].item() if 'subject' in d else ''}", x=0.01, ha="left", fontsize=11)
    fig.savefig(out)
    plt.close(fig)


def clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=0, labelsize=7, colors=MUTED)
