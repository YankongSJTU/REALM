"""Block diagram of REALM for the repository documentation (docs/fig_architecture.png)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / "fig_architecture.png"
BLUE, ORANGE, GREEN, GREY = "#dbe9f6", "#fbe6cf", "#d9efd6", "#ececec"
EDGE = {"seg": "#3a6ea5", "mesh": "#c07a1e", "fe": "#3f8f3f", "uq": "#7a7a7a"}


def box(ax, x, y, w, h, title, lines, kind, title_size=10, line_size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc={"seg": BLUE, "mesh": ORANGE, "fe": GREEN, "uq": GREY}[kind],
                                ec=EDGE[kind], lw=1.3))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color="#1f1f1f")
    ax.text(x + w / 2, y + h - 0.46, lines, ha="center", va="top", fontsize=line_size, color="#333333", linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, color="#444444", style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=14, lw=1.3, color=color, shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(16, 9.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.2); ax.axis("off")
# ------------------------------------------------------------------ row 1: image analysis
ax.text(0.25, 8.85, "1  Image analysis  —  OCT B-scan to simulation-ready geometry (src/digeye/seg, biomech/pipeline)", fontsize=11, fontweight="bold", color="#3a6ea5")
y1, h1 = 6.3, 2.1
box(ax, 0.3, y1, 2.1, h1, "OCT B-scan", "496 x 768 px\n3.87 um ax. / 11.3 um lat.\n(Duke DME convention)", "seg")
box(ax, 2.8, y1, 2.9, h1, "U-Net, ConvNeXt-S encoder", "timm / smp; ImageNet init.\nlabel head: 7 layers + fluid\nboundary-heatmap head: 8 lines\n(sub-pixel arg-max, 1.5 px MAD)", "seg")
box(ax, 6.1, y1, 2.9, h1, "Boundaries + fluid mask", "8 ordered curves per column\nfluid only between ILM and RPE\n5-point despike, gap fill\nmorphological fluid clean-up", "mesh")
box(ax, 9.4, y1, 2.9, h1, "Spike guard", "narrow excursion (> 12 px from the\n41-column running median, <= 10 cols)\nreplaced by the median; removes the\n'fluid columns' of 21/110 B-scans", "mesh")
box(ax, 12.7, y1, 3.0, h1, "Body-fitted layered mesh", "one structured grid per B-scan;\neach Q4 element in exactly one layer\nor fluid; fixed rows per layer;\ncollapsed layers < 1.5 px -> neighbour", "mesh")
for x0, x1 in ((2.4, 2.8), (5.7, 6.1), (9.0, 9.4), (12.3, 12.7)):
    arrow(ax, x0, y1 + h1 / 2, x1, y1 + h1 / 2)
# ------------------------------------------------------------------ row 2: mechanics
ax.text(0.25, 5.95, "2  Mechanics  —  plane-strain layered finite-element model (src/digeye/biomech)", fontsize=11, fontweight="bold", color="#c07a1e")
y2, h2 = 3.5, 2.1
box(ax, 12.1, y2, 3.6, h2, "Virtual layers + materials", "choroid 200 um (5 rows), sclera 1 mm (6 rows)\ncarry the boundary conditions;\nlayer-specific E, nu priors (configs/materials.yaml)\nfluid as a soft, nearly incompressible solid", "mesh")
box(ax, 8.1, y2, 3.6, h2, "Solver", "2-D plane strain, Q4 with B-bar\n(mean dilatation), Dirichlet by condensation;\n3-D hex8 for whole volumes;\nneo-Hookean extension (SRI, Newton-Raphson)", "fe")
box(ax, 4.1, y2, 3.6, h2, "Load cases", "IOP 10-45 mmHg -> hydrostatic pressure +\nscleral membrane strain (far field);\naxial stretch 0-10 % (myopia);\nERM: contracting truss bars on the ILM", "fe")
box(ax, 0.3, y2, 3.4, h2, "Read-outs", "layer thickness change;\ninterlaminar shear per interface;\ncyst-wall shear mean / P95 / P99\n(collapsed-layer elements excluded);\n3-D en-face maps", "fe")
for x0, x1 in ((12.1, 11.7), (8.1, 7.7), (4.1, 3.7)):
    arrow(ax, x0, y2 + h2 / 2, x1, y2 + h2 / 2)
arrow(ax, 13.9, y1, 13.9, y2 + h2, color=EDGE["mesh"])                     # mesh -> virtual layers + materials
# ------------------------------------------------------------------ row 3: uncertainty / task-based evaluation
ax.text(0.25, 3.0, "3  Uncertainty  —  task-based error budget (scripts 17-19, 24-34)", fontsize=11, fontweight="bold", color="#555555")
y3, h3 = 0.4, 2.2
box(ax, 11.3, y3, 4.4, h3, "Image-space uncertainty", "deep ensemble (5 members x 10 folds), test-time augmentation,\nsplit-conformal intervals per boundary\n(nominal marginal coverage under exchangeability)", "uq")
box(ax, 5.6, y3, 5.3, h3, "Propagation to the simulation", "ensemble Monte Carlo with fluid-only / boundary-only decomposition;\nsingle-boundary conformal moves (16 solves per B-scan and load);\nmaterial draws: independent and rank-preserving priors, small-strain subsets", "uq")
box(ax, 0.3, y3, 4.9, h3, "Error budget", "segmentation vs material spread of every read-out\n(SD and half-IQR relative to the output);\nmesh convergence of the read-outs;\nwhat the image analysis must deliver for each output", "uq")
for x0, x1 in ((11.3, 10.9), (5.6, 5.2)):
    arrow(ax, x0, y3 + h3 / 2, x1, y3 + h3 / 2, color="#7a7a7a")
arrow(ax, 2.0, y2, 2.0, y3 + h3, color=EDGE["fe"])                      # read-outs -> error budget
ax.text(8.0, 0.08, "Interactive viewers (webviewer/, webviewer3d/) show the mesh, the deformation and the stress fields for any combination of IOP, stretch and ERM contraction.",
        ha="center", fontsize=8.5, color="#666666", style="italic")
fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
print("written", OUT)
