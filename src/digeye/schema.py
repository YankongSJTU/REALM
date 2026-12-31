"""Annotation protocols (boundary / layer naming and label ids).

A protocol with B boundaries defines B-1 anatomical layers.  Label maps use:
    0                  region above the retina (vitrous)
    1 .. B-1           the layers, top to bottom
    B                  region below the retina (choroid / background)
    B+1                fluid (cystoid spaces, sub-retinal fluid) - overrides layers
Element material ids in the FEM use 0..B-2 for layers and then CHOROID, SCLERA, FLUID.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    name: str
    boundaries: tuple          # B names, top to bottom
    layers: tuple              # B-1 short keys (must exist in configs/materials.yaml)
    long: tuple                # B-1 long names
    inner: tuple               # keys counted as "inner retina"
    outer: tuple               # keys counted as "outer retina"
    px_axial_um: float = 3.87
    px_lateral_um: float = 7.8125     # 6 mm / 768 A-scans (nominal)
    slice_pitch_um: float = 100.0      # 6 mm / 61 B-scans (nominal)
    n_sub: tuple = (4, 4, 4, 4, 3, 2, 1)   # FEM element rows per layer

    @property
    def n_boundaries(self):
        return len(self.boundaries)

    @property
    def n_layers(self):
        return len(self.layers)

    @property
    def rbr_id(self):
        return self.n_layers + 1

    @property
    def fluid_id(self):
        return self.n_layers + 2

    @property
    def n_classes(self):
        return self.n_layers + 3

    @property
    def choroid_id(self):
        return self.n_layers

    @property
    def sclera_id(self):
        return self.n_layers + 1


# Chiu et al. 2015 (Biomed. Opt. Express 6(4):1172), Table 1 - the current public Duke release.
# 61 B-scans x 768 A-scans x 496 px; axial 3.87 um/px, lateral 11.07-11.59 um/px,
# azimuthal 118-128 um (nominal midpoints used below).
DUKE8 = Protocol(
    name="duke8",
    boundaries=("ILM", "NFL/GCL-IPL", "GCL-IPL/INL", "INL/OPL", "OPL/ONL", "ISM/ISE (EZ top)",
                "ISE/OS (EZ bottom)", "RPE/BM"),
    layers=("RNFL", "GCC", "INL", "OPL", "ONL_ISM", "ISE", "OS_RPE"),
    long=("RNFL", "GCL+IPL", "INL", "OPL", "ONL+IS myoid", "Ellipsoid zone (ISE)", "OS+RPE"),
    inner=("RNFL", "GCC", "INL", "OPL"),
    outer=("ONL_ISM", "ISE", "OS_RPE"),
    n_sub=(4, 4, 3, 2, 4, 2, 2),
    px_axial_um=3.87,
    px_lateral_um=11.3,
    slice_pitch_um=123.0,
)

# ReLayNet-era Duke release (no longer distributed) - kept so the code stays compatible.
DUKE11 = Protocol(
    name="duke11",
    boundaries=("ILM", "RNFL/GCL", "GCL/IPL", "IPL/INL", "INL/OPL", "OPL/ONL", "ELM", "IS/OS (EZ)",
                "OS/RPE", "RPE/BM", "BM/choroid"),
    layers=("RNFL", "GCL", "IPL", "INL", "OPL", "ONL", "IS", "OS", "RPE", "BM"),
    long=("RNFL", "GCL", "IPL", "INL", "OPL", "ONL", "Inner segments", "Outer segments", "RPE",
          "Bruch's membrane"),
    inner=("RNFL", "GCL", "IPL"),
    outer=("ONL", "IS", "OS"),
    n_sub=(4, 4, 3, 3, 3, 4, 3, 3, 2, 1),
)

# He et al. 2019 (Data in Brief 22:601-604) JHU MS / healthy-control release: 35 Spectralis macular
# volumes (49 B-scans x 1024 A-scans x 496 px), 9 boundaries drawn manually on every B-scan.
# Pixel sizes are the nominal header values (ScaleZ 3.867-3.872 um, ScaleX 5.55-6.0 um, scan pitch
# 0.119-0.121 mm vary per subject; the per-subject values are stored in processed_jhu/meta.json).
JHU9 = Protocol(
    name="jhu9",
    boundaries=("ILM", "RNFL/GCL", "IPL/INL", "INL/OPL", "OPL/ONL", "ONL/IS (ELM)", "IS/OS (EZ)",
                "OS/RPE", "RPE/BM"),
    layers=("RNFL", "GCC", "INL", "OPL", "ONL", "IS", "OS", "RPE"),
    long=("RNFL", "GCL+IPL", "INL", "OPL", "ONL", "Inner segments", "Outer segments", "RPE"),
    inner=("RNFL", "GCC", "INL", "OPL"), outer=("ONL", "IS", "OS", "RPE"),
    n_sub=(2, 4, 3, 2, 3, 2, 2, 2),
    px_axial_um=3.87,
    px_lateral_um=5.8,
    slice_pitch_um=120.0,
)

PROTOCOLS = {"duke8": DUKE8, "duke11": DUKE11, "jhu9": JHU9}

# Cross-dataset correspondence used for the zero-shot / transfer experiments (Duke model -> JHU).
# Boundary indices duke8 -> jhu9: Duke's "ISM/ISE (EZ top)" is compared with JHU's "IS/OS (EZ)";
# Duke's EZ bottom (index 6) and JHU's ELM (index 5) have no counterpart.
DUKE8_TO_JHU9 = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 7: 8}
# Label-id correspondence (layer k -> id k+1): a Duke layer maps to the union of these JHU layers.
DUKE8_LAYERS_TO_JHU9 = {1: (1,), 2: (2,), 3: (3,), 4: (4,), 5: (5, 6), 7: (7, 8)}
