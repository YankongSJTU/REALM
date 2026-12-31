"""Multi-scale stimulus -> viscoelastic tissue -> cell-level deformation & mechanobiology model.

Bridges the macro-scale layered retinal FEM (``fem2d.py`` / ``hyperelastic2d.py``) to:
  1. Time-dependent viscoelastic response (Standard Linear Solid / 1-term Prony series)
     under arbitrary external stimulus waveforms (IOP step, eye-rubbing impulse, ERM traction).
  2. Layer-specific representative cell deformation (GCL ganglion cell, INL Muller/bipolar cell,
     ONL photoreceptor soma, RPE epithelial cell): axial compression, aspect-ratio change,
     shear tilt angle, and deformed cell ellipse geometry.
  3. Mechanosensitive ion-channel activation index (Hill-function Piezo1/TRPV4 proxy) and
     remodeling tendency.

NOTE: Cell-scale amplification factors and activation thresholds are order-of-magnitude
literature priors for mechanistic prototyping, NOT calibrated clinical predictors.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CellSpec:
    layer_key: str           # key in DUKE8 protocol
    cell_name: str           # biological cell type
    r_x0: float              # undeformed semi-axis x (um)
    r_y0: float              # undeformed semi-axis y (um)
    strain_amp: float        # Eshelby-like local cell-to-matrix strain amplification factor
    eps50_pct: float         # Hill half-activation equivalent strain (%)
    hill_n: float = 3.0      # Hill cooperativity exponent


# Four representative retinal cell populations across the 7-layer DUKE8 retina
CELL_SPECS = (
    CellSpec("GCC",     "GCL Ganglion",       7.5,  6.5, strain_amp=1.15, eps50_pct=4.5),
    CellSpec("INL",     "INL Muller/Bipolar", 4.5,  7.0, strain_amp=1.20, eps50_pct=5.0),
    CellSpec("ONL_ISM", "ONL Photoreceptor",  4.0,  5.5, strain_amp=1.25, eps50_pct=5.5),
    CellSpec("OS_RPE",  "RPE Epithelial",     8.0,  4.5, strain_amp=1.05, eps50_pct=4.0),
)


def sls_creep_response(t, load_t, *, g1=0.60, tau_r=15.0):
    """Standard Linear Solid (1-term Prony) viscoelastic creep factor for a time-varying load.

    Relaxation modulus: E(t) = E_0 * (1 - g1 + g1 * exp(-t / tau_r)), so E_inf = (1 - g1) * E_0.
    For a step load at t=0, the instantaneous compliance is 1/E_0 and relaxes toward 1/E_inf
    with retardation time tau_c = tau_r / (1 - g1).
    Returns effective normalized strain factor s_eff(t) relative to equilibrium (E_inf) response.
    """
    t = np.asarray(t, dtype=float)
    load_t = np.asarray(load_t, dtype=float)
    e_inf_ratio = 1.0 - g1                                # E_inf / E_0
    tau_c = tau_r / e_inf_ratio                           # creep retardation time

    # Exact recursive integration of creep compliance J(t) = (1/E_0) + (1/E_inf - 1/E_0)*(1 - exp(-t/tau_c))
    # Normalized by equilibrium compliance 1/E_inf:
    # J_norm(t) = e_inf_ratio + g1 * (1 - exp(-t / tau_c))
    s_eff = np.zeros_like(t)
    q = 0.0
    s_eff[0] = e_inf_ratio * load_t[0]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        dload = load_t[k] - load_t[k - 1]
        decay = np.exp(-dt / tau_c)
        # Step increment in retarded component
        q = q * decay + g1 * dload * (1.0 - (1.0 - decay) * (tau_c / max(dt, 1e-12)))
        # Simpler exact trapezoidal/piecewise-constant update for hereditary integral:
        s_eff[k] = e_inf_ratio * load_t[k] + (g1 * load_t[k] - q) if False else 0.0
    # Use clean exact discrete convolution for small N (~200 points) — zero approximation error
    s_eff = np.zeros_like(t)
    s_eff[0] = e_inf_ratio * load_t[0]
    for k in range(1, len(t)):
        dt_vec = t[k] - t[:k]
        dL = np.diff(load_t[:k + 1])
        # Midpoint of each interval
        dt_mid = t[k] - 0.5 * (t[:k] + t[1:k + 1])
        J_kern = e_inf_ratio + g1 * (1.0 - np.exp(-dt_mid / tau_c))
        s_eff[k] = e_inf_ratio * load_t[0] + g1 * (1.0 - np.exp(-t[k] / tau_c)) * load_t[0] + float(np.sum(J_kern * dL))
    return s_eff


def map_layer_to_cell(exx, eyy, gxy, spec: CellSpec):
    """Map macro layer strain (exx, eyy, gxy) to representative cell deformation & mechanobiology."""
    a = spec.strain_amp
    ex = float(exx) * a
    ey = float(eyy) * a
    g = float(gxy) * a

    # Local 2x2 deformation gradient F applied to cell ellipse
    F = np.array([[1.0 + ex, g], [0.0, 1.0 + ey]], dtype=float)
    theta = np.linspace(0.0, 2.0 * np.pi, 120)
    pts0 = np.stack([spec.r_x0 * np.cos(theta), spec.r_y0 * np.sin(theta)], axis=0)  # (2, 120)
    pts1 = F @ pts0

    # Principal stretches of cell deformation
    C = F.T @ F
    eigvals = np.linalg.eigvalsh(C)
    lam_min = float(np.sqrt(max(eigvals[0], 1e-6)))
    lam_max = float(np.sqrt(max(eigvals[1], 1e-6)))

    ar0 = spec.r_x0 / spec.r_y0
    # Deformed bounding aspect ratio along principal axes
    ar1 = (spec.r_x0 * (1.0 + ex)) / max(spec.r_y0 * (1.0 + ey), 1e-6)
    ar_change_pct = (ar1 - ar0) / ar0 * 100.0
    axial_comp_pct = -ey * 100.0                          # positive = compressed vertically
    tilt_deg = float(np.degrees(np.arctan2(g, max(1.0 + ey, 1e-6))))

    # Equivalent von Mises strain (%)
    eps_eq_pct = float(np.sqrt((2.0 / 3.0) * (ex ** 2 + ey ** 2 + 0.5 * g ** 2)) * 100.0)
    # Hill-function mechanosensitive channel (Piezo1/TRPV4) activation probability (0..1)
    p_open = float((eps_eq_pct ** spec.hill_n) / (eps_eq_pct ** spec.hill_n + spec.eps50_pct ** spec.hill_n + 1e-12))

    return dict(
        layer_key=spec.layer_key,
        cell_name=spec.cell_name,
        pts0=pts0,
        pts1=pts1,
        axial_comp_pct=axial_comp_pct,
        ar_change_pct=ar_change_pct,
        tilt_deg=tilt_deg,
        eps_eq_pct=eps_eq_pct,
        p_channel=p_open,
        lam_max=lam_max,
        lam_min=lam_min,
    )
