"""Layer-specific material properties (linear elastic, plane strain).

All numbers are ORDER-OF-MAGNITUDE estimates.  In-vivo, layer-resolved stiffness of the
human retina does not exist in the literature; what exists are whole-retina measurements
(kPa range), scleral/choroidal measurements and a few modelling conventions.  The table is
therefore meant as (a) a starting point and (b) a prior for Monte-Carlo / sensitivity
analysis, NOT as calibrated truth.  See configs/materials.yaml for the notes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

TISSUES = ("CHOROID", "SCLERA", "FLUID")


def load_table(path=None):
    if path is None:
        path = Path(__file__).resolve().parents[3] / "configs" / "materials.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def keys_for(proto):
    return list(proto.layers) + list(TISSUES)


def key_vectors(elem_layer, proto):
    """(keys, index) such that keys[index[m]] is the material key of element m."""
    keys = keys_for(proto)
    lut = {k: i for i, k in enumerate(keys)}
    idx = np.full(len(elem_layer), -1, dtype=np.int64)
    for i, key in enumerate(proto.layers):
        idx[elem_layer == i] = lut[key]
    for code, key in ((proto.choroid_id, "CHOROID"), (proto.sclera_id, "SCLERA"), (proto.fluid_id, "FLUID")):
        idx[elem_layer == code] = lut[key]
    if (idx < 0).any():
        raise ValueError("unknown element material id")
    return keys, idx


def entry(table, key):
    return table["layers"][key] if key in table["layers"] else table["tissues"][key]


def material_vectors(table, elem_layer, proto, overrides=None, scale=None, rng=None, sample=False):
    """Per-element (E [kPa], nu) for the given element layer ids.

    overrides : dict key -> dict(E=.., nu=..)       hard overrides (e.g. a sweep value)
    scale     : dict key -> multiplicative factor on E
    sample    : draw E log-uniformly and nu uniformly from the tabulated ranges (per key)
    """
    keys, idx = key_vectors(elem_layer, proto)
    E = np.zeros(len(keys))
    nu = np.zeros(len(keys))
    for i, k in enumerate(keys):
        e = dict(entry(table, k))
        if sample and rng is not None:
            lo, hi = e["E_range"]
            E[i] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            nlo, nhi = e.get("nu_range", (e["nu"], e["nu"]))
            nu[i] = float(rng.uniform(nlo, nhi))
        else:
            E[i] = float(e["E"])
            nu[i] = float(e["nu"])
        if scale and k in scale:
            E[i] *= float(scale[k])
        if overrides and k in overrides:
            o = overrides[k]
            E[i] = float(o["E"]) if "E" in o else E[i]
            nu[i] = float(o["nu"]) if "nu" in o else nu[i]
    return E[idx], nu[idx]


def sample_materials(table, proto, rng, ordered=False):
    """One material draw -> dict key -> dict(E, nu); E log-uniform, nu uniform over the tabulated ranges.

    ordered=True keeps the nominal stiffness ranking of the retinal layers: the drawn E values are
    rank-assigned to the layers in nominal order (layers with equal nominal E share the geometric mean
    of the values drawn for their ranks), so no draw makes, e.g., OPL stiffer than RNFL."""
    draw = {}
    for k in keys_for(proto):
        e = dict(entry(table, k))
        lo, hi = e["E_range"]
        nlo, nhi = e.get("nu_range", (e["nu"], e["nu"]))
        draw[k] = dict(E=float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), nu=float(rng.uniform(nlo, nhi)))
    if ordered:
        layers = list(proto.layers)
        nominal = np.array([float(entry(table, k)["E"]) for k in layers])
        drawn = np.sort(np.array([draw[k]["E"] for k in layers]))
        pos = 0
        for val in np.unique(nominal):                 # ascending nominal order
            grp = [k for k, v in zip(layers, nominal) if v == val]
            block = drawn[pos:pos + len(grp)]
            pos += len(grp)
            g = float(np.exp(np.mean(np.log(block))))
            for k in grp:
                draw[k]["E"] = g
    return draw


def material_vectors_from(draw, elem_layer, proto):
    """Per-element (E, nu) from a dict key -> dict(E, nu) as returned by sample_materials."""
    keys, idx = key_vectors(elem_layer, proto)
    E = np.array([draw[k]["E"] for k in keys])
    nu = np.array([draw[k]["nu"] for k in keys])
    return E[idx], nu[idx]
