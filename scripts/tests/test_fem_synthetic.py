"""Sanity checks for the layered FEM on a synthetic flat patch (tiny compute, login-node safe)."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from digeye.biomech.fem2d import Elasticity2D, lame  # noqa: E402
from digeye.biomech.materials import load_table, material_vectors  # noqa: E402
from digeye.biomech.mesh import LayeredMesh  # noqa: E402
from digeye.biomech.scenarios import run_case, scleral_membrane_strain, summarise  # noqa: E402
from digeye.schema import DUKE8  # noqa: E402

P = DUKE8
W, H = 768, 496
thick_px = np.array([10, 15, 13, 16, 6, 4, 2], float)     # 7 layers, 66 px ~ 255 um
top = 200.0
yb = (top + np.concatenate([[0], np.cumsum(thick_px)]))[:, None].repeat(W, 1)
yy = np.arange(H)[:, None]
lab0 = (yb[:, None, :] + 0.5 <= yy[None, :, :]).sum(axis=0).astype(np.uint8)
cx, cy, rx, ry = W // 2, int(top + 38), 40, 4
X, Y = np.meshgrid(np.arange(W), np.arange(H))
cyst = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1
lab = lab0.copy()
lab[cyst] = P.fluid_id

tab = load_table(ROOT / "configs" / "materials.yaml")
g = tab["globe"]


def es(iop, Es=None):
    return scleral_membrane_strain(iop, Es or tab["tissues"]["SCLERA"]["E"], g["sclera_nu"],
                                   g["radius_mm"], g["scleral_thickness_mm"])


mesh0 = LayeredMesh(yb, P, lab0)
fem0 = Elasticity2D(mesh0.nodes, mesh0.elems)
E0, nu0 = material_vectors(tab, mesh0.elem_layer, P)
sol = run_case(mesh0, fem0, E0, nu0, iop_mmhg=15.0, far_strain=es(15.0))
s = summarise(mesh0, fem0, E0, nu0, sol)
print(f"FLAT, no cyst, 15 mmHg, eps_s={es(15.0)*100:.4f}%:")
ok = True
for i, k in enumerate(P.layers):
    lam, mu = lame(tab["layers"][k]["E"], tab["layers"][k]["nu"])
    eyy = (-15.0 * 0.13332236842105263 - lam * es(15.0)) / (lam + 2 * mu) * 100
    fem_v = s[f"thick_{k}_pct"]
    ok &= abs(fem_v - eyy) < 0.02
    print(f"  {k:8s} thick FEM {fem_v:+.3f}%  analytic {eyy:+.3f}%   exx {s[f'exx_{k}_pct']:+.4f}%  syy {s[f'syy_{k}_Pa']:+.1f} Pa")
print(f"  retina {s['thick_retina_pct']:+.3f}% ({s['thick_retina_um']:.0f} um)  choroid {s['thick_choroid_pct']:+.3f}%  "
      f"sclera {s['thick_sclera_pct']:+.3f}%  ILM v {s['ilm_v_um']:+.2f} um | analytic-vs-FEM {'OK' if ok else 'MISMATCH'}")

mesh = LayeredMesh(yb, P, lab)
fem = Elasticity2D(mesh.nodes, mesh.elems)
E, nu = material_vectors(tab, mesh.elem_layer, P)
print(f"mesh: {mesh.R} rows x {mesh.nx} cols, {mesh.M} elems, {fem.N} nodes, fluid elems {mesh.elem_is_fluid.sum()}")
for iop in (15.0, 30.0, 45.0):
    t0 = time.time()
    sol = run_case(mesh, fem, E, nu, iop_mmhg=iop, far_strain=es(iop))
    dt = time.time() - t0
    s = summarise(mesh, fem, E, nu, sol)
    print(f"IOP {iop:.0f} mmHg: solve {dt:.2f}s | retina thick {s['thick_retina_pct']:+.3f}% | "
          f"syy RNFL {s['syy_RNFL_Pa']:+.1f} Pa | exx RNFL {s['exx_RNFL_pct']:+.4f}% | ILM v {s['ilm_v_um']:+.3f} um | "
          f"cyst wall tau {s['cyst_wall_taumax_Pa']:.1f} Pa peak {s['cyst_wall_taumax_peak_Pa']:.1f} | cyst area {s['cyst_area_pct']:+.3f}% | cyst p {s['cyst_pressure_Pa']:.0f} Pa")

sol_m = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=0.05)
s = summarise(mesh, fem, E, nu, sol_m)
print(f"5% stretch: retina thick {s['thick_retina_pct']:+.3f}% | inner exx {s['exx_inner_pct']:+.3f}% outer {s['exx_outer_pct']:+.3f}% | "
      f"cyst area {s['cyst_area_pct']:+.3f}% | cyst wall tau peak {s['cyst_wall_taumax_peak_Pa']:.1f} Pa")

erm = dict(x_mm=mesh.x_center, half_mm=1.0, EA=100.0, alpha=0.05)
sol_t = run_case(mesh, fem, E, nu, iop_mmhg=15.0, far_strain=es(15.0), erm=erm)
s = summarise(mesh, fem, E, nu, sol_t)
u = sol_t["u"].reshape(-1, 2)
xt = mesh.nodes[mesh.top_nodes, 0]
ut = u[mesh.top_nodes, 0] * 1000
jl = np.argmin(np.abs(xt - (mesh.x_center - 0.5)))
jr = np.argmin(np.abs(xt - (mesh.x_center + 0.5)))
pk = max(v for k, v in s.items() if k.startswith("if") and k.endswith("_tau_peak_Pa"))
print(f"ERM traction: top u_x at x_c-0.5mm {ut[jl]:+.3f} um, at x_c+0.5mm {ut[jr]:+.3f} um "
      f"(toward centre expected) | inner exx {s['exx_inner_pct']:+.3f}% outer {s['exx_outer_pct']:+.3f}% | max interface shear {pk:.1f} Pa")
print("done")
