"""Sanity checks for the 3-D hex FEM on a synthetic flat layered block (small, login-node safe)."""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from digeye.biomech.fem2d import lame  # noqa: E402
from digeye.biomech.fem3d import Elasticity3D, apply_dirichlet, pressure_load_3d, solve_amg  # noqa: E402
from digeye.biomech.materials import load_table, material_vectors  # noqa: E402
from digeye.biomech.mesh3d import LayeredVolume  # noqa: E402
from digeye.schema import PROTOCOLS  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("b3", ROOT / "scripts" / "07_biomech_3d.py")
b3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b3)

P = PROTOCOLS["duke8"]
S, W = 9, 40
thick = np.array([6, 9, 8, 10, 4, 3, 2], float)
yb = (100.0 + np.concatenate([[0], np.cumsum(thick)]))[None, :, None].repeat(S, 0).repeat(W, 2)
vol = LayeredVolume(yb, P, None, j0=0, j1=W - 1, x_step=1, k0=0, k1=S - 1, k_step=1, n_choroid=2, n_sclera=2)
t0 = time.time()
fem = Elasticity3D(vol.nodes, vol.elems)
print(f"mesh {vol.R}x{vol.nz}x{vol.nx}: {vol.M} elems, {fem.N} nodes, {fem.ndof} DOFs, build {time.time() - t0:.1f}s")
tab = load_table()
E, nu = material_vectors(tab, vol.elem_layer, P)
p = 15.0 * b3.MMHG_TO_KPA
es = b3.far_strain(15.0, tab)
sol = b3.run_case_3d(vol, fem, E, nu, iop_mmhg=15.0, far_strain=es, tol=1e-8, verbose=True)
ok = True
for i, k in enumerate(P.layers):
    lam, mu = lame(tab["layers"][k]["E"], tab["layers"][k]["nu"])
    eyy = (-p - 2 * lam * es) / (lam + 2 * mu) * 100                  # biaxial confined compression
    fem_v = b3.summarise_3d(vol, fem, E, nu, sol)[f"thick_{k}_pct"]
    ok &= abs(fem_v - eyy) < 0.03
    print(f"  {k:8s} FEM {fem_v:+.3f}%  analytic {eyy:+.3f}%")
print("uniform stress check: syy mean in GCC = %.1f Pa (expect %.1f)" % (
    sol["sig"][vol.elem_layer == 1, 1].mean() * 1e3, -p * 1e3))
print("analytic-vs-FEM", "OK" if ok else "MISMATCH")
# traction: circular contracting membrane -> ILM centre nodes should move toward the disc centre
erm = dict(half_mm=0.3, EA=100.0, alpha=0.05)
sol_t = b3.run_case_3d(vol, fem, E, nu, iop_mmhg=15.0, far_strain=es, erm=erm, tol=1e-8, verbose=True)
u = sol_t["u"].reshape(-1, 3)
nd = fem.nodes
tn = vol.top_nodes
r = np.sqrt((nd[tn, 0] - vol.x_center) ** 2 + (nd[tn, 2] - vol.z_center) ** 2)
inside = tn[r < 0.2]
ux = u[inside, 0] * 1000
# projected radial displacement should be negative (toward the centre)
rad = (u[inside, 0] * (nd[inside, 0] - vol.x_center) + u[inside, 2] * (nd[inside, 2] - vol.z_center)) / np.maximum(r[r < 0.2], 1e-9)
print(f"ERM: mean radial displacement of ILM nodes inside the disc: {rad.mean() * 1000:+.3f} um (negative = toward centre)")
sm = b3.summarise_3d(vol, fem, E, nu, sol_t)
print("inner vs outer strain (%):", round(sm["exx_inner_pct"], 3), round(sm["exx_outer_pct"], 3))
print("done")
