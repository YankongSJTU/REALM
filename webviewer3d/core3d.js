// Data layer of the 3-D viewer: blob decoding, linear superposition, readouts.
// Conventions (identical to scripts/21_webviewer_3d_data.py):
//   node (r, k, j)   -> index (r*ns + k)*nc + j, displacement components at 3*index + {0,1,2} = (x, y-down, z), mm
//   cell  (rg, k, j) -> index (rg*(ns-1) + k)*(nc-1) + j, element rows between interface rg and rg+1
window.DE3 = (function () {
  const LAYER_COLORS = { RNFL: '#9ad0f5', GCC: '#6fcbe0', INL: '#7ed37e', OPL: '#f0e35a', ONL_ISM: '#f0a35a', ISE: '#e8604c',
    OS_RPE: '#a63a2e', CHOROID: '#8a4b6b', SCLERA: '#6a6a7e', FLUID: '#e9eef5' };
  const REGION_KEYS = ['RNFL', 'GCC', 'INL', 'OPL', 'ONL_ISM', 'ISE', 'OS_RPE', 'CHOROID', 'SCLERA'];

  function turbo(t) {
    t = Math.min(1, Math.max(0, t));
    const r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239394 + t * 59.28637943))));
    const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18533333 + t * (4.27729857 + t * 2.82956604))));
    const b = 0.10667330 + t * (12.64194608 + t * (-60.58208436 + t * (110.36276771 + t * (-85.98825387 + t * 22.79343832))));
    return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
  }
  function diverging(t) {
    t = Math.min(1, Math.max(-1, t));
    const a = Math.abs(t), end = t < 0 ? [0.12, 0.35, 0.85] : [0.85, 0.15, 0.12], mid = [0.95, 0.95, 0.95];
    return [0, 1, 2].map(i => mid[i] * (1 - a) + end[i] * a);
  }
  function hex(h) { return [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255]; }

  const WIN = 1.2;                                               // analysis window half-width (mm), = summarise_3d
  function decode(hdr) {
    const bin = atob(hdr.blob), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const f32 = new Float32Array(u8.buffer);
    const arr = name => { const o = hdr.layout[name]; return f32.subarray(o[0], o[0] + o[1]); };
    const ns = hdr.ns, nc = hdr.nc, nk = ns - 1, nj = nc - 1, nR = hdr.n_regions;
    const c = { hdr, X: arr('X'), Z: arr('Z'), Y0: arr('Y0'), ns, nc, nk, nj, nr: hdr.nrows, nR, nRet: hdr.n_retinal,
      uP: arr('u_P'), uS: arr('u_S'), uE: arr('u_E'), fluid: arr('fluid'), f: {}, keys: REGION_KEYS.slice(0, nR),
      colors: REGION_KEYS.slice(0, nR).map(k => hex(LAYER_COLORS[k])) };
    ['P', 'S', 'E'].forEach(k => hdr.fields.forEach(fl => { c.f[k + '_' + fl] = arr('f_' + k + '_' + fl); }));
    // cell centres, undeformed thickness per region/cell, analysis window (centre +-1.5 mm)
    c.xc = new Float32Array(nj); c.zc = new Float32Array(nk);
    for (let j = 0; j < nj; j++) c.xc[j] = 0.5 * (c.X[j] + c.X[j + 1]);
    for (let k = 0; k < nk; k++) c.zc[k] = 0.5 * (c.Z[k] + c.Z[k + 1]);
    c.T0 = new Float32Array(nR * nk * nj);
    for (let rg = 0; rg < nR; rg++) for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++) {
      const a = rg * ns * nc, b = (rg + 1) * ns * nc, q = k * nc + j;
      c.T0[(rg * nk + k) * nj + j] = 0.25 * ((c.Y0[b + q] - c.Y0[a + q]) + (c.Y0[b + q + 1] - c.Y0[a + q + 1]) +
        (c.Y0[b + q + nc] - c.Y0[a + q + nc]) + (c.Y0[b + q + nc + 1] - c.Y0[a + q + nc + 1]));
    }
    c.win = new Uint8Array(nk * nj);
    for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++)
      c.win[k * nj + j] = (Math.abs(c.xc[j] - hdr.x_center_mm) <= WIN && Math.abs(c.zc[k] - hdr.z_center_mm) <= WIN) ? 1 : 0;   // +-1.2 mm, as summarise_3d
    let jm = 0; for (let j = 0; j < nj; j++) if (Math.abs(c.xc[j] - hdr.x_center_mm) < Math.abs(c.xc[jm] - hdr.x_center_mm)) jm = j;
    c.jCenter = jm;
    c.fluidList = [];
    if (hdr.n_fluid_cells > 0) for (let rg = 0; rg < c.nRet; rg++) for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++)
      if (c.fluid[(rg * nk + k) * nj + j] > 0.5) c.fluidList.push([rg, k, j]);
    return c;
  }

  // linear combination of the unit responses (p mmHg, s and a in %)
  function combine(c, p, s, a, out) {
    out = out || { u: new Float32Array(c.nr * c.ns * c.nc * 3), f: {} };
    const u = out.u, n = u.length;
    for (let i = 0; i < n; i++) u[i] = p * c.uP[i] + s * c.uS[i] + a * c.uE[i];
    for (const name of c.hdr.fields) {
      const fP = c.f['P_' + name], fS = c.f['S_' + name], fE = c.f['E_' + name];
      let o = out.f[name]; if (!o || o.length !== fP.length) o = out.f[name] = new Float32Array(fP.length);
      for (let i = 0; i < fP.length; i++) o[i] = p * fP[i] + s * fS[i] + a * fE[i];
    }
    out.p = p; out.s = s; out.a = a;
    return out;
  }

  // readouts in the central window (the quantities of the report / 2-D viewer)
  function readouts(c, st) {
    const u = st.u, ns = c.ns, nc = c.nc, nk = c.nk, nj = c.nj, nR = c.nR, f = st.f;
    const uy = (r, k, j) => u[3 * ((r * ns + k) * nc + j) + 1];
    const dT = (rg, k, j) => 0.25 * ((uy(rg + 1, k, j) - uy(rg, k, j)) + (uy(rg + 1, k, j + 1) - uy(rg, k, j + 1)) +
      (uy(rg + 1, k + 1, j) - uy(rg, k + 1, j)) + (uy(rg + 1, k + 1, j + 1) - uy(rg, k + 1, j + 1)));
    const perReg = [];
    let pctRet = 0, nw = 0, T0ret = 0, dTret = 0;                   // mean over window cells of dT/T0 (as summarise_3d)
    for (let rg = 0; rg < nR; rg++) {
      let acc = 0, n = 0, T0 = 0, dTsum = 0;
      for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++) if (c.win[k * nj + j]) {
        const t0 = c.T0[(rg * nk + k) * nj + j], d = dT(rg, k, j);
        T0 += t0; dTsum += d;
        if (t0 >= 0.005) { acc += d / t0; n++; }                     // collapsed layers (< 5 um) are skipped, as in the report
      }
      perReg.push({ t0: T0 / Math.max(n, 1), dt: dTsum / Math.max(n, 1), pct: n ? 100 * acc / n : 0, n });
    }
    for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++) if (c.win[k * nj + j]) {
      let t0 = 0, d = 0;
      for (let rg = 0; rg < c.nRet; rg++) { t0 += c.T0[(rg * nk + k) * nj + j]; d += dT(rg, k, j); }
      T0ret += t0; dTret += d; if (t0 > 1e-9) { pctRet += d / t0; nw++; }
    }
    const T0r = T0ret / Math.max(nw, 1), dTr = dTret / Math.max(nw, 1);
    const i0 = c.hdr.kc * nc + c.jCenter;
    const ilm = [u[3 * i0], u[3 * i0 + 1], u[3 * i0 + 2]];
    let maxU = 0;
    for (let k = 0; k < ns; k++) for (let j = 0; j < nc; j++) maxU = Math.max(maxU, Math.abs(u[3 * (k * nc + j) + 1]));
    const exag = maxU > 1e-9 ? Math.min(100, Math.max(1, 0.08 / maxU)) : 1;   // ILM motion -> ~80 um on screen
    let tauPk = -1, tauReg = -1, tmaxPk = -1, wallPk = -1;
    const hasFluid = c.fluidList.length > 0;
    for (let rg = 0; rg < c.nRet; rg++) for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++) {
      if (!c.win[k * nj + j]) continue;
      const q = (rg * nk + k) * nj + j, tau = f.tauh[q], tm = f.tmax[q];
      if (tau > tauPk) { tauPk = tau; tauReg = rg; }
      if (tm > tmaxPk) tmaxPk = tm;
      if (hasFluid && c.fluid[q] <= 0.5) {
        const adj = (j > 0 && c.fluid[q - 1] > 0.5) || (j < nj - 1 && c.fluid[q + 1] > 0.5) ||
          (k > 0 && c.fluid[q - nj] > 0.5) || (k < nk - 1 && c.fluid[q + nj] > 0.5) ||
          (rg > 0 && c.fluid[q - nk * nj] > 0.5) || (rg < c.nRet - 1 && c.fluid[q + nk * nj] > 0.5);
        if (adj && tm > wallPk) wallPk = tm;
      }
    }
    return { perReg, retina: { t0: T0r, dt: dTr, pct: nw ? 100 * pctRet / nw : 0 },
      ilm, exag, tauPk, tauReg, tmaxPk, wallPk, choroid: perReg[c.nRet] || null, sclera: perReg[c.nRet + 1] || null };
  }

  return { LAYER_COLORS, REGION_KEYS, turbo, diverging, hex, decode, combine, readouts };
})();
