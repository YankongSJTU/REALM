/* Numerical core of the digital-eye web viewer (works in the browser and in node).
 *
 * The 2-D retinal model is linear plane-strain elasticity, so the response to any mix of
 * IOP p (mmHg), axial stretch s (fraction) and ERM contraction a (fraction) is an exact linear
 * combination of the unit responses precomputed by scripts/20_webviewer_data.py:
 *     u = p*P + 100 s*S + 100 a*E            (S, E per 1 %; the ERM bars change the stiffness matrix,
 *                                            so P_e / S_e are used whenever a > 0)
 * All fields are float32 (mm, kPa).  Node index n = r*npr + c, element index e = row*nx + col.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.DE = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function decodeBlob(hdr) {
    var bin = atob(hdr.blob), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf), i;
    for (i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    var f32 = new Float32Array(buf), arr = {};
    for (var name in hdr.layout) arr[name] = f32.subarray(hdr.layout[name][0], hdr.layout[name][0] + hdr.layout[name][1]);
    return arr;
  }

  function decodeOnh(hdr) {
    var arr = decodeBlob(hdr), M = hdr.M, i;
    var region = new Int16Array(M), elems = new Int32Array(4 * M);
    for (i = 0; i < M; i++) region[i] = arr.region[i];
    for (i = 0; i < 4 * M; i++) elems[i] = arr.elems[i];
    var line = function (a) { var out = new Int32Array(a.length); for (var j = 0; j < a.length; j++) out[j] = a[j]; return out; };
    return { hdr: hdr, kind: 'onh', arr: arr, N: hdr.N, M: M, elems: elems, layer: region, rCen: arr.r_cen,
             regionIds: hdr.regions.reduce(function (o, n, k) { o[n] = k; return o; }, {}),
             lines: { surfTop: line(arr.surf_top), postLc: line(arr.post_lc), piaOuter: line(arr.pia_outer), outer: line(arr.outer),
                      lcTop: line(arr.lc_top), canalWall: line(arr.canal_wall) },
             key: hdr.key_nodes, rCanal: hdr.r_canal, rOuter: hdr.r_outer };
  }

  function decode(hdr) {
    if (hdr.kind === 'onh') return decodeOnh(hdr);
    var arr = decodeBlob(hdr), i;
    var nx = hdr.nx, npr = hdr.npr, R = hdr.R, M = hdr.M, r, c, name;
    var layer = new Int16Array(M), fluid = new Uint8Array(M), wall = new Uint8Array(M), colIn = new Uint8Array(M);
    for (i = 0; i < M; i++) { layer[i] = arr.elem_layer[i]; fluid[i] = arr.is_fluid[i] > 0.5 ? 1 : 0; wall[i] = arr.cyst_wall[i] > 0.5 ? 1 : 0; }
    var winNode = new Uint8Array(npr), ecols = [], cols = arr.win_cols;
    for (i = 0; i < cols.length; i++) winNode[cols[i]] = 1;
    for (c = 0; c < nx; c++) if (winNode[c] && winNode[c + 1]) ecols.push(c);
    var winCols = Int32Array.from(ecols), inWin = new Uint8Array(M);
    for (r = 0; r < R; r++) for (i = 0; i < winCols.length; i++) inWin[r * nx + winCols[i]] = 1;
    var jc = 0, best = Infinity;
    for (c = 0; c < npr; c++) { var d = Math.abs(arr.X[c] - hdr.x_center_mm); if (d < best) { best = d; jc = c; } }
    // element rows touching each boundary (above / below) for the interlaminar shear
    var ifaceRows = hdr.boundary_row.map(function (rb) { return [rb - 1, rb]; });
    return { hdr: hdr, arr: arr, nx: nx, npr: npr, R: R, N: hdr.N, M: M, layer: layer, fluid: fluid, wall: wall,
             inWin: inWin, winCols: winCols, winNode: winNode, jc: jc, ifaceRows: ifaceRows,
             nLayers: hdr.n_layers, choroidRows: [hdr.boundary_row[hdr.n_layers], hdr.boundary_row[hdr.n_layers] + 5],
             scleraRows: [hdr.boundary_row[hdr.n_layers] + 5, R] };
  }

  function newState(c) {
    var n = c.kind === 'onh' ? 4 : 3;                 // components: retina sxx, syy, sxy | ONH srr, szz, stt, srz
    return { u: new Float32Array(2 * c.N), sig: new Float32Array(n * c.M), eps: new Float32Array(n * c.M), p: NaN, s: NaN, a: NaN };
  }

  function combine(c, p, s, a, out) {
    if (c.kind === 'onh') {                            // s = CSFP in mmHg
      var ui = c.arr.u_iop, uc = c.arr.u_csf, si = c.arr.sig_iop, sc = c.arr.sig_csf, ei = c.arr.eps_iop, ec = c.arr.eps_csf, j;
      for (j = 0; j < out.u.length; j++) out.u[j] = p * ui[j] + s * uc[j];
      for (j = 0; j < out.sig.length; j++) out.sig[j] = p * si[j] + s * sc[j];
      for (j = 0; j < out.eps.length; j++) out.eps[j] = p * ei[j] + s * ec[j];
      out.p = p; out.s = s; out.a = 0; return out;
    }
    var arr = c.arr, erm = a > 0, P = arr['u_' + (erm ? 'Pe' : 'P')], S = arr['u_' + (erm ? 'Se' : 'S')],
        E = erm ? arr.u_E : null, sf = 100 * s, af = 100 * a, i, n;
    for (i = 0; i < out.u.length; i++) out.u[i] = p * P[i] + sf * S[i] + (erm ? af * E[i] : 0);
    var Ps = arr['sig_' + (erm ? 'Pe' : 'P')], Ss = arr['sig_' + (erm ? 'Se' : 'S')], Es = erm ? arr.sig_E : null;
    for (i = 0; i < out.sig.length; i++) out.sig[i] = p * Ps[i] + sf * Ss[i] + (erm ? af * Es[i] : 0);
    var Pe = arr['eps_' + (erm ? 'Pe' : 'P')], Se = arr['eps_' + (erm ? 'Se' : 'S')], Ee = erm ? arr.eps_E : null;
    for (i = 0; i < out.eps.length; i++) out.eps[i] = p * Pe[i] + sf * Se[i] + (erm ? af * Ee[i] : 0);
    out.p = p; out.s = s; out.a = a;
    return out;
  }

  // per-column thickness change of the node-row span [r0, r1) over the analysis window, in %
  function thicknessPct(c, st, r0, r1) {
    var npr = c.npr, Y0 = c.arr.Y0, u = st.u, acc = 0, n = 0, k, cc;
    for (k = 0; k < c.winCols.length; k++) {
      cc = c.winCols[k];
      var t0 = Y0[r1 * npr + cc] - Y0[r0 * npr + cc];
      if (t0 < c.hdr.min_thick_mm) continue;
      var t1 = t0 + u[2 * (r1 * npr + cc) + 1] - u[2 * (r0 * npr + cc) + 1];
      acc += (t1 - t0) / t0; n++;
    }
    return n ? 100 * acc / n : NaN;
  }

  // peak / mean |tau_xy| (Pa) in the element rows touching boundary b, inside the window
  function interfaceShear(c, st, b) {
    var rows = c.ifaceRows[b], sxy = st.sig, M = c.M, peak = 0, acc = 0, n = 0, r, k, e;
    for (var q = 0; q < 2; q++) {
      r = rows[q]; if (r < 0 || r >= c.R) continue;
      for (k = 0; k < c.winCols.length; k++) {
        e = r * c.nx + c.winCols[k];
        var v = Math.abs(sxy[2 * M + e]) * 1e3; acc += v; n++; if (v > peak) peak = v;
      }
    }
    return { peak: peak, mean: n ? acc / n : 0 };
  }

  function tmaxAt(c, sig, e) { var M = c.M, a = (sig[e] - sig[M + e]) / 2, b = sig[2 * M + e]; return Math.sqrt(a * a + b * b); }

  // ONH: principal strain eps1 = max(mean in-plane + radius, hoop), max shear stress, per element
  function onhInvariants(c, st, e) {
    var M = c.M, sig = st.sig, eps = st.eps;
    var eAvg = 0.5 * (eps[e] + eps[M + e]), eRad = Math.sqrt(Math.pow(0.5 * (eps[e] - eps[M + e]), 2) + Math.pow(0.5 * eps[3 * M + e], 2));
    return { eps1: Math.max(eAvg + eRad, eps[2 * M + e]), tmax: Math.sqrt(Math.pow(0.5 * (sig[e] - sig[M + e]), 2) + sig[3 * M + e] * sig[3 * M + e]),
             vm: Math.sqrt(Math.max(0, 0.5 * (Math.pow(sig[e] - sig[M + e], 2) + Math.pow(sig[M + e] - sig[2 * M + e], 2) + Math.pow(sig[2 * M + e] - sig[e], 2)) + 3 * sig[3 * M + e] * sig[3 * M + e])),
             ezz: eps[M + e], szz: sig[M + e] };
  }

  function scalarsOnh(c, st) {
    var ids = c.regionIds, out = { lcEps1: [], lcTmax: [], insTmax: 0, pntEps1Peak: -Infinity }, e;
    for (e = 0; e < c.M; e++) {
      var r = c.layer[e];
      if (r === ids.LC) {
        var inv = onhInvariants(c, st, e); out.lcEps1.push(inv.eps1); out.lcTmax.push(inv.tmax);
        if (c.rCen[e] >= 0.8 * c.rCanal) out.insTmax = Math.max(out.insTmax, inv.tmax);
      } else if (r === ids.PNT) out.pntEps1Peak = Math.max(out.pntEps1Peak, onhInvariants(c, st, e).eps1);
    }
    var mean = function (v) { var s = 0; for (var i = 0; i < v.length; i++) s += v[i]; return v.length ? s / v.length : NaN; };
    out.lcEps1MeanPct = 100 * mean(out.lcEps1); out.lcEps1PeakPct = 100 * Math.max.apply(null, out.lcEps1);
    out.lcShearMeanPa = 1e3 * mean(out.lcTmax); out.lcShearPeakPa = 1e3 * Math.max.apply(null, out.lcTmax);
    out.insShearPa = 1e3 * out.insTmax; out.pntEps1PeakPct = 100 * out.pntEps1Peak;
    var k = c.key;
    out.lcPostDispUm = 1e3 * (st.u[2 * k.lc_center_ant + 1] - st.u[2 * k.canal_edge + 1]);
    out.canalExpUm = 1e3 * st.u[2 * k.canal_edge];
    out.tlp = st.p - st.s;
    return out;
  }

  function scalars(c, st) {
    if (c.kind === 'onh') return scalarsOnh(c, st);
    var br = c.hdr.boundary_row, nl = c.nLayers, out = { layerPct: [], ifacePeak: [], ifaceMean: [] }, i;
    for (i = 0; i < nl; i++) out.layerPct.push(thicknessPct(c, st, br[i], br[i + 1]));
    out.retinaPct = thicknessPct(c, st, br[0], br[nl]);
    out.choroidPct = thicknessPct(c, st, c.choroidRows[0], c.choroidRows[1]);
    out.scleraPct = thicknessPct(c, st, c.scleraRows[0], c.scleraRows[1]);
    var maxPeak = -1, maxB = -1;
    for (i = 0; i < br.length; i++) {
      var sh = interfaceShear(c, st, i); out.ifacePeak.push(sh.peak); out.ifaceMean.push(sh.mean);
      if (sh.peak > maxPeak) { maxPeak = sh.peak; maxB = i; }
    }
    out.ifaceMaxPeak = maxPeak; out.ifaceMaxB = maxB;
    var wp = 0, wa = 0, wn = 0, gp = 0, M = c.M, sig = st.sig, eps = st.eps;
    for (var e = 0; e < M; e++) {
      if (c.wall[e]) { var t = tmaxAt(c, sig, e) * 1e3; wp = Math.max(wp, t); wa += t; wn++; }   // all cyst-wall elements, as summarise()
      if (c.inWin[e] && c.layer[e] < nl && !c.fluid[e]) {
        var g = Math.sqrt(Math.pow(eps[e] - eps[M + e], 2) + eps[2 * M + e] * eps[2 * M + e]);
        if (g > gp) gp = g;
      }
    }
    out.cystPeakPa = wp; out.cystMeanPa = wn ? wa / wn : 0; out.cystWallElems = wn;
    out.gmaxPct = 100 * gp;
    var jn = c.jc;                                   // node column nearest the window centre, ILM row 0
    out.ilmV_um = 1e3 * st.u[2 * jn + 1]; out.ilmU_um = 1e3 * st.u[2 * jn];
    out.ilmVbottom_um = 1e3 * st.u[2 * (c.R * c.npr + jn) + 1];
    return out;
  }

  // ---- colours ---------------------------------------------------------------------------
  var LAYER_COLORS = { RNFL: '#9ad0f5', GCC: '#6fcbe0', INL: '#7ed37e', OPL: '#f0e35a', ONL_ISM: '#f0a35a', ISE: '#e8604c',
    OS_RPE: '#a63a2e', ONL: '#f0a35a', IS: '#f28c5a', OS: '#e8604c', RPE: '#a63a2e', FLUID: '#3b6fd6', CHOROID: '#8a4b6b', SCLERA: '#6a6a7e',
    PNT: '#6fcbe0', LC: '#e8c547', PPS: '#8d9db0', ON: '#c58bd6', PIA: '#5a5a6e' };

  function turbo(t) {
    t = Math.min(1, Math.max(0, t));
    var r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
    var g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
    var b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-85.98825387 + t * 22.79343832))));
    return [Math.min(1, Math.max(0, r)), Math.min(1, Math.max(0, g)), Math.min(1, Math.max(0, b))];
  }
  // blue (t=-1) - near white (0) - red (+1)
  function diverging(t) {
    t = Math.min(1, Math.max(-1, t));
    var a = Math.abs(t), end = t < 0 ? [0.12, 0.35, 0.85] : [0.85, 0.15, 0.12], mid = [0.95, 0.95, 0.95];
    return [0, 1, 2].map(function (i) { return mid[i] * (1 - a) + end[i] * a; });
  }

  return { decode: decode, newState: newState, combine: combine, scalars: scalars, tmaxAt: tmaxAt, onhInvariants: onhInvariants,
           LAYER_COLORS: LAYER_COLORS, turbo: turbo, diverging: diverging };
});
