/* node selftest.js [case-id]  -- checks the JS linear combination + scalar evaluation against the
 * Python reference values stored in each data file (computed with biomech.scenarios.summarise /
 * biomech.onh.summarise_onh). */
const fs = require('fs'), path = require('path');
const DE = require('./core.js');
const id = process.argv[2] || 'duke_subject_01';
global.window = {};
eval(fs.readFileSync(path.join(__dirname, 'data', id + '.js'), 'utf8'));
const hdr = window.DE_DATA[id], c = DE.decode(hdr), st = DE.newState(c);
let worst = 0, n = 0;
const cmp = (name, js, py) => {
  const rel = Math.abs(js - py) / Math.max(Math.abs(py), 1e-9);
  worst = Math.max(worst, rel); n++;
  if (rel > 2e-2 && Math.abs(js - py) > 1e-6) console.log(`  MISMATCH ${name}: js ${js.toPrecision(5)} vs py ${py.toPrecision(5)} (rel ${rel.toExponential(1)})`);
};
if (c.kind === 'onh') {
  const loads = { iop15_csf10: [15, 10], iop30_csf10: [30, 10], iop45_csf10: [45, 10], iop15_csf0: [15, 0], iop15_csf20: [15, 20], iop60_csf10: [60, 10] };
  for (const [name, [p, csf]] of Object.entries(loads)) {
    DE.combine(c, p, csf, 0, st);
    const sc = DE.scalars(c, st), ref = hdr.reference[name];
    for (const [js, py] of [['lcPostDispUm', 'lc_post_disp_um'], ['canalExpUm', 'canal_expansion_um'], ['lcEps1MeanPct', 'lc_eps1_mean_pct'],
      ['lcEps1PeakPct', 'lc_eps1_peak_pct'], ['lcShearMeanPa', 'lc_shear_mean_Pa'], ['lcShearPeakPa', 'lc_shear_peak_Pa'],
      ['insShearPa', 'lc_insertion_shear_Pa'], ['pntEps1PeakPct', 'pnt_eps1_peak_pct']]) cmp(`${name}.${js}`, sc[js], ref[py]);
    console.log(`${id} ${name.padEnd(12)} TLP ${sc.tlp.toFixed(0)} mmHg, LC post. displacement ${sc.lcPostDispUm.toFixed(1)} um (py ${ref.lc_post_disp_um.toFixed(1)}), ` +
      `canal expansion ${sc.canalExpUm.toFixed(1)} um, LC eps1 ${sc.lcEps1MeanPct.toFixed(2)} / ${sc.lcEps1PeakPct.toFixed(2)} %, LC shear ${sc.lcShearPeakPa.toFixed(0)} Pa, insertion ${sc.insShearPa.toFixed(0)} Pa`);
  }
} else {
  const loads = { iop15: [15, 0, 0], iop45: [45, 0, 0], stretch10: [15, 0.10, 0], erm10: [15, 0, 0.10] };
  for (const [name, [p, s, a]] of Object.entries(loads)) {
    DE.combine(c, p, s, a, st);
    const sc = DE.scalars(c, st), ref = hdr.reference[name];
    cmp(name + '.retina', sc.retinaPct, ref.thick_retina_pct);
    hdr.layers.forEach((k, i) => cmp(`${name}.thick_${k}`, sc.layerPct[i], ref[`thick_${k}_pct`]));
    cmp(name + '.choroid', sc.choroidPct, ref.thick_choroid_pct);
    cmp(name + '.sclera', sc.scleraPct, ref.thick_sclera_pct);
    hdr.boundaries.forEach((b, i) => cmp(`${name}.if${i}_peak`, sc.ifacePeak[i], ref[`if${i}_tau_peak_Pa`]));
    cmp(name + '.if_mean', sc.ifaceMean.reduce((x, y) => x + y, 0), hdr.boundaries.reduce((x, _, i) => x + ref[`if${i}_tau_Pa`], 0));
    cmp(name + '.cyst_peak', sc.cystPeakPa, ref.cyst_wall_taumax_peak_Pa);
    cmp(name + '.cyst_mean', sc.cystMeanPa, ref.cyst_wall_taumax_Pa);
    cmp(name + '.ilm_v', sc.ilmV_um, ref.ilm_v_um);
    console.log(`${id} ${name.padEnd(9)} retina ${sc.retinaPct.toFixed(2)} % (py ${ref.thick_retina_pct.toFixed(2)}), ILM v ${sc.ilmV_um.toFixed(1)} um, ` +
      `cyst wall ${sc.cystPeakPa.toFixed(0)} Pa (py ${ref.cyst_wall_taumax_peak_Pa.toFixed(0)}), max |tau| iface ${sc.ifaceMaxB} ${sc.ifaceMaxPeak.toFixed(0)} Pa, gmax ${sc.gmaxPct.toFixed(2)} %`);
  }
}
console.log(`${n} values compared, worst relative deviation ${(100 * worst).toFixed(3)} %`);
