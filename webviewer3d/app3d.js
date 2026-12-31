// 3-D (volumetric) viewer application: three.js scene, interaction, readouts.
// Loaded by index.html after vendor/three.min.js, data/index3d.js and core3d.js.
(function () {
  const $ = id => document.getElementById(id);
  const S = { case: null, c: null, st: null, p: 15, s: 0, a: 10, mode: 'layer', exagAuto: true, exag: 1, yScale: 3,
    opacity: 1.0, clip: true, zF: null, section: true, xClip: false, xF: 1.0, showDeep: false, showFluid: true,
    autoRotate: false, playing: false };
  let renderer, scene, camera, meshes = [], fluidMesh = null, sectionMesh = null, sectionCanvas, sectionTex, planeZ, planeX, axisGrp;
  const cam = { theta: 0.8, phi: 1.2, dist: 16, target: new THREE.Vector3(0, 0, 0) };
  const FLIP = -1;                                   // data y is depth (down); scene y is up

  // ------------------------------------------------------------------ case loading
  function loadCase(id) {
    $('loading').style.display = 'flex';
    const hdr = window.DE3D && window.DE3D[id];
    if (hdr) return finishLoad(hdr);
    const sc = document.createElement('script');
    sc.src = 'data/' + id + '.js';
    sc.onload = () => finishLoad(window.DE3D[id]);
    sc.onerror = () => { $('loading').textContent = '无法读取 data/' + id + '.js'; };
    document.head.appendChild(sc);
  }
  function finishLoad(hdr) {
    S.c = DE3.decode(hdr); S.case = hdr; const c = S.c;
    if (S.zF == null) S.zF = (hdr.kc + 0.5) / hdr.ns;
    $('caseinfo').textContent = `${hdr.group || hdr.subject} · ${hdr.geometry} · 网格 ${hdr.ns} 片 × ${hdr.nc} 列 × ${hdr.nrows} 界面 · ` +
      `${hdr.superposition ? '线性叠加（近似）' : ''}`;
    $('legend').innerHTML = c.keys.map((k, i) => `<span><i class="sw" style="background:${DE3.LAYER_COLORS[k]}"></i>${c.hdr.regions[i]}</span>`).join('');
    buildScene(); fitCamera(); updateAll(true);
    if (S.pendingView) { const v = S.pendingView; S.pendingView = null; setView(v); }
    $('z_v').textContent = 'B-scan ' + hdr.kc + ' / ' + (hdr.ns - 1) + '（中心凹）'; $('x_v').textContent = '关闭';
    $('loading').style.display = 'none';
  }

  // ------------------------------------------------------------------ geometry
  function buildScene() {
    if (renderer) { renderer.dispose(); while (scene.children.length) { const o = scene.children.pop(); o.geometry && o.geometry.dispose(); o.material && o.material.dispose(); } }
    const c = S.c;
    if (!renderer) {
      renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.localClippingEnabled = true;
      $('cv3d').appendChild(renderer.domElement);
      scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0e13);
      camera = new THREE.PerspectiveCamera(28, 1, 0.05, 500);
      scene.add(new THREE.HemisphereLight(0xffffff, 0x3a4450, 0.95));
      const dl = new THREE.DirectionalLight(0xffffff, 0.65); dl.position.set(1, 2, 1.5); scene.add(dl);
      const dl2 = new THREE.DirectionalLight(0xffffff, 0.25); dl2.position.set(-1, -0.5, -1); scene.add(dl2);
      resize(); window.addEventListener('resize', resize);
      bindInteraction();
    }
    planeZ = new THREE.Plane(new THREE.Vector3(0, 0, -1), 1e9);
    planeX = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e9);
    meshes = []; fluidMesh = null; sectionMesh = null; axisGrp = null;
    for (let rg = 0; rg < c.nR; rg++) meshes.push(buildRegion(c, rg));
    if (c.fluidList.length) buildFluid(c);
    buildSection(c);
    buildAxes(c);
    updateClipping();
  }

  function buildRegion(c, rg) {
    // one non-indexed geometry per anatomical region: top face, bottom face and four side walls.
    // Triangle winding gives outward normals (scene: x lateral, y up = -depth, z through the volume),
    // so FrontSide culling keeps the block opaque; the cut at the clipping plane is capped by the section plane.
    const nk = c.nk, nj = c.nj, nv = 2 * nk * nj * 6 + 2 * nj * 6 + 2 * nk * 6;
    const pos = new Float32Array(nv * 3), col = new Float32Array(nv * 3);
    const base = new Float32Array(nv * 3), uP = new Float32Array(nv * 3), uS = new Float32Array(nv * 3), uE = new Float32Array(nv * 3);
    const cell = new Int32Array(nv);
    let v = 0;
    const node = (r, k, j) => (r * c.ns + k) * c.nc + j;
    function vert(p) {
      const n = node(p[0], p[1], p[2]);
      base[3 * v] = c.X[p[2]]; base[3 * v + 1] = c.Y0[n]; base[3 * v + 2] = c.Z[p[1]];
      for (let t = 0; t < 3; t++) { uP[3 * v + t] = c.uP[3 * n + t]; uS[3 * v + t] = c.uS[3 * n + t]; uE[3 * v + t] = c.uE[3 * n + t]; }
      v++;
    }
    // quad a-b-c-d (counter-clockwise seen from outside) as two triangles, each vertex tagged with its cell
    function quad(a, b, cc, d, q) { const P = [a, b, cc, a, cc, d]; for (const p of P) { cell[v] = q; vert(p); } }
    const r0 = rg, r1 = rg + 1;
    for (let k = 0; k < nk; k++) for (let j = 0; j < nj; j++) {
      const q = (rg * nk + k) * nj + j;
      quad([r0, k, j], [r0, k + 1, j], [r0, k + 1, j + 1], [r0, k, j + 1], q);          // top (outward +y)
      quad([r1, k, j], [r1, k, j + 1], [r1, k + 1, j + 1], [r1, k + 1, j], q);          // bottom (outward -y)
    }
    for (let j = 0; j < nj; j++) {
      quad([r0, 0, j], [r0, 0, j + 1], [r1, 0, j + 1], [r1, 0, j], (rg * nk) * nj + j);             // z-min wall (-z)
      quad([r0, nk, j], [r1, nk, j], [r1, nk, j + 1], [r0, nk, j + 1], (rg * nk + nk - 1) * nj + j); // z-max wall (+z)
    }
    for (let k = 0; k < nk; k++) {
      quad([r0, k, 0], [r1, k, 0], [r1, k + 1, 0], [r0, k + 1, 0], (rg * nk + k) * nj);             // x-min wall (-x)
      quad([r0, k, nj], [r0, k + 1, nj], [r1, k + 1, nj], [r1, k, nj], (rg * nk + k) * nj + nj - 1); // x-max wall (+x)
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage));
    g.setAttribute('color', new THREE.BufferAttribute(col, 3).setUsage(THREE.DynamicDrawUsage));
    g.userData = { base, uP, uS, uE, cell, rg };
    const m = new THREE.MeshPhongMaterial({ vertexColors: true, side: THREE.FrontSide, flatShading: true, shininess: 10, specular: 0x161616,
      transparent: true, opacity: S.opacity, clippingPlanes: [planeZ, planeX], clipIntersection: false });
    const mesh = new THREE.Mesh(g, m); mesh.userData.rg = rg; mesh.renderOrder = rg;
    scene.add(mesh);
    return mesh;
  }

  function buildFluid(c) {
    const n = Math.min(c.fluidList.length, 6000);
    const g = new THREE.BoxGeometry(1, 1, 1);
    const m = new THREE.MeshPhongMaterial({ color: 0xeef2f7, transparent: true, opacity: 0.85, shininess: 30, clippingPlanes: [planeZ, planeX] });
    fluidMesh = new THREE.InstancedMesh(g, m, n); fluidMesh.userData.list = c.fluidList.slice(0, n); fluidMesh.renderOrder = 50;
    scene.add(fluidMesh);
  }

  function buildSection(c) {
    sectionCanvas = document.createElement('canvas'); sectionCanvas.width = 2048; sectionCanvas.height = 768;
    sectionTex = new THREE.CanvasTexture(sectionCanvas); sectionTex.colorSpace = THREE.SRGBColorSpace || sectionTex.colorSpace;
    const g = new THREE.PlaneGeometry(1, 1);
    const m = new THREE.MeshBasicMaterial({ map: sectionTex, side: THREE.DoubleSide, transparent: true, opacity: 1.0, alphaTest: 0.02 });
    sectionMesh = new THREE.Mesh(g, m); sectionMesh.renderOrder = 60;
    scene.add(sectionMesh);
  }

  function makeLabel(text) {
    const cv = document.createElement('canvas'); cv.width = 256; cv.height = 96; const g = cv.getContext('2d');
    g.fillStyle = 'rgba(0,0,0,0)'; g.fillRect(0, 0, 256, 96); g.font = 'bold 56px sans-serif'; g.fillStyle = '#dfe6ee'; g.textAlign = 'center'; g.textBaseline = 'middle';
    g.fillText(text, 128, 48);
    const t = new THREE.CanvasTexture(cv); const sm = new THREE.SpriteMaterial({ map: t, transparent: true, depthTest: false });
    const sp = new THREE.Sprite(sm); sp.scale.set(0.9, 0.34, 1); return sp;
  }
  function buildAxes(c) {
    axisGrp = new THREE.Group();
    const o = new THREE.Vector3(c.X[0] - 0.4, FLIP * c.Y0[(c.nr - 1) * c.ns * c.nc] * S.yScale - 0.3, c.Z[0]);
    const mk = (dx, dy, dz, col, label, lx, ly, lz) => {
      const dir = new THREE.Vector3(dx, dy, dz).normalize();
      axisGrp.add(new THREE.ArrowHelper(dir, o, 1.0, col, 0.18, 0.09));
      const sp = makeLabel(label); sp.position.set(o.x + lx, o.y + ly, o.z + lz); axisGrp.add(sp);
    };
    mk(1, 0, 0, 0x5fa8ff, 'x 横向', 1.35, 0.1, 0);
    mk(0, 0, 1, 0xf2c14e, 'z B-scan', 0, 0.1, 1.35);
    mk(0, -1, 0, 0xc9d1d9, '深度', 0, -1.3, 0);
    scene.add(axisGrp);
  }

  // ------------------------------------------------------------------ update
  function effective() {
    return { p: S.p, s: S.s, a: S.a };
  }
  function updateAll(rebuild) {
    const c = S.c; if (!c) return;
    const e = effective();
    S.st = DE3.combine(c, e.p, e.s, e.a, S.st);
    const R = DE3.readouts(c, S.st);
    if (S.exagAuto) { S.exag = R.exag; $('exag').value = Math.min(100, Math.max(1, S.exag)); }
    $('exag_lbl').textContent = '×' + S.exag.toFixed(1) + (S.exagAuto ? ' 自动' : '');
    const st = S.st, ex = S.exag, ys = S.yScale;
    for (const mesh of meshes) {
      const g = mesh.geometry, U = g.userData, pa = g.attributes.position.array, n = pa.length / 3;
      for (let i = 0; i < n; i++) {
        pa[3 * i] = U.base[3 * i] + ex * (e.p * U.uP[3 * i] + e.s * U.uS[3 * i] + e.a * U.uE[3 * i]);
        pa[3 * i + 1] = FLIP * (U.base[3 * i + 1] + ex * (e.p * U.uP[3 * i + 1] + e.s * U.uS[3 * i + 1] + e.a * U.uE[3 * i + 1])) * ys;
        pa[3 * i + 2] = U.base[3 * i + 2] + ex * (e.p * U.uP[3 * i + 2] + e.s * U.uS[3 * i + 2] + e.a * U.uE[3 * i + 2]);
      }
      paintCells(mesh, st, c);
      mesh.visible = S.showDeep || U.rg < c.nRet;
      const op = (U.rg >= c.nRet) ? Math.min(S.opacity, 0.5) : S.opacity; mesh.material.opacity = op; mesh.material.transparent = op < 0.999;
      g.attributes.position.needsUpdate = true; g.attributes.color.needsUpdate = true;
      g.computeVertexNormals(); g.computeBoundingSphere();
    }
    updateFluid(st, c); updateClipping(); drawSection(st, c); updateReadouts(R);
    render();
  }
  function cellColor(c, st, q, rg, out) {
    const sc = c.hdr.field_scale || {};
    switch (S.mode) {
      case 'layer': { const f = c.fluid[q]; if (rg < c.nRet && f > 0.5) { out[0] = out[1] = out[2] = 0.92; return; } const k = c.colors[rg]; out[0] = k[0]; out[1] = k[1]; out[2] = k[2]; return; }
      case 'tmax': case 'tauh': { const s = sc[S.mode] || 1; const t = DE3.turbo(Math.min(1, st.f[S.mode][q] / s)); out[0] = t[0]; out[1] = t[1]; out[2] = t[2]; return; }
      case 'exx': case 'eyy': { const s = sc[S.mode] || 1; const t = DE3.diverging(st.f[S.mode][q] / s); out[0] = t[0]; out[1] = t[1]; out[2] = t[2]; return; }
      case 'thick': { const t = DE3.diverging(thickChange(c, st, rg, q) / Math.max(c.T0[q], 1e-6) / 0.08); out[0] = t[0]; out[1] = t[1]; out[2] = t[2]; return; }
    }
  }
  function thickChange(c, st, rg, q) {
    const nk = c.nk, nj = c.nj, k = Math.floor((q % (nk * nj)) / nj), j = q % nj, ns = c.ns, nc = c.nc;
    const uy = (r, kk, jj) => st.u[3 * ((r * ns + kk) * nc + jj) + 1];
    return 0.25 * ((uy(rg + 1, k, j) - uy(rg, k, j)) + (uy(rg + 1, k, j + 1) - uy(rg, k, j + 1)) + (uy(rg + 1, k + 1, j) - uy(rg, k + 1, j)) + (uy(rg + 1, k + 1, j + 1) - uy(rg, k + 1, j + 1)));
  }
  function paintCells(mesh, st, c) {
    const g = mesh.geometry, U = g.userData, ca = g.attributes.color.array, tmp = [0, 0, 0];
    for (let i = 0; i < U.cell.length; i++) { cellColor(c, st, U.cell[i], U.rg, tmp); ca[3 * i] = tmp[0]; ca[3 * i + 1] = tmp[1]; ca[3 * i + 2] = tmp[2]; }
  }
  function updateFluid(st, c) {
    if (!fluidMesh) return;
    fluidMesh.visible = S.showFluid;
    if (!S.showFluid) return;
    const m = new THREE.Matrix4(), list = fluidMesh.userData.list, ex = S.exag, ys = S.yScale, ns = c.ns, nc = c.nc;
    for (let i = 0; i < list.length; i++) {
      const [rg, k, j] = list[i];
      const uy = (r, kk, jj) => st.u[3 * ((r * ns + kk) * nc + jj) + 1], ux = (r, kk, jj) => st.u[3 * ((r * ns + kk) * nc + jj)], uz = (r, kk, jj) => st.u[3 * ((r * ns + kk) * nc + jj) + 2];
      const yt = 0.25 * (c.Y0[(rg * ns + k) * nc + j] + c.Y0[(rg * ns + k) * nc + j + 1] + c.Y0[(rg * ns + k + 1) * nc + j] + c.Y0[(rg * ns + k + 1) * nc + j + 1]) + ex * 0.25 * (uy(rg, k, j) + uy(rg, k, j + 1) + uy(rg, k + 1, j) + uy(rg, k + 1, j + 1));
      const yb = 0.25 * (c.Y0[((rg + 1) * ns + k) * nc + j] + c.Y0[((rg + 1) * ns + k) * nc + j + 1] + c.Y0[((rg + 1) * ns + k + 1) * nc + j] + c.Y0[((rg + 1) * ns + k + 1) * nc + j + 1]) + ex * 0.25 * (uy(rg + 1, k, j) + uy(rg + 1, k, j + 1) + uy(rg + 1, k + 1, j) + uy(rg + 1, k + 1, j + 1));
      const xc = c.xc[j] + ex * 0.5 * (ux(rg, k, j) + ux(rg, k, j + 1)), zc = c.zc[k] + ex * 0.5 * (uz(rg, k, j) + uz(rg, k + 1, j));
      m.makeScale(c.X[j + 1] - c.X[j], Math.max(1e-4, (yt - yb) * ys), c.Z[k + 1] - c.Z[k]);
      m.setPosition(xc, FLIP * 0.5 * (yt + yb) * ys, zc);
      fluidMesh.setMatrixAt(i, m);
    }
    fluidMesh.instanceMatrix.needsUpdate = true;
  }
  function sliceIndex(c) { return Math.max(0, Math.min(c.ns - 1, Math.round(S.zF * (c.ns - 1)))); }
  // vertical extent (scene units) of the section at slice k: undeformed band +- 0.12 mm, shared by the plane and its texture
  function sectionExtents(c, k) {
    const rMax = rowMax(c), ys = S.yScale; let lo = 1e9, hi = -1e9;
    for (let r = 0; r <= rMax; r++) for (let j = 0; j < c.nc; j++) { const y = FLIP * c.Y0[(r * c.ns + k) * c.nc + j] * ys; lo = Math.min(lo, y); hi = Math.max(hi, y); }
    return [lo - 0.12, hi + 0.12];
  }
  function updateClipping() {
    const c = S.c, zcut = c.Z[0] + S.zF * (c.Z[c.ns - 1] - c.Z[0]), xcut = c.X[0] + S.xF * (c.X[c.nc - 1] - c.X[0]);
    planeZ.constant = S.clip ? zcut : 1e9; planeX.constant = S.xClip ? xcut : 1e9;
    if (sectionMesh) {
      sectionMesh.visible = S.section && S.clip;
      const ex = sectionExtents(c, sliceIndex(c));
      sectionMesh.position.set(c.hdr.x_center_mm, 0.5 * (ex[0] + ex[1]), zcut + 0.0008);
      sectionMesh.scale.set(c.X[c.nc - 1] - c.X[0], ex[1] - ex[0], 1);
    }
    for (const mesh of meshes) mesh.material.side = (S.clip && S.section) ? THREE.FrontSide : THREE.DoubleSide;
  }
  function rowMax(c) { return S.showDeep ? c.nr - 1 : c.nRet; }
  function drawSection(st, c) {
    if (!sectionMesh || !sectionMesh.visible) return;
    const rMax = rowMax(c), nReg = S.showDeep ? c.nR : c.nRet;
    const g = sectionCanvas.getContext('2d'), W = sectionCanvas.width, H = sectionCanvas.height, pad = 6;
    const k = sliceIndex(c), nk = c.nk, nj = c.nj, ns = c.ns, nc = c.nc, ex = S.exag, ys = S.yScale;
    const px = (j, r) => { const n = (r * ns + k) * nc + j; return [c.X[j] + ex * st.u[3 * n], -(c.Y0[n] + ex * st.u[3 * n + 1]) * ys]; };
    const ext = sectionExtents(c, k), ymin = ext[0], ymax = ext[1];
    const X0 = c.X[0], X1 = c.X[nc - 1];
    const sx = v => pad + (v - X0) / (X1 - X0) * (W - 2 * pad), sy = v => pad + (ymax - v) / (ymax - ymin) * (H - 2 * pad);
    g.clearRect(0, 0, W, H);                       // transparent background: only the tissue is opaque
    const tmp = [0, 0, 0], kk = Math.min(k, nk - 1);
    for (let rg = 0; rg < nReg; rg++) {
      if (S.mode === 'layer') {
        g.beginPath();
        for (let j = 0; j < nc; j++) { const p = px(j, rg); if (j === 0) g.moveTo(sx(p[0]), sy(p[1])); else g.lineTo(sx(p[0]), sy(p[1])); }
        for (let j = nc - 1; j >= 0; j--) { const p = px(j, rg + 1); g.lineTo(sx(p[0]), sy(p[1])); }
        g.closePath(); g.fillStyle = css(c.colors[rg]); g.fill();
        if (rg < c.nRet) for (let j = 0; j < nj; j++) if (c.fluid[(rg * nk + kk) * nj + j] > 0.5) { cellQuad(g, px, sx, sy, rg, j, '#e9eef5'); }
      } else {
        for (let j = 0; j < nj; j++) { cellColor(c, st, (rg * nk + kk) * nj + j, rg, tmp); cellQuad(g, px, sx, sy, rg, j, css(tmp)); }
      }
    }
    g.strokeStyle = 'rgba(255,255,255,0.85)'; g.lineWidth = 1.4;
    for (let r = 0; r <= rMax; r++) { g.beginPath(); for (let j = 0; j < nc; j++) { const p = px(j, r); if (j === 0) g.moveTo(sx(p[0]), sy(p[1])); else g.lineTo(sx(p[0]), sy(p[1])); } g.stroke(); }
    // fovea marker
    const jc = c.jCenter, pt = px(jc, 0);
    g.fillStyle = '#e8c547'; g.font = 'bold 30px sans-serif'; g.textAlign = 'center'; g.fillText('中心凹', sx(pt[0]), sy(pt[1]) - 14);
    g.strokeStyle = '#e8c547'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(sx(pt[0]), sy(pt[1]) - 8); g.lineTo(sx(pt[0]), sy(pt[1])); g.stroke();
    sectionTex.needsUpdate = true;
  }
  function cellQuad(g, px, sx, sy, rg, j, fill) {
    const a = px(j, rg), b = px(j + 1, rg), c2 = px(j + 1, rg + 1), d = px(j, rg + 1);
    g.beginPath(); g.moveTo(sx(a[0]), sy(a[1])); g.lineTo(sx(b[0]), sy(b[1])); g.lineTo(sx(c2[0]), sy(c2[1])); g.lineTo(sx(d[0]), sy(d[1])); g.closePath(); g.fillStyle = fill; g.fill();
  }
  function css(t) { return 'rgb(' + Math.round(255 * t[0]) + ',' + Math.round(255 * t[1]) + ',' + Math.round(255 * t[2]) + ')'; }

  function updateReadouts(R) {
    const c = S.c, f = v => (v == null || !isFinite(v)) ? '—' : v;
    $('r_ret').textContent = (R.retina.pct >= 0 ? '+' : '') + R.retina.pct.toFixed(2) + ' %';
    $('r_ilm').textContent = (1e3 * R.ilm[1] >= 0 ? '+' : '') + (1e3 * R.ilm[1]).toFixed(1) + ' µm (向下为正)';
    $('r_tau').textContent = R.tauPk > 0 ? (R.tauPk / 1e3).toFixed(2) + ' kPa · ' + (c.hdr.layer_long[R.tauReg] || c.keys[R.tauReg]) : '—';
    $('r_tmax').textContent = R.tmaxPk > 0 ? (R.tmaxPk / 1e3).toFixed(2) + ' kPa' : '—';
    $('r_cyst').textContent = c.fluidList.length ? (R.wallPk > 0 ? (R.wallPk / 1e3).toFixed(2) + ' kPa' : '0') : '无囊样液体';
    $('r_ch').textContent = R.choroid ? ((R.choroid.pct >= 0 ? '+' : '') + R.choroid.pct.toFixed(2) + ' % / ' + (R.sclera.pct >= 0 ? '+' : '') + R.sclera.pct.toFixed(2) + ' %') : '—';
    const rows = R.perReg.slice(0, c.nRet).map((r, i) => {
      const w = Math.min(50, Math.abs(r.pct) / 12 * 50);
      return `<div class="lrow"><span class="sw" style="background:${DE3.LAYER_COLORS[c.keys[i]]}"></span><span class="ln">${c.hdr.layer_long[i]}</span>` +
        `<span class="bar"><i style="width:${w}%;${r.pct < 0 ? 'background:#6aa9ff;margin-left:' + (50 - w) + '%' : 'background:#ff8c5a;margin-left:50%'}"></i></span><span class="lv">${(r.pct >= 0 ? '+' : '') + r.pct.toFixed(2)} %</span></div>`;
    }).join('');
    $('regtable').innerHTML = rows;
    const sc = c.hdr.field_scale || {};
    if (S.mode !== 'layer') { $('cbar').style.visibility = 'visible'; const s = sc[S.mode] || 1; const div = (S.mode === 'exx' || S.mode === 'eyy');
      $('cb_lo').textContent = div ? '−' + fmt(s) : '0'; $('cb_hi').textContent = (div ? '+' : '') + fmt(s); $('cb_ti').innerHTML = { tmax: 'τ<sub>max</sub> (Pa)', tauh: '层间剪切 τ<sub>xz</sub>/τ<sub>yz</sub> (Pa)', exx: 'ε<sub>xx</sub>', eyy: 'ε<sub>yy</sub>', thick: '厚度变化' }[S.mode] || '';
    } else $('cbar').style.visibility = 'hidden';
    const e = effective();
    $('ref_ret').textContent = refText('IOP 15 mmHg');
    function refText(k) { const r = c.hdr.reference && c.hdr.reference[k]; return r && r.thick_retina_pct != null ? `报告值 IOP15: ${(+r.thick_retina_pct).toFixed(2)} %` : ''; }
  }
  function fmt(v) { return v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2); }

  // ------------------------------------------------------------------ camera / interaction
  function fitCamera() {
    const c = S.c, ys = S.yScale;
    const yc = FLIP * 0.5 * (c.Y0[0] + c.Y0[(c.nr - 1) * c.ns * c.nc]) * ys;
    cam.target.set(c.hdr.x_center_mm, yc, c.hdr.z_center_mm);
    const rM = rowMax(c);
    cam.target.set(c.hdr.x_center_mm, FLIP * 0.5 * (c.Y0[0] + c.Y0[rM * c.ns * c.nc]) * ys, c.hdr.z_center_mm);
    const ext = Math.max(c.X[c.nc - 1] - c.X[0], (c.Y0[rM * c.ns * c.nc] - c.Y0[0]) * ys, c.Z[c.ns - 1] - c.Z[0]);
    cam.dist = 2.3 * ext; applyCamera();
  }
  function applyCamera() {
    if (!camera) return;
    const sp = Math.sin(cam.phi), cp = Math.cos(cam.phi);
    camera.position.set(cam.target.x + cam.dist * sp * Math.cos(cam.theta), cam.target.y + cam.dist * cp, cam.target.z + cam.dist * sp * Math.sin(cam.theta));
    camera.lookAt(cam.target); render();
  }
  function setView(name) {
    if (!camera) { S.pendingView = name; return; }
    if (name === 'oblique') { cam.theta = 0.8; cam.phi = 1.2; }
    if (name === 'top') { cam.theta = Math.PI / 2; cam.phi = 0.06; }
    if (name === 'section') { cam.theta = Math.PI / 2; cam.phi = Math.PI / 2; }
    if (name === 'side') { cam.theta = 0.0; cam.phi = Math.PI / 2; }
    applyCamera();
  }
  function bindInteraction() {
    const el = renderer.domElement; let drag = null;
    el.addEventListener('contextmenu', e => e.preventDefault());
    el.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, btn: e.button, shift: e.shiftKey, t: cam.theta, p: cam.phi, tx: cam.target.x, ty: cam.target.y, tz: cam.target.z }; el.setPointerCapture(e.pointerId); });
    el.addEventListener('pointermove', e => {
      if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (drag.btn === 2 || drag.shift) { // pan in the camera plane
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 0), up = new THREE.Vector3().setFromMatrixColumn(camera.matrix, 1), s = cam.dist * 0.0016;
        cam.target.set(drag.tx, drag.ty, drag.tz).addScaledVector(right, -dx * s).addScaledVector(up, dy * s);
      } else { cam.theta = drag.t - dx * 0.006; cam.phi = Math.min(Math.PI - 0.05, Math.max(0.05, drag.p - dy * 0.006)); }
      applyCamera();
    });
    el.addEventListener('pointerup', e => { drag = null; try { el.releasePointerCapture(e.pointerId); } catch (_) { } });
    el.addEventListener('wheel', e => { e.preventDefault(); cam.dist *= Math.exp(e.deltaY * 0.0012); cam.dist = Math.min(200, Math.max(1, cam.dist)); applyCamera(); }, { passive: false });
    let pinch = null;
    el.addEventListener('touchmove', e => { if (e.touches.length === 2) { e.preventDefault(); const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY); if (pinch) { cam.dist *= pinch / d; applyCamera(); } pinch = d; } }, { passive: false });
    el.addEventListener('touchend', () => { pinch = null; });
  }
  function resize() {
    const w = $('cv3d').clientWidth, h = $('cv3d').clientHeight; renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); render();
  }
  function render() { if (renderer && scene && camera) renderer.render(scene, camera); }
  function loop() { if (S.autoRotate) { cam.theta += 0.004; applyCamera(); } requestAnimationFrame(loop); }

  // ------------------------------------------------------------------ UI wiring
  function bindUI() {
    window.DE3D_CASES.forEach(cs => { const o = document.createElement('option'); o.value = cs.id; o.textContent = cs.label; $('case').appendChild(o); });
    $('case').addEventListener('change', e => loadCase(e.target.value));
    const slider = (id, cb, fmt2) => { const el = $(id); const h = () => { const v = parseFloat(el.value); cb(v); if (fmt2) $(id + '_v').textContent = fmt2(v); updateAll(); }; el.addEventListener('input', h); return h; };
    slider('p', v => S.p = v, v => v.toFixed(1) + ' mmHg');
    slider('s', v => S.s = v, v => v.toFixed(1) + ' %');
    slider('a', v => S.a = v, v => v.toFixed(1) + ' %');
    slider('ys', v => S.yScale = v, v => '×' + v.toFixed(1));
    slider('op', v => S.opacity = v, v => Math.round(100 * v) + ' %');
    slider('exag', v => { S.exagAuto = false; S.exag = v; }, v => '×' + v.toFixed(1));
    const zs = $('z'); zs.min = 0; zs.max = 1; zs.step = 0.002; zs.addEventListener('input', () => { S.zF = parseFloat(zs.value); $('z_v').textContent = 'B-scan ' + Math.round(S.zF * (S.c.ns - 1)) + ' / ' + (S.c.ns - 1); S.clip = true; $('tg_clip').checked = true; updateAll(); });
    const xs = $('x'); xs.min = 0; xs.max = 1; xs.step = 0.002; xs.addEventListener('input', () => { S.xF = parseFloat(xs.value); S.xClip = true; $('tg_xclip').checked = true; $('x_v').textContent = 'x = ' + (S.c.X[0] + S.xF * (S.c.X[S.c.nc - 1] - S.c.X[0])).toFixed(2) + ' mm'; updateAll(); });
    const modeBtn = m => { S.mode = m; document.querySelectorAll('.seg button').forEach(b => b.classList.toggle('on', b.dataset.m === m)); updateAll(); };
    document.querySelectorAll('.seg button').forEach(b => b.addEventListener('click', () => modeBtn(b.dataset.m)));
    const tg = (id, cb) => $(id).addEventListener('change', e => { cb(e.target.checked); updateAll(); });
    tg('tg_clip', v => S.clip = v); tg('tg_section', v => S.section = v); tg('tg_xclip', v => S.xClip = v);
    tg('tg_deep', v => { S.showDeep = v; fitCamera(); }); tg('tg_fluid', v => S.showFluid = v);
    $('tg_exag').addEventListener('change', e => { S.exagAuto = e.target.checked; updateAll(); });
    $('auto_rot').addEventListener('click', () => { S.autoRotate = !S.autoRotate; $('auto_rot').classList.toggle('on', S.autoRotate); });
    document.querySelectorAll('.viewbtn').forEach(b => b.addEventListener('click', () => { S.autoRotate = false; $('auto_rot').classList.remove('on'); setView(b.dataset.v); }));
    $('reset').addEventListener('click', () => { S.p = 15; S.s = 0; S.a = 10; S.ys = 3; $('p').value = 15; $('s').value = 0; $('a').value = 10; $('ys').value = 3; $('ys_v').textContent = '×3.0'; S.exagAuto = true; $('tg_exag').checked = true; fitCamera(); setView('oblique'); updateAll(); });
    $('png').addEventListener('click', () => { const a = document.createElement('a'); a.download = (S.case ? S.case.id : 'view3d') + '.png'; a.href = renderer.domElement.toDataURL('image/png'); a.click(); });
    const q = new URLSearchParams(location.search), want = q.get('case');
    if (want && window.DE3D_CASES.some(cs => cs.id === want)) { $('case').value = want; }
    loadCase(want && window.DE3D_CASES.some(cs => cs.id === want) ? want : window.DE3D_CASES[0].id);
    if (q.get('iop')) { S.p = +q.get('iop'); $('p').value = S.p; $('p_v').textContent = S.p.toFixed(1) + ' mmHg'; }
    if (q.get('str')) { S.s = +q.get('str'); $('s').value = S.s; $('s_v').textContent = S.s.toFixed(1) + ' %'; }
    if (q.get('erm')) { S.a = +q.get('erm'); $('a').value = S.a; $('a_v').textContent = S.a.toFixed(1) + ' %'; }
    if (q.get('mode')) modeBtn(q.get('mode'));
    if (q.get('z')) S.zF = Math.min(1, Math.max(0, +q.get('z')));
    if (q.get('view')) setTimeout(() => setView(q.get('view')), 50);
    loop();
  }
  document.addEventListener('DOMContentLoaded', bindUI);
})();
