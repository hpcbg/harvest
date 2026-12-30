/* HARVEST Live Farm — Browser 3D.

   Draws the shared farm model in this browser: the layout from
   GET /api/farm/layout, the prebuilt assets from /farm-assets/ (a GLB and its
   manifest, packaged with HARVEST — nothing is fetched from a network), and the
   reported vehicle poses from the FarmStore (web/farmview.js).

   It is a VIEW.  It never sends a request other than those two GETs, and every
   camera movement here is local to this browser.

   Frame: HARVEST is Z-up (x east, y north); three.js is Y-up, so
   (X, Y, Z) = (x, z, -y) and a heading h is a rotation of +h about +Y.
*/
import * as THREE from './vendor/three.module.min.js';
import {TASK_STYLE, ACTIVITY_COLOR, localToWorld} from './farmview.js';

const DEG = Math.PI / 180;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const toV3 = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
const FOV_DEFAULT = 48;
const FOLIAGE = new Set(['leaf', 'leaf_light', 'leaf_dark', 'kiwi', 'cane']);
const LOD_NEAR = 46, LOD_MID = 135;

let bundlePromise = null;
function loadBundle(base) {
  if (!bundlePromise) {
    bundlePromise = Promise.all([
      fetch(base + 'farm-assets/manifest.json', {cache: 'no-cache'}).then(r => { if (!r.ok) throw new Error('manifest'); return r.json(); }),
      fetch(base + 'farm-assets/farm_assets.glb', {cache: 'no-cache'}).then(r => { if (!r.ok) throw new Error('glb'); return r.arrayBuffer(); }),
    ]).then(([manifest, buf]) => ({manifest, parts: parseGlb(buf)}))
      .catch(e => { bundlePromise = null; throw e; });
  }
  return bundlePromise;
}
/* A GLB written by harvest_integrations/farm/export.py: name -> [{geometry, material}] */
function parseGlb(buf) {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546C67) throw new Error('not a GLB');
  const jsonLen = dv.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
  const binAt = 20 + jsonLen + 8;
  const view = (i, Type, n) => { const a = doc.accessors[i], v = doc.bufferViews[a.bufferView]; return new Type(buf, binAt + v.byteOffset, a.count * n); };
  const out = {};
  for (const node of doc.nodes) {
    out[node.name] = doc.meshes[node.mesh].primitives.map(p => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(view(p.attributes.POSITION, Float32Array, 3), 3));
      g.setAttribute('normal', new THREE.BufferAttribute(view(p.attributes.NORMAL, Float32Array, 3), 3));
      const acc = doc.accessors[p.indices];
      g.setIndex(new THREE.BufferAttribute(view(p.indices, acc.componentType === 5123 ? Uint16Array : Uint32Array, 1), 1));
      g.computeBoundingSphere(); g.computeBoundingBox();
      return {geometry: g, material: doc.materials[p.material].name};
    });
  }
  return out;
}
function hash01(n) { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); }

function groundTexture(kind) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d');
  const spec = {
    meadow: ['#55793f', ['#4a6c37', '#63894a', '#5d8244'], 900],
    lane: ['#628b48', ['#587f40', '#6d9750'], 700],
    vine_strip: ['#6a5638', ['#5c4a30', '#7a6646', '#4f5a33'], 800],
    track: ['#b3a68c', ['#a2957c', '#c4b89e', '#8f846f'], 1100],
    yard: ['#a5a092', ['#959083', '#b5b0a2', '#8a8578'], 1100],
    bay: ['#8b877b', ['#7e7a6f', '#979387'], 500],
    drain: ['#48654d', ['#3f5a44', '#527257'], 400],
  }[kind] || ['#777', ['#666', '#888'], 300];
  g.fillStyle = spec[0]; g.fillRect(0, 0, 128, 128);
  for (let i = 0; i < spec[2]; i++) {
    g.fillStyle = spec[1][i % spec[1].length];
    const s = 1 + hash01(i * 3.1) * 2.2;
    g.fillRect(hash01(i) * 128, hash01(i + 0.5) * 128, s, s);
  }
  if (kind === 'lane') { g.fillStyle = 'rgba(255,255,255,.05)'; for (let y = 0; y < 128; y += 32) g.fillRect(0, y, 128, 14); }   // mowing stripes
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 4;
  return t;
}
function labelSprite(text, bg, fg = '#fff') {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  g.font = '700 44px system-ui, sans-serif';
  const w = Math.ceil(g.measureText(text).width) + 36; c.width = w; c.height = 64;
  g.font = '700 44px system-ui, sans-serif';
  g.fillStyle = bg; g.beginPath(); g.roundRect ? g.roundRect(0, 0, w, 64, 12) : g.rect(0, 0, w, 64); g.fill();
  g.fillStyle = fg; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(text, w / 2, 34);
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: tex, depthTest: false, transparent: true}));
  s.userData.aspect = w / 64; s.renderOrder = 20;
  return s;
}

export class Farm3DView {
  constructor(host, store, hooks) {
    this.kind = '3d';
    this.host = host; this.store = store; this.hooks = hooks || {};
    this.base = store.url('');
    this.overlays = true; this.lowCost = false; this.selected = null;
    this.fps = 0; this._frames = 0; this._fpsAt = performance.now();
    this._running = false; this._raf = 0; this._ready = false; this._dead = false;
    this.cam = {target: new THREE.Vector3(), yaw: -35, pitch: 32, dist: 120, follow: null, preset: 'whole_farm', arg: null, moved: false};
    this._goal = null;                                  // eased camera moves
    /* An ONBOARD view: this browser looks through one fixed camera mount of
       one tractor ({id, mount}).  Local to this browser, like every camera
       here; the mount's pose and lens come from the sensor manifest and are
       never moved by a gesture. */
    this.onboard = null;
    this.renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: 'high-performance'});
    this.canvas = this.renderer.domElement;
    this.canvas.className = 'fv-canvas'; this.canvas.setAttribute('aria-hidden', 'true');
    host.appendChild(this.canvas);
    this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV_DEFAULT, 16 / 9, 0.3, 2500);
    this._sky(); this._lights();
    this.world = new THREE.Group(); this.scene.add(this.world);         // static farm
    this.dynamic = new THREE.Group(); this.scene.add(this.dynamic);     // vehicles
    this.overlay = new THREE.Group(); this.scene.add(this.overlay);     // tasks, routes
    this.ray = new THREE.Raycaster();
    this.focus = {value: new THREE.Vector3(0, -1000, 0)}; this.cutOn = {value: 0};
    this.eye = {value: new THREE.Vector3()};
    this.tractors = new Map(); this.taskMarks = new Map(); this.lodSets = [];
    this.materials = new Map();
    this._onLost = e => { e.preventDefault(); this.stop(); if (this.hooks.onLost) this.hooks.onLost(); };
    this.canvas.addEventListener('webglcontextlost', this._onLost);
    this._bind();
    this._ro = new ResizeObserver(() => this.resize()); this._ro.observe(host);
    this.resize();
    loadBundle(this.base).then(b => { if (this._dead) return; this.bundle = b; this._build(); })
      .catch(() => { if (!this._dead && this.hooks.onLost) this.hooks.onLost(); });
  }
  destroy() {
    this._dead = true; this.stop(); this._ro.disconnect(); this._unbind();
    this.canvas.removeEventListener('webglcontextlost', this._onLost);
    this.scene.traverse(o => { if (o.geometry && !o.userData.shared) o.geometry.dispose(); });
    for (const m of this.materials.values()) m.dispose();
    this.renderer.dispose(); this.canvas.remove();
  }
  start() { if (this._running || this._dead) return; this._running = true; this._last = performance.now(); const loop = () => { if (!this._running) return; this._frame(); this._raf = requestAnimationFrame(loop); }; this._raf = requestAnimationFrame(loop); }
  stop() { this._running = false; cancelAnimationFrame(this._raf); }
  resize() {
    const r = this.host.getBoundingClientRect(); this.w = Math.max(50, r.width); this.h = Math.max(50, r.height);
    this.renderer.setPixelRatio(this.lowCost ? 1 : Math.min(2, window.devicePixelRatio || 1));
    this.renderer.setSize(this.w, this.h, false);
    const was = this.camera.aspect;
    this.camera.aspect = this.w / this.h; this.camera.updateProjectionMatrix();
    if (Math.abs(was - this.camera.aspect) > 1e-3 && this.store.layout && this.cam) this.refit();
    if (!this._running && this._ready) this._frame();
  }
  setOverlays(on) { this.overlays = !!on; this.overlay.visible = this.overlays; }
  setLowCost(on) {
    on = !!on; if (on === this.lowCost) return; this.lowCost = on;
    this.renderer.shadowMap.enabled = !on; this.sun.castShadow = !on;
    for (const m of this.materials.values()) m.needsUpdate = true;
    this.resize();
  }
  setSelection(sel) { this.selected = sel; }
  layoutChanged() { if (this.bundle) { this._build(); } }

  /* ── scene ── */
  _sky() {
    const c = document.createElement('canvas'); c.width = 4; c.height = 256; const g = c.getContext('2d');
    const grad = g.createLinearGradient(0, 0, 0, 256);
    grad.addColorStop(0, '#6fa3d8'); grad.addColorStop(0.55, '#b9d6ee'); grad.addColorStop(1, '#e6eee6');
    g.fillStyle = grad; g.fillRect(0, 0, 4, 256);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace;
    this.scene.background = t;
    this.scene.fog = new THREE.Fog(0xcfdfe6, 220, 1400);
  }
  _lights() {
    this.scene.add(new THREE.HemisphereLight(0xdfeeff, 0x4a5a35, 1.15));
    const sun = this.sun = new THREE.DirectionalLight(0xfff2dc, 2.4);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.04;
    this.scene.add(sun); this.scene.add(sun.target);
  }
  _material(name) {
    let m = this.materials.get(name);
    if (m) return m;
    const spec = (this.bundle.manifest.materials || {})[name] || {color: [0.6, 0.6, 0.6]};
    m = new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(spec.color[0], spec.color[1], spec.color[2], THREE.SRGBColorSpace),
      roughness: spec.rough ?? 0.8, metalness: spec.metal ?? 0, flatShading: false});
    const e = spec.emissive || [0, 0, 0];
    if (e[0] + e[1] + e[2] > 0) m.emissive = new THREE.Color().setRGB(e[0], e[1], e[2], THREE.SRGBColorSpace);
    if (FOLIAGE.has(name)) {
      // Foliage between the camera and the vehicle being watched is cut away,
      // so a tractor under the pergola is never hidden by it.
      const focus = this.focus, cutOn = this.cutOn, eye = this.eye;
      m.onBeforeCompile = sh => {
        sh.uniforms.uFocus = focus; sh.uniforms.uCutOn = cutOn; sh.uniforms.uEye = eye;
        sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vFvWorld;')
          .replace('#include <project_vertex>', '#include <project_vertex>\n{ vec4 wp = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\n wp = instanceMatrix * wp;\n#endif\n vFvWorld = (modelMatrix * wp).xyz; }');
        sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vFvWorld;\nuniform vec3 uFocus;\nuniform vec3 uEye;\nuniform float uCutOn;')
          .replace('#include <clipping_planes_fragment>', `#include <clipping_planes_fragment>
          if (uCutOn > 0.5) {
            vec3 ab = uFocus - uEye; float t = clamp(dot(vFvWorld - uEye, ab) / dot(ab, ab), 0.0, 1.0);
            float d = length(vFvWorld - (uEye + ab * t));
            float r = mix(0.6, 2.6, t);
            float n = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
            if (t > 0.08 && d < r * (0.75 + 0.25 * n)) discard;
          }`);
      };
    }
    this.materials.set(name, m);
    return m;
  }
  _clear(group) { while (group.children.length) { const o = group.children.pop(); o.traverse(c => { if (c.geometry && !c.userData.shared) c.geometry.dispose(); if (c.material && c.material.map && c.userData.ownMap) c.material.map.dispose(); }); } }
  _build() {
    const L = this.store.layout; if (!L || !this.bundle) return;
    this._clear(this.world); this._clear(this.dynamic); this._clear(this.overlay);
    this.tractors.clear(); this.taskMarks.clear(); this.lodSets = [];
    this.layoutKey = L.fingerprint;
    const b = L.bounds; this.bounds = b;
    this.span = Math.hypot(b[2] - b[0], b[3] - b[1]);
    // ground: one mesh per surface kind, textured in world space
    const kinds = {};
    for (const s of L.surfaces) (kinds[s.kind] = kinds[s.kind] || []).push(s);
    for (const [kind, list] of Object.entries(kinds)) {
      const pos = [], uv = [], idx = [];
      for (const s of list) {
        const [x0, y0, x1, y1] = s.rect, y = s.z, k = pos.length / 3, sc = kind === 'meadow' ? 7 : 3.2;
        pos.push(x0, y, -y0, x1, y, -y0, x1, y, -y1, x0, y, -y1);
        uv.push(x0 / sc, y0 / sc, x1 / sc, y0 / sc, x1 / sc, y1 / sc, x0 / sc, y1 / sc);
        idx.push(k, k + 1, k + 2, k, k + 2, k + 3);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
      g.setIndex(idx); g.computeVertexNormals();
      const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({map: groundTexture(kind), roughness: 1, polygonOffset: true, polygonOffsetFactor: -list[0].z * 40, polygonOffsetUnits: -list[0].z * 40}));
      mesh.userData.ownMap = true; mesh.receiveShadow = true; mesh.userData.ground = true;
      this.world.add(mesh);
    }
    // the land around the farm, so the horizon is not a hard edge
    const apron = new THREE.Mesh(new THREE.PlaneGeometry(6000, 6000), new THREE.MeshStandardMaterial({color: 0x587a45, roughness: 1}));
    apron.rotation.x = -Math.PI / 2; apron.position.set((b[0] + b[2]) / 2, -0.03, -(b[1] + b[3]) / 2); apron.receiveShadow = true; apron.userData.ground = true;
    this.world.add(apron);
    // bay markings
    const lineMat = new THREE.LineBasicMaterial({color: 0xf5d76e});
    for (const s of L.surfaces) if (s.kind === 'bay') {
      const [x0, y0, x1, y1] = s.rect, y = 0.05;
      const g = new THREE.BufferGeometry().setFromPoints([toV3(x0, y0, y), toV3(x1, y0, y), toV3(x1, y1, y), toV3(x0, y1, y), toV3(x0, y0, y)]);
      this.world.add(new THREE.Line(g, lineMat));
    }
    // scenery, instanced; vegetation in tiles with three levels of detail
    const M = this.bundle.manifest, lods = M.lods || {}, variants = M.variants || {};
    const tile = Math.max(30, Math.sqrt((b[2] - b[0]) * (b[3] - b[1])) / 5);
    for (const [asset, rows] of Object.entries(L.instances || {})) {
      if (!rows.length || !this.bundle.parts[asset]) continue;
      const levels = lods[asset];
      if (!levels) { this.world.add(...this._instanced([asset], rows, asset !== 'trellis_wires' && asset !== 'irrigation_line')); continue; }
      const tiles = new Map();
      for (const r of rows) { const key = Math.floor(r[0] / tile) + ':' + Math.floor(r[1] / tile); (tiles.get(key) || tiles.set(key, []).get(key)).push(r); }
      for (const list of tiles.values()) {
        let cx = 0, cy = 0; for (const r of list) { cx += r[0]; cy += r[1]; } cx /= list.length; cy /= list.length;
        let rad = 0; for (const r of list) rad = Math.max(rad, Math.hypot(r[0] - cx, r[1] - cy));
        const set = {centre: toV3(cx, cy, 1.5), radius: rad + 3, levels: []};
        levels.forEach((name, i) => {
          const names = i === 0 && variants[asset] ? variants[asset] : [name];
          const meshes = this._instanced(names, list, true);
          for (const m of meshes) { m.visible = false; this.world.add(m); }
          set.levels.push(meshes);
        });
        this.lodSets.push(set);
      }
    }
    // vehicles
    for (const id of this.store.tractorIds()) this._addTractor(id);
    this._ready = true;
    this.overlay.visible = this.overlays;
    if (!this.onboard && !this.cam.moved && !this.cam.follow) this.preset(this.cam.preset === 'free' ? 'whole_farm' : this.cam.preset, this.cam.arg, true);
    if (!this._running) this._frame();
  }
  /* One InstancedMesh per (asset variant, material).  rows: [x, y, z, yaw, sx, sy, sz, variant] */
  _instanced(names, rows, shadows) {
    const out = [], m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0), col = new THREE.Color();
    names.forEach((name, vi) => {
      const mine = names.length > 1 ? rows.filter(r => (r[7] || 0) % names.length === vi) : rows;
      if (!mine.length) return;
      for (const part of this.bundle.parts[name] || []) {
        const mesh = new THREE.InstancedMesh(part.geometry, this._material(part.material), mine.length);
        mesh.userData.shared = true;
        const foliage = FOLIAGE.has(part.material);
        mine.forEach((r, i) => {
          q.setFromAxisAngle(up, r[3] * DEG);
          m4.compose(toV3(r[0], r[1], r[2]), q, new THREE.Vector3(r[4], r[6], r[5]));
          mesh.setMatrixAt(i, m4);
          if (foliage) { const k = 0.86 + 0.28 * hash01(r[0] * 7.3 + r[1] * 3.7); mesh.setColorAt(i, col.setRGB(k, k * (0.96 + 0.08 * hash01(r[0] + r[1])), k * 0.95)); }
        });
        mesh.instanceMatrix.needsUpdate = true; if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
        mesh.castShadow = shadows; mesh.receiveShadow = true;
        mesh.computeBoundingSphere();
        out.push(mesh);
      }
    });
    return out;
  }
  _assetGroup(name, tint) {
    const g = new THREE.Group();
    for (const part of this.bundle.parts[name] || []) {
      let mat = this._material(part.material);
      if (part.material === 'id_plate' && tint) { mat = mat.clone(); mat.color = new THREE.Color(tint); mat.emissive = new THREE.Color(tint).multiplyScalar(0.25); }
      const mesh = new THREE.Mesh(part.geometry, mat); mesh.userData.shared = true;
      mesh.castShadow = true; mesh.receiveShadow = true; g.add(mesh);
    }
    return g;
  }
  _addTractor(id) {
    const M = this.bundle.manifest, V = M.vehicle, color = this.store.fleetColor(id);
    const root = new THREE.Group(); root.userData = {type: 'tractor', id};
    const body = [0, 1, 2].map(i => this._assetGroup(M.lods.zetrabot[i], color));
    const wheels = [0, 1, 2].map(i => V.wheels.map(w => {
      const g = this._assetGroup(M.lods.zetrabot_wheel[i]); g.position.copy(toV3(w.pos[0], w.pos[1], w.pos[2])); g.userData.left = w.pos[1] > 0; return g; }));
    const levels = [0, 1, 2].map(i => { const g = new THREE.Group(); g.add(body[i], ...wheels[i]); g.visible = i === 0; root.add(g); return g; });
    const implement = new THREE.Group(); root.add(implement);
    /* Towed equipment is NOT a child of the tractor: the trailer is its own
       body, placed each frame about its drawbar eye on the tractor's tow pin
       at the heading the engine reported.  Only the pin belongs to the tractor. */
    const TR = M.trailer, pin = this._assetGroup('hitch_pin');
    let trailer = null, trailerWheels = [];
    if (TR && this.bundle.parts.implement_trailer) {
      pin.position.copy(toV3(TR.tow_pin_local[0], TR.tow_pin_local[1], TR.tow_pin_local[2])); pin.visible = false; root.add(pin);
      trailer = new THREE.Group(); trailer.visible = false;
      const body = this._assetGroup('implement_trailer'); body.position.copy(toV3(0, 0, V.hitch_rear_local[2])); trailer.add(body);
      trailerWheels = [1, -1].map(side => { const g = this._assetGroup('trailer_wheel'); g.position.copy(toV3(TR.axle_local[0], side * TR.track_m / 2, TR.axle_local[2])); trailer.add(g); return g; });
      this.dynamic.add(trailer);
    }
    const proxy = new THREE.Mesh(new THREE.BoxGeometry(V.length_m + 0.5, V.frame_height_m, V.width_m + 0.4), new THREE.MeshBasicMaterial({visible: false}));
    proxy.position.y = V.frame_height_m / 2; proxy.userData = {type: 'tractor', id}; root.add(proxy);
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.75, 2.0, 40), new THREE.MeshBasicMaterial({color: 0x8c949e, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthWrite: false}));
    ring.rotation.x = -Math.PI / 2; ring.position.y = 0.07;
    const pick = new THREE.Mesh(new THREE.RingGeometry(2.15, 2.4, 40), new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.95, side: THREE.DoubleSide, depthWrite: false}));
    pick.rotation.x = -Math.PI / 2; pick.position.y = 0.08; pick.visible = false;
    const label = labelSprite(id.replace('tractor_', 'T'), color);
    this.dynamic.add(root); this.overlay.add(ring, pick, label);
    const trail = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color}));
    const route = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({color: 0xffffff, dashSize: 1.2, gapSize: 0.9}));
    trail.frustumCulled = route.frustumCulled = false;
    this.overlay.add(trail, route);
    this.tractors.set(id, {root, levels, wheels, implement, pin, trailer, trailerWheels, TR, proxy, ring, pick, label, trail, route, trailN: -1, spinL: 0, spinR: 0, last: null, impl: null, V});
  }
  _taskMark(t) {
    let m = this.taskMarks.get(t.id);
    if (!m) {
      const R = this.store.workRadius();
      const disc = new THREE.Mesh(new THREE.CircleGeometry(R, 48), new THREE.MeshBasicMaterial({transparent: true, opacity: 0.2, depthWrite: false, side: THREE.DoubleSide}));
      disc.rotation.x = -Math.PI / 2; disc.userData = {type: 'task', id: t.id};
      const edge = new THREE.Mesh(new THREE.RingGeometry(R - 0.16, R, 64), new THREE.MeshBasicMaterial({transparent: true, opacity: 0.95, depthWrite: false, side: THREE.DoubleSide}));
      edge.rotation.x = -Math.PI / 2;
      m = {disc, edge, icon: null, state: null}; this.overlay.add(disc, edge); this.taskMarks.set(t.id, m);
    }
    const p = toV3(t.x, t.y, 0.055); m.disc.position.copy(p); m.edge.position.copy(p).setY(0.06);
    const key = t.state + (t.live ? '' : ':cfg');
    if (m.state !== key) {
      m.state = key;
      const st = TASK_STYLE[t.state] || TASK_STYLE.pending;
      m.disc.material.color.set(st.color); m.edge.material.color.set(st.color);
      m.edge.material.opacity = t.live ? 0.95 : 0.55;
      if (m.icon) { this.overlay.remove(m.icon); m.icon.material.map.dispose(); m.icon.material.dispose(); }
      m.icon = labelSprite(st.symbol + ' ' + t.id.replace('task_', '#'), st.color, t.state === 'completed' || t.state === 'missed' ? '#fff' : '#111');
      this.overlay.add(m.icon);
    }
    m.icon.position.copy(toV3(t.x, t.y, 3.3));
    return m;
  }

  /* ── camera ── */
  _extent() { const b = this.bounds || [0, 0, 100, 100]; return Math.max(b[2] - b[0], (b[3] - b[1]) * 1.5); }
  _clampCam() {
    const b = this.bounds || [0, 0, 100, 100], pad = 15, c = this.cam;
    c.target.x = clamp(c.target.x, b[0] - pad, b[2] + pad); c.target.z = clamp(c.target.z, -b[3] - pad, -b[1] + pad);
    c.target.y = clamp(c.target.y, 0, 3);
    c.pitch = clamp(c.pitch, 3, 89.5); c.dist = clamp(c.dist, 3.5, this._extent() * 2.2);
  }
  _place() {
    const c = this.cam, p = c.pitch * DEG, y = c.yaw * DEG;
    // yaw 0 looks north (+y in HARVEST, -Z here); positive yaw turns the view counter-clockwise
    const dir = new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p));
    this.camera.position.copy(c.target).addScaledVector(dir, c.dist);
    this.camera.lookAt(c.target);
    this.camera.near = Math.max(0.2, c.dist * 0.02); this.camera.far = Math.max(1500, c.dist * 12);
    this.camera.updateProjectionMatrix();
  }
  /* The nearest distance from which every one of `pts` (ground points) is inside
     the picture with a margin, looking at `t` from (yaw, pitch).  Worked out by
     projecting the points, so it is right at any aspect ratio and tilt: a
     formula on width and height alone cut the near edge off wide pictures. */
  _fitDist(t, yaw, pitch, pts, margin = 0.9) {
    const cam = this.camera.clone(), p = pitch * DEG, y = yaw * DEG, v = new THREE.Vector3();
    const dir = new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p));
    const fits = d => {
      cam.position.copy(t).addScaledVector(dir, d); cam.lookAt(t);
      cam.near = Math.max(0.2, d * 0.02); cam.far = Math.max(1500, d * 12);
      cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
      return pts.every(q => { v.copy(q).project(cam); return v.z < 1 && Math.abs(v.x) <= margin && Math.abs(v.y) <= margin; });
    };
    let lo = 5, hi = this._extent() * 2.2;
    if (!fits(hi)) return hi;
    for (let i = 0; i < 24; i++) { const mid = (lo + hi) / 2; if (fits(mid)) hi = mid; else lo = mid; }
    return hi;
  }
  /* Where to look, and from how far, so that `pts` sit in the MIDDLE of the
     picture: fit, measure where the points landed, move the target under their
     centre, fit again. */
  _frameOn(t0, yaw, pitch, pts, margin) {
    const t = t0.clone(), cam = this.camera.clone(), p = pitch * DEG, y = yaw * DEG, v = new THREE.Vector3();
    const dir = new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), Math.cos(y) * Math.cos(p));
    const right = new THREE.Vector3(Math.cos(y), 0, -Math.sin(y)), ahead = new THREE.Vector3(-Math.sin(y), 0, -Math.cos(y));
    let dist = this._fitDist(t, yaw, pitch, pts, margin);
    for (let i = 0; i < 6; i++) {
      cam.position.copy(t).addScaledVector(dir, dist); cam.lookAt(t); cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
      let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
      for (const q of pts) { v.copy(q).project(cam); x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y); }
      const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
      if (Math.abs(mx) < 0.01 && Math.abs(my) < 0.01) break;
      const half = dist * Math.tan(cam.fov * DEG / 2);
      t.addScaledVector(right, mx * half * cam.aspect * 0.9).addScaledVector(ahead, my * half / Math.max(0.2, Math.sin(p)) * 0.9);
      dist = this._fitDist(t, yaw, pitch, pts, margin);
    }
    return {t, dist};
  }
  /* The picture changed shape (resize, fullscreen): an untouched whole-farm or
     top-down view is framed again; a view the visitor moved is left alone. */
  refit() { const c = this.cam; if (this.onboard) return; if (!c.moved && !c.follow && (c.preset === 'whole_farm' || c.preset === 'top_down')) this.preset(c.preset, null, true); }
  reset() { this.cam.moved = false; this.cam.follow = null; this.preset('whole_farm'); }
  /* ── onboard cameras ── */
  _mount(mountId) { const S = this.store.sensors() || (this.bundle && this.bundle.manifest.sensors); return (S && S.mounts[mountId]) || null; }
  /* Put `cam` where mount `mountId` of tractor `id` is, for the pose being
     drawn now.  Body frame (+x forward, +y left, +z up) -> world -> browser. */
  _sensorCamera(cam, id, mountId) {
    const m = this._mount(mountId), p = this.store.pose(id);
    if (!m || !p) return null;
    const R = m.rotation_body_from_camera, t = m.translation_m;
    const at = localToWorld(p, t[0], t[1]);
    const dir = k => { const w = localToWorld({x: 0, y: 0, h: p.h}, R[0][k], R[1][k]); return toV3(w[0], w[1], R[2][k]); };   // column k of R
    const fwd = dir(2), down = dir(1);
    cam.position.copy(toV3(at[0], at[1], t[2]));
    cam.up.copy(down).multiplyScalar(-1);
    cam.lookAt(cam.position.clone().add(fwd));
    cam.fov = m.intrinsics.vfov_deg; cam.aspect = m.width_px / m.height_px; cam.near = m.near_m; cam.far = m.far_m;
    cam.updateProjectionMatrix(); cam.updateMatrixWorld(true);
    return {mount: m, pose: p};
  }
  _leaveOnboard() {
    if (!this.onboard) return;
    this.onboard = null;
    this.camera.up.set(0, 1, 0); this.camera.fov = FOV_DEFAULT; this.camera.aspect = this.w / this.h; this.camera.updateProjectionMatrix();
    this.renderer.setScissorTest(false); this.renderer.setViewport(0, 0, this.w, this.h);
    this.overlay.visible = this.overlays;
  }
  preset(name, arg, instant) {
    const L = this.store.layout; if (!L) return false;
    if (name === 'onboard') {
      const want = arg || {};
      if (!this._mount(want.mount) || !this.store.pose(want.id)) return false;
      this.onboard = {id: want.id, mount: want.mount}; this._goal = null;
      this._changed();
      return true;
    }
    this._leaveOnboard();
    const b = L.bounds, c = this.cam, cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    let goal = null;
    const corners = [toV3(b[0], b[1]), toV3(b[2], b[1]), toV3(b[0], b[3]), toV3(b[2], b[3])];
    if (name === 'whole_farm') { const f = this._frameOn(toV3(cx, cy), -28, 34, corners, 0.93); goal = {t: f.t, yaw: -28, pitch: 34, dist: f.dist}; }
    else if (name === 'top_down') { const t = toV3(cx, cy); goal = {t, yaw: 0, pitch: 89.5, dist: this._fitDist(t, 0, 89.5, corners, 0.92)}; }
    else if (name === 'charging_depot') {
      const bays = (L.depot && L.depot.bays) || [], y = L.yard && L.yard.rect;
      if (!bays.length && !y) return false;
      const px = bays.length ? bays.reduce((a, v) => a + v.pad[0], 0) / bays.length : (y[0] + y[2]) / 2;
      const py = bays.length ? bays[0].pad[1] + 2 : (y[1] + y[3]) / 2;
      goal = {t: toV3(px, py, 0.8), yaw: 205, pitch: 20, dist: 24};
    } else if (name === 'orchard_row') {
      const t = (L.camera_targets || []).find(q => q.kind === 'orchard_row' && (q.parcel === arg || q.id === 'orchard_row:' + arg)) || (L.camera_targets || []).find(q => q.kind === 'orchard_row');
      if (!t) return false;
      arg = t.parcel;
      goal = {t: toV3(t.pos[0], t.pos[1], 1.2), yaw: (t.heading_deg || 0) - 90, pitch: 5, dist: 9};      // standing in the lane, looking along it
    } else if (name === 'follow_tractor') {
      const p = this.store.pose(arg); if (!p) return false;
      goal = {t: toV3(p.x, p.y, 1.0), yaw: c.follow === arg ? c.yaw : p.h - 90 + 28, pitch: 17, dist: 12, follow: arg};
    } else if (name === 'task_zone') {
      const t = this.store.tasks().find(q => q.id === arg); if (!t) return false;
      goal = {t: toV3(t.x, t.y, 0.5), yaw: -30, pitch: 30, dist: 30};
    } else return false;
    c.preset = name; c.arg = arg || null; c.follow = goal.follow || null; if (name === 'whole_farm') c.moved = false;
    if (instant || !this._ready) { c.target.copy(goal.t); c.yaw = goal.yaw; c.pitch = goal.pitch; c.dist = goal.dist; this._goal = null; this._clampCam(); }
    else this._goal = {...goal, from: {t: c.target.clone(), yaw: c.yaw, pitch: c.pitch, dist: c.dist}, k: 0};
    this._changed();
    return true;
  }
  describe() {
    const c = this.cam;
    if (this.onboard) { const m = this._mount(this.onboard.mount) || {};
      return {preset: 'onboard', target: this.onboard.id, follow: null, adjusted: false,
        onboard: {id: this.onboard.id, mount: this.onboard.mount, label: m.label, rgb: true, fixed: true, renderer: 'browser3d'}}; }
    return {preset: c.preset, target: c.arg, follow: c.follow, adjusted: !!c.moved, onboard: null};
  }
  _changed() { if (this.hooks.onCamera) this.hooks.onCamera(this.describe()); }
  _manual(keepFollow) { this._goal = null; this.cam.moved = true; if (!keepFollow && this.cam.follow) { this.cam.follow = null; this.cam.preset = 'free'; this.cam.arg = null; } }
  /* A fixed mount is not moved by a gesture: orbit, zoom and pan do nothing onboard. */
  orbit(dyaw, dpitch) { if (this.onboard) return; this._manual(true); this.cam.yaw += dyaw; this.cam.pitch += dpitch; this._clampCam(); this._changed(); }
  zoom(factor) { if (this.onboard) return; this._manual(true); this.cam.dist *= factor; this._clampCam(); this._changed(); }
  /* Ground point under a screen position; null near the horizon. */
  groundAt(sx, sy) {
    this._place(); this.camera.updateMatrixWorld();
    this.ray.setFromCamera(new THREE.Vector2(sx / this.w * 2 - 1, -(sy / this.h * 2 - 1)), this.camera);
    const d = this.ray.ray.direction, o = this.ray.ray.origin;
    if (d.y > -0.02) return null;
    const t = -o.y / d.y;
    if (t > this.cam.dist * 8 + 60) return null;
    return o.clone().addScaledVector(d, t);
  }
  /* Pan so the ground point grabbed at (x0, y0) is now under (x1, y1): the eye
     and the target move together; angle and zoom are untouched. */
  panGrab(x0, y0, x1, y1) {
    if (this.onboard) return;
    const a = this.groundAt(x0, y0), b = this.groundAt(x1, y1);
    this._manual(false);
    if (a && b) { this.cam.target.x += a.x - b.x; this.cam.target.z += a.z - b.z; }
    else {                                        // near the horizon: move by screen distance instead
      const k = this.cam.dist * 2 * Math.tan(this.camera.fov * DEG / 2) / this.h, y = this.cam.yaw * DEG;
      const dx = -(x1 - x0) * k, dz = -(y1 - y0) * k;
      this.cam.target.x += dx * Math.cos(y) + dz * Math.sin(y); this.cam.target.z += -dx * Math.sin(y) + dz * Math.cos(y);
    }
    this._clampCam(); this._changed();
  }
  focusAt(sx, sy) {
    if (this.onboard) return false;
    const p = this.groundAt(sx, sy); if (!p) return false;
    this._manual(false); this.cam.target.x = p.x; this.cam.target.z = p.z; this._clampCam(); this._changed();
    return true;
  }
  nudge(kind, amount) {
    if (kind === 'pan') { const cx = this.w / 2, cy = this.h * 0.6; this.panGrab(cx, cy, cx - amount[0] * this.w, cy - amount[1] * this.h); return; }
    if (kind === 'yaw') this.orbit(amount, 0); else if (kind === 'pitch') this.orbit(0, amount); else if (kind === 'zoom') this.zoom(amount); }

  /* ── input: all local ── */
  _bind() {
    const c = this.canvas; let drag = null;
    const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    this._h = {
      down: e => {
        if (e.pointerType === 'mouse' && e.button > 2) return;
        const p = pos(e), pan = e.button === 1 || e.button === 2 || e.shiftKey;
        drag = {id: e.pointerId, x: p[0], y: p[1], sx: p[0], sy: p[1], pan, moved: false, button: e.button};
        try { c.setPointerCapture(e.pointerId); } catch (_) { /* capture is a nicety */ }
        if (e.button === 1) e.preventDefault();
      },
      move: e => {
        const p = pos(e);
        if (!drag || e.pointerId !== drag.id) { const hit = this.pick(p[0], p[1]); c.style.cursor = hit ? 'pointer' : ''; return; }
        if (!drag.moved && Math.hypot(p[0] - drag.sx, p[1] - drag.sy) < 4) return;
        drag.moved = true; c.classList.add('dragging');
        if (drag.pan) this.panGrab(drag.x, drag.y, p[0], p[1]);
        else this.orbit(-(p[0] - drag.x) / this.w * 200, (p[1] - drag.y) / this.h * 110);
        drag.x = p[0]; drag.y = p[1];
      },
      up: e => {
        if (!drag || e.pointerId !== drag.id) return;
        const was = drag; drag = null; c.classList.remove('dragging');
        try { c.releasePointerCapture(e.pointerId); } catch (_) { /* already released */ }
        if (!was.moved && e.type === 'pointerup' && was.button === 0) { const p = pos(e); if (this.hooks.onSelect) this.hooks.onSelect(this.pick(p[0], p[1])); }
      },
      cancel: () => { drag = null; c.classList.remove('dragging'); },
      wheel: e => { e.preventDefault(); this.zoom(Math.exp(clamp(e.deltaY, -120, 120) * 0.0022)); },
      dbl: e => { const p = pos(e); if (!this.pick(p[0], p[1])) this.focusAt(p[0], p[1]); },
      menu: e => e.preventDefault(),
    };
    c.addEventListener('pointerdown', this._h.down); c.addEventListener('pointermove', this._h.move);
    c.addEventListener('pointerup', this._h.up); c.addEventListener('pointercancel', this._h.cancel);
    c.addEventListener('lostpointercapture', this._h.cancel);
    c.addEventListener('wheel', this._h.wheel, {passive: false});
    c.addEventListener('dblclick', this._h.dbl); c.addEventListener('contextmenu', this._h.menu);
    c.addEventListener('auxclick', this._h.menu);
    window.addEventListener('blur', this._h.cancel);
  }
  _unbind() { window.removeEventListener('blur', this._h.cancel); }
  cancelGesture() { this._h.cancel(); }
  pick(sx, sy) {
    if (!this._ready) return null;
    this.ray.setFromCamera(new THREE.Vector2(sx / this.w * 2 - 1, -(sy / this.h * 2 - 1)), this.camera);
    const targets = [...this.tractors.values()].map(t => t.proxy);
    let hit = this.ray.intersectObjects(targets, false)[0];
    if (!hit && this.overlays) hit = this.ray.intersectObjects([...this.taskMarks.values()].map(m => m.disc), false)[0];
    return hit ? {type: hit.object.userData.type, id: hit.object.userData.id} : null;
  }
  screenOf(type, id) {
    let p = null;
    if (type === 'tractor') { const q = this.store.pose(id); if (q) p = toV3(q.x, q.y, 1.0); }
    else { const t = this.store.tasks().find(x => x.id === id); if (t) p = toV3(t.x, t.y, 0.1); }
    if (!p) return null;
    this.camera.updateMatrixWorld(); p.project(this.camera);
    return [(p.x + 1) / 2 * this.w, (1 - p.y) / 2 * this.h, p.z];
  }

  /* ── per frame ── */
  _frame() {
    if (!this._ready || this._dead) return;
    const L = this.store.layout;
    if (L && L.fingerprint !== this.layoutKey) { this._build(); return; }
    const now = performance.now(), dt = Math.min(0.1, (now - (this._last || now)) / 1000); this._last = now;
    const c = this.cam, tasksNow = this.store.tasks(), stateTasks = (this.store.state && this.store.state.tasks && this.store.state.tasks.rows) || [];
    for (const id of this.store.tractorIds()) if (!this.tractors.has(id)) this._addTractor(id);
    // vehicles: exactly where the store says they are
    for (const [id, T] of this.tractors) {
      const p = this.store.pose(id);
      T.root.visible = !!p; T.ring.visible = T.label.visible = !!p;
      if (!p) continue;
      T.root.position.copy(toV3(p.x, p.y, 0)); T.root.rotation.y = p.h * DEG;
      if (T.last) {            // wheels turn by the distance actually covered; the two sides differ when it turns
        const dx = p.x - T.last.x, dy = p.y - T.last.y, hr = p.h * DEG;
        const fwd = dx * Math.cos(hr) + dy * Math.sin(hr);
        let dh = (p.h - T.last.h) * DEG; dh = Math.atan2(Math.sin(dh), Math.cos(dh));
        if (Math.abs(fwd) < 3 && Math.abs(dh) < 1) { T.spinL += (fwd - dh * T.V.track_m / 2) / T.V.wheel_radius_m; T.spinR += (fwd + dh * T.V.track_m / 2) / T.V.wheel_radius_m; }
      }
      T.last = {x: p.x, y: p.y, h: p.h};
      const d = this.camera.position.distanceTo(T.root.position);
      const lvl = this.lowCost ? (d < 25 ? 1 : 2) : d < 38 ? 0 : d < 110 ? 1 : 2;
      T.levels.forEach((g, i) => { g.visible = i === lvl; });
      for (const w of T.wheels[lvl]) w.rotation.z = -(w.userData.left ? T.spinL : T.spinR);
      // The implement of the task it has been given.  MOUNTED tools (mower,
      // platform) are rigid with the tractor.  TOWED equipment is drawn only
      // from the trailer state the engine reported -- never guessed.
      const task = stateTasks.find(t => t.assigned_tractor === id && (t.state === 'assigned' || t.state === 'active'));
      const cfg = task && (L.tasks_static || []).find(t => t.id === task.id);
      const named = (p.row && p.row.implement !== undefined && p.row.implement !== null) ? p.row.implement : (cfg && cfg.implement) || null;
      const towed = !!(named && L.implements && L.implements[named] && L.implements[named].mount === 'towed');
      const want = (named && !towed && this.bundle.parts['implement_' + named]) ? named : null;
      if (want !== T.impl) {
        T.impl = want; while (T.implement.children.length) T.implement.remove(T.implement.children[0]);
        if (want) { const g = this._assetGroup('implement_' + want); const V = T.V;
          if (want === 'platform') g.position.copy(toV3(-0.1, 0, V.deck_height_m)); else g.position.copy(toV3(V.hitch_rear_local[0], 0, V.hitch_rear_local[2]));
          T.implement.add(g); }
      }
      const tow = towed && p.trailer && p.trailer.attached ? p.trailer : null;
      if (T.trailer) {
        T.pin.visible = !!tow; T.trailer.visible = !!tow;
        if (tow) {
          const pin = localToWorld(p, T.TR.tow_pin_local[0], T.TR.tow_pin_local[1]);
          T.trailer.position.copy(toV3(pin[0], pin[1], 0)); T.trailer.rotation.y = tow.yaw * DEG;
          T.trailerWheels[0].rotation.z = -tow.spin[0]; T.trailerWheels[1].rotation.z = -tow.spin[1];
        }
      }
      const act = p.row ? (p.row.blocked ? 'blocked' : p.row.activity) : null;
      T.ring.position.set(T.root.position.x, 0.07, T.root.position.z);
      T.ring.material.color.set(act ? (ACTIVITY_COLOR[act] || '#8C949E') : '#ffffff'); T.ring.material.opacity = p.source === 'live' ? 0.9 : 0.45;
      T.pick.visible = !!(this.selected && this.selected.type === 'tractor' && this.selected.id === id);
      T.pick.position.set(T.root.position.x, 0.08, T.root.position.z);
      const s = clamp(d * 0.028, 0.5, 9); T.label.scale.set(s * T.label.userData.aspect, s, 1);
      T.label.position.set(T.root.position.x, T.V.frame_height_m + 0.5 + s * 0.6, T.root.position.z);
      const trail = this.store.trails.get(id);
      const n = trail ? trail.length : 0;
      if (n !== T.trailN) { T.trailN = n; T.trail.geometry.setFromPoints(n > 1 ? trail.map(q => toV3(q[0], q[1], 0.09)) : []); }
      const route = this.store.route(id);
      if (route && route.length) { T.route.geometry.setFromPoints([toV3(p.x, p.y, 0.11), ...route.map(q => toV3(q[0], q[1], 0.11))]); T.route.computeLineDistances(); T.route.visible = true; }
      else T.route.visible = false;
    }
    // tasks
    const seen = new Set();
    for (const t of tasksNow) {
      const m = this._taskMark(t); seen.add(t.id);
      const on = this.selected && this.selected.type === 'task' && this.selected.id === t.id;
      m.disc.material.opacity = on ? 0.42 : 0.2;
      const d = this.camera.position.distanceTo(m.icon.position), s = clamp(d * 0.022, 0.4, 7);
      m.icon.scale.set(s * m.icon.userData.aspect, s, 1);
    }
    for (const [id, m] of this.taskMarks) if (!seen.has(id)) { this.overlay.remove(m.disc, m.edge, m.icon); this.taskMarks.delete(id); }
    // camera
    if (this._goal) {
      const g = this._goal; g.k = Math.min(1, g.k + dt * 2.2); const e = g.k * g.k * (3 - 2 * g.k);
      c.target.lerpVectors(g.from.t, g.t, e);
      let dy = ((g.yaw - g.from.yaw + 540) % 360) - 180; c.yaw = g.from.yaw + dy * e;
      c.pitch = g.from.pitch + (g.pitch - g.from.pitch) * e; c.dist = g.from.dist + (g.dist - g.from.dist) * e;
      if (g.k >= 1) this._goal = null;
    }
    if (c.follow) {
      const p = this.store.pose(c.follow);
      if (p) { const want = toV3(p.x, p.y, 1.0); if (this._goal) this._goal.t.copy(want); else c.target.lerp(want, 1 - Math.exp(-dt * 8)); }
      else { c.follow = null; this.preset('whole_farm'); }
    }
    this._clampCam(); this._place();
    // An onboard view replaces the observer's camera with the fixed mount.
    // Sensor imagery carries no observer aids: no labels, rings, task discs,
    // routes or trails (the overlay group), and no foliage cut-away.
    let sensor = null;
    if (this.onboard) {
      sensor = this._sensorCamera(this.camera, this.onboard.id, this.onboard.mount);
      if (!sensor) { const lost = this.onboard; this._leaveOnboard(); this.preset('whole_farm', null, true); if (this.hooks.onOnboardLost) this.hooks.onOnboardLost(lost); }
    }
    this.overlay.visible = this.overlays && !sensor;
    // foliage cut-away: towards the followed or selected tractor
    const watch = !sensor && (c.follow || (this.selected && this.selected.type === 'tractor' && this.selected.id));
    const wp = watch && this.store.pose(watch);
    if (wp) { this.focus.value.copy(toV3(wp.x, wp.y, 1.2)); this.eye.value.copy(this.camera.position); this.cutOn.value = 1; } else this.cutOn.value = 0;
    // level of detail per vegetation tile
    for (const set of this.lodSets) {
      const d = Math.max(0, this.camera.position.distanceTo(set.centre) - set.radius);
      let lvl = this.lowCost ? (d < LOD_NEAR * 0.6 ? 1 : 2) : d < LOD_NEAR ? 0 : d < LOD_MID ? 1 : 2;
      lvl = Math.min(lvl, set.levels.length - 1);
      if (set.level !== lvl) { set.level = lvl; set.levels.forEach((ms, i) => { for (const m of ms) m.visible = i === lvl; }); }
    }
    // the sun's shadow box follows what is being looked at
    const reach = sensor ? 45 : clamp(c.dist * 1.1, 30, 220), sh = this.sun.shadow.camera;
    const lookAt = sensor ? toV3(sensor.pose.x, sensor.pose.y, 0) : c.target;
    this.sun.target.position.copy(lookAt);
    this.sun.position.copy(lookAt).add(new THREE.Vector3(-0.45, 0.8, 0.35).multiplyScalar(reach * 2));
    if (sh.right !== reach) { sh.left = -reach; sh.right = reach; sh.top = reach; sh.bottom = -reach; sh.near = 1; sh.far = reach * 5; sh.updateProjectionMatrix(); }
    if (sensor) {
      // the mount's own aspect ratio, letterboxed: the picture is never stretched
      const a = sensor.mount.width_px / sensor.mount.height_px, vw = Math.min(this.w, this.h * a), vh = vw / a;
      this.renderer.setScissorTest(false); this.renderer.setClearColor(0x000000, 1); this.renderer.clear();
      this.renderer.setViewport((this.w - vw) / 2, (this.h - vh) / 2, vw, vh);
      this.renderer.setScissor((this.w - vw) / 2, (this.h - vh) / 2, vw, vh); this.renderer.setScissorTest(true);
    }
    this.renderer.render(this.scene, this.camera);
    this._frames++;
    if (now - this._fpsAt >= 1000) { this.fps = this._frames * 1000 / (now - this._fpsAt); this._frames = 0; this._fpsAt = now; }
  }
  snapshotBlob() { this._frame(); return new Promise(res => this.canvas.toBlob(res, 'image/png')); }
  /* One frame through a mount at the mount's OWN resolution, with nothing but
     the scene in it: {width, height, canvas}.  Rendered off screen, so it does
     not disturb what this browser is showing.  null when the tractor or the
     mount is not there. */
  renderMount(id, mountId) {
    if (!this._ready) return null;
    this._frame();                                           // poses and levels of detail are current
    const cam = new THREE.PerspectiveCamera(), sensor = this._sensorCamera(cam, id, mountId);
    if (!sensor) return null;
    const w = sensor.mount.width_px, h = sensor.mount.height_px;
    const target = new THREE.WebGLRenderTarget(w, h, {samples: 4, colorSpace: THREE.SRGBColorSpace});
    const was = {overlay: this.overlay.visible, cut: this.cutOn.value};
    this.overlay.visible = false; this.cutOn.value = 0;
    this.renderer.setScissorTest(false);
    this.renderer.setRenderTarget(target); this.renderer.render(this.scene, cam);
    const px = new Uint8Array(w * h * 4); this.renderer.readRenderTargetPixels(target, 0, 0, w, h, px);
    this.renderer.setRenderTarget(null); target.dispose();
    this.overlay.visible = was.overlay; this.cutOn.value = was.cut;
    const canvas = document.createElement('canvas'); canvas.width = w; canvas.height = h;
    const g = canvas.getContext('2d'), img = g.createImageData(w, h);
    for (let y = 0; y < h; y++) img.data.set(px.subarray((h - 1 - y) * w * 4, (h - y) * w * 4), y * w * 4);   // GL rows are bottom-up
    g.putImageData(img, 0, 0);
    if (!this._running) this._frame();
    return {width: w, height: h, canvas, mount: mountId, tractor: id};
  }
  mountBlob(id, mountId) { const r = this.renderMount(id, mountId); return r ? new Promise(res => r.canvas.toBlob(res, 'image/png')) : Promise.resolve(null); }
  stats() { const i = this.renderer.info.render; return {fps: +this.fps.toFixed(1), calls: i.calls, triangles: i.triangles}; }
}
