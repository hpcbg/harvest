/* HARVEST Live Farm — the browser's own view of the farm.

   Two things live here, both free of any dependency:

     FarmStore  the farm layout (fetched once per profile) and the live state
                (GET /api/simulator/state), kept as short time-stamped pose
                buffers so a viewer can draw BETWEEN reports.
     MapView    a Canvas 2D map of that farm: the fallback when WebGL is not
                available, lost or switched off, and a view in its own right.

   WHAT IS DRAWN IS WHAT WAS REPORTED.  Positions come from the engine of the
   current session; a pose is interpolated between two received reports and is
   never extrapolated past the newest one.  When reports stop, the vehicles
   stop where they were last seen and the view says the state is stale.  With
   no session the tractors stand at their CONFIGURED home positions and the
   view is labelled a preview.

   This module only ever sends GET requests.

   Frame (see harvest_integrations/farm/conventions.py): metres, x east,
   y north, heading in degrees counter-clockwise from +x.  On the map
   (u, v) = (x, -y): north is up.
*/

export const TASK_STYLE = {
  pending:   {color: '#8C949E', symbol: '○', label: 'Pending'},
  assigned:  {color: '#FA9E0D', symbol: '→', label: 'Assigned'},
  active:    {color: '#26F24D', symbol: '▶', label: 'Working'},
  completed: {color: '#1A4D24', symbol: '✓', label: 'Completed'},
  deferred:  {color: '#D9731A', symbol: '⏸', label: 'Deferred'},
  missed:    {color: '#E61F1F', symbol: '✕', label: 'Missed'},
};
export const ACTIVITY_COLOR = {idle: '#8C949E', travelling: '#FA9E0D', working: '#26F24D',
  charging: '#338CF2', blocked: '#E61F1F'};
export const FLEET_COLORS = ['#19B5A5', '#E8590C', '#7048E8', '#D6336C', '#2F9E44', '#1971C2'];

const RENDER_DELAY_S = 0.35;      // draw this far behind the newest report, so there are two to blend
const STALE_AFTER_S = 3.0;
const TRAIL_STEP_M = 0.75, TRAIL_MAX = 1500;

const wrapDeg = a => ((a + 180) % 360 + 360) % 360 - 180;
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/* The reported trailer at the moment a pose is drawn for.

   The engine computes the trailer once per simulation step and reports it with
   the tractor.  A pose drawn BETWEEN two reports blends the two reported
   trailer headings by the same fraction as the tractor's own -- nothing is
   eased, delayed or derived here, and with one report the trailer is exactly
   as reported.  `angle` is the signed hitch angle that goes with the drawn
   heading (tractor heading - trailer yaw; positive in a left turn). */
export function trailerOf(rowA, rowB, k, heading) {
  const b = rowB && rowB.trailer;
  if (!b || b.attachment !== 'attached' || typeof b.yaw_deg !== 'number') {
    return b ? {attached: false, attachment: b.attachment, reason: b.reason || null, implement: b.implement} : null;
  }
  const a = rowA && rowA.trailer && rowA.trailer.attachment === 'attached' && typeof rowA.trailer.yaw_deg === 'number' ? rowA.trailer : b;
  const yaw = a.yaw_deg + wrapDeg(b.yaw_deg - a.yaw_deg) * k;
  const sa = a.wheel_spin_rad || [0, 0], sb = b.wheel_spin_rad || sa;
  return {attached: true, attachment: 'attached', implement: b.implement, source: b.source || null,
    yaw, angle: wrapDeg(heading - yaw), reported: b.hitch_angle_deg, atLimit: !!b.at_limit, reason: b.reason || null,
    spin: [lerp(sa[0], sb[0], k), lerp(sa[1], sb[1], k)]};
}
/* Tractor-local (forward, left) -> world, for a drawn pose. */
export function localToWorld(p, fwd, left) {
  const r = p.h * Math.PI / 180, c = Math.cos(r), s = Math.sin(r);
  return [p.x + c * fwd - s * left, p.y + s * fwd + c * left];
}

/* ───────────────────────────── FarmStore ───────────────────────────── */
export class FarmStore {
  constructor({url, fetcher}) {
    this.url = url;                                // path -> absolute URL
    this.fetcher = fetcher || ((u, o) => fetch(u, Object.assign({cache: 'no-store', credentials: 'same-origin'}, o || {})));
    this.layouts = new Map();
    this.layout = null;
    this.state = null;                             // last /api/simulator/state document
    this.session = null;
    this.buffers = new Map();                      // id -> [{t, x, y, h, row}]
    this.trails = new Map();                       // id -> [[x, y], ...]   (received poses only)
    this.odometer = new Map();                     // id -> metres travelled (for wheel rotation)
    this.clockOffset = null;                       // performance.now()/1000 - sim time of newest report
    this.newest = 0;
    this.receivedAt = 0;
    this.fails = 0;
    this.listeners = new Set();
    this._timer = null; this._ctl = null; this._on = false;
    this.fastMs = 200; this.slowMs = 1000;
  }
  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  _emit(what) { for (const fn of this.listeners) { try { fn(what); } catch (_) { /* a listener must not stop the poll */ } } }

  async loadLayout(profile) {
    const key = profile || 'active';
    if (key !== 'active' && this.layouts.has(key)) return this.layouts.get(key);
    const r = await this.fetcher(this.url('api/farm/layout?profile=' + encodeURIComponent(key)));
    if (!r.ok) throw new Error('layout HTTP ' + r.status);
    const doc = await r.json();
    this.layouts.set(doc.profile && doc.profile.id || key, doc);
    return doc;
  }
  setLayout(layout) {
    if (this.layout && layout && this.layout.fingerprint === layout.fingerprint) return;
    this.layout = layout;
    this._emit('layout');
  }

  start() { if (this._on) return; this._on = true; this._poll(); }
  stop() {
    this._on = false; clearTimeout(this._timer); this._timer = null;
    if (this._ctl) { this._ctl.abort(); this._ctl = null; }
  }
  async _poll() {
    clearTimeout(this._timer);
    if (!this._on) return;
    const ctl = this._ctl = new AbortController();
    const kill = setTimeout(() => ctl.abort(), 4000);
    try {
      const r = await this.fetcher(this.url('api/simulator/state'), {signal: ctl.signal});
      if (!r.ok) throw new Error('state HTTP ' + r.status);
      this.ingest(await r.json());
      this.fails = 0;
    } catch (e) {
      if (!this._on) return;
      this.fails++;
      this._emit('error');
    } finally {
      clearTimeout(kill);
      if (this._ctl === ctl) this._ctl = null;
      if (this._on) {
        const live = this.state && this.state.session && !this.state.stale;
        const wait = this.fails ? Math.min(8000, this.slowMs * Math.pow(1.7, this.fails)) : (live ? this.fastMs : this.slowMs);
        this._timer = setTimeout(() => this._poll(), wait);
      }
    }
  }

  /* One state document.  Reports are numbered: an older one than we hold is
     dropped.  A lower number with a later time is a server that was restarted
     under a running engine and counts from one again. */
  ingest(doc) {
    const now = performance.now() / 1000;
    if (doc.session !== this.session) {            // another session: nothing carries over
      this.session = doc.session || null;
      this.buffers.clear(); this.trails.clear(); this.odometer.clear();
      this.clockOffset = null; this.newest = 0;
      this._lastSeq = null;
    }
    const prevSeq = this._lastSeq;
    this.state = doc;
    this.receivedAt = now;
    const t = typeof doc.sim_time_unix === 'number' ? doc.sim_time_unix : now;
    if (doc.session && doc.seq != null && doc.seq !== prevSeq && (prevSeq == null || doc.seq > prevSeq || t > this.newest)) {
      this._lastSeq = doc.seq;
      // The age the server measured tells us how old this report already is.
      const age = typeof doc.age_s === 'number' ? doc.age_s : 0;
      const offset = (now - age) - t;
      this.clockOffset = this.clockOffset == null ? offset : Math.min(this.clockOffset + 0.002, offset);
      this.newest = Math.max(this.newest, t);
      for (const [id, e] of Object.entries(doc.entities || {})) {
        if (!Array.isArray(e.pose)) continue;
        let buf = this.buffers.get(id);
        if (!buf) this.buffers.set(id, buf = []);
        const last = buf[buf.length - 1];
        let h = typeof e.heading_deg === 'number' ? e.heading_deg : (last ? last.h : 90);
        if (last && typeof e.heading_deg !== 'number') {
          const dx = e.pose[0] - last.x, dy = e.pose[1] - last.y;
          if (Math.hypot(dx, dy) > 0.05) h = Math.atan2(dy, dx) * 180 / Math.PI;
        }
        if (last && t <= last.t) continue;
        /* How often this engine reports, measured: the draw delay follows it,
           so a slower reporter (Isaac over ROS) is still blended, not stepped. */
        if (last && t - last.t < 3) this.interval = this.interval == null ? t - last.t
          : this.interval * 0.8 + (t - last.t) * 0.2;
        buf.push({t, x: e.pose[0], y: e.pose[1], h, row: e});
        if (buf.length > 40) buf.splice(0, buf.length - 40);
        if (last) this.odometer.set(id, (this.odometer.get(id) || 0) + Math.hypot(e.pose[0] - last.x, e.pose[1] - last.y));
        let trail = this.trails.get(id);
        if (!trail) this.trails.set(id, trail = []);
        const tip = trail[trail.length - 1];
        if (!tip || Math.hypot(tip[0] - e.pose[0], tip[1] - e.pose[1]) >= TRAIL_STEP_M) {
          trail.push([e.pose[0], e.pose[1]]);
          if (trail.length > TRAIL_MAX) trail.splice(0, trail.length - TRAIL_MAX);
        }
      }
    }
    this._emit('state');
  }

  get live() { return !!(this.state && this.state.session && Object.keys(this.state.entities || {}).length); }
  /* Seconds since the newest report was produced; null with no session. */
  age() {
    if (!this.live || this.clockOffset == null) return null;
    return performance.now() / 1000 - this.clockOffset - this.newest;
  }
  get stale() { const a = this.age(); return a == null ? false : a > STALE_AFTER_S; }

  renderDelay() { return Math.min(1.5, Math.max(RENDER_DELAY_S, (this.interval || 0) * 1.4)); }

  tractorIds() {
    const ids = new Set((this.layout && this.layout.tractors || []).map(t => t.id));
    for (const id of this.buffers.keys()) ids.add(id);
    return [...ids].sort();
  }
  fleetColor(id) { const i = this.tractorIds().indexOf(id); return FLEET_COLORS[(i < 0 ? 0 : i) % FLEET_COLORS.length]; }

  /* Where a tractor is drawn now.  `source` says why: 'live' (between two
     reports), 'held' (the newest report, reports have stopped) or 'preview'
     (its configured home; nothing is running). */
  pose(id) {
    const buf = this.buffers.get(id);
    if (!buf || !buf.length || !this.live) {
      const home = (this.layout && this.layout.tractors || []).find(t => t.id === id);
      if (!home) return null;
      return {x: home.home[0], y: home.home[1], h: 90, source: 'preview', row: null, odo: 0};
    }
    const odo = this.odometer.get(id) || 0;
    const t = performance.now() / 1000 - this.clockOffset - this.renderDelay();
    const last = buf[buf.length - 1];
    if (t >= last.t) return {x: last.x, y: last.y, h: last.h, row: last.row, odo,
      source: this.stale ? 'held' : 'live', trailer: trailerOf(last.row, last.row, 1, last.h)};
    for (let i = buf.length - 2; i >= 0; i--) {
      const a = buf[i];
      if (t >= a.t) {
        const b = buf[i + 1], k = (t - a.t) / Math.max(1e-6, b.t - a.t);
        const seg = Math.hypot(b.x - a.x, b.y - a.y);
        const h = a.h + wrapDeg(b.h - a.h) * k;
        return {x: lerp(a.x, b.x, k), y: lerp(a.y, b.y, k), h,
          row: b.row, source: 'live', odo: odo - this._tail(buf, i + 1) - seg * (1 - k),
          trailer: trailerOf(a.row, b.row, k, h)};
      }
    }
    const first = buf[0];
    return {x: first.x, y: first.y, h: first.h, row: first.row, source: 'live', odo,
      trailer: trailerOf(first.row, first.row, 1, first.h)};
  }
  /* The onboard camera mounts (farm/sensors.py), as the layout carries them. */
  sensors() { return (this.layout && this.layout.sensors) || null; }
  trailerSpec() { return (this.layout && this.layout.trailer) || null; }
  _tail(buf, from) { let d = 0; for (let i = from + 1; i < buf.length; i++) d += Math.hypot(buf[i].x - buf[i - 1].x, buf[i].y - buf[i - 1].y); return d; }

  tasks() {
    const rows = this.state && this.state.session && this.state.tasks && this.state.tasks.rows;
    if (rows && rows.length) return rows.map(r => ({id: r.id, name: r.name, state: r.state,
      x: Array.isArray(r.location) ? +r.location[0] : NaN, y: Array.isArray(r.location) ? +r.location[1] : NaN, row: r, live: true}))
      .filter(t => isFinite(t.x) && isFinite(t.y));
    // No session (stopped): the configured task list, drawn as "pending" -- never the
    // states a farm day that has ended left behind.
    return (this.layout && this.layout.tasks_static || []).map(t => ({id: t.id, name: t.name,
      state: 'pending', x: t.location[0], y: t.location[1], row: null, live: false}));
  }
  route(id) { const r = this.live && this.state.routes && this.state.routes[id]; return Array.isArray(r) ? r : null; }
  workRadius() { return (this.layout && +this.layout.work_radius_m) || 6; }

  /* A plain description of one tractor, for the selection card and the list. */
  describeTractor(id) {
    const p = this.pose(id) || {}, row = p.row || {};
    const fleet = this.state && this.state.fleet && this.state.fleet.tractors && this.state.fleet.tractors[id];
    const tasks = (this.state && this.state.tasks && this.state.tasks.rows) || [];
    const task = tasks.find(t => t.assigned_tractor === id && (t.state === 'assigned' || t.state === 'active'));
    return {id, source: p.source || 'unknown', x: p.x, y: p.y, trailer: p.trailer || null,
      blockedReason: row.blocked ? (row.blocked_reason || null) : null,
      activity: row.blocked ? 'blocked' : (row.activity || (p.source === 'preview' ? 'parked' : 'idle')),
      speed: row.speed_mps, soc: fleet ? fleet.soc_pct : null, charging: !!(fleet && fleet.charging) || !!row.charging,
      energy: fleet ? fleet.energy_kwh : null, use: (fleet && fleet.energy_use) || null,
      task: task || null, distance: row.distance_to_task_m};
  }
}

/* ───────────────────────────── MapView ─────────────────────────────── */
const MAP = {
  meadow: '#5f8a4b', lane: '#6f9c56', vine_strip: '#6b5a3c', track: '#b9ac92', yard: '#a9a394',
  bay: '#8d897c', drain: '#4d6b52', canopy: '#2f6b2a', canopyEdge: '#245521', post: '#6d5f4a',
  hedge: '#2c5a2b', tree: '#244d24', building: '#c9c4b6', roof: '#8a5a44', pv: '#1d3557',
  water: '#3b83bd', label: 'rgba(20,24,18,.86)',
};

export class MapView {
  constructor(host, store, hooks) {
    this.kind = 'map';
    this.host = host; this.store = store; this.hooks = hooks || {};
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'fv-canvas';
    this.canvas.setAttribute('aria-hidden', 'true');
    host.appendChild(this.canvas);
    this.ctx = this.canvas.getContext('2d');
    this.cam = {x: 0, y: 0, scale: 1, follow: null, preset: 'whole_farm'};
    this.onboard = null;                           // {id, mount}: shown as a frustum, never as a picture
    this.overlays = true; this.selected = null; this.hover = null;
    this.lowCost = false;
    this._static = null; this._staticKey = '';
    this._raf = 0; this._running = false; this._frames = 0; this._fpsAt = performance.now(); this.fps = 0;
    this._bind();
    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(host);
    this.resize();
    this.reset();
  }
  destroy() {
    this.stop(); this._ro.disconnect(); this._unbind();
    this.canvas.remove();
  }
  start() { if (this._running) return; this._running = true; const loop = () => { if (!this._running) return; this.draw(); this._raf = requestAnimationFrame(loop); }; this._raf = requestAnimationFrame(loop); }
  stop() { this._running = false; cancelAnimationFrame(this._raf); }
  setOverlays(on) { this.overlays = !!on; }
  setLowCost(on) { this.lowCost = !!on; this._static = null; }
  setSelection(sel) { this.selected = sel; }
  layoutChanged() { this._static = null; this.reset(); }

  resize() {
    const r = this.host.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
    this.w = Math.max(50, r.width); this.h = Math.max(50, r.height); this.dpr = dpr;
    this.canvas.width = Math.round(this.w * dpr); this.canvas.height = Math.round(this.h * dpr);
    this.canvas.style.width = this.w + 'px'; this.canvas.style.height = this.h + 'px';
    this._static = null;
    if (this.cam.preset === 'whole_farm' && !this._moved) this._fit(this._bounds(), 0.06);
  }
  _bounds() { const L = this.store.layout; return L ? L.bounds : [0, 0, 100, 100]; }
  _fit(rect, pad) {
    const w = rect[2] - rect[0], h = rect[3] - rect[1];
    this.cam.scale = Math.min(this.w / (w * (1 + 2 * pad)), this.h / (h * (1 + 2 * pad)));
    this.cam.x = (rect[0] + rect[2]) / 2; this.cam.y = (rect[1] + rect[3]) / 2;
  }
  /* world <-> screen (CSS pixels) */
  toScreen(x, y) { return [this.w / 2 + (x - this.cam.x) * this.cam.scale, this.h / 2 - (y - this.cam.y) * this.cam.scale]; }
  toWorld(sx, sy) { return [this.cam.x + (sx - this.w / 2) / this.cam.scale, this.cam.y - (sy - this.h / 2) / this.cam.scale]; }
  _clampCam() {
    const b = this._bounds(), pad = 12;
    this.cam.x = clamp(this.cam.x, b[0] - pad, b[2] + pad); this.cam.y = clamp(this.cam.y, b[1] - pad, b[3] + pad);
    const whole = Math.min(this.w / (b[2] - b[0]), this.h / (b[3] - b[1]));
    this.cam.scale = clamp(this.cam.scale, whole * 0.5, 60);
  }

  /* ── presets: the same names as the Isaac camera, applied locally ── */
  reset() { this._moved = false; this.preset('whole_farm'); }
  preset(name, target) {
    const L = this.store.layout; if (!L) return false;
    if (name === 'onboard') {
      // A map is not a camera image.  The map follows the tractor and draws
      // the mount's field of view; the page explains that RGB needs the 3D view.
      const S = this.store.sensors(), want = target || {};
      if (!S || !S.mounts[want.mount] || !this.store.pose(want.id)) return false;
      this.onboard = {id: want.id, mount: want.mount};
      this.cam.follow = want.id; this.cam.preset = 'onboard'; this.cam.target = want.id;
      this.cam.scale = Math.max(this.cam.scale, Math.min(this.w, this.h) / 40);
      this._clampCam(); this._changed();
      return true;
    }
    this.onboard = null;
    this.cam.follow = null; this.cam.preset = name; this.cam.target = target || null;
    if (name === 'whole_farm' || name === 'top_down') { this._moved = false; this._fit(L.bounds, 0.06); }
    else if (name === 'charging_depot') { const y = L.yard && L.yard.rect; if (y) this._fit(y, 0.25); }
    else if (name === 'orchard_row') {
      const t = (L.camera_targets || []).find(c => c.kind === 'orchard_row' && (c.parcel === target || c.id === 'orchard_row:' + target)) || (L.camera_targets || []).find(c => c.kind === 'orchard_row');
      if (!t) return false;
      this.cam.x = t.pos[0]; this.cam.y = t.pos[1]; this.cam.scale = Math.min(this.w, this.h) / 34;
    } else if (name === 'follow_tractor') { this.cam.follow = target; this.cam.scale = Math.max(this.cam.scale, Math.min(this.w, this.h) / 55); }
    else if (name === 'task_zone') {
      const t = this.store.tasks().find(x => x.id === target); if (!t) return false;
      this.cam.x = t.x; this.cam.y = t.y; this.cam.scale = Math.min(this.w, this.h) / 44;
    } else return false;
    this._clampCam();
    this._changed();
    return true;
  }
  describe() { return {preset: this.cam.preset, target: this.cam.target, follow: this.cam.follow, adjusted: !!this._moved,
    onboard: this.onboard ? {id: this.onboard.id, mount: this.onboard.mount, rgb: false} : null}; }
  _changed() { if (this.hooks.onCamera) this.hooks.onCamera(this.describe()); }
  zoomAt(factor, sx, sy) {
    const before = this.toWorld(sx, sy);
    this.cam.scale *= factor; this._clampCam();
    if (!this.cam.follow) { const after = this.toWorld(sx, sy); this.cam.x += before[0] - after[0]; this.cam.y += before[1] - after[1]; this._clampCam(); }
    this._moved = true; this._changed();
  }
  panBy(dxPx, dyPx) {          // the grabbed point follows the pointer; leaves follow where it is
    if (this.cam.follow) { this.cam.follow = null; this.cam.preset = 'free'; this.onboard = null; }
    this.cam.x -= dxPx / this.cam.scale; this.cam.y += dyPx / this.cam.scale;
    this._clampCam(); this._moved = true; this._changed();
  }
  focusAt(sx, sy) {            // centre there, same zoom (the map has no angle to keep)
    const w = this.toWorld(sx, sy);
    this.cam.follow = null; this.cam.preset = 'free'; this.cam.x = w[0]; this.cam.y = w[1];
    this._clampCam(); this._moved = true; this._changed();
  }
  nudge(kind, amount) {
    if (kind === 'pan') this.panBy(-amount[0] * this.w, -amount[1] * this.h);
    else if (kind === 'zoom') this.zoomAt(1 / amount, this.w / 2, this.h / 2);
    else if (kind === 'yaw') this.panBy(-amount * 4, 0);
    else if (kind === 'pitch') this.panBy(0, amount * 4);
  }

  /* ── pointer and keyboard: all local, nothing is sent anywhere ── */
  _bind() {
    const c = this.canvas; let drag = null;
    const pos = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    this._h = {
      down: e => {
        if (e.pointerType === 'mouse' && e.button > 2) return;
        const p = pos(e);
        drag = {id: e.pointerId, x: p[0], y: p[1], sx: p[0], sy: p[1], moved: false};
        try { c.setPointerCapture(e.pointerId); } catch (_) { /* capture is a nicety */ }
      },
      move: e => {
        const p = pos(e);
        if (!drag || e.pointerId !== drag.id) { this._hover(p); return; }
        if (!drag.moved && Math.hypot(p[0] - drag.sx, p[1] - drag.sy) < 4) return;      // a click, not a drag
        drag.moved = true; c.classList.add('dragging');
        this.panBy(p[0] - drag.x, p[1] - drag.y);
        drag.x = p[0]; drag.y = p[1];
      },
      up: e => {
        if (!drag || e.pointerId !== drag.id) return;
        const was = drag; drag = null; c.classList.remove('dragging');
        try { c.releasePointerCapture(e.pointerId); } catch (_) { /* already released */ }
        if (!was.moved && e.type === 'pointerup' && e.button === 0) this._click(pos(e));
      },
      cancel: () => { drag = null; c.classList.remove('dragging'); },
      wheel: e => { e.preventDefault(); const p = pos(e); this.zoomAt(Math.exp(-clamp(e.deltaY, -120, 120) * 0.0022), p[0], p[1]); },
      dbl: e => { const p = pos(e); if (!this.pick(p[0], p[1])) this.focusAt(p[0], p[1]); },
      menu: e => e.preventDefault(),
      leave: () => { if (this.hover) { this.hover = null; } },
    };
    c.addEventListener('pointerdown', this._h.down); c.addEventListener('pointermove', this._h.move);
    c.addEventListener('pointerup', this._h.up); c.addEventListener('pointercancel', this._h.cancel);
    c.addEventListener('lostpointercapture', this._h.cancel);
    c.addEventListener('wheel', this._h.wheel, {passive: false});
    c.addEventListener('dblclick', this._h.dbl); c.addEventListener('contextmenu', this._h.menu);
    c.addEventListener('pointerleave', this._h.leave);
    window.addEventListener('blur', this._h.cancel);
  }
  _unbind() { window.removeEventListener('blur', this._h.cancel); }
  cancelGesture() { this._h.cancel(); }
  _hover(p) { const hit = this.pick(p[0], p[1]); this.hover = hit; this.canvas.style.cursor = hit ? 'pointer' : ''; }
  _click(p) { const hit = this.pick(p[0], p[1]); if (this.hooks.onSelect) this.hooks.onSelect(hit); }
  pick(sx, sy) {
    let best = null, bestD = 18;
    for (const id of this.store.tractorIds()) {
      const p = this.store.pose(id); if (!p) continue;
      const s = this.toScreen(p.x, p.y), d = Math.hypot(s[0] - sx, s[1] - sy);
      if (d < bestD) { best = {type: 'tractor', id}; bestD = d; }
    }
    if (best || !this.overlays) return best;
    for (const t of this.store.tasks()) {
      const s = this.toScreen(t.x, t.y), d = Math.hypot(s[0] - sx, s[1] - sy);
      if (d < Math.max(14, this.store.workRadius() * this.cam.scale) && d < 60 && (!best || d < bestD)) { best = {type: 'task', id: t.id}; bestD = d; }
    }
    return best;
  }
  /* Screen position of a world point, for the test hooks and the labels. */
  screenOf(type, id) {
    if (type === 'tractor') { const p = this.store.pose(id); return p ? this.toScreen(p.x, p.y) : null; }
    const t = this.store.tasks().find(x => x.id === id); return t ? this.toScreen(t.x, t.y) : null;
  }

  /* ── drawing ── */
  _rect(ctx, r) { const a = this.toScreen(r[0], r[3]), b = this.toScreen(r[2], r[1]); ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); }
  _drawStatic() {
    const L = this.store.layout, key = [L.fingerprint, this.cam.x.toFixed(2), this.cam.y.toFixed(2), this.cam.scale.toFixed(4), this.w, this.h, this.lowCost].join('|');
    if (this._static && this._staticKey === key) return;
    if (!this._static) { this._static = document.createElement('canvas'); }
    const cv = this._static; cv.width = this.canvas.width; cv.height = this.canvas.height;
    const ctx = cv.getContext('2d'); ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this._staticKey = key;
    const s = this.cam.scale;
    ctx.fillStyle = '#41603a'; ctx.fillRect(0, 0, this.w, this.h);
    const order = ['meadow', 'drain', 'lane', 'track', 'yard', 'vine_strip', 'bay'];
    for (const kind of order) {
      ctx.fillStyle = MAP[kind] || '#777';
      for (const f of L.surfaces) if (f.kind === kind) this._rect(ctx, f.rect);
    }
    // bay markings
    ctx.strokeStyle = '#f5d76e'; ctx.lineWidth = Math.max(1, 0.14 * s);
    for (const f of L.surfaces) if (f.kind === 'bay') { const a = this.toScreen(f.rect[0], f.rect[3]), b = this.toScreen(f.rect[2], f.rect[1]); ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); }
    // vine rows: the canopy band over each trellis line
    const cw = (L.design && L.design.canopy_width_m) || 2.4;
    for (const row of L.rows) {
      const a = this.toScreen(row.x0, row.y + cw / 2), b = this.toScreen(row.x1, row.y - cw / 2);
      ctx.fillStyle = row.agrivoltaic ? '#2c5f4a' : MAP.canopy;
      ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
    }
    const I = L.instances || {};
    if (s > 2.2 && !this.lowCost) {              // close enough to see individual vines and posts
      ctx.fillStyle = MAP.canopyEdge;
      for (const v of I.vine || []) { const p = this.toScreen(v[0], v[1]); ctx.beginPath(); ctx.arc(p[0], p[1], 1.25 * s * v[4], 0, 6.283); ctx.fill(); }
      ctx.fillStyle = MAP.post;
      for (const v of (I.trellis_post || []).concat(I.trellis_end || [])) { const p = this.toScreen(v[0], v[1]); ctx.fillRect(p[0] - 0.12 * s, p[1] - 0.12 * s, 0.24 * s, 0.24 * s); }
    }
    for (const row of L.rows) if (row.agrivoltaic) {      // elevated panels: a study overlay
      const a = this.toScreen(row.x0, row.y + 1.6), b = this.toScreen(row.x1, row.y - 1.6);
      ctx.fillStyle = 'rgba(29,53,87,.62)'; ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]);
    }
    ctx.fillStyle = MAP.hedge; for (const v of I.hedge || []) { const p = this.toScreen(v[0], v[1]); ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(1, 1.1 * s), 0, 6.283); ctx.fill(); }
    ctx.fillStyle = MAP.tree; for (const v of I.tree || []) { const p = this.toScreen(v[0], v[1]); ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(1.5, 2.6 * s * v[4]), 0, 6.283); ctx.fill(); }
    // buildings and equipment, from the same collision footprints the engines use
    for (const c of L.collision || []) {
      if (c.kind === 'trellis') continue;
      const p = this.toScreen(c.pos[0], c.pos[1]);
      ctx.save(); ctx.translate(p[0], p[1]); ctx.rotate(-(c.yaw_deg || 0) * Math.PI / 180);
      ctx.fillStyle = c.kind === 'pv_table' || c.kind === 'pv_array' ? MAP.pv : c.kind === 'water_tank' ? MAP.water : c.kind === 'shed' ? MAP.roof : MAP.building;
      ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.lineWidth = 1;
      if (c.type === 'cylinder') { ctx.beginPath(); ctx.arc(0, 0, Math.max(2, c.radius * s), 0, 6.283); ctx.fill(); ctx.stroke(); }
      else { const w = Math.max(2, c.size[0] * s), h = Math.max(2, c.size[1] * s); ctx.fillRect(-w / 2, -h / 2, w, h); ctx.strokeRect(-w / 2, -h / 2, w, h); }
      ctx.restore();
    }
    // names, only when there is room for them
    if (s > 1.4) {
      ctx.font = '600 11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const tag = (text, x, y) => { const p = this.toScreen(x, y), w = ctx.measureText(text).width + 10; ctx.fillStyle = MAP.label; ctx.fillRect(p[0] - w / 2, p[1] - 9, w, 18); ctx.fillStyle = '#f2efe2'; ctx.fillText(text, p[0], p[1]); };
      for (const p of L.parcels) if ((p.rows || []).length) tag(p.name, (p.rect[0] + p.rect[2]) / 2, p.rect[3] - 3 / Math.max(1, s / 4));
      if (s > 5) for (const b of (L.depot && L.depot.bays) || []) tag(b.id.replace('charger_', 'Bay '), b.pad[0], b.pad[1] - b.size[1] / 2 - 2.2);
      else if (L.depot && L.depot.bays && L.depot.bays.length) { const bs = L.depot.bays; tag('Charging bays', bs.reduce((a, b) => a + b.pad[0], 0) / bs.length, bs[0].pad[1] - bs[0].size[1] / 2 - 2.6); }
      // Equipment drawn over rows (the agrivoltaic canopy) has no single position:
      // it is labelled above the first row it covers.
      if (s > 3) for (const e of L.equipment || []) {
        const r0 = !e.pos && e.rows && e.rows.length ? (L.rows || []).find(r => r.id === e.rows[0] || r.id === (e.rows[0] && e.rows[0].id)) : null;
        const at = e.pos || (r0 ? [(r0.x0 + r0.x1) / 2, r0.y] : null);
        if (at) tag(e.label || e.kind, at[0], at[1] + 2.4);
      }
    }
  }
  /* The towed trailer, about its drawbar eye on the tractor's pin, at the
     reported heading: the same numbers Browser 3D and Isaac use. */
  _trailer(ctx, p, id) {
    const T = this.store.trailerSpec(); if (!T) return;
    const s = this.cam.scale, pin = localToWorld(p, T.tow_pin_local[0], 0), c = this.toScreen(pin[0], pin[1]);
    ctx.save(); ctx.translate(c[0], c[1]); ctx.rotate(-p.trailer.yaw * Math.PI / 180);
    if (p.source !== 'live') ctx.globalAlpha = 0.78;
    ctx.strokeStyle = '#3a3f44'; ctx.lineWidth = Math.max(1.5, 0.08 * s);
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(T.body_front_m * s, 0); ctx.stroke();                      // drawbar
    ctx.fillStyle = '#17191a';
    const wl = T.wheel_radius_m * 2 * s, ww = T.wheel_width_m * s, half = T.track_m / 2 * s;
    for (const sy of [-1, 1]) ctx.fillRect(T.axle_local[0] * s - wl / 2, sy * half - ww / 2, wl, ww);         // wheels
    const x0 = T.body_rear_m * s, bl = (T.body_front_m - T.body_rear_m) * s, bw = T.deck_width_m * s;
    ctx.fillStyle = '#8a5a2b'; ctx.fillRect(x0, -bw / 2, bl, bw);
    ctx.strokeStyle = this.store.fleetColor(id); ctx.lineWidth = Math.max(1.2, 0.08 * s); ctx.strokeRect(x0, -bw / 2, bl, bw);
    ctx.fillStyle = '#7fb04a'; ctx.fillRect(x0 + bl * 0.06, -bw * 0.4, bl * 0.4, bw * 0.8); ctx.fillRect(x0 + bl * 0.54, -bw * 0.4, bl * 0.4, bw * 0.8);
    ctx.restore();
    ctx.beginPath(); ctx.arc(c[0], c[1], Math.max(2.2, 0.09 * s), 0, 6.283);                                  // the pin
    ctx.fillStyle = p.trailer.atLimit ? '#E61F1F' : '#f5d76e'; ctx.fill(); ctx.strokeStyle = '#111'; ctx.lineWidth = 1; ctx.stroke();
  }
  /* Where the selected onboard camera is and what it sees: a wedge on the map. */
  _frustum(ctx) {
    const S = this.store.sensors(), p = this.store.pose(this.onboard.id), m = S && S.mounts[this.onboard.mount];
    if (!p || !m) return;
    const at = localToWorld(p, m.translation_m[0], m.translation_m[1]), c = this.toScreen(at[0], at[1]);
    const dir = (p.h + m.yaw_deg) * Math.PI / 180, half = m.hfov_deg / 2 * Math.PI / 180;
    const reach = Math.max(40, Math.min(m.pitch_deg < -25 ? 6 : 18, m.far_m) * this.cam.scale);
    ctx.save();
    ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.arc(c[0], c[1], reach, -(dir + half), -(dir - half)); ctx.closePath();
    ctx.fillStyle = 'rgba(255,214,102,.22)'; ctx.fill(); ctx.strokeStyle = '#ffd666'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.beginPath(); ctx.arc(c[0], c[1], 3.5, 0, 6.283); ctx.fillStyle = '#ffd666'; ctx.fill();
    const text = (m.label || this.onboard.mount) + ' · field of view';
    ctx.font = '600 10px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const tx = c[0] + Math.cos(dir) * (reach + 14), ty = c[1] - Math.sin(dir) * (reach + 14), w = ctx.measureText(text).width + 8;
    ctx.fillStyle = 'rgba(16,18,16,.82)'; ctx.fillRect(tx - w / 2, ty - 8, w, 16); ctx.fillStyle = '#ffd666'; ctx.fillText(text, tx, ty + 0.5);
    ctx.restore();
  }
  _tractor(ctx, p, id, V) {
    const s = this.cam.scale, c = this.toScreen(p.x, p.y), color = this.store.fleetColor(id);
    const len = Math.max(13, V.length_m * s), wid = Math.max(8, V.width_m * s);
    const act = p.row ? (p.row.blocked ? 'blocked' : p.row.activity) : null;
    ctx.save(); ctx.translate(c[0], c[1]); ctx.rotate(-p.h * Math.PI / 180);
    if (p.source !== 'live') ctx.globalAlpha = 0.78;
    // wheels (four equal ones), chassis, deck, the open frame over the seat
    ctx.fillStyle = '#17191a';
    const wl = len * 0.3, ww = wid * 0.24, ax = len * 0.28;
    for (const sx of [-1, 1]) for (const sy of [-1, 1]) ctx.fillRect(sx * ax - wl / 2, sy * (wid / 2 - ww / 2) - ww / 2, wl, ww);
    ctx.fillStyle = '#22272b'; ctx.fillRect(-len / 2, -wid * 0.3, len, wid * 0.6);
    ctx.fillStyle = '#eceff1'; ctx.fillRect(-len * 0.5, -wid * 0.36, len * 0.62, wid * 0.72);
    ctx.strokeStyle = color; ctx.lineWidth = Math.max(1.5, 0.12 * s); ctx.strokeRect(-len * 0.5, -wid * 0.36, len * 0.62, wid * 0.72);
    ctx.fillStyle = '#16304f'; ctx.fillRect(len * 0.14, -wid * 0.3, len * 0.26, wid * 0.6);
    ctx.fillStyle = color; ctx.beginPath(); ctx.moveTo(len / 2 + 3, 0); ctx.lineTo(len / 2 - 3, -wid * 0.22); ctx.lineTo(len / 2 - 3, wid * 0.22); ctx.closePath(); ctx.fill();
    ctx.restore();
    // activity ring, then the fleet id
    ctx.beginPath(); ctx.arc(c[0], c[1], Math.max(len, wid) * 0.62 + 4, 0, 6.283);
    ctx.strokeStyle = act ? (ACTIVITY_COLOR[act] || '#8C949E') : 'rgba(255,255,255,.55)';
    ctx.lineWidth = 2.5; if (p.source !== 'live') ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);
    const tag = id.replace('tractor_', 'T');
    ctx.font = '700 11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const tw = ctx.measureText(tag).width + 8, ty = c[1] - Math.max(len, wid) * 0.62 - 15;
    ctx.fillStyle = color; ctx.fillRect(c[0] - tw / 2, ty - 8, tw, 16);
    ctx.fillStyle = '#fff'; ctx.fillText(tag, c[0], ty + 0.5);
  }
  draw() {
    const L = this.store.layout, ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (!L) { ctx.fillStyle = '#101210'; ctx.fillRect(0, 0, this.w, this.h); return; }
    if (this.cam.follow) {
      const p = this.store.pose(this.cam.follow);
      if (p) { this.cam.x = p.x; this.cam.y = p.y; } else { this.cam.follow = null; this.onboard = null; this.cam.preset = 'whole_farm'; this._fit(L.bounds, 0.06); this._changed(); }
    }
    this._drawStatic();
    ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(this._static, 0, 0); ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    const s = this.cam.scale, sel = this.selected, R = this.store.workRadius();
    const ids = this.store.tractorIds();
    if (this.overlays) {
      // tasks: the work zone the simulator actually uses (a radius about the goal)
      for (const t of this.store.tasks()) {
        const st = TASK_STYLE[t.state] || TASK_STYLE.pending, c = this.toScreen(t.x, t.y), r = Math.max(7, R * s);
        const on = sel && sel.type === 'task' && sel.id === t.id;
        ctx.beginPath(); ctx.arc(c[0], c[1], r, 0, 6.283);
        ctx.fillStyle = st.color + (on ? '55' : '2b'); ctx.fill();
        ctx.lineWidth = on ? 3 : 1.5; ctx.strokeStyle = st.color; if (!t.live) ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(16,18,16,.82)'; ctx.beginPath(); ctx.arc(c[0], c[1], 9, 0, 6.283); ctx.fill();
        ctx.fillStyle = '#fff'; ctx.font = '700 11px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(st.symbol, c[0], c[1] + 0.5);
        if (s > 2 || on) { ctx.font = '600 10px system-ui, sans-serif'; ctx.fillStyle = 'rgba(16,18,16,.82)'; const text = t.id.replace('task_', '#') + ' ' + (t.name || ''); const w = ctx.measureText(text).width + 8; ctx.fillRect(c[0] - w / 2, c[1] + 12, w, 15); ctx.fillStyle = '#f2efe2'; ctx.fillText(text, c[0], c[1] + 20); }
      }
      // actual trails (solid, where the tractor WAS) and planned routes (dashed, where the engine intends to go)
      for (const id of ids) {
        const color = this.store.fleetColor(id), trail = this.store.trails.get(id);
        if (trail && trail.length > 1) {
          ctx.beginPath(); trail.forEach((q, i) => { const c = this.toScreen(q[0], q[1]); i ? ctx.lineTo(c[0], c[1]) : ctx.moveTo(c[0], c[1]); });
          ctx.strokeStyle = color; ctx.globalAlpha = 0.75; ctx.lineWidth = 2.5; ctx.stroke(); ctx.globalAlpha = 1;
        }
        const route = this.store.route(id), p = this.store.pose(id);
        if (route && route.length && p) {
          ctx.beginPath(); const c0 = this.toScreen(p.x, p.y); ctx.moveTo(c0[0], c0[1]);
          for (const q of route) { const c = this.toScreen(q[0], q[1]); ctx.lineTo(c[0], c[1]); }
          ctx.setLineDash([7, 6]); ctx.strokeStyle = '#ffffff'; ctx.globalAlpha = 0.85; ctx.lineWidth = 1.6; ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
        }
      }
    }
    const V = L.vehicle || {length_m: 2.6, width_m: 1.36};
    for (const id of ids) {
      const p = this.store.pose(id); if (!p) continue;
      if (sel && sel.type === 'tractor' && sel.id === id) { const c = this.toScreen(p.x, p.y); ctx.beginPath(); ctx.arc(c[0], c[1], Math.max(16, V.length_m * s) * 0.62 + 10, 0, 6.283); ctx.strokeStyle = '#fff'; ctx.lineWidth = 3; ctx.stroke(); }
      if (p.trailer && p.trailer.attached) this._trailer(ctx, p, id);
      this._tractor(ctx, p, id, V);
    }
    if (this.onboard) this._frustum(ctx);
    // scale bar and north arrow
    const metres = [1, 2, 5, 10, 20, 50, 100, 200].find(m => m * s >= 60) || 200, bw = metres * s;
    ctx.fillStyle = 'rgba(16,18,16,.72)'; ctx.fillRect(10, this.h - 30, bw + 16, 22);
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(18, this.h - 14); ctx.lineTo(18 + bw, this.h - 14); ctx.stroke();
    ctx.fillStyle = '#fff'; ctx.font = '600 10px system-ui, sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic'; ctx.fillText(metres + ' m', 18 + bw / 2, this.h - 18);
    ctx.fillStyle = 'rgba(16,18,16,.72)'; ctx.fillRect(this.w - 34, this.h - 44, 24, 36);
    ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.moveTo(this.w - 22, this.h - 40); ctx.lineTo(this.w - 16, this.h - 26); ctx.lineTo(this.w - 28, this.h - 26); ctx.closePath(); ctx.fill();
    ctx.fillText('N', this.w - 22, this.h - 13);
    this._frames++;
    const now = performance.now();
    if (now - this._fpsAt >= 1000) { this.fps = this._frames * 1000 / (now - this._fpsAt); this._frames = 0; this._fpsAt = now; }
  }
  snapshotBlob() { return new Promise(res => this.canvas.toBlob(res, 'image/png')); }
}

/* Can this browser draw the 3D view, and is it worth defaulting to? */
export function webglSupport() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2');
    if (!gl) return {ok: false, software: false, reason: 'This browser has no WebGL 2, so the farm is shown as a map.'};
    let renderer = '';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) renderer = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
    const software = /swiftshader|llvmpipe|software|softpipe/i.test(renderer);
    const lose = gl.getExtension('WEBGL_lose_context'); if (lose) lose.loseContext();
    return {ok: true, software, renderer};
  } catch (e) {
    return {ok: false, software: false, reason: 'WebGL could not be started, so the farm is shown as a map.'};
  }
}
