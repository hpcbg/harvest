/* HARVEST Analytics — what happened on a farm day, and what supports it.

   Reads GET /api/analytics/* and nothing else: the history that the context
   broker (Orion-LD) delivered and the history service stored.  This module
   cannot change anything.  It sends GET requests, and its links to Live Farm
   change the view, never the farm.

   IT IS ABOUT THE FARM.  Events here are farm events: the server sorts them out
   (see stored.js).  Whether the services talk to each other and whether readings
   can be trusted is told in Diagnostics, and one small link says when to look.

   WHAT IS DRAWN IS WHAT WAS STORED.  A line breaks where nothing was observed,
   and the stretch is shaded and named.  Long ranges are thinned by the server
   with every peak kept, and the lane says when that happened.  A figure that
   rests on too little data is not shown as a number.

   One time axis serves every lane, on the clock the reader chose: farm time
   (the day the tractors live in, usually 60 times faster than the wall) or UTC.
*/

import {FLEET_COLORS} from './farmview.js';
import {CLOSED, REASONS, ageText, bar, bytesText, chip, dateText, eventList, exact, farmText, fill, h,
  known, moments, nameOf, num, plural, reader, runChips, runLabel, severity, spanText, table, unavailable, utcText} from './stored.js';

const LEFT = 86;                     // px: every lane starts here, so instants line up
const POLL_MS = 2000, SLOW_POLL_MS = 10000;
const TABLE_ROWS = 240;
const RANGES = [['full', 'Whole run'], ['360', 'Last 6 hours'], ['60', 'Last hour'],
  ['15', 'Last 15 minutes'], ['custom', 'Custom range']];

/* Hue separates the three that matter (checked for colour-blind readers in
   both themes); a block is hatched, and every stretch is named in words too. */
const ACTIVITY = {
  working: {label: 'Working', token: '--reg-3'},
  travelling: {label: 'Travelling', token: '--reg-4'},
  charging: {label: 'Charging', token: '--reg-1'},
  blocked: {label: 'Blocked', token: '--red', hatch: true},
  waiting: {label: 'Waiting', token: '--an-wait'},
  idle: {label: 'Idle', token: '--an-idle'},
};
function nearest(xs, x) {
  let low = 0, high = xs.length - 1;
  if (high < 0) return -1;
  while (high - low > 1) { const mid = (low + high) >> 1; if (xs[mid] <= x) low = mid; else high = mid; }
  return Math.abs(xs[low] - x) <= Math.abs(xs[high] - x) ? low : high;
}

/* ── Colours: read from the page's own theme, never written here ─────────── */
let theme = {};
function token(name) {
  if (!(name in theme)) theme[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return theme[name];
}
function channels(color) {
  const hex = color.replace('#', ''), full = hex.length === 3 ? [...hex].map(c => c + c).join('') : hex;
  return [0, 2, 4].map(i => parseInt(full.slice(i, i + 2), 16) || 0);
}
const alpha = (color, a) => color.startsWith('#') ? `rgba(${channels(color).join(',')},${a})` : color;
function inkOn(color) {
  if (!color.startsWith('#')) return token('--text');
  const [r, g, b] = channels(color).map(v => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.3 ? '#ffffff' : '#0b0b0b';
}

/* ── Two clocks on one farm ─────────────────────────────────────────────── */
class Clocks {
  constructor(run) {
    this.run = run; this.rate = (run.config && run.config.farm_minutes_per_s) || 1; this.whole = false;
    [this.ms, this.farm] = Clocks.ends(run);
  }
  /* The run's first and last moment: enough to begin with. */
  static ends(run) {
    const ms = [run.started_ms ?? run.first_ms, run.ended_ms ?? run.last_ms], farm = [run.farm_start, run.farm_end];
    return ms.every(known) && farm.every(known) && ms[1] > ms[0] ? [ms, farm] : [[], []];
  }
  /* Readings carry both times.  Those of a part of the run are exact there,
     and the run's ends serve outside it until the whole has been read. */
  learn(series, whole) {
    if (!series || !series.farm || !series.ms || series.ms.length < 2 || !known(series.farm[0])) return;
    if (whole) { this.ms = series.ms; this.farm = series.farm; this.whole = true; return; }
    if (this.whole) return;
    const [ms, farm] = Clocks.ends(this.run), n = series.ms.length, first = ms.length && ms[0] < series.ms[0], last = ms.length && ms[1] > series.ms[n - 1];
    this.ms = [...(first ? [ms[0]] : []), ...series.ms, ...(last ? [ms[1]] : [])];
    this.farm = [...(first ? [farm[0]] : []), ...series.farm, ...(last ? [farm[1]] : [])];
  }
  static cross(xs, ys, x, slope) {
    const n = xs.length;
    if (!n || !known(x)) return null;
    if (x <= xs[0]) return ys[0] + (x - xs[0]) * slope;
    if (x >= xs[n - 1]) return ys[n - 1] + (x - xs[n - 1]) * slope;
    let low = 0, high = n - 1;
    while (high - low > 1) { const mid = (low + high) >> 1; if (xs[mid] <= x) low = mid; else high = mid; }
    const width = xs[high] - xs[low];
    return width > 0 ? ys[low] + (ys[high] - ys[low]) * (x - xs[low]) / width : ys[low];
  }
  toFarm(ms) { return this.run.time_base === 'farm' ? Clocks.cross(this.ms, this.farm, ms, this.rate / 1000) : null; }
  toMs(farm) { return Clocks.cross(this.farm, this.ms, farm, 1000 / this.rate); }
}

/* Axis marks at round times, as many as fit. */
const FARM_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 180, 240, 360, 720, 1440, 2880, 10080];
const UTC_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400, 604800].map(s => s * 1000);
function timeTicks(low, high, clock, width) {
  const steps = clock === 'farm' ? FARM_STEPS : UTC_STEPS, room = Math.max(2, Math.floor(width / 74));
  const step = steps.find(s => (high - low) / s <= room) || steps[steps.length - 1];
  const out = [];
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) out.push({value: v});
  return {ticks: out, step};
}

/* ── The page ───────────────────────────────────────────────────────────── */
export function createAnalytics(root, side, host) {
  const S = {
    on: false, epoch: 0, mode: 'live', runs: [], cursorNext: null, run: null, runId: null, otherId: null,
    summary: null, health: null, clocks: null, tractor: '', clock: 'farm', range: 'full',
    custom: null, zoom: null, brush: null, cursor: null, elsewhere: null,
    skew: 0, timers: {}, control: null, error: null, tookMs: 0, compare: null, tables: new Set(),
  };
  const ui = {};
  let lanes = [];
  let drawQueued = false;

  const get = reader(host.url);

  const farmRun = () => !!S.run && S.run.time_base === 'farm';
  const plainValues = () => !!S.run && S.run.source_kind === 'ros';
  const clock = () => farmRun() ? S.clock : 'utc';
  const tractors = () => {
    const ids = new Set((S.run && S.run.config && S.run.config.tractors) || []);
    for (const t of (S.summary && S.summary.tractors) || []) ids.add(t.asset_id);
    return [...ids].sort();
  };
  const chargers = () => {
    const ids = new Set(Object.keys((S.run && S.run.config && S.run.config.chargers) || {}));
    for (const c of (S.summary && S.summary.chargers) || []) ids.add(c.asset_id);
    return [...ids].sort();
  };
  /* The same colour as on Live Farm: a tractor keeps it in every view and filter. */
  const fleetColor = id => FLEET_COLORS[Math.max(0, tractors().indexOf(id)) % FLEET_COLORS.length];
  /* Beyond three, hue alone no longer separates every pair for every reader. */
  const fleetDash = id => [[], [], [], [9, 4], [2, 3], [10, 3, 2, 3]][Math.max(0, tractors().indexOf(id)) % 6];
  const shownTractors = () => S.tractor ? tractors().filter(t => t === S.tractor) : tractors();
  const timeText = (x, seconds) => clock() === 'farm' ? farmText(x) : utcText(x, seconds !== false);
  const at = (ms, farm) => clock() === 'farm' ? (known(farm) ? farm : S.clocks.toFarm(ms)) : ms;

  function fullWindow() {
    const r = S.run;
    if (clock() === 'farm') return [r.farm_start, Math.max(r.farm_end ?? r.farm_start, r.farm_start + 5)];
    const start = r.started_ms ?? r.first_ms, end = r.ended_ms ?? r.last_ms ?? start;
    return [start, Math.max(end, start + 5000)];
  }
  function window_() {
    if (S.zoom) return S.zoom[clock()];
    const [low, high] = fullWindow();
    if (S.range === 'custom' && S.custom) return S.custom[clock()];
    const minutes = Number(S.range);
    return minutes ? [Math.max(low, high - minutes * (clock() === 'farm' ? 1 : 60000)), high] : [low, high];
  }
  /* A window is kept on both clocks, so changing the clock shows the same moment. */
  function both(low, high) {
    if (!farmRun()) return {utc: [low, high], farm: [low, high]};
    return clock() === 'farm' ? {farm: [low, high], utc: [S.clocks.toMs(low), S.clocks.toMs(high)]}
      : {utc: [low, high], farm: [S.clocks.toFarm(low), S.clocks.toFarm(high)]};
  }
  const windowed = () => !!S.zoom || S.range !== 'full';
  function rangeQuery() {
    if (!windowed()) return {};
    const [low, high] = window_();
    return clock() === 'farm' ? {start: low, end: high} : {start: low / 1000, end: high / 1000};
  }

  /* ── Lanes ── */
  const FARM_LANES = () => [
    {id: 'power', title: 'Grid import, grid cap and PV output', unit: 'kW', height: 210, floor: 1,
      metrics: ['grid.draw_kw', 'grid.pv_kw', 'grid.cap_kw', 'storage.power_kw'], style: powerStyle},
    {id: 'battery', title: 'Battery charge', unit: '%', height: 150, fixed: [0, 100], digits: 2,
      metrics: ['tractor.soc_pct', 'storage.soc_pct'], assets: () => S.tractor || '', style: tractorStyle, explain: explainBattery},
    {id: 'activity', title: 'Tractor activity and tasks', rows: () => shownTractors(), rowHeight: 42,
      metrics: ['motion.activity', 'motion.task', 'motion.blocked'], assets: () => S.tractor || '', draw: drawActivity, read: readActivity, explain: explainActivity},
    {id: 'speed', title: 'Speed', unit: 'm/s', height: 110, floor: 1, when: () => !!S.tractor,
      metrics: ['motion.speed_mps'], assets: () => S.tractor, style: tractorStyle},
    {id: 'chargers', title: 'Charger occupancy and delivered power', rows: () => chargers(), rowHeight: 46,
      metrics: ['charger.occupied_by', 'charger.power_kw', 'motion.physical_state'], draw: drawChargers, read: readChargers, explain: explainChargers},
    {id: 'alerts', title: 'Alerts', rows: () => ['alerts'], rowHeight: 26, draw: drawAlerts, read: readAlerts, pick: pickAlert},
  ];
  const RECORDED_LANES = () => [
    {id: 'battery', title: 'Battery charge (recorded)', unit: '%', height: 170, fixed: [0, 100], digits: 2, metrics: ['telemetry.soc_pct'], style: tractorStyle},
    {id: 'power', title: 'Battery power (recorded, voltage × current)', unit: 'kW', height: 170, metrics: ['telemetry.battery_power_kw'], style: tractorStyle},
    {id: 'speed', title: 'Speed (recorded)', unit: 'km/h', height: 120, floor: 1, metrics: ['telemetry.speed_kmh'], style: tractorStyle},
    {id: 'flags', title: 'Driving and PTO (recorded)', rows: () => ['telemetry.drive_active', 'telemetry.pto_active'], rowHeight: 24,
      metrics: ['telemetry.drive_active', 'telemetry.pto_active'], draw: drawFlags, read: readFlags},
    {id: 'alerts', title: 'Alerts', rows: () => ['alerts'], rowHeight: 26, draw: drawAlerts, read: readAlerts, pick: pickAlert},
  ];

  /* Numbers from ROS 2 that nobody put into a farm day: shown as they came. */
  const VALUE_LANES = () => [
    {id: 'power', title: 'Grid import and PV output (as received)', unit: 'kW', height: 190, floor: 1, metrics: ['grid.draw_kw', 'grid.pv_kw'], style: powerStyle},
    {id: 'battery', title: 'Battery charge (as received)', unit: '%', height: 150, fixed: [0, 100], digits: 2, metrics: ['tractor.soc_pct'], style: tractorStyle},
    {id: 'price', title: 'Electricity price (as received)', unit: '€/kWh', height: 110, metrics: ['grid.price_eur_per_kwh'], style: () => ({label: 'Price', color: token('--reg-2'), order: 0})},
    {id: 'alerts', title: 'Alerts', rows: () => ['alerts'], rowHeight: 26, draw: drawAlerts, read: readAlerts, pick: pickAlert},
  ];

  function powerStyle(series) {
    if (series.metric === 'grid.draw_kw') return {label: 'Grid import', color: token('--reg-1'), order: 0};
    if (series.metric === 'grid.pv_kw') {
      if ((S.run.config || {}).pv_peak_kw === 0) return null;             // no panels on this farm: nothing to draw
      return {label: 'PV output', color: token('--reg-4'), order: 1};
    }
    if (series.metric === 'storage.power_kw') return {label: 'Storage', color: token('--reg-3'), order: 2};
    if (series.metric === 'grid.cap_kw') {
      if (series.value.every(v => !(v > 0))) return null;                       // off-grid: there is no cap to draw
      return {label: 'Grid cap', color: token('--text2'), limit: true, order: 9};
    }
    return null;
  }
  function tractorStyle(series) {
    if (series.metric === 'storage.soc_pct') return S.tractor ? null : {label: 'Storage', color: token('--text3'), order: 9};
    return {label: nameOf(series.asset_id), color: fleetColor(series.asset_id), dash: fleetDash(series.asset_id), order: tractors().indexOf(series.asset_id)};
  }

  const xsOf = series => clock() === 'farm' ? series.farm : series.ms;
  const gapsOf = series => (series.gaps || []).map(g => ({x0: at(g.start_ms, g.farm_start), x1: at(g.end_ms, g.farm_end), reason: g.reason}));

  /* The reading at an instant: the nearest one, and none inside a gap. */
  function valueAt(series, x) {
    const xs = xsOf(series), i = nearest(xs, x);
    if (i < 0 || gapsOf(series).some(g => x > g.x0 && x < g.x1)) return null;
    const slack = Math.max((window_()[1] - window_()[0]) / 40, clock() === 'farm' ? 6 : 6000);
    return Math.abs(xs[i] - x) <= slack ? series.value[i] : null;
  }
  function spanAt(series, x) {
    const spans = (series && series.spans) || [], last = spans[spans.length - 1];
    const hit = spans.find(s => at(s.start_ms, s.farm_start) <= x && x <= at(s.end_ms, s.farm_end));
    if (hit || !last) return hit || null;
    const late = x - at(last.end_ms, last.farm_end);             // just past the newest reading
    return late > 0 && late <= (clock() === 'farm' ? 6 : 6000) ? last : null;
  }
  const seriesOf = (lane, metric, asset) => ((lane.data && lane.data.series) || []).find(s => s.metric === metric && (asset === undefined || s.asset_id === asset));

  function points(series) {
    const xs = xsOf(series), gaps = gapsOf(series), out = [];
    let g = 0;
    for (let i = 0; i < xs.length; i++) {
      while (g < gaps.length && gaps[g].x1 <= xs[i]) { out.push({x: (gaps[g].x0 + gaps[g].x1) / 2, y: null}); g++; }
      out.push({x: xs[i], y: series.value[i]});
    }
    return out;
  }

  /* ── Drawing ── */
  function clip(chart, paint) {
    const {ctx, chartArea: a} = chart;
    ctx.save(); ctx.beginPath(); ctx.rect(a.left, a.top, a.right - a.left, a.bottom - a.top); ctx.clip();
    paint(ctx, a, v => chart.scales.x.getPixelForValue(v)); ctx.restore();
  }
  function block(ctx, x0, x1, y, height, color, text, hatch) {
    const width = Math.max(1.5, x1 - x0 - (x1 - x0 > 5 ? 2 : 0));       // the surface shows between neighbours
    ctx.fillStyle = color; ctx.beginPath(); ctx.roundRect(x0, y, width, height, Math.min(3, width / 2)); ctx.fill();
    if (hatch) {
      ctx.save(); ctx.clip(); ctx.strokeStyle = 'rgba(255,255,255,.55)'; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let x = x0 - height; x < x0 + width; x += 6) { ctx.moveTo(x, y + height); ctx.lineTo(x + height, y); }
      ctx.stroke(); ctx.restore();
    }
    if (text && !hatch) label(ctx, x0, width, y, height, color, text);
  }
  /** A name inside a bar, if there is room for all of it. */
  function label(ctx, x0, width, y, height, color, text) {
    ctx.font = '11px ' + token('--sans');
    if (ctx.measureText(text).width + 12 <= width) { ctx.fillStyle = inkOn(color); ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.fillText(text, x0 + 6, y + height / 2 + 0.5); }
  }
  const paper = {
    id: 'harvestPaper',
    beforeDatasetsDraw(chart) {
      const lane = chart.$lane;
      if (!lane) return;                              // Chart.js draws once while it is being made
      clip(chart, (ctx, a, px) => {
        for (const gap of lane.gaps || []) {
          const x0 = Math.max(a.left, px(gap.x0)), x1 = Math.min(a.right, px(gap.x1));
          if (x1 <= x0) continue;
          ctx.fillStyle = token('--bg3'); ctx.fillRect(x0, a.top, Math.max(1, x1 - x0), a.bottom - a.top);
          const words = REASONS[gap.reason] || 'no data';
          ctx.font = '10px ' + token('--sans');
          if (ctx.measureText(words).width + 8 <= x1 - x0) { ctx.fillStyle = token('--text3'); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillText(words, (x0 + x1) / 2, a.top + 3); }
        }
        const alert = events.selected();
        if (alert) {
          const color = token(severity(alert.severity).token), [x0, x1] = alertSpan(alert).map(px);
          ctx.fillStyle = alpha(color, 0.13); ctx.fillRect(x0, a.top, Math.max(2, x1 - x0), a.bottom - a.top);
          ctx.fillStyle = color; ctx.fillRect(x0, a.top, 1, a.bottom - a.top); ctx.fillRect(Math.max(x0 + 1, x1), a.top, 1, a.bottom - a.top);
        }
        if (lane.draw) lane.draw(ctx, a, px, lane);
      });
    },
    afterDatasetsDraw(chart) {
      const lane = chart.$lane;
      if (!lane) return;
      clip(chart, (ctx, a, px) => {
        if (S.brush) {
          const [x0, x1] = [px(S.brush[0]), px(S.brush[1])].sort((p, q) => p - q);
          ctx.fillStyle = alpha(token('--text'), 0.10); ctx.fillRect(x0, a.top, x1 - x0, a.bottom - a.top);
        }
        if (S.cursor !== null) {
          const x = Math.round(px(S.cursor)) + 0.5;
          ctx.strokeStyle = token('--text3'); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, a.top); ctx.lineTo(x, a.bottom); ctx.stroke();
        }
      });
      if (lane.limitLabel) {
        const {ctx, chartArea: a} = chart, y = chart.scales.y.getPixelForValue(lane.limitLabel.value);
        if (y >= a.top - 1 && y <= a.bottom) {
          ctx.save(); ctx.font = '10px ' + token('--sans'); ctx.fillStyle = token('--text2'); ctx.textAlign = 'right';
          ctx.textBaseline = y - a.top < 14 ? 'top' : 'bottom'; ctx.fillText(lane.limitLabel.text, a.right - 4, y + (y - a.top < 14 ? 3 : -3)); ctx.restore();
        }
      }
    },
  };

  /* The activity the engine names, with the stretches cut in that it reported
     as blocked: "travelling" is only what a blocked tractor was sent to do. */
  function doing(lane, id) {
    const stuck = ((seriesOf(lane, 'motion.blocked', id) || {}).spans || []).filter(s => s.value), out = [];
    const part = (s, value, from, to) => { if (to[0] > from[0]) out.push({...s, value, start_ms: from[0], farm_start: from[1], end_ms: to[0], farm_end: to[1]}); };
    for (const s of (seriesOf(lane, 'motion.activity', id) || {}).spans || []) {
      const end = [s.end_ms, s.farm_end];
      let from = [s.start_ms, s.farm_start];
      for (const b of stuck) {
        if (b.end_ms <= from[0] || b.start_ms >= end[0]) continue;
        const since = b.start_ms > from[0] ? [b.start_ms, b.farm_start] : from, till = b.end_ms < end[0] ? [b.end_ms, b.farm_end] : end;
        part(s, s.value, from, since); part(s, 'blocked', since, till);
        from = till;
      }
      part(s, s.value, from, end);
    }
    return out;
  }
  function drawActivity(ctx, a, px, lane) {
    const items = (S.summary && S.summary.task_items) || [];
    const pitch = (a.bottom - a.top) / lane.rowIds.length;
    lane.rowIds.forEach((id, i) => {
      const top = a.top + i * pitch + 2;
      for (const s of doing(lane, id)) {
        const look = ACTIVITY[s.value] || {label: nameOf(s.value), token: '--an-idle'};
        block(ctx, px(at(s.start_ms, s.farm_start)), px(at(s.end_ms, s.farm_end)), top, 19, token(look.token), look.label, look.hatch);
      }
      /* Under it the task: hollow while driving there, filled while working. */
      for (const t of items) {
        if (t.tractor !== id || !known(t.assigned_ms)) continue;
        const inHand = /^(assigned|active)$/.test(t.state), over = S.run.state === 'closed';
        const end = t.completed_ms ?? t.missed_ms ?? (inHand ? (over ? S.run.ended_ms : null) ?? S.run.last_ms : t.started_ms);
        if (!known(end)) continue;
        const from = px(at(t.assigned_ms, t.assigned_min)), work = known(t.started_ms) ? px(at(t.started_ms, t.started_min)) : null;
        const to = Math.max(from + 3, px(at(end, t.completed_min ?? t.missed_min))) - 1, y = top + 22;
        if (work !== null) { ctx.fillStyle = alpha(token('--text3'), 0.38); ctx.fillRect(work, y, Math.max(2, to - work), 13); }
        ctx.strokeStyle = token('--text3'); ctx.lineWidth = 1; ctx.strokeRect(from + 0.5, y + 0.5, to - from - 1, 12);
        const mark = t.state === 'completed' ? ' ✓' : t.state === 'missed' ? ' ✕' : inHand && over ? ' unfinished' : '', short = t.task_id.replace(/^task_0*/, '#') + mark;
        ctx.font = '10px ' + token('--sans'); ctx.fillStyle = token('--text'); ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
        const fits = [`${short} ${t.name || ''}`, short].find(words => ctx.measureText(words).width + 8 <= to - from);
        if (fits) ctx.fillText(fits, from + 4, y + 7);
      }
    });
  }
  function drawChargers(ctx, a, px, lane) {
    const pitch = (a.bottom - a.top) / lane.rowIds.length;
    lane.rowIds.forEach((id, i) => {
      const top = a.top + i * pitch + 2, base = a.top + (i + 1) * pitch - 5, room = base - top - 17;
      for (const p of occupancy(lane, id)) {
        const mine = !S.tractor || p.tractor === S.tractor, color = mine ? fleetColor(p.tractor) : token('--an-idle'), x0 = px(p.x0), x1 = px(p.x1);
        if (!p.away) { block(ctx, x0, x1, top, 13, color, nameOf(p.tractor)); continue; }
        const width = Math.max(2, x1 - x0 - 2);
        ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.strokeRect(x0 + 0.5, top + 0.5, width - 1, 12);
        ctx.font = '10px ' + token('--sans');
        if (ctx.measureText('elsewhere').width + 8 <= width) { ctx.fillStyle = token('--text2'); ctx.textBaseline = 'middle'; ctx.textAlign = 'left'; ctx.fillText('elsewhere', x0 + 4, top + 7); }
      }
      const power = seriesOf(lane, 'charger.power_kw', id);
      ctx.fillStyle = token('--border2'); ctx.fillRect(a.left, base, a.right - a.left, 1);
      if (!power || !power.value.length) return;
      const top_kw = Math.max(rated(id) || 0, ...power.value, 0.1), color = token('--reg-1');
      let run = [];
      const flush = () => {
        if (run.length > 1) {
          ctx.beginPath(); ctx.moveTo(run[0][0], base); for (const [x, y] of run) ctx.lineTo(x, y); ctx.lineTo(run[run.length - 1][0], base); ctx.closePath();
          ctx.fillStyle = alpha(color, 0.18); ctx.fill();
          ctx.beginPath(); run.forEach(([x, y], k) => k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.stroke();
        }
        run = [];
      };
      for (const p of points(power)) { if (p.y === null) flush(); else run.push([px(p.x), base - room * Math.max(0, p.y) / top_kw]); }
      flush();
    });
  }
  /* What the charger reports, cut where the engine sees that tractor away from
     every charger: both are drawn, because both were reported. */
  function occupancy(lane, id) {
    const out = [];
    for (const s of (seriesOf(lane, 'charger.occupied_by', id) || {}).spans || []) {
      if (!s.value || s.value === 'none') continue;
      const x0 = at(s.start_ms, s.farm_start), x1 = at(s.end_ms, s.farm_end);
      let x = x0;
      for (const p of (seriesOf(lane, 'motion.physical_state', s.value) || {}).spans || []) {
        const from = Math.max(x0, at(p.start_ms, p.farm_start)), to = Math.min(x1, at(p.end_ms, p.farm_end));
        if (to <= from || p.value === 'docked' || p.value === 'charging') continue;
        if (from > x) out.push({tractor: s.value, x0: x, x1: from});
        const last = out[out.length - 1];
        if (last && last.away && last.x1 >= from - 1e-6 && last.tractor === s.value) last.x1 = to; else out.push({tractor: s.value, x0: from, x1: to, away: true});
        x = to;
      }
      if (x1 > x) out.push({tractor: s.value, x0: x, x1});
    }
    return out;
  }
  /* What the battery lines are: an estimate that reacts, one that does not, or a reading. */
  function explainBattery() {
    const model = (S.run.config || {}).energy_model;
    if (S.run.source_kind !== 'simulation') return null;
    return h('span', {}, model
      ? `Simulation estimate, not a measurement: ${num(model.driving_kwh_per_km, 2)} kWh per km driven, the PTO of the task while it is worked on, ${num(model.idle_kwh_per_h, 2)} kWh per hour otherwise, and charging.`
      : 'Simulated: in this run only charging and V2L changed a battery. Driving and work drew nothing from it, so a flat line is what to expect.');
  }
  const inView = p => { const [low, high] = window_(); return p.x1 > low && p.x0 < high; };
  function explainActivity(lane) {
    const seen = new Set();
    for (const id of lane.rowIds) for (const s of doing(lane, id)) if (inView({x0: at(s.start_ms, s.farm_start), x1: at(s.end_ms, s.farm_end)})) seen.add(s.value);
    const colors = Object.entries(ACTIVITY).filter(([name]) => seen.has(name)).map(([, look]) => h('span', {class: 'an-read'}, key(token(look.token), look.hatch ? 'box hatch' : 'box'), look.label));
    return colors.length ? [...colors, h('span', {}, 'Below each row its task: outlined until the work starts, then grey.')] : null;
  }
  function explainChargers(lane) {
    const away = lane.rowIds.some(id => occupancy(lane, id).some(p => p.away && inView(p)));
    return h('span', {}, `Bar: the tractor the charger reports${away ? ', outlined while the engine sees that tractor elsewhere' : ''}. Line: power delivered.`);
  }
  const rated = id => { const c = ((S.run && S.run.config) || {}).chargers || {}; return c[id]; };
  function drawFlags(ctx, a, px, lane) {
    const pitch = (a.bottom - a.top) / lane.rowIds.length;
    lane.rowIds.forEach((metric, i) => {
      const top = a.top + i * pitch + 4;
      for (const s of (seriesOf(lane, metric) || {}).spans || []) if (s.value) block(ctx, px(s.start_ms), px(s.end_ms), top, 15, token(i ? '--reg-2' : '--reg-3'), 'on');
    });
  }
  function drawAlerts(ctx, a, px) {
    const y = a.top + 4;
    const chosenLast = alert => alert.alert_id === events.chosen ? 1 : 0;
    // What is painted last is on top: the most severe, and above all the chosen one.
    const bars = events.list().sort((p, q) => chosenLast(p) - chosenLast(q) || severity(q.severity).rank - severity(p.severity).rank || p.first_ms - q.first_ms)
      .map(alert => { const [x0, x1] = alertSpan(alert).map(px); return {alert, x0, x1: Math.max(x1, x0 + 9), color: token(severity(alert.severity).token)}; });
    for (const b of bars) block(ctx, b.x0, b.x1, y, 16, b.color);
    bars.forEach((b, i) => {                                           // its name stands where the bar can be seen
      const [x0, x1] = uncovered(b, bars.slice(i + 1));
      label(ctx, x0, x1 - x0, y, 16, b.color, severity(b.alert.severity).icon + ' ' + b.alert.rule_title);
      if (b.alert.alert_id === events.chosen) { ctx.strokeStyle = token('--text'); ctx.lineWidth = 1.5; ctx.strokeRect(b.x0, y - 1, b.x1 - b.x0 - 1, 18); }
    });
  }
  /** The widest stretch of a bar that nothing painted later covers. */
  function uncovered(bar, later) {
    let best = [bar.x0, bar.x0], from = bar.x0;
    const keep = to => { if (to - from > best[1] - best[0]) best = [from, to]; };
    for (const o of later.filter(o => o.x1 > bar.x0 && o.x0 < bar.x1).sort((p, q) => p.x0 - q.x0)) { keep(o.x0); from = Math.max(from, o.x1); }
    keep(bar.x1);
    return best;
  }
  function pickAlert(x) {
    const slack = (window_()[1] - window_()[0]) / 80;
    return events.list().find(a => { const [p, q] = alertSpan(a); return x >= p - slack && x <= q + slack; });
  }

  /* What each lane says about one instant.  The same words serve the pointer,
     the keyboard and a screen reader. */
  const key = (color, kind) => h('i', {class: 'an-key ' + (kind || 'line'), style: `--c:${color}`, 'aria-hidden': 'true'});
  function reading(label, value, color, kind) { return h('span', {class: 'an-read'}, color ? key(color, kind) : null, h('span', {class: 'n'}, label), ' ', h('b', {}, value)); }
  const edge = () => S.cursor ?? Math.min(window_()[1], fullWindow()[1]);
  function readLine(lane) {
    const x = edge();
    return lane.items.map(({series, look}) => {
      const v = valueAt(series, x);
      return reading(look.label, v === null ? 'no data' : `${lane.digits ? exact(v, lane.digits) : num(v, 2)} ${lane.unit}`, look.color, look.limit ? 'dash' : 'line');
    }).concat(lane.id === 'power' && farmRun() && (S.run.config || {}).pv_peak_kw === 0 ? h('span', {class: 'an-read'}, 'PV: none on this farm') : []);
  }
  function readActivity(lane) {
    const x = edge();
    return lane.rowIds.map(id => {
      const now = spanAt({spans: doing(lane, id)}, x), job = spanAt(seriesOf(lane, 'motion.task', id), x);
      const look = now && ACTIVITY[now.value];
      return reading(nameOf(id), (now ? (look ? look.label.toLowerCase() : now.value) : 'no data') + (job && job.value !== 'none' ? `, ${job.value}` : ''), look ? token(look.token) : null, 'box');
    });
  }
  function readChargers(lane) {
    const x = edge();
    return lane.rowIds.map(id => {
      const who = spanAt(seriesOf(lane, 'charger.occupied_by', id), x), power = seriesOf(lane, 'charger.power_kw', id), v = power ? valueAt(power, x) : null;
      const away = occupancy(lane, id).some(p => p.away && x >= p.x0 && x < p.x1);
      return reading(nameOf(id), (v === null ? 'no data' : `${num(v, 2)} kW`) + (who ? (who.value === 'none' ? ', free' : `, ${nameOf(who.value)}${away ? ' (elsewhere)' : ''}`) : ''), token('--reg-1'), 'line');
    });
  }
  function readFlags(lane) {
    const x = edge();
    return lane.rowIds.map((metric, i) => { const s = spanAt(seriesOf(lane, metric), x); return reading(i ? 'PTO' : 'Driving', s ? (s.value ? 'on' : 'off') : 'no data', token(i ? '--reg-2' : '--reg-3'), 'box'); });
  }
  function readAlerts() {
    const x = edge(), now = events.list().filter(a => { const [p, q] = alertSpan(a); return x >= p && x <= q; });
    return now.length ? now.slice(0, 3).map(a => reading(severity(a.severity).label, a.title, token(severity(a.severity).token), 'box')) : [h('span', {class: 'an-read'}, 'None at this moment.')];
  }

  function buildLane(spec) {
    const lane = {...spec, data: null, items: [], gaps: [], rowIds: [], chart: null};
    lane.legend = h('div', {class: 'an-legend'});
    lane.foot = h('div', {class: 'an-foot'});
    lane.keys = h('div', {class: 'an-foot an-keys'});
    lane.box = h('div', {class: 'an-canvas'});
    lane.canvas = h('canvas', {role: 'img', 'aria-label': spec.title});
    lane.table = h('div', {class: 'an-table', style: 'display:none', tabindex: '0', role: 'region', 'aria-label': `${spec.title}: table`});
    lane.toggle = h('button', {type: 'button', class: 'an-mini', 'aria-pressed': 'false', 'aria-label': `${spec.title}: show as a table`, onclick: () => showTable(lane, lane.table.style.display === 'none')}, 'Table');
    lane.box.append(lane.canvas);
    lane.el = h('section', {class: 'an-lane', id: 'an-lane-' + spec.id, 'aria-label': spec.title},
      h('div', {class: 'an-lane-head'}, h('h3', {}, spec.title, spec.unit ? h('span', {class: 'u'}, ` ${spec.unit}`) : null), lane.legend, lane.toggle),
      lane.box, lane.keys, lane.foot, lane.table);
    pointers(lane);
    return lane;
  }

  function chartOf(lane) {
    if (lane.chart) return lane.chart;
    const rows = !!lane.draw;
    lane.chart = new globalThis.Chart(lane.canvas, {
      type: 'line', data: {datasets: []}, plugins: [paper],
      options: {
        animation: false, responsive: true, maintainAspectRatio: false, parsing: false, normalized: true, events: [],
        layout: {padding: {left: 0, right: 12, top: rows ? 0 : 8, bottom: 0}},
        plugins: {legend: {display: false}, tooltip: {enabled: false}},
        elements: {point: {radius: 0}, line: {borderWidth: 2, tension: 0, borderJoinStyle: 'round', borderCapStyle: 'round'}},
        scales: {
          x: {type: 'linear', border: {display: true}, grid: {drawTicks: true, tickLength: 4},
            afterBuildTicks: axis => { const t = timeTicks(axis.min, axis.max, clock(), axis.width || 600); axis.ticks = t.ticks; lane.step = t.step; },
            ticks: {autoSkip: false, maxRotation: 0, font: {size: 10}, callback: v => clock() === 'farm' ? farmText(v) : utcText(v, lane.step < 60000)}},
          y: rows
            ? {type: 'linear', min: 0, reverse: true, border: {display: false}, grid: {display: false}, afterFit: axis => { axis.width = LEFT; },
              afterBuildTicks: axis => { axis.ticks = lane.rowIds.map((_, i) => ({value: i + 0.5})); },
              ticks: {autoSkip: false, font: {size: 11}, callback: v => rowName(lane, lane.rowIds[Math.floor(v)])}}
            : {type: 'linear', border: {display: false}, afterFit: axis => { axis.width = LEFT; }, ticks: {font: {size: 10}, maxTicksLimit: 6}},
        },
      },
    });
    lane.chart.$lane = lane;
    return lane.chart;
  }
  const rowName = (lane, id) => lane.id === 'chargers' ? [nameOf(id), known(rated(id)) ? `0 to ${num(rated(id))} kW` : 'power'] : id === 'alerts' ? '' : id === 'telemetry.drive_active' ? 'Driving' : id === 'telemetry.pto_active' ? 'PTO' : nameOf(id);

  function renderLane(lane) {
    const visible = !lane.when || lane.when();
    lane.el.style.display = visible ? '' : 'none';
    if (!visible || !S.run) return;
    const rows = !!lane.draw;
    lane.rowIds = rows ? lane.rows() : [];
    lane.items = rows ? [] : ((lane.data && lane.data.series) || []).map(series => ({series, look: lane.style(series)})).filter(i => i.look && i.series.value).sort((p, q) => p.look.order - q.look.order);
    /* Gaps of the lane's own readings, and the time nobody watched at either end. */
    const lead = ((lane.data && lane.data.series) || []).find(s => (s.gaps || []).length);
    const ends = ((S.summary && S.summary.coverage.gaps) || []).filter(g => /_sample$/.test(g.reason)).map(g => ({x0: at(g.start_ms, g.farm_start), x1: at(g.end_ms, g.farm_end), reason: g.reason}));
    lane.gaps = [...(lead ? gapsOf(lead) : lane.id === 'alerts' && lanes[0] !== lane ? lanes[0].gaps.filter(g => !/_sample$/.test(g.reason)) : []), ...(S.run.live ? ends.filter(g => g.reason !== 'after_last_sample') : ends)];
    lane.box.style.height = (rows ? lane.rowIds.length * lane.rowHeight + 28 : lane.height) + 'px';
    const chart = chartOf(lane), [low, high] = window_(), sc = chart.options.scales;
    sc.x.min = low; sc.x.max = high;
    for (const axis of [sc.x, sc.y]) { axis.ticks.color = token('--text2'); axis.grid.color = token('--border'); axis.border.color = token('--border2'); }
    if (rows) sc.y.max = Math.max(1, lane.rowIds.length);
    else if (lane.fixed) [sc.y.min, sc.y.max] = lane.fixed;
    else { sc.y.beginAtZero = true; sc.y.suggestedMax = lane.floor; sc.y.grace = '6%'; }
    const limit = lane.items.find(i => i.look.limit);
    lane.limitLabel = limit && limit.series.value.length ? {value: limit.series.value[limit.series.value.length - 1], text: `cap ${num(limit.series.value[limit.series.value.length - 1], 1)} ${lane.unit}`} : null;
    chart.data.datasets = lane.items.map(({series, look}) => ({
      label: look.label, data: points(series), borderColor: look.color, backgroundColor: alpha(look.color, 0.10), order: look.order,
      borderDash: look.limit ? [6, 4] : look.dash || [], borderWidth: look.limit ? 1.5 : 2, stepped: look.limit ? 'before' : false,
      fill: lane.items.length === 1 && !look.limit ? 'origin' : false, spanGaps: false, clip: 4,
    }));
    lane.canvas.setAttribute('aria-label', `${lane.title}. ${describeLane(lane)} Use the arrow keys to move the time cursor; the values are written above the chart. A table is available.`);
    chart.update('none');
    readLane(lane);
    if (lane.explain) fill(lane.keys, lane.explain(lane));
    const thin = ((lane.data && lane.data.series) || []).find(s => s.downsampled || (s.resolution && s.resolution !== 'samples'));
    fill(lane.foot, thin ? (thin.resolution && thin.resolution !== 'samples'
      ? `Original readings of this run have expired. Shown: ${thin.resolution} kept for the long term.`
      : `${thin.value.length} of ${thin.count.toLocaleString('en-GB')} readings drawn; every peak is kept. Zoom in for all of them.`) : (lane.id === 'alerts' && partly()) || '');
    if (lane.table.style.display !== 'none') renderTable(lane);
  }
  function describeLane(lane) {
    if (lane.draw) return `${lane.rowIds.length} row${lane.rowIds.length === 1 ? '' : 's'}.`;
    return lane.items.map(({series, look}) => {
      const seen = series.value.filter(known);
      return seen.length ? `${look.label}: ${num(Math.min(...seen), 1)} to ${num(Math.max(...seen), 1)} ${lane.unit}.` : '';
    }).join(' ');
  }
  function readLane(lane) { fill(lane.legend, lane.draw ? lane.read(lane) : lane.items.length ? readLine(lane) : h('span', {class: 'an-read'}, lane.failed || 'No readings in this range.')); }

  function redraw() {
    if (drawQueued) return;
    drawQueued = true;
    requestAnimationFrame(() => {
      drawQueued = false;
      if (!S.on || !S.run) return;
      for (const lane of lanes) if (lane.chart && lane.el.style.display !== 'none') { lane.chart.draw(); readLane(lane); }
      renderCursor();
    });
  }
  function renderCursor() {
    if (!S.run || !S.clocks) return;
    const x = edge(), farm = clock() === 'farm' ? x : S.clocks.toFarm(x), ms = clock() === 'farm' ? S.clocks.toMs(x) : x;
    fill(ui.cursor, h('span', {class: 'k'}, S.cursor === null ? 'Latest in view' : 'At the cursor'), ' ',
      farmRun() ? h('b', {}, `${farmText(farm)} farm time`) : null, farmRun() ? ' · ' : null,
      farmRun() ? `${utcText(ms)} UTC` : h('b', {}, `${dateText(ms)} ${utcText(ms)} UTC`));
  }

  /* ── Pointer and keyboard: one cursor, one zoom, for every lane ── */
  function snap(x) {
    const lead = lanes[0] && lanes[0].items[0];
    if (!lead) return x;
    const xs = xsOf(lead.series), i = nearest(xs, x);
    return i >= 0 && Math.abs(xs[i] - x) < (window_()[1] - window_()[0]) / 30 ? xs[i] : x;
  }
  function pointers(lane) {
    const c = lane.canvas;
    const value = e => { const r = c.getBoundingClientRect(), [low, high] = window_(); return Math.min(high, Math.max(low, lane.chart.scales.x.getValueForPixel(e.clientX - r.left))); };
    let from = null, moved = false;
    c.addEventListener('pointerdown', e => {
      if (e.button || !lane.chart) return;
      from = {x: value(e), px: e.clientX}; moved = false;
      try { c.setPointerCapture(e.pointerId); } catch (_) { /* the pointer is already gone */ }
    });
    c.addEventListener('pointermove', e => {
      if (!lane.chart) return;
      const x = value(e);
      if (from && (moved || Math.abs(e.clientX - from.px) > 6)) { moved = true; S.brush = [from.x, x]; S.cursor = x; } else S.cursor = snap(x);
      redraw();
    });
    const drop = () => { from = null; S.brush = null; redraw(); };
    c.addEventListener('pointerup', e => {
      if (!from) return;
      const x = value(e), start = from.x, dragged = moved;
      drop();
      if (dragged) zoomTo(Math.min(start, x), Math.max(start, x));
      else if (lane.pick) { const hit = lane.pick(x, lane); if (hit) selectAlert(hit.alert_id, true); }
    });
    c.addEventListener('pointercancel', drop);
    c.addEventListener('pointerleave', () => { if (!from) { S.cursor = null; redraw(); } });
    c.addEventListener('dblclick', () => zoomReset());
  }
  function zoomTo(low, high) {
    const least = clock() === 'farm' ? 4 : 4000, mid = (low + high) / 2, [first, last] = fullWindow();
    if (high - low < least) [low, high] = [mid - least / 2, mid + least / 2];
    const slack = (last - first) * 0.02;
    low = Math.max(low, first - slack); high = Math.min(high, last + slack);
    if (!(high > low)) return;
    S.zoom = both(low, high);
    windowChanged();
  }
  function zoomBy(factor) {
    const [low, high] = window_(), x = S.cursor ?? (low + high) / 2;
    zoomTo(x - (x - low) * factor, x + (high - x) * factor);
  }
  function panBy(share) { const [low, high] = window_(), step = (high - low) * share; zoomTo(low + step, high + step); }
  function zoomReset() { if (S.zoom) { S.zoom = null; windowChanged(); } }
  function windowChanged() {
    for (const lane of lanes) renderLane(lane);
    renderZoom(); renderCursor(); syncHash(); loadLanes();
  }
  function renderZoom() {
    const [low, high] = window_();
    ui.zoomReset.disabled = !S.zoom;
    fill(ui.window, h('b', {}, `${timeText(low)} – ${timeText(high)}`), ` ${clock() === 'farm' ? 'farm time' : 'UTC'}`,
      S.run && S.run.live ? (S.zoom || S.range === 'custom' ? ' · view held still while new data arrive' : ' · following the live day') : '');
  }
  function keys(e) {
    const step = {ArrowLeft: -1, ArrowRight: 1}[e.key];
    if (step && !e.altKey && !e.ctrlKey && !e.metaKey) {
      if (e.shiftKey) panBy(step * 0.25);
      else {
        const lead = lanes.find(l => l.items.length), xs = lead ? xsOf(lead.items[0].series) : [], [low, high] = window_();
        const i = nearest(xs, S.cursor ?? high);
        S.cursor = i < 0 ? null : Math.min(high, Math.max(low, xs[Math.min(xs.length - 1, Math.max(0, i + step))]));
        redraw(); clearTimeout(S.timers.say); S.timers.say = setTimeout(sayCursor, 350);
      }
    } else if (e.key === '+' || e.key === '=') zoomBy(0.5);
    else if (e.key === '-' || e.key === '_') zoomBy(2);
    else if (e.key === '0') zoomReset();
    else if (e.key === 'Escape') { if (S.cursor !== null) { S.cursor = null; redraw(); } else if (S.zoom) zoomReset(); else return; } else return;
    e.preventDefault();
  }
  function sayCursor() {
    const lane = lanes.find(l => l.el.contains(document.activeElement)) || lanes[0];
    ui.announce.textContent = `${ui.cursor.textContent}. ${lane ? lane.title + ': ' + [...lane.legend.children].map(c => c.textContent).join('; ') : ''}`;
  }

  /* ── The same readings as a table ── */
  function showTable(lane, on) {
    lane.table.style.display = on ? '' : 'none';
    lane.toggle.setAttribute('aria-pressed', String(on));
    lane.toggle.textContent = on ? 'Hide table' : 'Table';
    if (on) renderTable(lane);
  }
  const both_ = (ms, farm) => moments(S.run, ms, farm);
  /* A list that has more pages says so wherever it is drawn. */
  const partly = () => { const shown = events.list().length, all = events.total(); return shown < all ? `${num(shown, 0)} of ${num(all, 0)} events: the open and the newest ones. "Show older events" under the list brings the rest.` : null; };
  const timeHeads = farm => farm ? ['Farm time', 'UTC'] : ['UTC'];
  function renderTable(lane) {
    const [low, high] = window_(), within = (a, b) => b >= low && a <= high;
    if (lane.id === 'alerts') { fill(lane.table, table([...timeHeads(farmRun()), 'Severity', 'Alert', 'Lasted', 'State'], events.list().map(a => [...both_(a.first_ms, a.first_farm), severity(a.severity).label, a.title, events.lasted(a), a.state]), partly())); return; }
    if (lane.draw) {
      const rows = [];
      for (const s of (lane.data && lane.data.series) || []) {
        for (const p of s.spans || []) if (within(at(p.start_ms, p.farm_start), at(p.end_ms, p.farm_end)) && p.value !== 'none') rows.push([p.start_ms, [...both_(p.start_ms, p.farm_start), ...both_(p.end_ms, p.farm_end), lane.rowIds.includes(s.metric) ? s.label : nameOf(s.asset_id), s.label, typeof p.value === 'boolean' ? (p.value ? 'yes' : 'no') : nameOf(p.value)]]);
      }
      rows.sort((p, q) => p[0] - q[0]);
      const heads = farmRun() ? ['From (farm)', 'From (UTC)', 'To (farm)', 'To (UTC)'] : ['From (UTC)', 'To (UTC)'];
      fill(lane.table, table([...heads, 'What', 'Reading', 'State'], rows.slice(0, TABLE_ROWS).map(r => r[1]), rows.length > TABLE_ROWS ? `First ${TABLE_ROWS} of ${rows.length} intervals in view. The export has all of them.` : null));
      return;
    }
    const lead = lane.items[0];
    if (!lead) { fill(lane.table, h('div', {class: 'an-foot'}, 'No readings in this range.')); return; }
    const xs = xsOf(lead.series), index = xs.map((_, i) => i).filter(i => xs[i] >= low && xs[i] <= high), every = Math.max(1, Math.ceil(index.length / TABLE_ROWS));
    const rows = index.filter((_, k) => k % every === 0).map(i => [...both_(lead.series.ms[i], lead.series.farm && lead.series.farm[i]), ...lane.items.map(({series}) => { const v = valueAt(series, xs[i]); return v === null ? 'no data' : num(v, 3); })]);
    fill(lane.table, table([...timeHeads(farmRun()), ...lane.items.map(i => `${i.look.label} (${lane.unit})`)], rows, every > 1 ? `One in ${every} of the ${index.length} readings drawn. The export has every stored reading.` : null));
  }

  /* ── Events of the farm ── */
  const events = eventList({
    get, destination: 'analytics', none: run => run && run.live ? 'No rule has been broken in this run so far.' : 'No rule was broken in this run.',
    view: () => ({run: S.run, tractor: S.tractor, tractors: S.run ? tractors() : [], chargers: S.run ? chargers() : []}),
    announce: text => { ui.announce.textContent = text; },
    changed: why => { if (!S.on || !ui.run || !S.run) return; renderTiles(); for (const lane of lanes) if (lane.id === 'alerts') renderLane(lane); redraw(); if (why === 'chosen') syncHash(); },
    actions: (a, tractor) => {
      const live = S.run && S.run.live && a.run_id === S.run.run_id;
      return [h('button', {type: 'button', class: 'lv-btn', onclick: () => inspect(a)}, 'Inspect telemetry'),
        live && tractor ? h('button', {type: 'button', class: 'lv-btn', onclick: () => host.live(tractor)}, `View ${nameOf(tractor)} on farm`)
          : h('span', {class: 'lv-hint'}, live ? 'This event concerns no single tractor.' : 'This run is not running now, so the live farm would not show this event.')];
    },
  });
  function alertSpan(a) { const [ms, farm] = events.endOf(a); return [at(a.first_ms, a.first_farm), Math.max(at(ms, farm), at(a.first_ms, a.first_farm))]; }
  function inspect(a) {
    const who = (a.related || []).find(r => tractors().includes(r)), [low, high] = alertSpan(a), pad = Math.max((high - low) * 0.25, clock() === 'farm' ? 12 : 12000);
    if (who && S.tractor && S.tractor !== who) { S.tractor = who; events.load(); }
    zoomTo(low - pad, high + pad); renderAll();
    lanes[0].el.scrollIntoView({block: 'start', behavior: 'smooth'});
  }

  /* ── Figures ── */
  const STATUS = {
    partial: f => `covers ${num(f.coverage_pct, 0)} % of the run`, insufficient: f => `not enough data (${num(f.coverage_pct, 0)} % observed)`,
    unavailable: f => f.reason || 'not measured',
  };
  function figure(f, digits = 1, unit) {
    if (!f || !known(f.value)) return ['n/a', f && STATUS[f.status] ? STATUS[f.status](f) : 'not measured'];
    return [`${num(f.value, digits)}${unit === '' ? '' : ' ' + (unit || f.unit || '')}`.trim(), f.status === 'partial' ? STATUS.partial(f) : ''];
  }
  const cellOf = (f, digits, unit) => { const [value, note] = figure(f, digits, unit); return note ? h('span', {class: 'an-weak', title: note}, value, h('small', {}, ` ${note}`)) : value; };
  function tile(label, f, {digits = 1, unit, sub, onclick, time} = {}) {
    const text = figure(f, digits, ''), missing = !f || !known(f.value);
    if (time && !missing) { text[0] = spanText(f.value); unit = ''; }
    return h('div', {class: 'kpi-card' + (missing || f.status === 'partial' ? ' weak' : ''), title: (f && f.method) || null},
      h('div', {class: 'kpi-label'}, label), h('div', {class: 'kpi-val'}, text[0], missing ? null : [' ', h('span', {class: 'kpi-unit'}, unit ?? f.unit ?? '')]),
      h('div', {class: 'kpi-delta dn'}, text[1] || sub || ''), onclick ? h('button', {type: 'button', class: 'link-btn an-tile-link', onclick}, 'Show') : null);
  }
  function renderTiles() {
    const s = S.summary, head = (s && s.headline) || {}, running = !!S.run && S.run.state === 'active';
    if (!s) { fill(ui.tiles); return; }
    /* A finished run has nothing open: there the count is of what was raised.
       The numbers are of the whole run, not of the events loaded so far. */
    const c = events.state.counts, count = (c && c[running ? 'open_by_severity' : 'by_severity']) || {}, notes = count.info || 0;
    const alarms = c ? Object.entries(count).reduce((n, [name, k]) => n + (name === 'info' ? 0 : k), 0) : null;
    const alerts = tile(running ? 'Open alerts' : 'Alerts in this run', {value: alarms, status: c ? 'ok' : 'unavailable', reason: 'loading', method: 'Events on the farm of severity warning or critical. Technical ones are in Diagnostics.'}, {digits: 0, unit: '', sub: notes ? `and ${plural(notes, 'note')}` : 'no notes', onclick: () => ui.alertPanel.scrollIntoView({block: 'start', behavior: 'smooth'})});
    if (plainValues()) {
      fill(ui.tiles, tile('Values received', head.values_received, {digits: 0, unit: '', sub: 'over ROS 2 and DDS'}), tile('Highest grid draw', head.peak_demand, {digits: 2}),
        tile('Observed for', {value: known(S.run.duration_ms) ? S.run.duration_ms / 60000 : null, unit: 'min', status: 'ok', method: 'From the first value to the last, real time'}, {time: true, sub: 'real time'}), alerts);
      return;
    }
    if (!farmRun()) {
      const soc = head.soc || {};
      fill(ui.tiles, tile('Battery at the end', {value: soc.end_pct, unit: '%', status: 'ok', method: 'last recorded state of charge'}, {sub: known(soc.start_pct) ? `from ${num(soc.start_pct)} %` : ''}), tile('Energy discharged', head.energy_discharged, {digits: 2}), tile('Distance driven', head.distance, {digits: 0}), tile('Driving time', head.driving_time, {time: true}), alerts);
      return;
    }
    const t = S.tractor && s.tractors.find(x => x.asset_id === S.tractor);
    if (t) {
      const soc = t.soc || {}, moved = figure(t.mean_moving_speed_mps, 2)[0];
      fill(ui.tiles, tile('Tasks completed', {value: t.tasks_completed, status: 'ok', method: 'Completed by this tractor'}, {digits: 0, unit: '', sub: 'by this tractor'}),
        tile(running ? 'Battery now' : 'Battery at the end', {value: soc.end_pct, unit: '%', status: known(soc.end_pct) ? 'ok' : 'unavailable', method: 'Last reported state of charge'}, {sub: `${num(soc.start_pct)} % at the start${t.battery_signal === 'constant' ? ' · signal never moved' : ''}`}),
        tile('Distance driven', t.distance_m, {digits: 0, sub: `mean speed ${moved} in motion`}), tile('Charging time', {value: (t.activity_min || {}).charging, unit: 'min', status: known((t.activity_min || {}).charging) ? 'ok' : 'unavailable', method: 'Farm minutes in the activity "charging"'}, {time: true, sub: `working or driving ${figure(t.utilization_pct, 0)[0]} of the time`}), alerts);
      return;
    }
    const tasks = s.tasks || {}, peak = head.peak_demand || {}, done = head.tasks_done || {};
    fill(ui.tiles,
      tile('Tasks done', done, {digits: 0, unit: known(done.of) ? `of ${done.of}` : '', sub: [tasks.missed ? `${tasks.missed} missed` : '', tasks.in_progress ? `${tasks.in_progress} in progress` : '', tasks.unfinished ? `${tasks.unfinished} unfinished` : tasks.deferred ? `${tasks.deferred} deferred` : ''].filter(Boolean).join(' · ') || 'none missed'}),
      tile('Energy imported', head.energy_imported, {digits: 1, sub: s.grid && known(s.grid.cost_eur.value) ? `€ ${num(s.grid.cost_eur.value, 2)} at the tariff in force` : ''}),
      tile('Peak demand', peak, {digits: 1, sub: s.grid && s.grid.off_grid ? 'this farm is off-grid' : known(peak.cap_kw) ? `cap ${num(peak.cap_kw)} kW${known(peak.at_farm) ? `, at ${farmText(peak.at_farm)}` : ''}` : ''}),
      tile('Charging time', head.charging_time, {time: true, sub: 'farm time, all chargers together'}), alerts);
  }

  /* How a task that was never finished stood still, if it did. */
  const stuckText = (t, before) => t.blocked_reason ? `${before}${String(t.blocked_reason).replace(/_/g, ' ')}` : '';
  function unfinishedText(t) {
    const still = t.without_progress_min >= 30 ? `no progress for ${spanText(t.without_progress_min)} of farm time` : '';
    return [h('b', {}, t.name || t.task_id), ': ', [t.tractor ? nameOf(t.tractor) : nameOf(t.state), still + stuckText(t, still ? ', ' : '')].filter(Boolean).join(', ')];
  }
  function renderDetails() {
    const s = S.summary;
    if (!s) { fill(ui.details); return; }
    const parts = [], g = s.grid, sect = (title, ...kids) => parts.push(h('div', {class: 'an-sect'}, h('h4', {}, title), ...kids));
    if (plainValues()) {
      sect('Values as they were received', h('div', {class: 'an-scroll'}, table(['Value', 'Of', 'Received', 'First', 'Last', 'Lowest', 'Highest'], (s.values || []).map(v => [v.label, nameOf(v.asset_id), num(v.samples, 0), ...[v.first, v.last, v.min, v.max].map(x => `${num(x, 3)} ${v.unit || ''}`.trim())]))));
      fill(ui.details, parts); return;
    }
    if (!farmRun()) {
      sect('Recorded tractor', h('div', {class: 'an-scroll'}, table(['Tractor', 'Battery', 'Discharged', 'Net battery energy', 'Distance', 'Driving', 'PTO'], s.tractors.map(t => [nameOf(t.asset_id), t.soc ? `${num(t.soc.start_pct)} → ${num(t.soc.end_pct)} %` : 'n/a', cellOf(t.energy_discharged_kwh, 2), cellOf(t.net_battery_energy_kwh, 2), cellOf(t.distance_m, 0), cellOf(t.driving_min, 0), cellOf(t.pto_min, 0)]))));
      fill(ui.details, parts); return;
    }
    if (g) {
      sect('Grid and solar', h('dl', {class: 'an-facts'}, [['Imported', cellOf(g.imported_kwh, 2)], ['Exported', cellOf(g.exported_kwh, 2)], ['Cost', known(g.cost_eur.value) ? `€ ${num(g.cost_eur.value, 2)}` : 'n/a'], ['Above the cap', g.off_grid ? 'no cap: off-grid' : cellOf(g.minutes_above_cap, 0)], ['PV produced', cellOf(g.pv_kwh, 2)], ['PV used on the farm', cellOf(g.pv_used_kwh, 2)], ['Demand not served', cellOf(g.unmet_kwh, 2)], ['Import check', `${num(g.imported_kwh.integral_kwh, 2)} kWh from the power readings`]].map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v)))));
      const use = [...s.loads.map(l => [nameOf(l.asset_id), l.consumed_kwh.value ?? l.consumed_kwh.observed ?? 0]), ...s.chargers.map(c => [nameOf(c.asset_id), c.delivered_kwh.value ?? c.delivered_kwh.observed ?? 0])].filter(r => r[1] > 0).sort((p, q) => q[1] - p[1]), most = use.length ? use[0][1] : 1;
      sect('Energy by consumer', use.length ? h('div', {class: 'an-rank'}, use.map(([name, kwh]) => h('div', {}, h('span', {}, name), bar(100 * kwh / most, 'var(--reg-1)'), h('b', {}, `${num(kwh, 1)} kWh`)))) : h('p', {class: 'an-foot'}, 'No consumption was measured.'));
    }
    const rows = s.tractors.filter(t => !S.tractor || t.asset_id === S.tractor);
    sect('Tractors', h('div', {class: 'an-scroll'}, table(['Tractor', 'Time spent', 'Utilisation', 'Battery', 'Battery change', 'Charge received', 'Distance', 'PTO work', 'Tasks'], rows.map(t => {
      const spent = Object.entries(ACTIVITY).map(([k, look]) => [look, (t.activity_min || {})[k] || 0]).filter(p => p[1] > 0), sum = spent.reduce((n, p) => n + p[1], 0) || 1;
      return [nameOf(t.asset_id), h('div', {class: 'an-split'}, h('div', {class: 'b', role: 'img', 'aria-label': spent.map(([l, m]) => `${l.label} ${num(m, 0)} minutes`).join(', ')}, spent.map(([l, m]) => h('i', {style: `flex:${m / sum};--c:var(${l.token})`}))), h('small', {}, spent.map(([l, m]) => `${l.label.toLowerCase()} ${num(m, 0)}`).join(' · ') + ' min')),
        cellOf(t.utilization_pct, 0, '%'), t.soc ? `${num(t.soc.start_pct)} → ${num(t.soc.end_pct)} %` : 'n/a', cellOf(t.battery_change_kwh, 2), cellOf(t.charge_received_kwh, 2), cellOf(t.distance_m, 0), cellOf(t.pto_work_min, 0), String(t.tasks_completed ?? 'n/a')];
    }))));
    sect('Chargers', h('div', {class: 'an-scroll'}, table(['Charger', 'Rating (configured)', 'Occupied, as reported', 'of that, tractor elsewhere', 'Delivering', 'Delivered energy', 'Peak delivery', 'Utilisation', 'Share of its rating'], s.chargers.map(c => [nameOf(c.asset_id), known(c.rated_kw) ? `${num(c.rated_kw)} kW` : 'n/a', cellOf(c.occupied_min, 0), known(c.occupied_while_away_min) ? `${num(c.occupied_while_away_min, 0)} min` : 'n/a', cellOf(c.delivering_min, 0), cellOf(c.delivered_kwh, 2), cellOf(c.peak_kw, 1), cellOf(c.utilization_pct, 0, '%'), cellOf(c.load_factor_pct, 0, '%')]))));
    const items = s.task_items.filter(t => !S.tractor || t.tractor === S.tractor), T = s.tasks || {};
    sect('Tasks', h('p', {class: 'an-foot'}, `${T.completed ?? 'n/a'} completed (${T.completed_late || 0} after the deadline), ${T.missed ?? 0} missed, ${T.deferred ?? 0} deferred, ${T.not_started ?? 0} not started. From assignment to start ${spanText(T.to_start_min)}, of which driving ${figure(T.travel_min, 0).join(' ').trim()} and charging first ${figure(T.charging_before_start_min, 0).join(' ').trim()}. Work ${spanText(T.work_min)}. Tasks waited ${spanText(T.waiting_min)} for a tractor. Counted from the run's ${T.events ?? 0} recorded events${T.events_lost ? `; ${T.events_lost} events are missing, so these are lower bounds` : ''}.`),
      h('div', {class: 'an-scroll'}, table(['Task', 'Name', 'State', 'Tractor', 'Assigned', 'Started', 'Finished', 'Deadline'], items.map(t => [t.task_id, t.name || 'n/a', S.run.state === 'closed' && /^(active|assigned)$/.test(t.state) ? `Unfinished${stuckText(t, ': ')}` : nameOf(t.state), t.tractor ? nameOf(t.tractor) : 'none', farmText(t.assigned_min), farmText(t.started_min), farmText(t.completed_min ?? t.missed_min), farmText(t.deadline_min)]))));
    fill(ui.details, parts);
  }

  /* ── Identity, freshness, warnings ── */
  const now = () => Date.now() + S.skew;
  function renderIdentity() {
    const r = S.run;
    if (!r) { fill(ui.identity); return; }
    const c = S.summary && S.summary.coverage, R = S.summary && S.summary.reliability;
    fill(ui.identity, runChips(r), c ? chip('Coverage', known(c.pct) ? `${num(c.pct)} %` : 'n/a', c.status === 'ok' ? '' : 'weak') : null,
      ui.fresh, chip('Run', r.run_id.slice(0, 8), '', r.run_id),
      R && !R.complete ? h('button', {type: 'button', class: 'link-btn an-incomplete', title: R.reasons.join(' '), onclick: () => host.view('diag', here())}, 'Incomplete data · View diagnostics') : null);
    renderFresh();
  }
  /* What another view needs to show the same run and tractor.  The day that is
     running has no name in it: whoever follows it goes on following. */
  const here = () => ({...(S.mode === 'live' ? {live: 1} : {run: S.runId}), tractor: S.tractor, via: 'analytics'});
  function renderFresh() {
    const r = S.run;
    if (!r) return;
    const age = (now() - r.last_ms) / 1000, open = r.state === 'active';
    ui.fresh.className = 'an-chip ' + (open && !r.live ? 'weak' : r.live ? 'live' : '');
    fill(ui.fresh, h('span', {class: 'k'}, 'Last observation'), ' ', known(r.last_ms) ? (open ? ageText(age) : `${utcText(r.last_ms)} UTC`) : 'none yet',
      !open ? ` · ended: ${CLOSED[r.closed_reason] || r.closed_reason || 'closed'}` : r.live ? ' · live' : ' · no longer updated');
  }
  function renderBanner() {
    const out = [], say = (level, ...text) => out.push(h('div', {class: 'an-say ' + level, role: 'status'}, ...text)), S_ = S.summary;
    if (S.error) say('bad', unavailable(S.error));
    if (S.elsewhere) say('info', 'The event in this link is a technical one. ', h('button', {type: 'button', class: 'link-btn', onclick: () => host.view('diag', {...here(), run: S.runId, alert: S.elsewhere})}, 'Show it in Diagnostics'));
    if (!S.error && S.run && S.mode === 'live' && !S.run.live) say('info', 'No farm day is running. Shown: the most recent stored run. ', h('button', {type: 'button', class: 'link-btn', onclick: () => host.live(null)}, 'Open Live Farm'), ' to start one.');
    if (S_ && S.mode !== 'compare') {
      const before = (S_.data_quality || []).find(q => q.code === 'continues' && q.run_id);
      if (before) say('info', before.text, ' ', h('button', {type: 'button', class: 'link-btn', onclick: () => show(before.run_id)}, 'Show that day'));
    }
    if (S_ && S_.run.outcome === 'partial' && S.mode !== 'compare') {
      const left = S_.run.unfinished || {}, tasks = left.tasks || [], total_ = (S_.tasks || {}).total;
      say('info', left.total ? `This run ended with ${left.total}${total_ ? ` of ${total_}` : ''} tasks unfinished. They count neither as completed nor as missed, and the totals are not comparable with a complete day.` : 'This run ended before its work was finished. Its totals are not comparable with a complete day.',
        tasks.length ? h('ul', {}, tasks.slice(0, 3).map(t => h('li', {}, unfinishedText(t))), left.total > 3 ? h('li', {}, `and ${left.total - 3} more`) : null) : null);
    }
    fill(ui.banner, out);
  }

  /* ── Comparing two runs ── */
  async function loadCompare() {
    if (!S.runId || !S.otherId || S.runId === S.otherId) { S.compare = null; renderCompare(); return; }
    const epoch = S.epoch, pair = [S.runId, S.otherId];
    try {
      const doc = await get('compare', {run_id: pair[0], with: pair[1]}), farm = doc.runs.every(r => r.run.time_base === 'farm');
      const power = farm ? await Promise.all(pair.map(id => get('series', {run_id: id, metric: 'grid.draw_kw', clock: 'farm', max_points: 800}))) : null;
      if (epoch !== S.epoch || pair[0] !== S.runId || pair[1] !== S.otherId) return;
      S.compare = {...doc, power};
    } catch (e) { if (epoch !== S.epoch) return; S.compare = {error: e.message}; }
    renderCompare();
  }
  let compareChart = null;
  function renderCompare() {
    const D = S.compare;
    if (compareChart) { compareChart.destroy(); compareChart = null; }
    if (!D || D.error) { fill(ui.compare, h('p', {class: 'an-foot'}, D && D.error ? `The runs could not be compared: ${D.error}` : S.runs.length < 2 ? 'Two stored runs are needed. Complete another farm day first.' : 'Choose two different runs.')); return; }
    const [a, b] = D.runs, colors = [token('--reg-1'), token('--reg-2')], g = r => r.grid || {}, f = r => r.headline || {}, T = r => r.tasks || {};
    const sum = (r, get_) => { const v = r.tractors.map(get_); return v.every(known) && v.length ? v.reduce((n, x) => n + x, 0) : null; };
    const row = (label, get_, digits, unit, tell) => {
      const [x, y] = [get_(a), get_(b)], show = v => v && typeof v === 'object' ? cellOf(v, digits, unit) : known(v) ? `${num(v, digits)}${unit ? ' ' + unit : ''}` : 'n/a', raw = v => v && typeof v === 'object' ? v.value : v;
      const d = known(raw(x)) && known(raw(y)) ? raw(y) - raw(x) : null;
      return [label, show(x), show(y), d === null ? 'n/a' : Math.abs(d) < 0.5 * 10 ** -digits ? 'same' : `${d > 0 ? '+' : '−'}${num(Math.abs(d), digits)}${unit ? ' ' + unit : ''}`, tell || ''];
    };
    const energy = row('Energy per completed task', r => f(r).energy_per_task, 2, 'kWh', 'read together with the tasks above');
    const rows = [
      row('Tasks completed', r => T(r).completed, 0, '', known(T(a).total) ? `of ${T(a).total} and ${T(b).total}` : ''), row('Completion rate', r => T(r).completion_pct, 0, '%'), row('Tasks missed', r => T(r).missed, 0, ''), row('Tasks deferred', r => T(r).deferred, 0, ''),
      row('Observed', r => r.coverage.pct, 1, '%', 'share of each run with usable data'), row('Energy imported', r => f(r).energy_imported, 1, 'kWh'), energy,
      row('Change of energy in the batteries', r => D.stored_kwh[r === a ? 0 : 1], 1, 'kWh', 'end of the run against its start'), row('Cost', r => g(r).cost_eur, 2, '€'), row('Peak demand', r => f(r).peak_demand, 1, 'kW'), row('Time above the cap', r => g(r).minutes_above_cap, 0, 'min'),
      row('PV used on the farm', r => g(r).pv_used_kwh, 1, 'kWh'), row('Demand not served', r => g(r).unmet_kwh, 1, 'kWh'), row('Charging time', r => f(r).charging_time, 0, 'min'), row('Distance driven', r => sum(r, t => t.distance_m && t.distance_m.value), 0, 'm'), row('Observed farm time', r => r.coverage.observed_farm_min, 0, 'min'),
    ];
    const per = [f(a).energy_per_task, f(b).energy_per_task].map(x => x && x.value);
    const verdict = D.rankable ? (known(per[0]) && known(per[1]) ? (Math.abs(per[0] - per[1]) <= 0.01 * Math.max(...per) ? 'Same conditions, same work, and the same energy per task (within 1 %).' : `Same conditions and same work: the ${per[0] < per[1] ? 'first' : 'second'} run used ${num(Math.abs(per[0] - per[1]), 2)} kWh less per completed task.`) : 'Same conditions and same work.') : 'The figures stand side by side, but neither run is ranked as better:';
    const show = v => v === null || v === undefined ? 'n/a' : typeof v === 'object' ? (Array.isArray(v) ? v.map(x => typeof x === 'object' ? JSON.stringify(x) : nameOf(x)).join(', ') : Object.entries(v).map(([k, x]) => typeof x === 'object' ? nameOf(k) : `${nameOf(k)} ${x}`).join(', ')) : typeof v === 'boolean' ? (v ? 'yes' : 'no') : String(v);
    const canvas = h('canvas', {role: 'img', 'aria-label': 'Grid import of both runs on the farm clock. The table below has the totals.'});
    fill(ui.compare, h('div', {class: 'an-say ' + (D.rankable ? 'good' : 'info')}, verdict, D.rankable ? null : h('ul', {}, D.reasons.map(r => h('li', {}, r)))),
      D.power ? h('section', {class: 'an-lane'}, h('div', {class: 'an-lane-head'}, h('h3', {}, 'Grid import on the farm clock', h('span', {class: 'u'}, ' kW')), h('div', {class: 'an-legend'}, reading('First run', runLabel(a.run), colors[0]), reading('Second run', runLabel(b.run), colors[1], 'dash'))), h('div', {class: 'an-canvas', style: 'height:230px'}, canvas)) : null,
      h('div', {class: 'an-scroll'}, table(['Measure', 'First run', 'Second run', 'Difference', ''], rows)),
      h('h4', {class: 'an-h4'}, 'Conditions that differ'), D.differences.length ? h('div', {class: 'an-scroll'}, table(['Condition', 'First run', 'Second run', 'Matters for a comparison'], D.differences.map(d => [d.label, show(d.a), show(d.b), d.decisive ? 'yes' : 'no'])))
        : h('p', {class: 'an-foot'}, 'None: same farm, fleet, tasks, tariffs, hours and battery levels at the start.'));
    if (D.power) {
      const series = D.power.map(p => p.series[0]).map(s => s || {farm: [], value: [], gaps: []});
      const ends = [a.run, b.run].flatMap(r => [r.farm_start, r.farm_end]).filter(known);
      compareChart = new globalThis.Chart(canvas, {
        type: 'line', data: {datasets: series.map((s, i) => { const out = []; let k = 0; s.farm.forEach((x, j) => { while (k < s.gaps.length && s.gaps[k].farm_end <= x) { out.push({x: (s.gaps[k].farm_start + s.gaps[k].farm_end) / 2, y: null}); k++; } out.push({x, y: s.value[j]}); }); return {label: i ? 'Second run' : 'First run', data: out, borderColor: colors[i], borderWidth: 2, pointRadius: 0, pointHitRadius: 12, spanGaps: false, borderDash: i ? [7, 3] : []}; })},
        options: {animation: false, responsive: true, maintainAspectRatio: false, parsing: false, normalized: true, interaction: {mode: 'nearest', axis: 'x', intersect: false},
          plugins: {legend: {display: false}, tooltip: {callbacks: {title: items => items.length ? `${farmText(items[0].parsed.x)} farm time` : '', label: item => `${num(item.parsed.y, 2)} kW ${item.dataset.label.toLowerCase()}`}}},
          scales: {x: {type: 'linear', min: Math.min(...ends), max: Math.max(...ends), grid: {color: token('--border')}, afterBuildTicks: axis => { axis.ticks = timeTicks(axis.min, axis.max, 'farm', axis.width || 600).ticks; }, ticks: {color: token('--text2'), autoSkip: false, maxRotation: 0, font: {size: 10}, callback: v => farmText(v)}}, y: {beginAtZero: true, grid: {color: token('--border')}, ticks: {color: token('--text2'), font: {size: 10}}}}},
      });
    }
  }

  /* ── Exports ── */
  async function download(what, format) {
    if (!S.runId) return;
    const query = {run_id: S.runId, what, format};
    if (what === 'samples') { Object.assign(query, rangeQuery(), {clock: clock()}); if (S.tractor) query.asset_id = `${S.tractor},grid`; }
    fill(ui.exportNote, 'Preparing…');
    try {
      const text = new URLSearchParams(Object.entries(query).filter(([, v]) => known(v))).toString(), answer = await fetch(host.url('api/analytics/export') + '?' + text, {cache: 'no-store'});
      if (!answer.ok) { const doc = await answer.json().catch(() => ({})); throw new Error(doc.error || `HTTP ${answer.status}`); }
      const blob = await answer.blob(), name = /filename="?([^";]+)/.exec(answer.headers.get('Content-Disposition') || ''), link = h('a', {href: URL.createObjectURL(blob), download: name ? name[1] : `harvest_${what}.${format}`, onclick: e => e.stopPropagation()});
      document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      fill(ui.exportNote, `Saved ${link.download} (${bytesText(blob.size)}).`);
    } catch (e) { fill(ui.exportNote, `Not exported: ${e.message}`); }
  }

  /* ── Loading ── */
  const stale = epoch => epoch !== S.epoch || !S.on;
  async function loadLanes() {
    if (!S.run || S.mode === 'compare') return;
    const epoch = S.epoch, turn = S.turn = (S.turn || 0) + 1, run = S.runId, width = Math.max(400, Math.min(1600, ui.lanes.clientWidth || 900)), query = {run_id: run, clock: clock(), max_points: width, ...rangeQuery()}, began = performance.now();
    await Promise.all(lanes.filter(l => l.metrics && (!l.when || l.when())).map(async lane => {
      try {
        const doc = await get('series', {...query, metric: lane.metrics.join(','), asset_id: lane.assets ? lane.assets() : ''});
        if (stale(epoch) || turn !== S.turn || run !== S.runId) return;
        lane.data = doc; lane.failed = null; lane.el.classList.remove('dim');
        if (doc.run) S.run = {...S.run, ...doc.run};
        const lead = doc.series.find(s => s.metric === 'grid.draw_kw' || s.farm);
        if (lead) { S.clocks.run = S.run; S.clocks.learn(lead, !windowed()); }
      } catch (e) { if (stale(epoch) || turn !== S.turn) return; lane.failed = `Not loaded: ${e.message}`; lane.el.classList.add('dim'); }
    }));
    if (stale(epoch) || turn !== S.turn) return;
    S.tookMs = performance.now() - began;
    for (const lane of lanes) renderLane(lane);
    renderZoom(); renderCursor(); renderFresh();
  }
  async function loadFigures() {
    if (!S.runId) return;
    const epoch = S.epoch, run = S.runId;
    const [summary, , health] = await Promise.allSettled([get('summary', {run_id: run}), events.load(), get('health')]);
    if (stale(epoch) || run !== S.runId) return;
    if (health.status === 'fulfilled') { S.health = health.value; S.skew = S.health.now_ms - Date.now(); }
    if (summary.status === 'fulfilled') { S.summary = summary.value; S.run = {...S.run, ...summary.value.run}; S.error = null; } else S.error = summary.reason;
    renderAll();
  }
  async function loadRuns() {
    const epoch = S.epoch;
    try {
      const doc = await get('runs', {limit: 50});
      if (stale(epoch)) return false;
      const older = S.runs.filter(r => !doc.runs.some(n => n.run_id === r.run_id) && r.older);
      S.runs = [...doc.runs, ...older]; if (!older.length) S.cursorNext = doc.next_cursor;
      S.error = null; renderPickers();
      return true;
    } catch (e) { if (stale(epoch)) return false; S.error = e; S.failed = true; renderAll(); return false; }
  }
  async function olderRuns() {
    if (!S.cursorNext) return;
    const doc = await get('runs', {limit: 50, cursor: S.cursorNext});
    S.runs = [...S.runs, ...doc.runs.map(r => ({...r, older: true}))]; S.cursorNext = doc.next_cursor; renderPickers();
  }
  const liveRun = () => S.runs.find(r => r.live) || null;

  function choose(id, keepView) {
    const run = S.runs.find(r => r.run_id === id) || (S.run && S.run.run_id === id ? S.run : null);
    if (!run) return;
    const changed = S.runId !== id;
    S.runId = id;
    if (changed) {
      S.run = {...run, config: run.config || {}}; S.clocks = new Clocks(S.run); S.summary = null; S.elsewhere = null; S.cursor = null; S.zoom = null;
      { const link = keepView ? events.chosen : null; events.clear(); events.chosen = link; }
      if (!keepView) { S.custom = null; if (S.range === 'custom') S.range = 'full'; }
      if (S.tractor && run.config && run.config.tractors && !run.config.tractors.includes(S.tractor)) S.tractor = '';
      buildLanes();
    }
    renderPickers(); syncHash();
  }
  function buildLanes() {
    for (const lane of lanes) if (lane.chart) lane.chart.destroy();
    lanes = (farmRun() ? FARM_LANES() : plainValues() ? VALUE_LANES() : RECORDED_LANES()).map(buildLane);
    fill(ui.lanes, lanes.map(l => l.el));
  }

  async function refresh() {                                 // everything about the chosen run
    if (S.mode === 'compare') { await loadCompare(); return; }
    await loadFigures(); await loadLanes();
  }
  /* While a day is running: new readings every two seconds, and never faster
     than the history can comfortably answer. */
  function schedule() {
    clearTimeout(S.timers.fast); clearTimeout(S.timers.slow);
    if (!S.on) return;
    const live = S.mode !== 'compare' && S.run && S.run.state === 'active';
    if (live) S.timers.fast = setTimeout(async () => { await refresh(); schedule(); }, Math.max(POLL_MS, 8 * S.tookMs));
    else S.timers.slow = setTimeout(tickSlow, SLOW_POLL_MS);
  }
  async function tickSlow() {
    await loadRuns(); await follow();
    if (S.mode !== 'compare') { const epoch = S.epoch; try { const doc = await get('health'); if (!stale(epoch)) { S.health = doc; S.skew = doc.now_ms - Date.now(); renderFresh(); } } catch (_) { /* the next round reports it */ } }
    schedule();
  }
  /* In Live, a new farm day takes over by itself; a run chosen by hand stays. */
  async function follow() {
    if (S.mode !== 'live') return;
    const live = liveRun() || S.runs[0];
    if (live && live.run_id !== S.runId) { choose(live.run_id); ui.announce.textContent = live.live ? 'A new farm day is being recorded and is now shown.' : ''; renderAll(); await refresh(); }
  }

  /* ── Controls ── */
  let pickMark = '';
  function renderPickers() {
    const mark = JSON.stringify([S.mode, S.runId, S.otherId, S.tractor, S.range, S.clock, S.cursorNext, S.runs.map(runLabel), tractors()]);
    if (mark === pickMark || !ui.run) return;
    pickMark = mark;
    for (const [name, button] of Object.entries(ui.modes)) button.setAttribute('aria-pressed', String(S.mode === name));
    const option = (value, text, on) => { const o = h('option', {value}, text); o.selected = on; return o; };
    fill(ui.run, S.runs.map(r => option(r.run_id, runLabel(r), r.run_id === S.runId)));
    fill(ui.other, option('', 'Choose a run…', !S.otherId), S.runs.filter(r => r.run_id !== S.runId).map(r => option(r.run_id, runLabel(r), r.run_id === S.otherId)));
    fill(ui.tractor, option('', 'All tractors', !S.tractor), tractors().map(t => option(t, nameOf(t), t === S.tractor)));
    fill(ui.range, RANGES.map(([v, t]) => option(v, Number(v) ? `${t} of ${clock() === 'farm' ? 'farm time' : 'real time'}` : t, v === S.range)));
    ui.older.style.display = S.cursorNext ? '' : 'none';
    ui.runLabel.textContent = S.mode === 'compare' ? 'First run' : 'Run';
    for (const el of ui.onlyCompare) el.style.display = S.mode === 'compare' ? '' : 'none';
    for (const el of ui.notCompare) el.style.display = S.mode === 'compare' ? 'none' : '';
    ui.custom.style.display = S.mode !== 'compare' && S.range === 'custom' ? '' : 'none';
    ui.farm.setAttribute('aria-pressed', String(clock() === 'farm')); ui.utc.setAttribute('aria-pressed', String(clock() === 'utc'));
    ui.farm.disabled = !!S.run && !farmRun(); ui.farm.title = ui.farm.disabled ? 'A recording has no farm clock' : '';
  }
  /* One particular run, by its id. */
  function show(id) {
    S.mode = 'history'; S.epoch++;
    const known_ = S.runs.some(r => r.run_id === id) ? Promise.resolve() : get('summary', {run_id: id}).then(doc => { S.runs.push({...doc.run, older: true}); });
    known_.then(() => { choose(id); renderAll(); root.scrollIntoView({block: 'start'}); return refresh(); }).then(schedule).catch(() => {});
  }
  function setMode(mode) {
    if (S.mode === mode) return;
    S.mode = mode; S.epoch++; S.cursor = null;
    if (mode === 'live') { S.zoom = null; const live = liveRun() || S.runs[0]; if (live) choose(live.run_id); }
    if (mode === 'compare' && !S.otherId) {
      const mine = S.runs.find(r => r.run_id === S.runId), like = S.runs.filter(r => r.run_id !== S.runId && r.state === 'closed');
      S.otherId = ((like.find(r => mine && r.profile === mine.profile) || like[0]) || {}).run_id || null;
    }
    pickMark = ''; renderPickers(); renderAll(); syncHash(); refresh().then(schedule);
  }
  function parseMoment(text) {
    const m = /^\s*(\d{1,3}):(\d{2})(?::(\d{2}))?\s*$/.exec(text);
    if (!m || +m[2] > 59 || +(m[3] || 0) > 59) return null;
    const minutes = +m[1] * 60 + +m[2] + (+(m[3] || 0)) / 60;
    if (clock() === 'farm') return minutes;
    const start = S.run.started_ms ?? S.run.first_ms, day = Math.floor(start / 86400000) * 86400000;
    let ms = day + minutes * 60000;
    if (ms < start - 60000) ms += 86400000;                   // after midnight, still the same run
    return ms;
  }
  function applyCustom(e) {
    if (e) e.preventDefault();
    const low = parseMoment(ui.from.value), high = parseMoment(ui.to.value);
    if (low === null || high === null || high <= low) { fill(ui.customNote, 'Enter two times as HH:MM, the first one earlier.'); return; }
    fill(ui.customNote, ''); S.custom = both(low, high); S.zoom = null; windowChanged();
  }
  function setRange(value) {
    S.range = value; S.zoom = null; fill(ui.customNote, '');
    if (value === 'custom') { const [low, high] = fullWindow(); ui.from.value = timeText(low).replace(/ .*/, ''); ui.to.value = timeText(high).replace(/ .*/, ''); S.custom = both(low, high); }
    pickMark = ''; renderPickers(); windowChanged();
  }
  function setClock(value) {
    if (S.clock === value) return;
    S.clock = value; S.cursor = null; pickMark = ''; renderPickers();
    if (S.range === 'custom' && S.custom) { const [low, high] = S.custom[clock()]; ui.from.value = timeText(low).replace(/ .*/, ''); ui.to.value = timeText(high).replace(/ .*/, ''); }
    events.render(true); windowChanged();
  }
  function setTractor(value) { S.tractor = value; pickMark = ''; renderPickers(); renderAll(); for (const lane of lanes) renderLane(lane); syncHash(); loadLanes(); events.load(); }

  function syncHash() {
    const p = {};
    if (S.runId && S.mode !== 'live') p.run = S.runId;
    if (S.mode === 'compare') { p.view = 'compare'; if (S.otherId) p.with = S.otherId; }
    if (S.tractor) p.tractor = S.tractor;
    if (S.clock !== 'farm') p.clock = S.clock;
    if (S.range !== 'full' && S.range !== 'custom') p.range = S.range;
    if (S.zoom || (S.range === 'custom' && S.custom)) { const [low, high] = (S.zoom || S.custom).utc; if (known(low) && known(high)) { p.from = Math.round(low); p.to = Math.round(high); if (!p.run) p.run = S.runId; } }
    if (events.chosen) p.alert = events.chosen;
    host.hash(p);
  }
  function applyParams(p) {
    if (!p) return;
    if (p.clock === 'utc' || p.clock === 'farm') S.clock = p.clock;
    if (RANGES.some(r => r[0] === p.range) && p.range !== 'custom') S.range = p.range;
    if (p.tractor !== undefined && /^[\w:.-]{0,80}$/.test(p.tractor)) S.tractor = p.tractor;
    if (p.alert) events.chosen = p.alert;
    if (p.with) S.otherId = p.with;
    if (p.view === 'compare') S.mode = 'compare'; else if (p.run) S.mode = 'history'; else if (p.tractor !== undefined || p.live) S.mode = 'live';
  }

  function renderAll() {
    const none = !S.run, compare = S.mode === 'compare';
    ui.empty.style.display = none ? '' : 'none';
    for (const el of [ui.tiles, ui.lanePanel, ui.alertPanel, ui.more, ui.identity]) el.style.display = none || compare ? 'none' : '';
    ui.comparePanel.style.display = compare && !none ? '' : 'none';
    renderBanner();
    if (none) { renderEmpty(); return; }
    renderPickers();
    if (compare) return;
    renderIdentity(); renderTiles(); events.render(); renderDetails(); renderZoom();
  }
  function renderEmpty() {
    const since = S.health && (S.health.history_started_ms), wait = !S.runs.length && !S.error;
    fill(ui.empty, h('div', {class: 'an-empty-t'}, S.error ? 'No history to show' : S.health ? 'No farm day has been recorded yet' : 'Loading the history…'),
      since && wait ? h('p', {}, `History collection started at ${utcText(since, false)} UTC on ${dateText(since)}. Earlier data is unavailable.`) : null,
      !S.error && S.health ? h('p', {}, 'Start a farm day in Live Farm. Its data appear here within seconds, without restarting anything.') : null,
      h('button', {type: 'button', class: 'lv-btn', onclick: () => host.live(null)}, 'Open Live Farm'));
  }

  function build() {
    const button = (text, onclick, extra) => h('button', {type: 'button', class: 'lv-btn', onclick, ...extra}, text);
    ui.announce = h('div', {class: 'sr-only', role: 'status', 'aria-live': 'polite'});
    ui.modes = {live: button('Live', () => setMode('live')), history: button('History', () => setMode('history')), compare: button('Compare', () => setMode('compare'))};
    ui.run = h('select', {id: 'an-run', onchange: e => { const id = e.target.value; if (S.mode === 'live' && !(liveRun() && liveRun().run_id === id)) S.mode = 'history'; S.epoch++; choose(id); renderAll(); refresh().then(schedule); }});
    ui.other = h('select', {id: 'an-other', onchange: e => { S.otherId = e.target.value || null; syncHash(); pickMark = ''; renderPickers(); loadCompare(); }});
    ui.older = button('Older runs', () => olderRuns().catch(() => {}));
    ui.tractor = h('select', {id: 'an-tractor', onchange: e => setTractor(e.target.value)});
    ui.range = h('select', {id: 'an-range', onchange: e => setRange(e.target.value)});
    ui.from = h('input', {id: 'an-from', class: 'an-time', inputmode: 'numeric', placeholder: 'HH:MM', autocomplete: 'off'});
    ui.to = h('input', {id: 'an-to', class: 'an-time', inputmode: 'numeric', placeholder: 'HH:MM', autocomplete: 'off'});
    ui.customNote = h('span', {class: 'lv-hint', role: 'status'});
    ui.custom = h('form', {class: 'an-ctl', onsubmit: applyCustom}, h('label', {class: 'lv-lab', for: 'an-from'}, 'From'), ui.from, h('label', {class: 'lv-lab', for: 'an-to'}, 'to'), ui.to, h('button', {type: 'submit', class: 'lv-btn'}, 'Apply'), ui.customNote);
    ui.farm = button('Farm time', () => setClock('farm')); ui.utc = button('UTC', () => setClock('utc'));
    ui.exportNote = h('div', {class: 'lv-hint', role: 'status'});
    const ex = (what, text) => h('div', {class: 'an-ex'}, h('span', {}, text), h('button', {type: 'button', class: 'exp-btn', 'aria-label': `${text} as CSV`, onclick: () => download(what, 'csv')}, 'CSV'), h('button', {type: 'button', class: 'exp-btn', 'aria-label': `${text} as JSON`, onclick: () => download(what, 'json')}, 'JSON'));
    const exportMenu = h('details', {class: 'an-export'}, h('summary', {class: 'lv-btn'}, 'Export'), h('div', {class: 'an-pop'}, ex('samples', 'Readings in view'), ex('events', 'Task events of the run'), ex('alerts', 'All alerts, technical ones too'), ex('summary', 'Figures of the run'), ui.exportNote));
    const group = (label, control, ...more) => h('span', {class: 'an-ctl'}, h('label', {class: 'lv-lab', for: control.id}, label), control, ...more);
    const runs = group('Run', ui.run, ui.older); ui.runLabel = runs.querySelector('label');
    const other = group('Second run', ui.other), tractor = group('Tractor', ui.tractor), range = group('Range', ui.range), clocks = h('span', {class: 'an-ctl', role: 'group', 'aria-label': 'Clock'}, h('span', {class: 'lv-lab'}, 'Clock'), ui.farm, ui.utc);
    ui.onlyCompare = [other]; ui.notCompare = [tractor, range, clocks, exportMenu];
    ui.identity = h('div', {class: 'an-identity'}); ui.fresh = h('span', {class: 'an-chip'}); ui.banner = h('div', {class: 'an-banner'}); ui.tiles = h('div', {class: 'kpi-grid'});
    ui.empty = h('div', {class: 'an-empty'});
    ui.cursor = h('div', {class: 'an-cursor'}); ui.window = h('span', {class: 'an-window'}); ui.lanes = h('div', {class: 'an-lanes'});
    ui.zoomReset = button('Whole range', zoomReset);
    ui.lanePanel = h('section', {class: 'diag-panel an-panel', 'aria-label': 'Charts on one time axis', tabindex: '0', onkeydown: keys},
      h('div', {class: 'an-bar2'}, ui.cursor, h('span', {class: 'grow'}), ui.window, h('span', {class: 'lv-seg', role: 'group', 'aria-label': 'Zoom'}, button('−', () => zoomBy(2), {'aria-label': 'Zoom out'}), button('+', () => zoomBy(0.5), {'aria-label': 'Zoom in'}), ui.zoomReset)),
      ui.lanes, h('div', {class: 'an-foot'}, 'Drag across a chart to zoom in, double-click to see everything again. Keyboard: ← → move the cursor, + − zoom, Shift with ← → moves the view, 0 resets.'));
    ui.alertPanel = h('section', {class: 'diag-panel', 'aria-labelledby': 'an-alert-title'}, h('div', {class: 'diag-title'}, h('span', {id: 'an-alert-title'}, 'Events and alerts'), events.ui.note), events.ui.sevs, events.ui.list, events.ui.more);
    ui.details = h('div', {class: 'an-details'});
    ui.more = h('details', {class: 'lv-more an-more'}, h('summary', {}, 'All figures: energy, tractors, chargers and tasks'), ui.details);
    ui.compare = h('div', {}); ui.comparePanel = h('section', {class: 'diag-panel', 'aria-label': 'Comparison of two runs', style: 'display:none'}, h('div', {class: 'diag-title'}, 'Two runs side by side'), ui.compare);
    fill(root, ui.announce, h('div', {class: 'an-top', role: 'group', 'aria-label': 'What to show'}, h('span', {class: 'lv-seg', role: 'group', 'aria-label': 'Mode'}, Object.values(ui.modes)), runs, other, tractor, range, ui.custom, clocks, h('span', {class: 'grow'}), exportMenu),
      ui.banner, ui.identity, ui.empty, ui.tiles, ui.lanePanel, ui.alertPanel, ui.more, ui.comparePanel);
    document.addEventListener('click', e => { if (exportMenu.open && !exportMenu.contains(e.target)) exportMenu.open = false; });
    new MutationObserver(() => { theme = {}; if (S.on && S.run) { if (S.mode === 'compare') renderCompare(); else { for (const lane of lanes) renderLane(lane); events.render(true); } } }).observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    document.addEventListener('visibilitychange', () => { if (!S.on) return; if (document.hidden) { clearTimeout(S.timers.fast); clearTimeout(S.timers.slow); } else tickSlow(); });
  }

  async function renderSide() {
    try {
      const doc = await get('catalog');
      const mine = doc.rules.filter(r => r.destination === 'analytics');
      fill(side, mine.map(r => h('details', {class: 'lv-more'}, h('summary', {}, h('span', {class: 'an-sev ' + r.severity}, severity(r.severity).icon), ` ${r.title}`), h('div', {}, h('p', {}, r.meaning), h('ul', {}, Object.entries(r.limits).map(([name, l]) => h('li', {}, `${l.text}: `, h('b', {}, `${num(l.value, 3)}${l.unit ? ' ' + l.unit : ''}`)))), h('p', {class: 'an-foot'}, `${r.id}, version ${r.version}`)))), h('p', {class: 'an-foot'}, `${doc.rules.length - mine.length} more rules watch the services and the readings. They are listed in Diagnostics.`));
    } catch (_) { fill(side, h('p', {class: 'an-foot'}, 'The rules could not be loaded.')); }
  }

  return {
    async open(params) {
      if (!ui.run) { build(); renderSide(); }
      if (S.on) { S.epoch++; } else { S.on = true; S.epoch++; S.timers.fresh = setInterval(renderFresh, 1000); }
      applyParams(params);
      const wanted = params && params.run, epoch = S.epoch;
      renderAll();
      try { S.health = await get('health'); S.skew = S.health.now_ms - Date.now(); } catch (_) { /* loadRuns reports it */ }
      if (stale(epoch)) return;
      if (await loadRuns()) {
        while (wanted && !S.runs.some(r => r.run_id === wanted) && S.cursorNext) await olderRuns();
        if (stale(epoch)) return;
        const pick = S.runs.find(r => r.run_id === wanted) || (S.mode === 'live' || !S.runId ? liveRun() || S.runs[0] : S.runs.find(r => r.run_id === S.runId));
        if (wanted && pick && pick.run_id !== wanted) { S.mode = 'live'; events.chosen = null; }
        if (pick) {
          choose(pick.run_id, true);
          if (params && params.from && params.to && +params.to > +params.from) {
            await loadLanes();                                  // teaches the two clocks about each other
            const low = +params.from, high = +params.to;
            S.zoom = {utc: [low, high], farm: farmRun() ? [S.clocks.toFarm(low), S.clocks.toFarm(high)] : [low, high]};
            syncHash();
          }
        }
        renderAll(); await refresh();
        if (events.chosen) { const id = events.chosen, a = await events.find(id); if (stale(epoch)) return; if (a && a.destination === 'analytics') events.select(id, true); else { events.chosen = null; S.elsewhere = a ? id : null; renderBanner(); syncHash(); } }
      }
      schedule();
    },
    close() {
      if (!S.on) return;
      S.on = false; S.epoch++; S.cursor = null;
      for (const timer of Object.values(S.timers)) { clearTimeout(timer); clearInterval(timer); }
    },
    state: S,
  };
}
