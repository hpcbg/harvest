/* The stored history in words: what Analytics and Diagnostics share.

   Asking for it (GET /api/analytics/* and nothing else), writing times, numbers
   and runs the same way everywhere, and the list of events.

   WHERE AN EVENT IS SHOWN IS DECIDED BY THE SERVER.  A list asks for one place
   -- analytics, communication or data_quality -- and gets what belongs there,
   filtered and counted over the whole run before a page is cut.  No page sorts
   events by itself, and none takes the pages it has loaded for everything.
*/

const PAGE = 200;                    // events in one answer: the most the server gives

/* Severities.  One that this page does not know is named as it came. */
export const SEVERITY = {
  critical: {icon: '◆', label: 'Critical', token: '--red', rank: 0},
  warning: {icon: '▲', label: 'Warning', token: '--amber', rank: 1},
  info: {icon: '●', label: 'Note', token: '--blue', rank: 2},
};
export const severity = name => SEVERITY[name] || {icon: '○', label: nameOf(name || 'unknown'), token: '--text2', rank: 3};
export const REASONS = {
  held: 'paused', collector_stopped: 'history service stopped', device_unreachable: 'device silent',
  broker_unreachable: 'broker unreachable', before_first_sample: 'before the first reading',
  after_last_sample: 'after the last reading', not_observed: 'no data',
  messages_lost: 'messages lost', too_large: 'message too large',
};
export const SOURCES = {simulation: 'Simulation', replay: 'Replay of a recording', field_telemetry: 'Recorded telemetry',
  field_devices: 'Field devices', ros: 'ROS 2 values without a farm day', unknown: 'Unknown source'};
/* How the readings got into the context broker.  Never both for one reading. */
export const WAYS = {
  dds: ['ROS 2 over DDS', 'HARVEST’s ROS 2 node published them on DDS, and Orion-LD received them there itself.'],
  http: ['HTTP mirror', 'HARVEST’s service fiware-sync wrote them to Orion-LD over HTTP.'],
  mixed: ['ROS 2 over DDS and HTTP mirror', 'The way changed during this run. Every reading is stored from one of the two only.'],
};
export const FAMILIES = {tractor: 'batteries', motion: 'motion', charger: 'chargers', grid: 'grid', load: 'consumers',
  tasks: 'tasks', storage: 'storage', engine: 'simulator', telemetry: 'telemetry', integration: 'ROS 2 switch'};
export const ENGINES = {lightweight: 'Lightweight', mujoco: 'MuJoCo', isaac: 'Isaac Sim'};
export const CLOSED = {session_stopped: 'the simulation was stopped', new_day: 'a new day was started',
  next_day: 'the farm day ended at midnight', new_run: 'a new run began', superseded: 'a newer run replaced it',
  service_stopped: 'HARVEST was stopped', interrupted: 'HARVEST ended without closing it',
  work_unfinished: 'the day was over, with work unfinished', source_silent: 'its ROS 2 source fell silent'};

/* ── Small helpers ──────────────────────────────────────────────────────── */
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key === 'class') el.className = value;
    else if (key === 'style') el.style.cssText = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  // Text only ever enters the page as text: names come from the farm's data.
  for (const kid of kids.flat(9)) if (kid !== null && kid !== undefined && kid !== false) el.append(kid);
  return el;
}
export const fill = (el, ...kids) => { el.replaceChildren(...kids.flat(9).filter(k => k !== null && k !== undefined && k !== false)); return el; };
export const nameOf = id => { const t = String(id ?? '').replace(/_/g, ' '); return t.charAt(0).toUpperCase() + t.slice(1); };
export const known = v => v !== null && v !== undefined && !Number.isNaN(v);
export function num(v, digits = 1) {
  return known(v) ? Number(v).toLocaleString('en-GB', {maximumFractionDigits: digits}) : 'n/a';
}
const two = n => String(Math.floor(n)).padStart(2, '0');
export function farmText(minutes, seconds = false) {
  if (!known(minutes)) return 'n/a';
  const day = Math.floor(minutes / 1440), m = minutes - day * 1440;
  const text = two(m / 60) + ':' + two(m % 60) + (seconds && m % 1 ? ':' + two((m % 1) * 60) : '');
  return day ? `${text} (+${day} d)` : text;
}
export function utcText(ms, seconds = true) {
  if (!known(ms)) return 'n/a';
  const d = new Date(ms);
  return two(d.getUTCHours()) + ':' + two(d.getUTCMinutes()) + (seconds ? ':' + two(d.getUTCSeconds()) : '');
}
/* As many decimals as asked for, zeros included: 78.80 beside 78.88 shows the change. */
export const exact = (v, digits) => known(v) ? Number(v).toLocaleString('en-GB', {minimumFractionDigits: digits, maximumFractionDigits: digits}) : 'n/a';
export const dateText = ms => known(ms) ? new Date(ms).toISOString().slice(0, 10) : 'n/a';
export function spanText(minutes) {
  if (!known(minutes)) return 'n/a';
  if (minutes === 0) return '0 min';
  if (minutes < 1) return `${Math.round(minutes * 60)} s`;
  if (minutes < 60) return `${num(minutes, minutes < 10 ? 1 : 0)} min`;
  const whole = Math.round(minutes);
  return `${Math.floor(whole / 60)} h ${two(whole % 60)} min`;
}
export function ageText(seconds) {
  if (!known(seconds)) return 'n/a';
  if (seconds < 90) return `${Math.max(0, Math.round(seconds))} s ago`;
  if (seconds < 5400) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 129600) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} days ago`;
}
export function bytesText(n) {
  if (!known(n)) return 'n/a';
  return n < 1e6 ? `${num(n / 1e3, 0)} kB` : n < 1e9 ? `${num(n / 1e6, 1)} MB` : `${num(n / 1e9, 2)} GB`;
}
export function table(heads, rows, note) {
  return [note ? h('div', {class: 'an-foot'}, note) : null, h('table', {class: 'task-table'}, h('thead', {}, h('tr', {}, heads.map(t => h('th', {scope: 'col'}, t)))),
    h('tbody', {}, rows.map(r => h('tr', {}, r.map(v => h('td', {}, v))))))];
}
export function bar(share, color) { return h('span', {class: 'an-bar', 'aria-hidden': 'true'}, h('i', {style: `width:${Math.max(0, Math.min(100, share))}%;--c:${color}`})); }
export function pill(text, state) { return h('span', {class: 'dstate ds-' + state}, text); }
export const chip = (k, v, cls, title) => h('span', {class: 'an-chip ' + (cls || ''), title}, h('span', {class: 'k'}, k), ' ', v);
export const plural = (n, one, many) => `${num(n, 0)} ${n === 1 ? one : many || one + 's'}`;

/* A moment on both clocks of a run: farm time first, if it has one. */
export const moments = (run, ms, farm) => run && run.time_base === 'farm' ? [farmText(farm), utcText(ms)] : [`${dateText(ms)} ${utcText(ms)}`];
export function runLabel(r) {
  const began = r.started_ms ?? r.first_ms, when = `${dateText(began).slice(5)} ${utcText(began, false)}`, what = r.time_base === 'farm' ? `${(r.profile || 'farm').replace(/_/g, ' ')} · ${ENGINES[r.engine] || r.engine || 'no engine'}` : `${SOURCES[r.source_kind] || 'Telemetry'}`;
  const done = r.headline && r.headline.tasks_done, tail = r.live ? ' · live' : r.state === 'active' ? ' · open' : done && known(done.of) ? ` · ${done.value} of ${done.of} tasks` : '';
  return `${when} UTC · ${what}${tail}`;
}

/* What a stored run is, in a row of small labels. */
export function runChips(r) {
  return [chip('Source', `${SOURCES[r.source_kind] || nameOf(r.source_kind)}, stored FIWARE history`),
    WAYS[r.data_path] ? chip('Into Orion-LD by', WAYS[r.data_path][0], '', WAYS[r.data_path][1]) : null,
    r.profile ? chip('Farm', r.farm_name || r.profile) : null, r.engine ? chip('Engine', ENGINES[r.engine] || r.engine) : null,
    r.time_base === 'farm' ? chip('Farm day', `${r.farm_day}, ${farmText(r.farm_start)} – ${farmText(r.farm_end)}`) : null,
    chip('UTC', `${dateText(r.started_ms)} ${utcText(r.started_ms)} – ${r.ended_ms ? utcText(r.ended_ms) : utcText(r.last_ms)}`)];
}

/* ── Asking ─────────────────────────────────────────────────────────────── */
export function reader(url) {
  return async function get(name, query = {}, signal = undefined) {
    const params = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) if (known(value) && value !== '') params.set(key, value);
    const text = params.toString();
    const answer = await fetch(url('api/analytics/' + name) + (text ? '?' + text : ''), {signal, cache: 'no-store'});
    let document_;
    try { document_ = await answer.json(); } catch (_) { throw new Error(`The server gave no readable answer (HTTP ${answer.status}).`); }
    if (!answer.ok) { const e = new Error(document_.error || `HTTP ${answer.status}`); e.reason = document_.reason; e.status = answer.status; throw e; }
    return document_;
  };
}
/* Why there is no history to show, and what to do about it. */
export function unavailable(error) {
  return [error.message, error.reason === 'not_configured' || error.reason === 'no_history'
    ? h('div', {class: 'an-foot'}, 'The history is part of the normal launch: ./run_harvest_dashboard.sh. The other tabs work without it.') : null];
}

/* ── The events of one run that belong in one place ─────────────────────── */
/* view() says what surrounds the list: {run, tractor, tractors, chargers}.
   actions(event, tractor) gives the buttons under an opened event.
   changed('chosen') follows a choice, changed() new data. */
export function eventList({get, destination, view, none, actions = () => [], changed = () => {}, announce = () => {}}) {
  const E = {rows: new Map(), counts: null, next: null, pages: 0, scope: '', severity: new Set(), chosen: null, observed: new Map(), seen: null, error: null, waiting: false};
  const ui = {note: h('span', {class: 'diag-note'}), sevs: h('div', {class: 'an-sevs', role: 'group', 'aria-label': 'Filter by severity'}), list: h('ul', {class: 'an-alerts'}), more: h('div', {class: 'an-more-events'})};

  const scope = () => { const v = view(); return {run_id: v.run ? v.run.run_id : '', destination, tractor: v.tractor || '', severity: [...E.severity].sort().join(',')}; };
  const about = a => { const v = view(); return !v.tractor || (a.related || []).includes(v.tractor) || !(a.related || []).some(r => v.tractors.includes(r)); };
  const list = () => [...E.rows.values()].filter(a => about(a) && (!E.severity.size || E.severity.has(a.severity)))
    .sort((p, q) => (p.state === 'open' ? 0 : 1) - (q.state === 'open' ? 0 : 1) || severity(p.severity).rank - severity(q.severity).rank || q.first_ms - p.first_ms);
  const selected = () => E.chosen ? E.rows.get(E.chosen) || null : null;
  /* How many there are in the run, loaded or not, with the chosen severities. */
  const total = () => Object.entries((E.counts || {}).by_severity || {}).reduce((n, [name, count]) => n + (!E.severity.size || E.severity.has(name) ? count : 0), 0);

  async function load() {
    const asked = scope(), mark = JSON.stringify(asked), current = () => mark === JSON.stringify(scope());
    if (!asked.run_id) return;
    try {
      const doc = await get('alerts', {...asked, order: 'open_first', limit: PAGE}), rows = new Map(doc.alerts.map(a => [a.alert_id, a]));
      if (!current()) return;                          // the choice changed while the answer was on its way
      if (mark === E.scope) {                          // the same list again: keep the older pages, and see what became of open events
        const gone = [...E.rows.values()].filter(a => a.state === 'open' && !rows.has(a.alert_id)).slice(0, PAGE);
        if (gone.length) for (const a of (await get('alerts', {run_id: asked.run_id, limit: PAGE, alert_id: gone.map(a => a.alert_id).join(',')})).alerts) rows.set(a.alert_id, a);
        if (!current()) return;
        for (const [id, a] of E.rows) if (!rows.has(id)) rows.set(id, a);
      } else { E.pages = 0; E.seen = null; }
      if (E.pages < 2) { E.pages = 1; E.next = doc.next_cursor; }
      Object.assign(E, {rows, counts: doc.counts, scope: mark, error: null});
      tell();
    } catch (e) { if (!current()) return; E.error = e; }
    render(); changed();
    const open = selected();
    if (open && open.state === 'open') observe(open);
  }
  async function more() {
    if (!E.next || E.waiting) return;
    const asked = scope(), mark = JSON.stringify(asked);
    E.waiting = true; render(true);
    try {
      const doc = await get('alerts', {...asked, order: 'open_first', limit: PAGE, cursor: E.next});
      if (mark === E.scope) { for (const a of doc.alerts) if (!E.rows.has(a.alert_id)) E.rows.set(a.alert_id, a); E.next = doc.next_cursor; E.pages += 1; }
    } catch (e) { E.error = e; }
    E.waiting = false; render(true); changed();
  }
  /* One event by its id, as a link names it: also one on a later page, and one that belongs elsewhere. */
  async function find(id) {
    if (E.rows.has(id)) return E.rows.get(id);
    const {run_id} = scope();
    try {
      const [a] = (await get('alerts', {run_id, alert_id: id})).alerts;
      if (a && a.destination === destination && run_id === scope().run_id) { E.rows.set(id, a); render(true); }
      return a || null;
    } catch (_) { return null; }
  }
  function clear() { Object.assign(E, {rows: new Map(), counts: null, next: null, pages: 0, scope: '', chosen: null, seen: null, error: null}); E.observed.clear(); render(true); }
  /* Said once: an alarm that opened while the reader was looking at this list. */
  function tell() {
    const open = [...E.rows.values()].filter(a => a.state === 'open' && a.severity !== 'info');
    if (E.seen) for (const a of open) if (!E.seen.has(a.alert_id)) announce(`New ${severity(a.severity).label.toLowerCase()}: ${a.title}`);
    E.seen = new Set(open.map(a => a.alert_id));
  }

  /* ── When, and for how long ── */
  const endOf = a => { const r = view().run; return known(a.resolved_ms) ? [a.resolved_ms, a.resolved_farm] : a.state === 'open' && r && r.live ? [Math.max(a.last_ms, r.last_ms), r.farm_end] : [a.last_ms, a.last_farm]; };
  function lasted(a) {
    // What happened on the farm in farm time, an outage of services or readings in real time.
    const [ms, farm] = endOf(a), wall = a.category === 'service' || (a.category === 'quality' && ((a.evidence || {}).duration || {}).unit === 's'), r = view().run;
    return known(farm) && known(a.first_farm) && !wall ? `${spanText(Math.max(0, farm - a.first_farm))} farm time`
      : spanText(Math.max(0, ms - a.first_ms) / 60000) + (r && r.time_base === 'farm' ? ' real time' : '');
  }
  function select(id, jump) {
    E.chosen = E.chosen === id && !jump ? null : id;
    render(true); changed('chosen');
    if (E.chosen) { observe(selected()); if (jump) { const el = document.getElementById('an-alert-' + id); if (el) { el.scrollIntoView({block: 'nearest'}); el.querySelector('button').focus({preventScroll: true}); } } }
  }
  /* The stored readings a verdict rests on, over the time of the event. */
  async function observe(a) {
    if (!a || !a.metrics.length || (E.observed.has(a.alert_id) && a.state !== 'open')) return;
    const {run_id} = scope(), [end] = endOf(a), pad = Math.max((end - a.first_ms) * 0.25, 12000);
    let doc;
    try { doc = await get('series', {run_id, metric: a.metrics.join(','), asset_id: [...new Set([...(a.related || []), 'grid', 'farm'])].join(','), clock: 'utc', start: (a.first_ms - pad) / 1000, end: (end + pad) / 1000, max_points: 400}); } catch (e) { doc = {error: e.message}; }
    if (scope().run_id !== run_id) return;
    E.observed.set(a.alert_id, doc);
    if (E.chosen === a.alert_id) render(true);
  }

  /* ── On the page ── */
  function factOf(fact) {
    if (!fact || fact.value === undefined) return 'n/a';
    const v = fact.value;
    return (typeof v === 'number' ? num(v, 2) : typeof v === 'boolean' ? (v ? 'yes' : 'no') : nameOf(v)) + (fact.unit ? ` ${fact.unit}` : '') + (fact.meaning ? ` (${fact.meaning})` : '');
  }
  function observations(a) {
    const doc = E.observed.get(a.alert_id);
    if (!a.metrics.length) return null;
    if (!doc) return h('div', {class: 'an-foot'}, 'Loading the readings behind this event…');
    if (doc.error) return h('div', {class: 'an-foot'}, `The readings could not be loaded: ${doc.error}`);
    const rows = doc.series.filter(s => s.count).map(s => {
      let first, last, range;
      if (s.spans) { const words = s.spans.map(p => typeof p.value === 'boolean' ? (p.value ? 'yes' : 'no') : String(p.value)); [first, last] = [words[0], words[words.length - 1]]; range = `${s.spans.length} state${s.spans.length === 1 ? '' : 's'}`; } else { const v = s.value.filter(known); [first, last] = [num(v[0], 2), num(v[v.length - 1], 2)]; range = `${num(Math.min(...v), 2)} to ${num(Math.max(...v), 2)}${s.unit ? ' ' + s.unit : ''}`; }
      return [nameOf(s.asset_id), s.label, first, last, range, String(s.count), s.gaps.length ? plural(s.gaps.length, 'gap') : 'complete'];
    });
    return h('div', {class: 'an-scroll'}, table(['Equipment', 'Reading', 'First', 'Last', 'Range', 'Readings', 'Data'], rows));
  }
  function item(a) {
    const look = severity(a.severity), open = E.chosen === a.alert_id, e = a.evidence || {}, v = view(), r = v.run, id = 'an-alert-' + a.alert_id;
    const who = (a.related || []).filter(x => v.tractors.includes(x) || v.chargers.includes(x)), when = (ms, farm) => moments(r, ms, farm).join(' farm time · ') + ' UTC';
    const head = h('button', {type: 'button', class: 'an-alert-head', 'aria-expanded': String(open), onclick: () => select(a.alert_id)},
      h('span', {class: 'an-sev ' + a.severity}, h('span', {'aria-hidden': 'true'}, look.icon), ` ${look.label}`),
      h('span', {class: 't'}, a.title),
      h('span', {class: 'w'}, `${known(a.first_farm) && r && r.time_base === 'farm' ? farmText(a.first_farm) : utcText(a.first_ms) + ' UTC'} · ${lasted(a)} · `, h('b', {class: a.state}, a.state === 'open' ? 'open' : 'resolved')));
    if (!open) return h('li', {id}, head);
    /* A statistical comparison shows what it was held against: the usual range, how many episodes of how many earlier days, and how far off. */
    const base = (e.context || {}).baseline, day = ms => new Date(ms).toISOString().slice(0, 10);
    const usual = !base ? [] : [['Usual range', base.expected_range ? `${num(base.expected_range[0])} to ${num(base.expected_range[1])} ${base.unit} (${base.of})` : 'none'],
      ['Compared with', `${base.episodes} episodes of ${base.farm_days} earlier farm days${base.period && known(base.period.from_ms) ? `, ${day(base.period.from_ms)} to ${day(base.period.to_ms)}` : ''}`
        + (Object.keys(base.left_out || {}).length ? `; left out: ${Object.entries(base.left_out).map(([why, n]) => `${n} ${why.replace(/_/g, ' ')}`).join(', ')}` : '')],
      ['Deviation', `${num(e.context.deviation_spreads, 1)} spreads${known(e.context.deviation_pct) ? `, ${num(e.context.deviation_pct, 0)} %` : ''} (median and median absolute deviation)`]];
    const facts = [['Observed', factOf(e.observed)], ['Threshold', factOf(e.threshold)], ...usual, ['Duration', lasted(a)], ['Began', when(a.first_ms, a.first_farm)],
      ['Noticed', known(a.seconds_to_detect) ? `${num(a.seconds_to_detect, 0)} s after it began` : 'time not recorded'], ['Last confirmed', when(a.last_ms, a.last_farm)],
      ['State', a.state === 'open' ? 'open' : `resolved${a.resolution && a.resolution !== 'cleared' ? ` (${nameOf(a.resolution).toLowerCase()})` : ''}`],
      ['Equipment', (who.length ? who : [a.asset_id]).map(nameOf).join(', ')], ['Occurrences', String(a.occurrences)],
      ['Rule', `${a.rule} version ${a.rule_version}, ${a.method === 'rule' ? 'a fixed rule' : 'an experimental statistical comparison'}`]];
    const doing = actions(a, who.find(x => v.tractors.includes(x)) || null);
    return h('li', {id, class: 'open'}, head, h('div', {class: 'an-alert-body'},
      a.detail ? h('p', {}, a.detail) : null, h('p', {class: 'm'}, a.meaning || 'This version of HARVEST does not know the rule. What it stored is shown as it is.'),
      h('dl', {class: 'an-facts'}, facts.map(([k, x]) => h('div', {}, h('dt', {}, k), h('dd', {}, x)))),
      a.metrics.length ? h('h4', {}, 'Readings behind this event') : null, observations(a),
      a.causes.length || a.checks.length ? h('div', {class: 'an-two tight'},
        h('div', {}, h('h4', {}, 'Likely explanations'), h('ul', {}, a.causes.map(c => h('li', {}, c)))),
        h('div', {}, h('h4', {}, 'Recommended checks'), h('ul', {}, a.checks.map(c => h('li', {}, c))))) : null,
      doing.length ? h('div', {class: 'an-acts'}, doing) : null));
  }
  let drawn = '';
  function render(force) {
    const rows = list(), c = E.counts || {open: 0, resolved: 0, by_severity: {}}, all = total(), v = view();
    const mark = JSON.stringify([E.chosen, v.tractor, [...E.severity], v.run && v.run.live, E.error && E.error.message, c.by_severity, c.open, E.next, rows.map(a => [a.alert_id, a.state, a.title, a.last_ms])]);
    if (!force && mark === drawn) return;
    drawn = mark;
    const held = document.activeElement && ui.list.contains(document.activeElement) ? document.activeElement.closest('li') : null, focus = held && held.id;
    fill(ui.sevs, [...new Set([...Object.keys(SEVERITY), ...Object.keys(c.by_severity)])].map(name => h('button', {type: 'button', class: 'an-mini', 'aria-pressed': String(E.severity.has(name)),
      onclick: () => { E.severity.has(name) ? E.severity.delete(name) : E.severity.add(name); render(true); changed(); load(); }}, h('span', {class: 'an-sev ' + name}, severity(name).icon), ` ${severity(name).label} ${num(c.by_severity[name] || 0, 0)}`)));
    fill(ui.note, E.counts ? `${num(c.open, 0)} open · ${num(c.resolved, 0)} resolved` : '');
    fill(ui.list, E.error ? h('li', {class: 'none'}, `The events could not be loaded: ${E.error.message}`) : null,
      rows.length ? rows.map(item) : E.error ? null : h('li', {class: 'none'}, !E.counts ? 'Loading the events…' : E.severity.size ? 'No alerts of this severity.' : typeof none === 'function' ? none(view().run) : none));
    fill(ui.more, E.next && all > rows.length ? [h('button', {type: 'button', class: 'lv-btn', onclick: more}, E.waiting ? 'Loading…' : 'Show older events'), h('span', {class: 'lv-hint'}, ` ${num(rows.length, 0)} of ${num(all, 0)} shown`)] : null);
    if (focus) { const again = document.getElementById(focus); if (again) again.querySelector('button').focus({preventScroll: true}); }
  }

  return {ui, state: E, load, more, find, clear, select, selected, list, total, render, lasted, endOf, observe, get chosen() { return E.chosen; }, set chosen(id) { E.chosen = id; }};
}
