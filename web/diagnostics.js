/* HARVEST Diagnostics, the part that rests on the stored history.

   Two questions, kept apart on the page:
   -- RIGHT NOW: does the history service run, does the context broker answer,
      do messages arrive?  (GET /api/analytics/health)
   -- IN A STORED RUN: what went wrong between the services, and can its
      readings be trusted?  (summary and alerts of that run)

   It needs nothing from the Analytics tab: it can be opened first, asks for
   itself, and is silent while another tab is shown.  It sends GET requests only.
*/

import {CLOSED, FAMILIES, REASONS, WAYS, ageText, bar, bytesText, chip, dateText, eventList, farmText, fill, h, known, nameOf, num, pill, plural,
  reader, runChips, runLabel, severity, spanText, table, unavailable, utcText} from './stored.js';

const LIVE_POLL_MS = 5000, SLOW_POLL_MS = 15000;
const LOSS_ROWS = 12;

/* places: {now, run, rules} -- the elements of the page to fill.
   host: {url, hash(params), view(name, params), live()}. */
export function createDiagnostics(places, host) {
  const D = {on: false, epoch: 0, follow: true, runs: [], cursor: null, run: null, summary: null, health: null, skew: 0, tractor: '', via: '', error: null, missing: null,
    busy: null, timer: 0, read: 0, wanted: null};
  const ui = {};
  const get = reader(host.url);
  const now = () => Date.now() + D.skew;
  const tractors = () => [...new Set([...(((D.run || {}).config || {}).tractors || []), ...((D.summary && D.summary.tractors) || []).map(t => t.asset_id)])].sort();
  const chargers = () => Object.keys(((D.run || {}).config || {}).chargers || {}).sort();
  const farmRun = () => !!D.run && D.run.time_base === 'farm';

  /* The events of each part, sorted out by the server. */
  const part = (destination, none) => eventList({
    get, destination, none, announce: text => { ui.announce.textContent = text; },
    view: () => ({run: D.run, tractor: D.tractor, tractors: tractors(), chargers: chargers()}),
    changed: why => { if (!D.on) return; if (why === 'chosen') syncHash(); renderNotes(); },
    actions: a => [h('button', {type: 'button', class: 'lv-btn', onclick: () => {
      const [end] = lists[destination].endOf(a), pad = Math.max((end - a.first_ms) * 0.25, 12000);
      host.view('analytics', {run: D.run.run_id, tractor: D.tractor, from: Math.round(a.first_ms - pad), to: Math.round(end + pad)});
    }}, 'See that time in Analytics')],
  });
  const lists = {
    communication: part('communication', 'No interruption between the services was recorded in this run.'),
    data_quality: part('data_quality', 'No doubtful reading was recorded in this run.'),
  };
  const every = action => Promise.all(Object.values(lists).map(action));

  /* ── Right now ── */
  function ddsText(dds) {
    const topics = (dds && dds.topics) || [], sum = name => topics.reduce((n, t) => n + (t[name] || 0), 0);
    if (!topics.length) return 'none. Without ROS 2 the HTTP mirror fills the history.';
    /* Documents and plain values have a subscription each; one that fails alone is named. */
    const readBack = Object.entries(dds.forms || {}).filter(([, form]) => form && form.mode === 'polling').map(([name]) => name === 'documents' ? 'the documents' : 'the plain values');
    return `${num(sum('received'), 0)} received on ${topics.length} topics, last ${ageText((now() - dds.received_ms) / 1000)}. ${num(sum('missing'), 0)} missing${sum('withheld') ? `, ${num(sum('withheld'), 0)} held back as too large` : ''}${sum('duplicates') ? `, ${num(sum('duplicates'), 0)} delivered again and counted once` : ''}.${readBack.length ? ` The broker does not notify the history of ${readBack.join(' and ')}: they are read back every second, and what came in between two readings counts as missing.` : ''}`;
  }
  /* Its subscriptions keep going to another address: more than one move, and not long ago. */
  const contested = sub => (sub.taken || 0) > (sub.count || 1) && known(sub.taken_ms) && now() - sub.taken_ms < 120000;
  function renderNow() {
    if (!D.health) {
      ui.nowNote.textContent = '';
      fill(ui.now, D.missing ? h('div', {class: 'an-say bad', role: 'status'}, unavailable(D.missing)) : h('p', {class: 'an-foot'}, 'Asking the history service…'));
      return;
    }
    const H = D.health, c = H.collector || {}, rule = c.rules || {}, broken = Object.values(rule.failures || {}), sub = c.subscription || {}, broker = c.broker || {}, lost = (H.streams || []).reduce((n, x) => n + (x.lost || 0), 0);
    const dropped = (c.queue_dropped || 0) + (c.batches_lost || 0), refused = Object.values(c.rejected || {}).reduce((n, v) => n + v, 0);
    ui.nowNote.textContent = D.missing ? '' : `updated ${new Date().toLocaleTimeString()}`;
    fill(ui.now, D.missing ? h('div', {class: 'an-say warn', role: 'status'}, `No answer since then: ${D.missing.message}`) : null, h('dl', {class: 'an-health'}, [
      ['History service', pill(c.running ? 'running' : 'silent', c.running ? 'healthy' : 'failed'), c.running ? (known(c.last_write_ms) ? `last write ${ageText((now() - c.last_write_ms) / 1000)}` : 'nothing written since it started') : `last heard ${ageText(c.age_s)}. Nothing new is being recorded; what was stored before stays readable.`],
      ['Context broker', pill(broker.reachable ? 'reachable' : 'silent', broker.reachable ? 'healthy' : 'failed'), broker.reachable ? `${c.mode === 'notifications' ? 'notifies the history of every update' : 'is asked at intervals'}${known((c.lag_ms || {}).median) ? `, delay ${num(c.lag_ms.median, 0)} ms` : ''}`
        : known(broker.since_ms) ? `has not answered since ${utcText(broker.since_ms)} UTC. The stored history is complete up to then, and the farm itself is not affected.` : 'has not answered yet'],
      ['Subscriptions', contested(sub) ? pill('contested', 'failed') : pill(sub.state || 'none', sub.state === 'active' ? 'healthy' : 'unknown'), contested(sub) ? `taken back ${plural(sub.taken, 'time')} from another receiver (${sub.other_endpoint}), last ${ageText((now() - sub.taken_ms) / 1000)}. Two histories use one broker and interrupt each other: give each its own broker, or stop one.` : sub.resumed ? `resumed ${plural(sub.resumed, 'time')}` : `${sub.count || 1} of Orion-LD, checked regularly`],
      ['Messages over DDS', null, ddsText(c.dds)],
      ['Dropped or rejected', null, `${plural(dropped, 'batch', 'batches')}, ${plural(refused, 'reading')}${lost ? `, ${plural(lost, 'task event')} never arrived` : ''}`],
      ['Rules', broken.length ? pill('failed', 'failed') : null, `${rule.catalog ? rule.catalog.filter(r => r.enabled).length : 0} active${(rule.problems || []).length ? `, ${plural(rule.problems.length, 'setting')} ignored` : ''}${broken.length ? `. ${broken.map(f => `"${f.title}"`).join(', ')} stopped with an error and watch${broken.length > 1 ? '' : 'es'} nothing. The history service's log has the details.` : ''}`],
      ['Stored', null, `${bytesText(H.database_bytes)}, original readings kept ${num((c.retention || {}).raw_days, 0)} days, ${num((c.retention || {}).rollup_days, 0)} days as 15-minute values`],
      ['History since', null, `${dateText(H.first_run_ms ?? H.history_started_ms)} ${utcText(H.first_run_ms ?? H.history_started_ms)} UTC. Earlier data is not available.`],
    ].map(([k, state, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, state, ' ', v)))));
  }

  /* ── In a stored run ── */
  const span = g => farmRun() && known(g.farm_start) && known(g.farm_end) ? `${farmText(g.farm_start)} – ${farmText(g.farm_end)}` : `${utcText(g.start_ms)} – ${known(g.end_ms) ? utcText(g.end_ms) : 'now'} UTC`;
  function wayRows(s) {                                       // which readings came which way
    const ways = {};
    for (const p of s.provenance || []) if (FAMILIES[p.family]) (ways[p.origin] = ways[p.origin] || []).push(p);
    const twice = (s.provenance || []).reduce((n, p) => n + (p.superseded || 0), 0);
    const rows = Object.entries(ways).map(([way, list]) => [`Came by ${WAYS[way] ? WAYS[way][0] : way}`, [...new Set(list.map(p => FAMILIES[p.family]))].join(', ')]);
    if (twice) rows.push(['Said twice', `${num(twice, 0)} readings came the other way as well. They were not stored a second time.`]);
    return rows.length ? h('dl', {class: 'an-health'}, rows.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v)))) : null;
  }
  /* What is missing and written down as such: of one device, or of all. */
  function losses(place) {
    const L = (D.summary && D.summary.losses) || {newest: [], count: 0};
    const rows = L.newest.filter(g => g.destination === place && (!D.tractor || g.asset_id === D.tractor || !tractors().includes(g.asset_id)));
    if (!rows.length) return null;
    /* One outage of many devices is one matter, however many entries it left behind. */
    const matters = [], near = (a, b) => a === b || Math.abs(a - b) <= 1500;
    for (const g of rows) {
      const same = matters.find(([m]) => m.reason === g.reason && m.detail === g.detail && near(m.start_ms, g.start_ms) && near(m.end_ms, g.end_ms));
      if (same) same.push(g); else matters.push([g]);
    }
    const shown = matters.slice(0, LOSS_ROWS), entries = shown.reduce((n, m) => n + m.length, 0);
    const whose = m => [...new Set(m.map(g => g.asset_id ? nameOf(g.asset_id) : 'everything'))].sort().join(', ');
    return [h('h4', {class: 'an-h4'}, place === 'communication' ? 'Messages that never arrived' : 'Devices that did not answer'),
      h('div', {class: 'an-scroll'}, table(['When', 'Of', 'Why', 'Details'], shown.map(m => [span(m[0]), whose(m), REASONS[m[0].reason] || nameOf(m[0].reason), (m.length > 1 && /\d/.test(m[0].detail) ? 'each: ' : '') + (m[0].detail || '')]))),
      rows.length > entries || L.count > L.newest.length ? h('p', {class: 'an-foot'}, `The newest ${entries} entries are shown. ${num(L.count, 0)} were written down for this run in all.`) : null];
  }
  function renderNotes() {                                    // what the reader must know before trusting the figures
    const s = D.summary;
    if (!s) { fill(ui.notes); return; }
    /* One matter, one place: a note gives way to the event that says the same. */
    const told = {...((lists.communication.state.counts || {}).by_rule), ...((lists.data_quality.state.counts || {}).by_rule)};
    const notes = (s.data_quality || []).filter(q => q.destination === 'data_quality' && !(q.rule && told[q.rule]));
    fill(ui.notes, notes.length ? h('ul', {class: 'an-notes'}, notes.map(q => h('li', {class: q.level}, h('span', {class: 'lv lv-' + (q.level === 'warning' ? 'warning' : 'info')}, q.level === 'warning' ? 'warning' : 'note'), ' ', q.text))) : null);
  }
  function renderRun() {
    const r = D.run, s = D.summary;
    ui.body.style.display = r ? '' : 'none';
    fill(ui.empty, r ? null : D.error ? h('div', {class: 'an-say bad', role: 'status'}, unavailable(D.error))
      : D.runs.length || !D.read ? h('p', {class: 'an-foot'}, 'Loading the stored runs…')
        : [h('p', {class: 'an-foot'}, `No farm day has been recorded yet${D.health && D.health.history_started_ms ? `. History collection started at ${utcText(D.health.history_started_ms, false)} UTC on ${dateText(D.health.history_started_ms)}` : ''}. Its events and the quality of its data appear here once one is running.`), h('button', {type: 'button', class: 'lv-btn', onclick: () => host.live()}, 'Open Live Farm')]);
    renderPickers();
    if (!r) return;
    fill(ui.stale, D.error ? h('div', {class: 'an-say warn', role: 'status'}, `Not refreshed: ${D.error.message} Shown is what was read before.`) : null);
    fill(ui.identity, runChips(r), r.state === 'active' ? chip('State', r.live ? 'live, still being recorded' : 'no longer updated', r.live ? 'live' : 'weak') : chip('Ended', CLOSED[r.closed_reason] || r.closed_reason || 'closed'), chip('Run', r.run_id.slice(0, 8), '', r.run_id));
    if (!s) { fill(ui.coverage, h('p', {class: 'an-foot'}, 'Loading…')); fill(ui.missing); fill(ui.sources); fill(ui.gaps); return; }
    const c = s.coverage, gaps = c.gaps || [];
    fill(ui.coverage, h('div', {class: 'an-meter'}, h('div', {}, h('b', {}, known(c.pct) ? `${num(c.pct)} %` : 'n/a'), ' of this run was observed'), bar(c.pct || 0, c.pct >= 90 ? 'var(--green)' : c.pct >= 50 ? 'var(--amber)' : 'var(--red)')),
      h('p', {class: 'an-foot'}, `${num(c.samples, 0)} readings of the grid meter, one expected every ${num(r.mirror_period_s, 0)} s. ${c.gap_count ? `${plural(c.gap_count, 'gap')}.` : 'No gaps.'}${c.held_ms ? ` Paused for ${spanText(c.held_ms / 60000)}.` : ''}`),
      gaps.length ? h('ul', {class: 'an-gaps'}, gaps.slice(0, 6).map(g => h('li', {}, h('b', {}, span(g)), ` ${spanText((g.end_ms - g.start_ms) / 60000)} real time, ${REASONS[g.reason] || g.reason}`)), gaps.length > 6 ? h('li', {}, `and ${gaps.length - 6} more`) : null) : null);
    renderNotes();
    fill(ui.missing, losses('communication')); fill(ui.gaps, losses('data_quality'));
    fill(ui.sources, wayRows(s));
  }
  let picked = '';
  function renderPickers() {
    const mark = JSON.stringify([D.run && D.run.run_id, D.follow, D.tractor, D.via, D.cursor, D.runs.map(runLabel), tractors()]);
    ui.bar.style.display = D.runs.length ? '' : 'none';
    if (mark === picked) return;
    picked = mark;
    const option = (value, text, on) => { const o = h('option', {value}, text); o.selected = on; return o; };
    fill(ui.pick, D.runs.map(r => option(r.run_id, runLabel(r), !!D.run && r.run_id === D.run.run_id)));
    fill(ui.tractor, option('', 'All tractors', !D.tractor), tractors().map(t => option(t, nameOf(t), t === D.tractor)));
    ui.older.style.display = D.cursor ? '' : 'none';
    ui.back.textContent = D.via === 'analytics' ? '← Back to Analytics' : 'Open this run in Analytics';
  }

  /* ── Asking ── */
  const stale = epoch => epoch !== D.epoch || !D.on;
  function choose(run) {
    const changed = !D.run || D.run.run_id !== run.run_id;
    D.run = changed ? {...run, config: run.config || {}} : {...D.run, ...run};
    if (changed) { D.summary = null; every(l => { const link = l.chosen; l.clear(); l.chosen = link; }); }
  }
  async function readRuns(epoch) {
    const doc = await get('runs', {limit: 50});
    if (stale(epoch)) return;
    const older = D.runs.filter(r => r.older && !doc.runs.some(n => n.run_id === r.run_id));
    D.runs = [...doc.runs, ...older];
    if (!older.length) D.cursor = doc.next_cursor;
    if (D.wanted && !D.runs.some(r => r.run_id === D.wanted)) {      // a link to a run beyond the newest fifty
      const found = await get('summary', {run_id: D.wanted}).catch(() => null);
      if (stale(epoch)) return;
      if (found) D.runs.push({...found.run, older: true}); else D.wanted = null;
    }
    const pick = D.runs.find(r => r.run_id === (D.wanted || (!D.follow && D.run && D.run.run_id))) || D.runs.find(r => r.live) || D.runs[0];
    D.follow = !D.wanted && (D.follow || !D.run); D.wanted = null;
    if (pick) choose(pick);
  }
  /* One round of questions.  Two never run at the same time: a second caller waits for the first. */
  function refresh(all) {
    if (!D.busy) D.busy = round(all).finally(() => { D.busy = null; });
    return D.busy;
  }
  async function round(all) {
    const epoch = D.epoch;
    try { const doc = await get('health'); if (stale(epoch)) return; D.health = doc; D.skew = doc.now_ms - Date.now(); D.missing = null; } catch (e) { if (stale(epoch)) return; D.missing = e; }
    renderNow();
    try {
      await readRuns(epoch);
      if (stale(epoch)) return;
      /* A run that is over does not change: it is read once, or when somebody asks again. */
      if (D.run && (all || !D.summary || !D.summary.final || D.run.state === 'active')) {
        const id = D.run.run_id, [doc] = await Promise.all([get('summary', {run_id: id}), every(l => l.load())]);
        if (stale(epoch) || !D.run || D.run.run_id !== id) return;
        D.summary = doc; D.run = {...D.run, ...doc.run};
      }
      D.error = null; D.read = Date.now();
    } catch (e) { if (stale(epoch)) return; D.error = e; }
    renderRun(); every(l => l.render());
    ui.updated.textContent = D.error ? '' : `updated ${new Date().toLocaleTimeString()}`;
  }
  function schedule() {
    clearTimeout(D.timer);
    if (D.on && !document.hidden) D.timer = setTimeout(async () => { const epoch = D.epoch; await refresh(); if (!stale(epoch)) schedule(); }, D.run && D.run.live ? LIVE_POLL_MS : SLOW_POLL_MS);
  }
  /* A choice of the reader: whatever was being asked is no longer of interest. */
  async function restart(all) {
    D.epoch++; clearTimeout(D.timer);
    const epoch = D.epoch;
    if (D.busy) await D.busy;
    if (stale(epoch)) return;
    await refresh(all);
    if (!stale(epoch)) schedule();
  }

  function syncHash() {
    const p = {}, chosen = lists.communication.chosen || lists.data_quality.chosen;
    if (D.run && !D.follow) p.run = D.run.run_id;
    if (D.tractor) p.tractor = D.tractor;
    if (chosen) { p.alert = chosen; if (D.run) p.run = D.run.run_id; }
    host.hash(p);
  }
  const back = () => host.view('analytics', {...(D.follow ? {live: 1} : {run: D.run && D.run.run_id}), tractor: D.tractor});

  function build() {
    const button = (text, onclick, extra) => h('button', {type: 'button', class: 'lv-btn', onclick, ...extra}, text);
    ui.announce = h('div', {class: 'sr-only', role: 'status', 'aria-live': 'polite'});
    ui.nowNote = h('span', {class: 'diag-note'}); ui.now = h('div', {});
    fill(places.now, h('div', {class: 'diag-title'}, 'History service and context broker', ui.nowNote), ui.now);
    ui.pick = h('select', {id: 'dg-run', onchange: e => { const run = D.runs.find(r => r.run_id === e.target.value); if (!run) return; D.follow = !!run.live; choose(run); renderRun(); syncHash(); restart(true); }});
    ui.older = button('Older runs', async () => { const doc = await get('runs', {limit: 50, cursor: D.cursor}).catch(() => null); if (!doc) return; D.runs = [...D.runs, ...doc.runs.map(r => ({...r, older: true}))]; D.cursor = doc.next_cursor; renderPickers(); });
    ui.tractor = h('select', {id: 'dg-tractor', onchange: e => { D.tractor = e.target.value; renderRun(); syncHash(); every(l => l.load()); }});
    ui.updated = h('span', {class: 'lv-hint'});
    ui.back = button('', back, {class: 'lv-btn dg-back'});
    const group = (label, control, ...more) => h('span', {class: 'an-ctl'}, h('label', {class: 'lv-lab', for: control.id}, label), control, ...more);
    ui.bar = h('div', {class: 'an-top', role: 'group', 'aria-label': 'Which stored run', style: 'display:none'}, group('Run', ui.pick, ui.older), group('Tractor', ui.tractor), button('Refresh', () => restart(true)), ui.updated, h('span', {class: 'grow'}), ui.back);
    ui.empty = h('div', {}); ui.stale = h('div', {}); ui.identity = h('div', {class: 'an-identity'});
    ui.coverage = h('div', {}); ui.notes = h('div', {}); ui.missing = h('div', {}); ui.gaps = h('div', {}); ui.sources = h('div', {});
    const panel = (id, title, list, ...rest) => h('section', {class: 'diag-panel', id: 'dg-' + id, 'aria-labelledby': `dg-${id}-title`}, h('div', {class: 'diag-title'}, h('span', {id: `dg-${id}-title`}, title), list.ui.note), ...rest);
    const C = lists.communication, Q = lists.data_quality;
    ui.body = h('div', {class: 'dg-body', style: 'display:none'}, ui.stale, ui.identity, h('div', {class: 'an-two dg-two'},
      panel('communication', 'Communication', C, h('p', {class: 'an-foot'}, 'Between ROS 2, DDS, the context broker and the history, while this run was recorded.'), C.ui.sevs, C.ui.list, C.ui.more, ui.missing),
      panel('quality', 'Data quality and sources', Q, ui.coverage, ui.notes, Q.ui.sevs, Q.ui.list, Q.ui.more, ui.gaps, ui.sources)));
    fill(places.run, ui.announce, ui.bar, ui.empty, ui.body);
    document.addEventListener('visibilitychange', () => { if (!D.on) return; if (document.hidden) clearTimeout(D.timer); else restart(); });
  }
  async function renderRules() {
    const words = {communication: 'Communication', data_quality: 'Data quality and sources'};
    try {
      const doc = await get('catalog');
      fill(places.rules, Object.entries(words).map(([place, title]) => [h('div', {class: 'slabel'}, title), doc.rules.filter(r => r.destination === place).map(r => h('details', {class: 'lv-more'},
        h('summary', {}, h('span', {class: 'an-sev ' + r.severity}, severity(r.severity).icon), ` ${r.title}`), h('div', {}, h('p', {}, r.meaning), h('ul', {}, Object.entries(r.limits).map(([, l]) => h('li', {}, `${l.text}: `, h('b', {}, `${num(l.value, 3)}${l.unit ? ' ' + l.unit : ''}`)))), h('p', {class: 'an-foot'}, `${r.id}, version ${r.version}`))))]));
    } catch (_) { fill(places.rules, h('p', {class: 'an-foot'}, 'The rules could not be loaded.')); }
  }

  return {
    async open(params = {}) {
      const p = params || {};
      if (!ui.bar) { build(); renderRules(); }
      D.on = true;
      if (p.run) D.wanted = p.run; else if (p.live) { D.follow = true; D.wanted = null; }
      if (p.tractor !== undefined && /^[\w:.-]{0,80}$/.test(p.tractor)) D.tractor = p.tractor;
      if (p.via) D.via = p.via;
      renderNow(); renderRun();
      /* Whoever comes for a run is taken to it, and again once what stands above it has its height. */
      const arrive = !!(p.run || p.live || p.alert), show = () => { if (arrive && D.on) places.run.scrollIntoView({block: 'start'}); };
      let moved = false;
      if (arrive) for (const kind of ['wheel', 'touchstart', 'keydown', 'mousedown']) window.addEventListener(kind, () => { moved = true; }, {once: true, passive: true});
      show();
      await restart(true);
      if (!D.on) return;
      syncHash();
      if (p.alert && D.run) {
        for (const list of Object.values(lists)) list.chosen = null;
        const a = await lists.data_quality.find(p.alert), list = a && lists[a.destination];
        if (list) { await list.find(p.alert); list.select(p.alert, true); return; }
      }
      if (!moved) show();
    },
    close() { if (!D.on) return; D.on = false; D.epoch++; clearTimeout(D.timer); },
    state: D, lists,
  };
}
