// The three things to try. All text and numbers come from data.json: saved runs, and the decoder's own answers (demo/build.py).
const $ = (s, at = document) => at.querySelector(s);
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter((k) => k != null)); return e; };
const pressed = (all, on) => all.forEach((b) => b.setAttribute('aria-pressed', b === on));

// ---- a calculation in signs that people read
const SIGN = { '-': '−', '*': '×', '/': '÷', '+': '+' };
const cellsIn = (t) => (t[0] === 'cell' ? [t[1]] : t[0] === 'const' ? [] : t.slice(1).filter(Array.isArray).flatMap(cellsIn));
function formula(t, facts, top = true) {
  const f = (x) => formula(x, facts, false), wrap = (s) => (top ? s : `(${s})`);
  if (t[0] === 'cell') return facts.find((c) => c.id === t[1])?.shown ?? t[1];
  if (t[0] === 'const') return t[1];
  if (t[0] === 'percent' || t[0] === 'in' || t[0] === 'show_in' || t[0] === 'points') return formula(t[1], facts, top);
  if (t[0] === 'abs') return formula(t[1], facts, top);
  if (t[0] === 'pct_change') return wrap(`(${f(t[1])} − ${f(t[2])}) ÷ ${f(t[2])}`);
  if (t[0] === 'pct_of') return wrap(`${f(t[1])} ÷ ${f(t[2])}`);
  if (SIGN[t[0]]) return wrap(`${f(t[1])} ${SIGN[t[0]]} ${f(t[2])}`);
  return `${t[0]}(${t.slice(1).map(f).join(', ')})`;
}
function receipt(text, tree, facts, negative) {
  const ids = [...new Set(cellsIn(tree))], copied = tree[0] === 'cell' || (tree[0] === 'abs' && tree[1][0] === 'cell');
  return [el('b', '', text), el('p', 'how', copied ? 'Copied from the source' : `Calculated: ${formula(tree, facts)}`),
    el('ul', '', ...ids.map((i) => { const c = facts.find((x) => x.id === i); return el('li', '', el('span', '', c.label), el('span', '', c.shown)); })),
    negative ? el('p', 'how', 'The value is negative, and the sentence says so in words.') : null].filter(Boolean);
}

// ---- 1. the key that turns Numlock on and off
export function lock(box) {
  const key = $('.numkey', box), views = [...box.querySelectorAll('[data-lock]')];
  let on = true, touched = false;
  const set = (v) => { on = v; key.setAttribute('aria-pressed', on); views.forEach((v) => { v.hidden = v.dataset.lock !== (on ? 'on' : 'off'); }); };
  key.onclick = () => { touched = true; set(!on); };
  set(true);
  // Once, on arrival: what the model writes alone, and then the key is pressed.
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !location.search.includes('still')) {
    set(false);
    setTimeout(() => { if (touched) return; key.classList.add('down'); setTimeout(() => { key.classList.remove('down'); if (!touched) set(true); }, 160); }, 2200);
  }
}

// ---- 2. be the model: only keys that lead to a number in the source work
export function pad(box, { facts, typed, calc }) {
  const forms = Object.keys(typed), screen = $('.screen', box), note = $('.note', box), rows = {};
  let part = '';
  $('.facts', box).append(...facts.map((f) => (rows[f.id] = el('tr', '', el('td', '', f.label), el('td', '', f.shown)))));
  const light = (ids) => Object.entries(rows).forEach(([id, r]) => r.classList.toggle('on', ids.includes(id)));
  const buttons = Object.fromEntries([...'789456123', '.', '0'].map((c) => [c, el('button', '', c)]));
  const clear = el('button', 'clear', 'Clear');
  $('.keys', box).append(...[...'789456123', '.', '0'].map((c) => buttons[c]), clear);
  const next = () => new Set(forms.filter((f) => f.startsWith(part) && f !== part).map((f) => f[part.length]));
  function draw(said) {
    const live = next(), done = typed[part];
    for (const [c, b] of Object.entries(buttons)) { b.classList.toggle('live', live.has(c)); b.setAttribute('aria-disabled', !live.has(c)); }
    screen.className = `screen${done ? ' locked' : ''}`;
    screen.replaceChildren(done ? done.text : part || el('span', '', '0'), done || !part ? '' : el('i'));
    light(done ? cellsIn(done.tree) : []);
    note.textContent = said ?? (done ? `Locked. Copied from ${facts.find((f) => f.id === cellsIn(done.tree)[0]).label}. The unit is the source’s.`
      : part ? 'Go on: only the lit keys lead to a number in the source.' : 'Type any number. Your keyboard works too.');
  }
  function type(c) {
    if (typed[part]) part = '';
    if (next().has(c)) { part += c; draw(); return; }
    const b = buttons[c]; b.classList.remove('no'); void b.offsetWidth; b.classList.add('no'); setTimeout(() => b.classList.remove('no'), 320);
    draw(`Blocked. No number in the source starts with ${part + c}.`);
  }
  for (const [c, b] of Object.entries(buttons)) b.onclick = () => type(c);
  clear.onclick = () => { part = ''; draw(); };
  box.addEventListener('keydown', (e) => {
    if (e.target.closest('select') || e.metaKey || e.ctrlKey || e.altKey) return;
    if (buttons[e.key]) { e.preventDefault(); type(e.key); } else if (e.key === 'Backspace') { e.preventDefault(); part = typed[part] ? '' : part.slice(0, -1); draw(); }
  });
  draw();

  const [op, a, b] = box.querySelectorAll('.picks select'), out = $('.out', box);
  for (const s of [a, b]) s.append(...facts.map((f) => new Option(`${f.label}: ${f.shown}`, f.id)));
  a.value = 'operating_cash_flow_2025'; b.value = 'operating_cash_flow_2024';
  const UNITS = { USD: 'dollars', 'USD/share': 'dollars per share' };
  function work() {
    const r = calc[`${op.value} ${a.value} ${b.value}`];
    out.classList.toggle('no', !r || Boolean(r.refused));
    if (!r) out.replaceChildren(el('b', '', 'Pick two different numbers.'));
    else if (r.refused) out.replaceChildren(el('b', '', 'Refused'), el('p', 'how', `Numlock ${r.refused.replace(/USD(\/share)?/g, (u) => UNITS[u])}.`));
    else out.replaceChildren(...receipt(r.text, r.tree, facts).slice(0, 2));
  }
  [op, a, b].forEach((s) => { s.onchange = work; });
  work();
}

// ---- 3. six reports: select a number, see its receipt
export function reports(box, list, start = 0) {
  const who = $('.tabs:not(.few)', box), few = $('.few', box), text = $('.text', box), slip = $('.reports .receipt', box), table = $('.facts', box);
  let at = start, by = 'numlock';
  few.append(...list.map((_, i) => { const b = el('button', '', String(i + 1)); b.setAttribute('aria-label', `Report ${i + 1}`); b.onclick = () => { at = i; draw(); }; return b; }));
  [...who.children].forEach((b) => { b.onclick = () => { by = b.dataset.by; draw(); }; });
  const light = (ids) => [...table.rows].forEach((r) => r.classList.toggle('on', ids.includes(r.dataset.id)));
  function open(n, b) {
    const { facts } = list[at];
    pressed([...text.querySelectorAll('.n')], b);
    if (n.tree) { light(cellsIn(n.tree)); slip.replaceChildren(...receipt(n.text, n.tree, facts, n.sign)); } else {
      light([]); slip.replaceChildren(el('b', '', n.text), el('p', 'how', n.kind === 'count' ? 'The count of the values listed just before it' : 'A year or a label that the source prints')); }
  }
  function draw() {
    const d = list[at], o = d[by], kids = [], put = (a, b) => kids.push(o.text.slice(a, b).replace(/\s*\n\s*/g, '\n\n')); // one blank line between paragraphs
    pressed([...few.children], few.children[at]); pressed([...who.children], [...who.children].find((b) => b.dataset.by === by));
    table.replaceChildren(...d.facts.map((f) => { const r = el('tr', '', el('td', '', f.label), el('td', '', f.shown)); r.dataset.id = f.id; return r; }));
    let i = 0, first;
    if (by === 'numlock') {
      for (const n of o.numbers) {
        let from = n.start > i && '$€£¥'.includes(o.text[n.start - 1]) ? n.start - 1 : n.start;
        if (from - 1 > i && '-−'.includes(o.text[from - 1]) && /[\s(]/.test(o.text[from - 2])) from--; // a minus stays with its number
        const b = el('button', `n ${n.kind}`, o.text.slice(from, n.end)); b.type = 'button'; b.onclick = () => open(n, b);
        put(i, from); kids.push(b); i = n.end;
        if (n.kind === 'calc' && n.text.endsWith('%')) first ??= [n, b];
      }
    } else for (const [x, y] of o.bad) { put(i, x); kids.push(el('span', 'bad', o.text.slice(x, y))); i = y; }
    put(i);
    text.replaceChildren(...kids);
    light([]);
    if (first) open(...first);
    else if (by !== 'numlock') slip.replaceChildren(el('b', '', o.bad.length ? `${o.bad.length} with no source` : 'None marked'),
      el('p', 'how', o.bad.length ? 'Marked in red: the source does not print it, and no single step of arithmetic on the source gives it.' : 'Every figure can be reached from the source in one step. It may still be the wrong figure.'));
  }
  draw();
}

export async function start() {
  const box = (id) => document.getElementById(id);
  if (box('lock')) lock(box('lock'));
  const data = await (await fetch(new URL('./data.json', import.meta.url))).json();
  if (box('pad')) pad(box('pad'), data.pad);
  if (box('reports')) reports(box('reports'), data.reports, 5);
  document.body.dataset.ready = 'yes';
}
start();
