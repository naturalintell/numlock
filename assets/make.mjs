// Draws every picture in assets/ from pictures.html:   node assets/make.mjs
// Needs Node 22, Chrome (or CHROME=/path/to/a/chromium) and ffmpeg.
import { execFileSync, spawn } from 'node:child_process';
import { createReadStream, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join } from 'node:path';

const root = join(import.meta.dirname, '..'), out = join(root, 'assets'), tmp = mkdtempSync(join(tmpdir(), 'pictures-'));
const chromePath = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const TYPES = { '.html': 'text/html', '.json': 'application/json', '.svg': 'image/svg+xml' };
const server = createServer((q, a) => { const p = new URL(q.url, 'http://x').pathname; a.setHeader('content-type', TYPES[extname(p)] ?? 'text/plain'); createReadStream(join(root, p)).on('error', () => { a.statusCode = 404; a.end(); }).pipe(a); });
await new Promise((r) => server.listen(0, '127.0.0.1', r));

const chrome = spawn(chromePath, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${tmp}/chrome`, '--hide-scrollbars', '--no-first-run', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
const host = await new Promise((ok, no) => { let s = ''; chrome.stderr.on('data', (d) => { s += d; const m = /listening on ws:\/\/([^/]+)/.exec(s); if (m) ok(m[1]); }); chrome.on('exit', () => no(new Error(s))); });
process.on('exit', () => chrome.kill());
const tab = (await (await fetch(`http://${host}/json`)).json()).find((t) => t.type === 'page');
const ws = new WebSocket(tab.webSocketDebuggerUrl), waiting = new Map(); let id = 0;
await new Promise((r) => { ws.onopen = r; });
ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.id) { waiting.get(m.id)(m.result ?? m); waiting.delete(m.id); } };
const send = (method, params = {}) => new Promise((ok) => { waiting.set(++id, ok); ws.send(JSON.stringify({ id, method, params })); });
const run = async (expression) => { const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description); return r.result.value; };

await send('Emulation.setDeviceMetricsOverride', { width: 1300, height: 900, deviceScaleFactor: 1, mobile: false });
await send('Emulation.setDefaultBackgroundColorOverride', { color: { r: 0, g: 0, b: 0, a: 0 } });
await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/assets/pictures.html` });
for (let i = 0; i < 200 && !(await run('document.body?.dataset.ready === "yes" && document.fonts.ready.then(() => true)')); i++) await new Promise((r) => setTimeout(r, 100));
await run('document.body.style.background = "none"');

async function shot(name, sel, scale) {
  const clip = await run(`(() => { const r = document.querySelector('${sel}').getBoundingClientRect(); return { x: r.x + scrollX, y: r.y + scrollY, width: r.width, height: r.height, scale: ${scale} }; })()`);
  writeFileSync(name, Buffer.from((await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip })).data, 'base64'));
}
const only = process.argv.slice(2), want = (n) => !only.length || only.includes(n);
for (const f of ['keys', 'calc', 'receipt', 'gap', 'units', 'speed']) if (want(f)) await shot(join(out, `${f}.png`), `#f-${f}`, 2);
if (want('share')) await shot(join(out, 'share.png'), '#share', 1);
if (want('social')) { await run(`document.querySelector('#share').style.cssText = 'width:1280px;height:640px'`); await shot(join(out, 'social-preview.png'), '#share', 1); }
if (want('touch')) await shot(join(out, 'touch.png'), '#touch', 1);
if (want('favicon')) await shot(join(out, 'favicon.png'), '#favicon', 1);
if (want('hero')) {
  await shot(join(out, 'hero.png'), '#hero', 1.25);
  const n = await run('window.frames_');
  let list = '';
  for (let k = 0; k <= n; k++) { await run(`window.frame(${k})`); await shot(join(tmp, `${k}.png`), '#hero', 1); list += `file ${k}.png\nduration ${k === n ? 5 : k === 0 ? 0.6 : 0.16}\n`; }
  writeFileSync(join(tmp, 'list.txt'), `${list}file ${n}.png\n`);
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', join(tmp, 'list.txt'), '-fps_mode', 'vfr', '-vf', 'split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle', '-loop', '0', join(out, 'hero.gif')]);
}
ws.close(); server.close();
await new Promise((r) => { chrome.on('exit', r); chrome.kill(); });
rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
