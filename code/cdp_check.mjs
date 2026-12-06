// 用无界面 Edge 直接开 file:// 的页面，量加载、播放速度、绘制耗时，并截图
// 用法：node cdp_check.mjs <index.html 的绝对路径> <输出目录>
import { spawn } from 'node:child_process';
import { writeFileSync, mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';

const page = process.argv[2], outDir = process.argv[3];
const width = Number(process.argv[4] || 1440), height = Number(process.argv[5] || 860);
const port = 9333;
mkdirSync(outDir, { recursive: true });
const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const child = spawn(edge, [
  '--headless=new', '--remote-debugging-port=' + port, '--user-data-dir=' + join(outDir, 'edge_profile'),
  '--window-size=' + width + ',' + height, '--no-first-run', '--no-default-browser-check', '--enable-unsafe-swiftshader', 'about:blank',
], { stdio: 'ignore' });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function target() {
  for (let i = 0; i < 60; i++) {
    try {
      const list = await (await fetch('http://127.0.0.1:' + port + '/json/list')).json();
      const t = list.find((x) => x.type === 'page');
      if (t) return t.webSocketDebuggerUrl;
    } catch { /* 还没起来 */ }
    await sleep(250);
  }
  throw new Error('Edge 没起来');
}

const problems = [];
let ws, nextId = 1;
const waiting = new Map();
function send(method, params = {}) {
  const id = nextId++;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((resolve, reject) => waiting.set(id, { resolve, reject }));
}
async function evaluate(expression) {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}
async function shot(name) {
  const r = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(join(outDir, name), Buffer.from(r.data, 'base64'));
}

try {
  ws = new WebSocket(await target());
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && waiting.has(m.id)) {
      const w = waiting.get(m.id);
      waiting.delete(m.id);
      if (m.error) w.reject(new Error(m.error.message)); else w.resolve(m.result);
    }
    if (m.method === 'Runtime.exceptionThrown') problems.push('exception: ' + JSON.stringify(m.params.exceptionDetails).slice(0, 400));
    if (m.method === 'Log.entryAdded' && m.params.entry.level === 'error') problems.push('log: ' + m.params.entry.text + ' ' + (m.params.entry.url || ''));
    if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') problems.push('console.error: ' + JSON.stringify(m.params.args).slice(0, 400));
  };
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Log.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  const url = pathToFileURL(page).href;
  const t0 = Date.now();
  await send('Page.navigate', { url });

  // 等数据读完
  let state;
  for (let i = 0; i < 480; i++) {
    await sleep(250);
    state = await evaluate(`(() => { const D = window.R4D_DEBUG; if (!D) return { toast: document.getElementById('toast') && document.getElementById('toast').textContent }; return { n: D.M.n, loaded: D.loadedFrames(), map: D.map.ready, shown: D.S.shown, tf: D.S.tf, playing: D.S.playing }; })()`);
    if (state.loaded === state.n && state.map && state.shown >= 0) break;
  }
  const loadMs = Date.now() - t0;
  const info = await evaluate(`(() => { const D = window.R4D_DEBUG, gl = D.gl; const ext = gl.getExtension('WEBGL_debug_renderer_info'); return { url: location.protocol, renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : 'unknown', canvas: [gl.canvas.width, gl.canvas.height], toastHidden: document.getElementById('toast').hidden, toast: document.getElementById('toast').textContent }; })()`);

  // 播放速度：自动播放下，3 秒走了几帧
  const play = await evaluate(`(async () => { const D = window.R4D_DEBUG; if (!D.S.playing) document.getElementById('play').click(); D.S.tf = 60; let frames = 0, stop = false; const tick = () => { frames++; if (!stop) requestAnimationFrame(tick); }; requestAnimationFrame(tick); const a = performance.now(); await new Promise(r => setTimeout(r, 3000)); stop = true; const sec = (performance.now() - a) / 1000; return { secs: +sec.toFixed(2), framesAdvanced: +(D.S.tf - 60).toFixed(2), shown: D.S.shown, tf: +D.S.tf.toFixed(2), rafPerSec: +(frames / sec).toFixed(1), cache: D.cache.size, glErr: D.gl.getError() }; })()`);
  await shot('file_play.png');

  // 2 倍速
  const play2 = await evaluate(`(async () => { const D = window.R4D_DEBUG; const sp = document.getElementById('speed'); sp.value = '2'; sp.dispatchEvent(new Event('change')); const from = D.S.tf; const a = performance.now(); await new Promise(r => setTimeout(r, 2000)); const sec = (performance.now() - a) / 1000; const out = { secs: +sec.toFixed(2), framesAdvanced: +(D.S.tf - from).toFixed(2), lag: +(D.S.tf - D.S.shown).toFixed(2) }; sp.value = '1'; sp.dispatchEvent(new Event('change')); document.getElementById('play').click(); return out; })()`);

  // 绘制和解码耗时
  const cost = await evaluate(`(async () => { const D = window.R4D_DEBUG, gl = D.gl; D.S.tf = 150; D.draw(); await new Promise(r => setTimeout(r, 800)); const px = new Uint8Array(4); const a = performance.now(); for (let i = 0; i < 20; i++) { D.draw(); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); } const drawMs = (performance.now() - a) / 20; const ts = []; for (const t of [10, 30, 200, 210, 220]) { const b = performance.now(); D.S.tf = t; D.draw(); while (!(D.cache.get(t) && D.cache.get(t).ready)) await new Promise(r => setTimeout(r, 1)); ts.push(+(performance.now() - b).toFixed(1)); } D.S.tf = 150; D.draw(); await new Promise(r => setTimeout(r, 600)); D.draw(); return { drawMs: +drawMs.toFixed(2), seekDecodeMs: ts, playing: D.S.playing }; })()`);
  await shot('file_frame150.png');

  // 跑到结尾：停在最后一帧、整张地图
  const end = await evaluate(`(async () => { const D = window.R4D_DEBUG; D.S.tf = 222; document.getElementById('play').click(); await new Promise(r => setTimeout(r, 1500)); return { tf: D.S.tf, playing: D.S.playing, shown: D.S.shown, button: document.getElementById('play').textContent, label: document.getElementById('frameLabel').textContent, seek: document.getElementById('seek').value }; })()`);
  await evaluate(`(() => { document.getElementById('over').click(); window.R4D_DEBUG.draw(); return 1; })()`);
  await shot('file_end_overview.png');

  console.log(JSON.stringify({ loadMs, state, info, play, play2, cost, end, problems }, null, 1));
} catch (e) {
  console.log('FAILED', e.message, JSON.stringify(problems));
} finally {
  try { ws && ws.close(); } catch { /* 无所谓 */ }
  child.kill();
}
