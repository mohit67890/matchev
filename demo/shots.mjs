// The README's images: each panel of demo/visuals.html (built by build_visuals.py from stored reports) in light and dark,
// and one business scenario from demo/index.html, as PNGs in docs/assets/readme/. Every image is a picture of real,
// stored output; nothing is drawn by hand.
//
//   python demo/build_visuals.py && node demo/shots.mjs     # PUPPETEER: path to puppeteer-core's ESM entry; CHROME: Chrome
import { createServer } from 'node:http';
import { readFile, mkdir } from 'node:fs/promises';
import { extname, join } from 'node:path';

const DEMO = decodeURIComponent(new URL('.', import.meta.url).pathname);
const OUT = join(DEMO, '..', 'docs', 'assets', 'readme');
const { default: puppeteer } = await import(process.env.PUPPETEER || 'puppeteer-core');
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const TYPES = { '.html': 'text/html', '.ttf': 'font/ttf', '.json': 'application/json' };
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(req.url.split('?')[0]);
  let body;
  try { body = await readFile(join(DEMO, path)); } catch { res.writeHead(404); return res.end(); }
  res.writeHead(200, { 'Content-Type': TYPES[extname(path)] || 'application/octet-stream' }); res.end(body);
}).listen(0);
const base = `http://127.0.0.1:${server.address().port}`;
await mkdir(OUT, { recursive: true });
const browser = await puppeteer.launch({ executablePath: CHROME, headless: 'new' });
const shot = async (p, selector, file) => { await (await p.$(selector)).screenshot({ path: join(OUT, file) }); console.log(file); };

for (const theme of ['light', 'dark']) {
  const p = await browser.newPage();
  await p.setViewport({ width: 1180, height: 900, deviceScaleFactor: 2 });
  await p.goto(`${base}/visuals.html`, { waitUntil: 'networkidle0' });
  await p.evaluate(t => { document.documentElement.dataset.theme = t; }, theme);
  await p.evaluate(() => document.fonts.ready);
  for (const id of ['request', 'layers', 'judges', 'automation', 'usecases', 'case-cash', 'case-bank', 'case-vendors', 'case-catalogue', 'case-kyb', 'loop', 'highlights']) await shot(p, `#${id}`, `${id}-${theme}.png`);
  await p.close();
}
for (const theme of ['light', 'dark']) {   // the scenarios page follows the system theme
  const p = await browser.newPage();
  await p.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: theme }]);
  await p.setViewport({ width: 1240, height: 900, deviceScaleFactor: 2 });
  await p.goto(`${base}/index.html`, { waitUntil: 'networkidle0' });
  await p.evaluate(() => document.fonts.ready);
  await p.click('.tabs button[data-sc="catalogue"][data-i="3"]');
  await shot(p, 'section.sc:nth-of-type(4)', `scenario-catalogue-${theme}.png`);
  await p.close();
}
await browser.close(); server.close();
