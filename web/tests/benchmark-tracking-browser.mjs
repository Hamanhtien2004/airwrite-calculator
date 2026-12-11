import { chromium } from '@playwright/test';
import { readFile, writeFile } from 'node:fs/promises';

const source = await readFile(new URL('../core.js', import.meta.url), 'utf8');
// The previous kernel implementation, accepting the new reusable output buffer.
const previousMorphology = `function morphology(mask, width, height, dilate, output) {
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let value = dilate ? 0 : 255;
    for (const [dx,dy] of ELLIPSE5) {
      const xx = x + dx, yy = y + dy;
      const pixel = xx < 0 || xx >= width || yy < 0 || yy >= height ? (dilate ? 0 : 255) : mask[yy * width + xx];
      if (dilate ? pixel !== 0 : pixel === 0) { value = dilate ? 255 : 0; break; }
    }
    output[y * width + x] = value;
  }
  return output;
}
`;
const previousSource = source.replace(/function morphology\([\s\S]*?(?=export class MarkerTracker)/, previousMorphology);
const browser = await chromium.launch({ channel: 'chrome', headless: true });
try {
  const page = await browser.newPage();
  await page.route('http://airwrite.test/**', async route => {
    const pathname = new URL(route.request().url()).pathname;
    await route.fulfill({ status: 200, contentType: pathname.endsWith('.js') ? 'text/javascript' : 'text/html',
      body: pathname === '/core.js' ? source : pathname === '/previous.js' ? previousSource : '<!doctype html><title>AirWrite tracking benchmark</title>' });
  });
  await page.goto('http://airwrite.test/');
  const results = await page.evaluate(async () => {
    const current = await import('/core.js'), previous = await import('/previous.js'), results = [];
    const width = 640, height = 480;
    for (const kind of ['empty', 'marker', 'blue-background']) {
      const data = new Uint8ClampedArray(width * height * 4);
      for (let i = 0; i < data.length; i += 4) { data[i] = 45; data[i+1] = 50; data[i+2] = 55; data[i+3] = 255; }
      if (kind === 'marker') {
        for (let y = 226; y < 246; y++) for (let x = 306; x < 326; x++) {
          const i = (y * width + x) * 4; data[i] = 0; data[i+1] = 80; data[i+2] = 255;
        }
      } else if (kind === 'blue-background') {
        for (let i = 0; i < data.length; i += 4) { data[i] = 0; data[i+1] = 80; data[i+2] = 255; }
      }
      const image = { data, width, height }, outputs = [];
      for (const [version, {MarkerTracker}] of [['previous-kernel',previous], ['optimized',current]]) {
        const tracker = new MarkerTracker(), samples = [];
        let point;
        for (let i = 0; i < 30; i++) {
          const begin = performance.now(); point = tracker.track(image);
          if (i >= 10) samples.push(performance.now() - begin);
        }
        samples.sort((a,b) => a-b);
        results.push({ kind, version, width, height, samples:samples.length, point,
          medianMs:samples[Math.floor(samples.length/2)], p95Ms:samples[Math.floor(samples.length*.95)],
          meanMs:samples.reduce((a,b) => a+b)/samples.length });
        outputs.push(new Uint8Array(tracker.lastMask));
      }
      if (outputs[0].some((pixel,i) => pixel !== outputs[1][i])) throw new Error(`Morphology changed for ${kind}`);
    }
    return results;
  });
  const report = { browser: await browser.version(), scope:'Headless Chrome CPU tracker only; excludes camera, video decoding, canvas rendering. Both versions reuse buffers to isolate kernel speed.', results };
  if (process.argv[2]) await writeFile(process.argv[2], JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally { await browser.close(); }
