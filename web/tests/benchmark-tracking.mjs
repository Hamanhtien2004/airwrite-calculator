import { MarkerTracker } from '../core.js';
import { performance } from 'node:perf_hooks';

const width = 640, height = 480;
function frame(kind) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = 45; data[i + 1] = 50; data[i + 2] = 55; data[i + 3] = 255;
  }
  if (kind === 'marker') {
    for (let y = 226; y < 246; y++) for (let x = 306; x < 326; x++) {
      const i = (y * width + x) * 4;
      data[i] = 0; data[i + 1] = 80; data[i + 2] = 255;
    }
  } else if (kind === 'blue-background') {
    for (let i = 0; i < data.length; i += 4) { data[i] = 0; data[i + 1] = 80; data[i + 2] = 255; }
  }
  return { data, width, height };
}

const results = [];
for (const kind of ['empty', 'marker', 'blue-background']) {
  const image = frame(kind), tracker = new MarkerTracker(), samples = [];
  let point;
  for (let n = 0; n < 25; n++) {
    const begin = performance.now();
    point = tracker.track(image);
    if (n >= 5) samples.push(performance.now() - begin);
  }
  samples.sort((a, b) => a - b);
  results.push({ kind, width, height, samples: samples.length, point, area: tracker.area,
    meanMs: samples.reduce((a, b) => a + b) / samples.length,
    medianMs: samples[Math.floor(samples.length / 2)], p95Ms: samples[Math.floor(samples.length * .95)] });
}
console.log(JSON.stringify({ runtime: process.version, scope: 'Node CPU tracker only; excludes video decoding, rendering and camera hardware', results }, null, 2));
