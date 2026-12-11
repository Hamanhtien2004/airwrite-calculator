/** Browser equivalents of the desktop tracker, segmenter and safe calculator. */
export const CLASSES = Object.freeze([..."0123456789", "+", "-", "*", "/"]);
export const MAX_SEGMENTS = 64;

export function normalizeExpression(value) {
  if (typeof value !== "string" || value.length > 128) throw new Error("Invalid Expression");
  return value.replace(/[xX×]/g, "*").replace(/[÷:／]/g, "/").replace(/[−–﹣]/g, "-")
    .replace(/＋/g, "+").replace(/\s/g, "");
}

/** Recursive-descent arithmetic parser; it never executes JavaScript input. */
export function safeEvalMath(value) {
  try {
    const text = normalizeExpression(value);
    if (!text) return "Empty";
    if (!/^[0-9+\-*/().]+$/.test(text)) return "Invalid Expression";
    let cursor = 0;
    const checked = number => {
      if (!Number.isFinite(number) || Math.abs(number) > 1e100) throw new Error("Invalid Expression");
      return number;
    };
    const primary = depth => {
      if (depth > 32) throw new Error("Invalid Expression");
      if (text[cursor] === "+" || text[cursor] === "-") {
        const sign = text[cursor++] === "-" ? -1 : 1;
        return checked(sign * primary(depth + 1));
      }
      if (text[cursor] === "(") {
        cursor++;
        const number = expression(depth + 1);
        if (text[cursor++] !== ")") throw new Error("Invalid Expression");
        return number;
      }
      const match = /^(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)/.exec(text.slice(cursor));
      if (!match) throw new Error("Invalid Expression");
      if (/^0[0-9]+$/.test(match[0]) && /[1-9]/.test(match[0])) throw new Error("Invalid Expression");
      cursor += match[0].length;
      return checked(Number(match[0]));
    };
    const term = depth => {
      let number = primary(depth), chain = 0;
      while (text[cursor] === "*" || text[cursor] === "/") {
        if (++chain + depth > 32) throw new Error("Invalid Expression");
        const operation = text[cursor++], next = primary(depth + 1);
        if (operation === "/" && next === 0) throw new Error("Error: Div by 0");
        number = checked(operation === "*" ? number * next : number / next);
      }
      return number;
    };
    const expression = depth => {
      let number = term(depth), chain = 0;
      while (text[cursor] === "+" || text[cursor] === "-") {
        if (++chain + depth > 32) throw new Error("Invalid Expression");
        const operation = text[cursor++], next = term(depth + 1);
        number = checked(operation === "+" ? number + next : number - next);
      }
      return number;
    };
    const result = expression(0);
    if (cursor !== text.length) return "Invalid Expression";
    if (result === 0) return "0";
    if (Number.isInteger(result) && Math.abs(result) < 1e21) return String(result);
    return String(Number(result.toPrecision(12)));
  } catch (error) {
    return error.message === "Error: Div by 0" ? error.message : "Invalid Expression";
  }
}

export function softmax(logits) {
  const maximum = Math.max(...logits);
  const values = Array.from(logits, value => Math.exp(value - maximum));
  const sum = values.reduce((a, b) => a + b, 0);
  return values.map(value => value / sum);
}

export function beamSearchTop3(probabilities, classes = CLASSES) {
  if (probabilities.length > MAX_SEGMENTS) throw new Error("Quá nhiều ký tự. Hãy viết biểu thức ngắn hơn.");
  let beams = [{ expression: "", score: 0 }];
  for (const row of probabilities) {
    if (row.length !== classes.length || Array.from(row).some(v => !Number.isFinite(v) || v < 0 || v > 1)) throw new Error("Invalid character probabilities");
    const best = Array.from(row, (value, index) => ({ value, index })).sort((a, b) => b.value - a.value || a.index - b.index).slice(0, 2);
    const candidates = [];
    for (const beam of beams) for (const candidate of best) if (candidate.value > 0) {
      candidates.push({ expression: beam.expression + classes[candidate.index], score: beam.score + Math.log(candidate.value) });
    }
    beams = candidates.sort((a, b) => b.score - a.score || (a.expression < b.expression ? -1 : a.expression > b.expression ? 1 : 0)).slice(0, 3);
    if (!beams.length) throw new Error("Each character needs a positive class probability");
  }
  return probabilities.length ? beams.map(({ expression, score }) => ({ expression, confidence: Math.exp(score) })) : [];
}

export function toGrayscale(pixels, width, height) {
  const source = pixels.data || pixels, size = width * height;
  if (source.length === size) return new Uint8Array(source);
  if (source.length !== size * 4) throw new Error("Kích thước ảnh không hợp lệ.");
  const result = new Uint8Array(size);
  for (let i = 0; i < size; i++) {
    const j = i * 4, alpha = source[j + 3] / 255;
    result[i] = Math.round((source[j] * .299 + source[j + 1] * .587 + source[j + 2] * .114) * alpha + 255 * (1 - alpha));
  }
  return result;
}

/** Return 8-connected components with pixel counts and rectangular extents. */
export function connectedComponents(mask, width, height, workspace) {
  const seen = workspace?.seen || new Uint8Array(mask.length);
  const queue = workspace?.queue || new Int32Array(mask.length), components = [];
  if (seen.length !== mask.length || queue.length !== mask.length) throw new Error("Invalid component workspace");
  seen.fill(0);
  for (let first = 0; first < mask.length; first++) {
    if (!mask[first] || seen[first]) continue;
    let head = 0, tail = 1, area = 0;
    queue[0] = first; seen[first] = 1;
    let minX = width, minY = height, maxX = -1, maxY = -1, sumX = 0, sumY = 0;
    while (head < tail) {
      const index = queue[head++], y = Math.floor(index / width), x = index - y * width;
      area++; sumX += x; sumY += y;
      minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nx = x + dx, ny = y + dy;
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const next = ny * width + nx;
        if (mask[next] && !seen[next]) { seen[next] = 1; queue[tail++] = next; }
      }
    }
    components.push({ box: [minX, minY, maxX - minX + 1, maxY - minY + 1], area, cx: sumX / area, cy: sumY / area });
  }
  return components;
}

export function mergeOverlappingComponents(input, threshold = .5) {
  if (!(threshold >= 0 && threshold <= 1)) throw new Error("Invalid overlap threshold");
  const boxes = input.map(box => [...box]).sort((a, b) => a[0] - b[0]);
  let changed = true;
  while (changed) {
    changed = false;
    outer: for (let i = 0; i < boxes.length; i++) for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      const overlap = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
      if (overlap > threshold * Math.min(a[2], b[2])) {
        const x = Math.min(a[0], b[0]), y = Math.min(a[1], b[1]);
        boxes[i] = [x, y, Math.max(a[0] + a[2], b[0] + b[2]) - x, Math.max(a[1] + a[3], b[1] + b[3]) - y];
        boxes.splice(j, 1); changed = true; break outer;
      }
    }
  }
  return boxes.sort((a, b) => a[0] - b[0]);
}

const roundEven = number => { const floor = Math.floor(number); return number - floor === .5 ? floor + (floor % 2) : Math.round(number); };

/** Area integration matches INTER_AREA downsampling, rather than stretching. */
function resizeArea(source, sourceWidth, sourceHeight, width, height) {
  const result = new Uint8Array(width * height), scaleX = sourceWidth / width, scaleY = sourceHeight / height;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const x0 = x * scaleX, x1 = (x + 1) * scaleX, y0 = y * scaleY, y1 = (y + 1) * scaleY;
    let sum = 0;
    for (let sy = Math.floor(y0); sy < Math.ceil(y1); sy++) {
      const wy = Math.max(0, Math.min(y1, sy + 1) - Math.max(y0, sy));
      for (let sx = Math.floor(x0); sx < Math.ceil(x1); sx++) {
        const wx = Math.max(0, Math.min(x1, sx + 1) - Math.max(x0, sx));
        sum += source[sy * sourceWidth + sx] * wx * wy;
      }
    }
    result[y * width + x] = roundEven(sum / (scaleX * scaleY));
  }
  return result;
}

export function normalizeCharacter(source, width, height, dilate = true) {
  let minX = width, minY = height, maxX = -1, maxY = -1;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (source[y * width + x]) {
    minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y);
  }
  if (maxX < minX) return new Uint8Array(784);
  const cropWidth = maxX - minX + 1, cropHeight = maxY - minY + 1, crop = new Uint8Array(cropWidth * cropHeight);
  for (let y = 0; y < cropHeight; y++) crop.set(source.subarray((minY + y) * width + minX, (minY + y) * width + minX + cropWidth), y * cropWidth);
  const scale = 20 / Math.max(cropWidth, cropHeight), targetWidth = Math.max(1, roundEven(cropWidth * scale)), targetHeight = Math.max(1, roundEven(cropHeight * scale));
  const resized = resizeArea(crop, cropWidth, cropHeight, targetWidth, targetHeight);
  let output = new Uint8Array(784);
  const left = Math.floor((28 - targetWidth) / 2), top = Math.floor((28 - targetHeight) / 2);
  for (let y = 0; y < targetHeight; y++) output.set(resized.subarray(y * targetWidth, (y + 1) * targetWidth), (top + y) * 28 + left);
  if (dilate) {
    const expanded = new Uint8Array(784);
    for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
      const i = y * 28 + x;
      expanded[i] = Math.max(output[i], x ? output[i - 1] : 0, x < 27 ? output[i + 1] : 0, y ? output[i - 28] : 0, y < 27 ? output[i + 28] : 0);
    }
    output = expanded;
  }
  let mass = 0, sumX = 0, sumY = 0;
  minX = minY = 28; maxX = maxY = -1;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const value = output[y * 28 + x]; mass += value; sumX += x * value; sumY += y * value;
    if (value) { minX = Math.min(minX, x); maxX = Math.max(maxX, x); minY = Math.min(minY, y); maxY = Math.max(maxY, y); }
  }
  if (!mass) return output;
  const shiftX = Math.max(-minX, Math.min(13.5 - sumX / mass, 27 - maxX)), shiftY = Math.max(-minY, Math.min(13.5 - sumY / mass, 27 - maxY));
  const centered = new Uint8Array(784), sample = (x, y) => x < 0 || x >= 28 || y < 0 || y >= 28 ? 0 : output[y * 28 + x];
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const sx = Math.round((x - shiftX) * 32) / 32, sy = Math.round((y - shiftY) * 32) / 32;
    const ix = Math.floor(sx), iy = Math.floor(sy), fx = sx - ix, fy = sy - iy;
    centered[y * 28 + x] = Math.round(sample(ix, iy) * (1 - fx) * (1 - fy) + sample(ix + 1, iy) * fx * (1 - fy) + sample(ix, iy + 1) * (1 - fx) * fy + sample(ix + 1, iy + 1) * fx * fy);
  }
  return centered;
}

export function segmentCharacters(pixels, width, height, minArea = 8, overlapThreshold = .5) {
  if (pixels.width && pixels.height) { width = pixels.width; height = pixels.height; }
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || width * height > 4096 * 4096) throw new Error("Kích thước bảng vẽ không hợp lệ.");
  const gray = toGrayscale(pixels, width, height), foreground = Uint8Array.from(gray, value => value <= 200 ? 255 : 0);
  const components = connectedComponents(foreground, width, height).filter(component => component.area >= minArea);
  if (components.length > 1000) throw new Error("Quá nhiều nét nhiễu. Hãy xóa bảng và thử lại.");
  const boxes = mergeOverlappingComponents(components.map(component => component.box), overlapThreshold);
  if (boxes.length > MAX_SEGMENTS) throw new Error("Quá nhiều ký tự. Hãy viết biểu thức ngắn hơn.");
  return boxes.map(box => {
    const [x, y, w, h] = box, crop = new Uint8Array(w * h);
    for (let row = 0; row < h; row++) crop.set(foreground.subarray((y + row) * width + x, (y + row) * width + x + w), row * w);
    return { box, image: normalizeCharacter(crop, w, h) };
  });
}

const ELLIPSE5 = [[0,-2],[-2,-1],[-1,-1],[0,-1],[1,-1],[2,-1],[-2,0],[-1,0],[0,0],[1,0],[2,0],[-2,1],[-1,1],[0,1],[1,1],[2,1],[0,2]];
function morphology(mask, width, height, dilate, output) {
  // Tracker masks contain only 0/255. Unrolled bitwise operations avoid the
  // 17-element kernel iterator and boundary checks at every interior pixel.
  const twoRows = width * 2;
  if (dilate) {
    for (let y = 2; y < height - 2; y++) {
      const end = y * width + width - 2;
      for (let i = y * width + 2; i < end; i++) {
        const a = i - width, c = i + width;
        output[i] = mask[i - twoRows]
          | mask[a - 2] | mask[a - 1] | mask[a] | mask[a + 1] | mask[a + 2]
          | mask[i - 2] | mask[i - 1] | mask[i] | mask[i + 1] | mask[i + 2]
          | mask[c - 2] | mask[c - 1] | mask[c] | mask[c + 1] | mask[c + 2]
          | mask[i + twoRows];
      }
    }
  } else {
    for (let y = 2; y < height - 2; y++) {
      const end = y * width + width - 2;
      for (let i = y * width + 2; i < end; i++) {
        const a = i - width, c = i + width;
        output[i] = mask[i - twoRows]
          & mask[a - 2] & mask[a - 1] & mask[a] & mask[a + 1] & mask[a + 2]
          & mask[i - 2] & mask[i - 1] & mask[i] & mask[i + 1] & mask[i + 2]
          & mask[c - 2] & mask[c - 1] & mask[c] & mask[c + 1] & mask[c + 2]
          & mask[i + twoRows];
      }
    }
  }
  const border = (x, y) => {
    let value = dilate ? 0 : 255;
    for (const [dx,dy] of ELLIPSE5) {
      const xx = x + dx, yy = y + dy;
      const pixel = xx < 0 || xx >= width || yy < 0 || yy >= height ? (dilate ? 0 : 255) : mask[yy * width + xx];
      if (dilate ? pixel !== 0 : pixel === 0) { value = dilate ? 255 : 0; break; }
    }
    output[y * width + x] = value;
  };
  // Only the two outer rows/columns need neutral values outside the image.
  for (let y = 0; y < height; y++) {
    if (width < 5 || y < 2 || y >= height - 2) {
      for (let x = 0; x < width; x++) border(x, y);
    } else {
      border(0, y); border(1, y); border(width - 2, y); border(width - 1, y);
    }
  }
  return output;
}

export class MarkerTracker {
  constructor({lower = [95,120,70], upper = [130,255,255], minArea = 150, maxArea = 3000, alpha = .65} = {}) {
    if (!(alpha > 0 && alpha <= 1) || !(minArea >= 0 && minArea < maxArea)) throw new Error("Invalid tracker parameters");
    this.minArea = minArea; this.maxArea = maxArea; this.alpha = alpha; this.lastMask = null; this.setHSV(lower, upper);
  }
  setHSV(lower, upper) {
    if (lower.length !== 3 || upper.length !== 3 || lower.some((v, i) => !(v >= 0 && v <= upper[i] && upper[i] <= [179,255,255][i]))) throw new Error("Ngưỡng HSV thấp phải nhỏ hơn hoặc bằng ngưỡng cao.");
    this.lower = [...lower]; this.upper = [...upper]; this.reset();
  }
  reset() { this.smooth = null; this.rawPoint = null; this.area = 0; }
  track({data, width, height}) {
    if (data.length !== width * height * 4) throw new Error("Expected RGBA camera image");
    const size = width * height;
    if (this._mask?.length !== size) {
      this._mask = new Uint8Array(size); this._scratchMask = new Uint8Array(size);
      this._componentsWorkspace = { seen: new Uint8Array(size), queue: new Int32Array(size) };
    }
    const mask = this._mask, scratch = this._scratchMask;
    mask.fill(0);
    const [hMin,sMin,vMin] = this.lower, [hMax,sMax,vMax] = this.upper;
    for (let i = 0; i < mask.length; i++) {
      const j = i * 4, r = data[j], g = data[j + 1], b = data[j + 2], high = Math.max(r,g,b), low = Math.min(r,g,b), delta = high - low;
      const saturation = high ? Math.round(delta / high * 255) : 0;
      if (high < vMin || high > vMax || saturation < sMin || saturation > sMax) continue;
      let hue = delta ? (high === r ? (g-b) / delta : high === g ? (b-r) / delta + 2 : (r-g) / delta + 4) * 30 : 0;
      if (hue < 0) hue += 180;
      hue = Math.round(hue) % 180;
      if (hue >= hMin && hue <= hMax) mask[i] = 255;
    }
    morphology(mask, width, height, false, scratch); morphology(scratch, width, height, true, mask);
    morphology(mask, width, height, true, scratch); morphology(scratch, width, height, false, mask);
    this.lastMask = mask;
    const candidates = connectedComponents(mask, width, height, this._componentsWorkspace).filter(component => component.area > this.minArea && component.area < this.maxArea).sort((a,b) => b.area - a.area);
    if (!candidates.length) { this.reset(); return null; }
    const best = candidates[0]; this.area = best.area; this.rawPoint = [best.cx, best.cy];
    this.smooth = this.smooth ? this.smooth.map((v,i) => (1-this.alpha) * v + this.alpha * this.rawPoint[i]) : [...this.rawPoint];
    return this.smooth.map(Math.round);
  }
}

export class StrokeRecorder {
  constructor({lostTimeout = .35, maxPoints = 30000} = {}) {
    if (!(lostTimeout > 0 && maxPoints >= 1)) throw new Error("Invalid stroke parameters");
    this.lostTimeout = lostTimeout; this.maxPoints = maxPoints; this.paused = false; this.clear();
  }
  get full() { return this.pointCount >= this.maxPoints; }
  endStroke() { this.current = null; this.lastSeen = null; }
  setPaused(value) { value = Boolean(value); if (value !== this.paused) this.endStroke(); this.paused = value; }
  clear() { this.strokes = []; this.pointCount = 0; this.endStroke(); }
  update(point, now = performance.now() / 1000) {
    if (this.paused || this.full) { this.endStroke(); return null; }
    if (this.lastSeen !== null && now - this.lastSeen > this.lostTimeout) this.endStroke();
    if (!point) return null;
    this.lastSeen = now;
    const current = point.map(Math.round);
    if (!this.current) { this.current = []; this.strokes.push(this.current); }
    const previous = this.current.at(-1) || current;
    if (this.current.length && previous[0] === current[0] && previous[1] === current[1]) return null;
    this.current.push(current); this.pointCount++;
    return [previous, current];
  }
}
