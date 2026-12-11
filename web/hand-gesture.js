/**
 * Index finger = ink, closed fist = finish one expression, open hand = pen up.
 * Coordinates belong to the mirrored camera image. Depth and aspect ratio keep
 * pose tests independent of image-plane rotation and left/right handedness.
 */
const DEFAULTS = Object.freeze({
  stableMs: 80,
  fistHoldMs: 450,
  releaseMs: 120,
  maxGapMs: 250,
  maxJump: .18,
  alpha: .5,
  minConfidence: .5,
  aspectRatio: 4 / 3,
});

function validLandmarks(landmarks) {
  return Array.isArray(landmarks) && landmarks.length === 21 && landmarks.every(point =>
    point && Number.isFinite(point.x) && Number.isFinite(point.y) &&
    point.x >= -.25 && point.x <= 1.25 && point.y >= -.25 && point.y <= 1.25 &&
    (point.z === undefined || Number.isFinite(point.z)));
}

function poseMetrics(landmarks, aspectRatio) {
  if (!validLandmarks(landmarks)) return null;
  // MediaPipe depth uses the same scale as normalized x, rather than y.
  const vector = (a, b) => [(a.x - b.x) * aspectRatio, a.y - b.y,
    ((a.z || 0) - (b.z || 0)) * aspectRatio];
  const distance = (a, b) => Math.hypot(...vector(a, b));
  const angle = (a, b, c) => {
    const u = vector(a, b), v = vector(c, b), length = Math.hypot(...u) * Math.hypot(...v);
    if (length < 1e-8) return 0;
    return Math.acos(Math.max(-1, Math.min(1, u.reduce((sum, value, i) => sum + value * v[i], 0) / length))) * 180 / Math.PI;
  };
  const palmWidth = distance(landmarks[5], landmarks[17]);
  const palmLength = distance(landmarks[0], landmarks[9]);
  if (palmWidth < .025 || palmLength < .025) return null;
  const fingers = [5, 9, 13, 17].map(index => {
    const [mcp, pip, dip, tip] = landmarks.slice(index, index + 4);
    const length = distance(mcp, pip) + distance(pip, dip) + distance(dip, tip);
    if (length < .015) return {extended: false, folded: false};
    const straightness = distance(mcp, tip) / length;
    const radialReach = distance(landmarks[0], tip) / Math.max(distance(landmarks[0], pip), .001);
    const pipAngle = angle(mcp, pip, dip);
    return {
      extended: pipAngle >= 145 && straightness >= .85 && radialReach >= 1.08,
      // An uncertain/occluded finger is not sufficient evidence of a fist.
      folded: straightness <= .72 && (pipAngle <= 130 || radialReach <= 1.02),
    };
  });
  const thumbExtended = distance(landmarks[4], landmarks[9]) / palmWidth > .85 &&
    distance(landmarks[4], landmarks[0]) / Math.max(distance(landmarks[2], landmarks[0]), .001) > 1.25 &&
    angle(landmarks[2], landmarks[3], landmarks[4]) > 145;
  const indexVisible = landmarks[8].x >= 0 && landmarks[8].x <= 1 &&
    landmarks[8].y >= 0 && landmarks[8].y <= 1;
  const pointing = indexVisible && fingers[0].extended &&
    fingers.slice(1).every(finger => !finger.extended) &&
    fingers.slice(1).filter(finger => finger.folded).length >= 2;
  const fist = fingers.every(finger => finger.folded) && !thumbExtended;
  return {pose: pointing ? 'point' : fist ? 'fist' : 'hover'};
}

export function classifyHandPose(landmarks, {aspectRatio = DEFAULTS.aspectRatio} = {}) {
  return poseMetrics(landmarks, aspectRatio)?.pose || 'no-hand';
}

export class HandGestureController {
  constructor(options = {}) {
    this.options = {...DEFAULTS, ...options};
    const {stableMs, fistHoldMs, releaseMs, maxGapMs, maxJump, alpha, minConfidence, aspectRatio} = this.options;
    if (![stableMs, fistHoldMs, releaseMs, maxGapMs, maxJump, alpha, minConfidence, aspectRatio].every(Number.isFinite) ||
      stableMs < 0 || fistHoldMs <= 0 || releaseMs <= 0 || maxGapMs <= 0 ||
      maxJump <= 0 || maxJump > 1 || alpha <= 0 || alpha > 1 ||
      minConfidence < 0 || minConfidence > 1 || aspectRatio <= 0) {
      throw new RangeError('Invalid hand gesture parameters');
    }
    this.reset();
  }

  /** Explicit fresh session. Temporary tracking loss uses update([]). */
  reset() {
    this.submitted = false;
    this.clearContinuity();
  }

  clearContinuity() {
    this.lastTimestamp = null;
    this.previousRaw = null;
    this.smooth = null;
    this.pointStarted = null;
    this.fistStarted = null;
    this.releaseStarted = null;
  }

  /**
   * drawing:false ends a stroke. submit is a single-frame event once per fist.
   * Its latch survives tracking loss, pauses and slow frames. A stable visible
   * non-fist rearms it. Optional confidence must be presence, not handedness.
   */
  update(landmarks, timestampMs, {armed = false, paused = false, confidence = 1} = {}) {
    const metrics = poseMetrics(landmarks, this.options.aspectRatio);
    if (!metrics || !Number.isFinite(timestampMs) || !Number.isFinite(confidence) ||
      confidence < this.options.minConfidence || confidence > 1) {
      this.clearContinuity();
      return {point: null, drawing: false, state: 'no-hand', pose: 'no-hand', landmarks: null, submit: false, fistProgress: 0};
    }
    const {stableMs, fistHoldMs, releaseMs, maxGapMs, maxJump, alpha} = this.options;
    if (this.lastTimestamp !== null && (timestampMs <= this.lastTimestamp || timestampMs - this.lastTimestamp > maxGapMs)) {
      this.clearContinuity();
    }
    const raw = [landmarks[8].x, landmarks[8].y];
    const jumped = this.previousRaw !== null && Math.hypot(raw[0] - this.previousRaw[0], raw[1] - this.previousRaw[1]) > maxJump;
    if (jumped) {
      this.pointStarted = null;
      this.fistStarted = null;
      this.releaseStarted = null;
      this.smooth = null;
    }
    this.lastTimestamp = timestampMs;
    this.previousRaw = raw;
    this.smooth = this.smooth ? this.smooth.map((value, index) => value + alpha * (raw[index] - value)) : [...raw];
    const result = {point: [...this.smooth], drawing: false, state: 'hover', pose: metrics.pose, landmarks, submit: false, fistProgress: 0};
    if (!armed || paused) {
      this.pointStarted = null;
      this.fistStarted = null;
      this.releaseStarted = null;
      return result;
    }
    if (metrics.pose === 'fist') {
      this.pointStarted = null;
      this.releaseStarted = null;
      if (this.submitted) return {...result, state: 'submitted', fistProgress: 1};
      this.fistStarted ??= timestampMs;
      const fistProgress = Math.min(1, (timestampMs - this.fistStarted) / fistHoldMs);
      if (fistProgress >= 1) {
        this.submitted = true;
        return {...result, state: 'submitted', fistProgress: 1, submit: true};
      }
      return {...result, state: 'fist', fistProgress};
    }
    this.fistStarted = null;
    if (this.submitted) {
      this.releaseStarted ??= timestampMs;
      if (timestampMs - this.releaseStarted >= releaseMs) this.submitted = false;
    }
    if (metrics.pose !== 'point') {
      this.pointStarted = null;
      return result;
    }
    this.pointStarted ??= timestampMs;
    if (jumped || timestampMs - this.pointStarted < stableMs) return {...result, state: 'stabilizing'};
    return {...result, drawing: true, state: 'point'};
  }
}

