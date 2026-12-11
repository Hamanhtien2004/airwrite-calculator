import * as ort from 'onnxruntime-web';
import { CLASSES, segmentCharacters, softmax, beamSearchTop3, safeEvalMath } from './core.js';
let session = null;
let busy = false;
self.onmessage = async ({ data }) => {
  const { type, id } = data;
  try {
    if (type === 'init') {
      if (busy) throw new Error('Mô hình đang được khởi tạo.');
      busy = true;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      if (data.wasmPath) ort.env.wasm.wasmPaths = data.wasmPath;
      session = await ort.InferenceSession.create(data.modelUrl, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      if (!session.inputNames.includes('images') || !session.outputNames.includes('logits')) throw new Error('Mô hình CNN không tương thích.');
      busy = false;
      self.postMessage({ type: 'ready', classes: CLASSES });
      return;
    }
    if (type !== 'recognize') return;
    if (!session) throw new Error('Mô hình chưa sẵn sàng. Vui lòng chờ tải xong.');
    if (busy) throw new Error('Đang nhận diện nét viết trước đó.');
    busy = true;
    const started = performance.now();
    const segments = segmentCharacters(data.pixels, data.width, data.height);
    if (!segments.length) {
      self.postMessage({ type: 'result', id, predictions: [], result: 'Empty', boxes: [], inferenceMs: performance.now() - started });
      busy = false; return;
    }
    const batch = new Float32Array(segments.length * 784);
    segments.forEach((segment, index) => { for (let i = 0; i < 784; i++) batch[index * 784 + i] = segment.image[i] / 255; });
    const input = new ort.Tensor('float32', batch, [segments.length, 1, 28, 28]);
    const outputs = await session.run({ images: input });
    const logits = outputs.logits.data;
    const probabilities = segments.map((_, index) => softmax(logits.subarray(index * CLASSES.length, (index + 1) * CLASSES.length)));
    const predictions = beamSearchTop3(probabilities);
    self.postMessage({ type: 'result', id, predictions, result: safeEvalMath(predictions[0].expression), boxes: segments.map(s => s.box), inferenceMs: performance.now() - started });
    busy = false;
  } catch (error) {
    busy = false;
    self.postMessage({ type: 'error', id, phase: type, message: error.message || String(error) });
  }
};
