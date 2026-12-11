/* Classic worker: MediaPipe's WASM loader uses importScripts. */
let landmarker = null;
let initializing = false;
self.onmessage = async ({data}) => {
  const {type, id} = data;
  try {
    if (type === 'init') {
      if (initializing || landmarker) return;
      initializing = true;
      self.postMessage({type: 'loading', message: 'Đang tải bộ theo dõi tay…'});
      importScripts(new URL('vision.js', data.wasmPath).href);
      const {FilesetResolver, HandLandmarker} = self.AirWriteVision;
      const files = await FilesetResolver.forVisionTasks(data.wasmPath);
      self.postMessage({type: 'loading', message: 'Đang tải mô hình tay và WASM lần đầu. Vui lòng đợi…'});
      landmarker = await HandLandmarker.createFromOptions(files, {
        baseOptions: {modelAssetPath: data.modelUrl, delegate: 'CPU'},
        runningMode: 'VIDEO', numHands: 1,
        minHandDetectionConfidence: .5,
        minHandPresenceConfidence: .5,
        minTrackingConfidence: .5
      });
      initializing = false;
      self.postMessage({type: 'ready'});
      return;
    }
    if (type !== 'track') return;
    if (!landmarker) throw new Error('Bộ theo dõi tay chưa sẵn sàng.');
    const started = performance.now();
    const result = landmarker.detectForVideo(data.bitmap, data.timestamp);
    self.postMessage({type: 'hand', id, landmarks: result.landmarks[0] || [], inferenceMs: performance.now() - started});
  } catch (error) {
    initializing = false;
    self.postMessage({type: 'error', id, phase: type, message: error.message || String(error)});
  } finally {
    data.bitmap?.close();
  }
};
