/**
 * Detector YOLO en el navegador (ONNX Runtime Web).
 *
 * Modelo: YOLO26m/s/n (Ultralytics, COCO) exportado a ONNX a 640x640.
 * Runtime: ONNX Runtime Web con WebGPU (rápido) y WASM como respaldo.
 * Todo es local: modelos y runtime viven en web/vendor/.
 *
 * Expone:
 *   window.YoloDetector.load()               -> { name, backend, classes }
 *   window.YoloDetector.detect(source, opts) -> [{ class, score, bbox, width, height }]
 *     source: <video>, <canvas> o <img>
 *     opts:   { threshold: 0.35, iouThreshold: 0.45 }
 *     bbox:   [x, y, ancho, alto] en píxeles de la fuente original
 */
(() => {
  'use strict';

  const MODEL_DIR = './vendor/yolo/';
  const CLASSES_URL = './vendor/yolo/coco-classes.json';
  const INPUT_SIZE = 640;
  const DEFAULT_IOU = 0.45;

  // Solo estas 7 clases (las mismas del proyecto Python) se devuelven.
  const TARGET_NAMES = new Set([
    'person', 'bottle', 'chair', 'laptop', 'mouse', 'keyboard', 'cell phone',
  ]);

  let session = null;
  let classNames = [];
  let inputName = 'images';
  let outputName = 'output0';
  let canvas = null;
  let ctx = null;
  let backend = '-';
  let modelSize = 'n';
  let loadPromise = null;

  // Modelo: "m" máxima precisión, "s" equilibrado, "n" rápido.
  // Por defecto usa "m" si hay WebGPU; "n" en el respaldo WASM.
  // Se puede forzar con ?model=m|s|n o con el selector de la interfaz.
  function chooseModelSize() {
    const params = new URLSearchParams(location.search);
    let saved = null;
    try { saved = localStorage.getItem('yoloModel'); } catch (e) { /* modo privado */ }
    const forced = params.get('model') || saved;
    if (forced === 'n' || forced === 's' || forced === 'm') return forced;
    if (params.get('yolo') === 'wasm') return 'n';
    return (typeof navigator !== 'undefined' && navigator.gpu) ? 'm' : 'n';
  }

  function createSession(size, providers) {
    return ort.InferenceSession.create(`${MODEL_DIR}yolo26${size}.onnx`, {
      graphOptimizationLevel: 'all',
      executionProviders: providers,
    });
  }

  function setupCanvas() {
    if (canvas) return;
    canvas = document.createElement('canvas');
    canvas.width = INPUT_SIZE;
    canvas.height = INPUT_SIZE;
    ctx = canvas.getContext('2d', {
      alpha: false,
      desynchronized: true,
      willReadFrequently: true,
    });
  }

  async function load() {
    if (loadPromise) return loadPromise;

    loadPromise = (async () => {
      if (typeof ort === 'undefined') {
        throw new Error('No se pudo cargar ONNX Runtime Web (vendor/ort/ort.min.js).');
      }

      // El wasm y el modelo se sirven desde la propia carpeta del proyecto.
      // ORT resuelve esta ruta desde el documento: usamos una URL absoluta.
      ort.env.wasm.wasmPaths = new URL('./vendor/ort/', document.baseURI).href;
      // Sin cabeceras COOP/COEP no hay SharedArrayBuffer: un solo hilo.
      ort.env.wasm.numThreads = self.crossOriginIsolated
        ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2))
        : 1;
      ort.env.logLevel = 'error';

      const response = await fetch(CLASSES_URL);
      if (!response.ok) throw new Error('No se pudo cargar coco-classes.json');
      classNames = await response.json();
      setupCanvas();

      // ?yolo=wasm fuerza el respaldo CPU (útil si WebGPU da problemas).
      const forceWasm = new URLSearchParams(location.search).get('yolo') === 'wasm';
      modelSize = chooseModelSize();

      try {
        session = await createSession(modelSize, forceWasm ? ['wasm'] : ['webgpu', 'wasm']);
        backend = forceWasm ? 'WASM' : ((typeof navigator !== 'undefined' && navigator.gpu) ? 'WebGPU' : 'WASM');
      } catch (error) {
        console.warn('[YOLO] No se pudo usar WebGPU, se usará WASM:', error && error.message);
        // El modelo "s" es demasiado lento en CPU: en WASM usamos el "n".
        if (modelSize !== 'n') modelSize = 'n';
        session = await createSession(modelSize, ['wasm']);
        backend = 'WASM';
      }

      inputName = session.inputNames[0];
      outputName = session.outputNames[0];

      return { name: `YOLO26${modelSize}`, backend, classes: classNames.length };
    })();

    return loadPromise;
  }

  // Redimensiona la fuente con "letterbox" (mantiene proporción, rellena con gris)
  // y devuelve el tensor CHW normalizado que espera el modelo.
  function preprocess(source, sw, sh) {
    const scale = Math.min(INPUT_SIZE / sw, INPUT_SIZE / sh);
    const w = Math.max(1, Math.round(sw * scale));
    const h = Math.max(1, Math.round(sh * scale));
    const padX = Math.floor((INPUT_SIZE - w) / 2);
    const padY = Math.floor((INPUT_SIZE - h) / 2);

    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    ctx.drawImage(source, 0, 0, sw, sh, padX, padY, w, h);

    const pixels = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const area = INPUT_SIZE * INPUT_SIZE;
    const data = new Float32Array(area * 3);
    for (let i = 0, j = 0; i < area; i++, j += 4) {
      data[i] = pixels[j] / 255;          // R
      data[area + i] = pixels[j + 1] / 255; // G
      data[2 * area + i] = pixels[j + 2] / 255; // B
    }
    return { data, scale, padX, padY };
  }

  function iou(a, b) {
    const ax1 = a.x, ay1 = a.y, ax2 = a.x + a.w, ay2 = a.y + a.h;
    const bx1 = b.x, by1 = b.y, bx2 = b.x + b.w, by2 = b.y + b.h;
    const interW = Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
    const interH = Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1));
    const inter = interW * interH;
    if (inter <= 0) return 0;
    const union = a.w * a.h + b.w * b.h - inter;
    return union > 0 ? inter / union : 0;
  }

  // Supresión de no-máximos por clase.
  function nms(items, iouThreshold) {
    const groups = new Map();
    for (const item of items) {
      if (!groups.has(item.class)) groups.set(item.class, []);
      groups.get(item.class).push(item);
    }

    const out = [];
    for (const group of groups.values()) {
      group.sort((a, b) => b.score - a.score);
      const kept = [];
      for (const candidate of group) {
        let keep = true;
        for (const previous of kept) {
          if (iou(candidate, previous) > iouThreshold) { keep = false; break; }
        }
        if (keep) kept.push(candidate);
      }
      out.push(...kept);
    }
    return out;
  }

  async function detect(source, opts) {
    if (!session) throw new Error('El modelo YOLO todavía no está cargado.');

    const sw = source.videoWidth || source.naturalWidth || source.width || 0;
    const sh = source.videoHeight || source.naturalHeight || source.height || 0;
    if (!sw || !sh) return [];

    const threshold = opts && opts.threshold != null ? opts.threshold : 0.35;
    const iouThreshold = opts && opts.iouThreshold != null ? opts.iouThreshold : DEFAULT_IOU;

    const { data, scale, padX, padY } = preprocess(source, sw, sh);
    const feeds = {};
    feeds[inputName] = new ort.Tensor('float32', data, [1, 3, INPUT_SIZE, INPUT_SIZE]);

    const results = await session.run(feeds);
    const output = results[outputName];
    const [, channels, numBoxes] = output.dims; // [1, 84, 8400]
    const numClasses = channels - 4;
    const values = output.data;

    const proposals = [];
    for (let i = 0; i < numBoxes; i++) {
      let bestClass = -1;
      let bestScore = 0;
      for (let c = 0; c < numClasses; c++) {
        const score = values[(4 + c) * numBoxes + i];
        if (score > bestScore) { bestScore = score; bestClass = c; }
      }
      if (bestScore < threshold) continue;

      const name = classNames[bestClass];
      if (!TARGET_NAMES.has(name)) continue;

      const cx = values[i];
      const cy = values[numBoxes + i];
      const bw = values[2 * numBoxes + i];
      const bh = values[3 * numBoxes + i];

      proposals.push({
        class: name,
        score: bestScore,
        x: (cx - bw / 2 - padX) / scale,
        y: (cy - bh / 2 - padY) / scale,
        w: bw / scale,
        h: bh / scale,
      });
    }

    return nms(proposals, iouThreshold).map((p) => {
      const x = Math.max(0, Math.min(sw, p.x));
      const y = Math.max(0, Math.min(sh, p.y));
      const x2 = Math.max(x, Math.min(sw, p.x + p.w));
      const y2 = Math.max(y, Math.min(sh, p.y + p.h));
      const width = x2 - x;
      const height = y2 - y;
      return {
        class: p.class,
        score: p.score,
        bbox: [x, y, width, height],
        width: Math.round(width),
        height: Math.round(height),
        _vw: sw,
        _vh: sh,
      };
    });
  }

  function isReady() {
    return !!session;
  }

  window.YoloDetector = { load, detect, isReady };
})();
