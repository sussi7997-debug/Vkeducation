import { EnhancerModel } from "./model-runtime.js";
import {
  computeAnalysisSize,
  extractFeatures,
  paramsFromModel,
  applyCorrection,
} from "./enhancer-core.js";
import { decodeHeic, isHeic } from "./heic-loader.js";

const MAX_MEGAPIXELS = 15;
const MODEL_URL = new URL("../model/enhancer-model.json", import.meta.url);

let modelPromise = null;
function getModel() {
  if (!modelPromise) modelPromise = EnhancerModel.load(MODEL_URL);
  return modelPromise;
}

/** taskId -> { cancelled: boolean } */
const activeTasks = new Map();

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === "process") {
    await handleProcess(msg);
  } else if (msg.type === "cancel") {
    const task = activeTasks.get(msg.taskId);
    if (task) task.cancelled = true;
  }
};

function report(taskId, status, progress, extra = {}) {
  self.postMessage({ type: "status", taskId, status, progress, ...extra });
}

async function handleProcess({ taskId, file, mimeType, fileName }) {
  const taskState = { cancelled: false };
  activeTasks.set(taskId, taskState);

  try {
    report(taskId, "processing", 0.02, { stage: "decode" });

    const { bitmap } = await decodeInput(file, mimeType, fileName);

    const megapixels = (bitmap.width * bitmap.height) / 1_000_000;
    if (megapixels > MAX_MEGAPIXELS + 0.05) {
      throw new Error(
        `Изображение слишком большое: ${megapixels.toFixed(1)} Мпк (максимум ${MAX_MEGAPIXELS} Мпк)`
      );
    }

    if (taskState.cancelled) return report(taskId, "cancelled", 0);
    report(taskId, "processing", 0.12, { stage: "analyze" });

    // 1) Уменьшенная копия для быстрого анализа гистограмм
    const { w: aw, h: ah } = computeAnalysisSize(bitmap.width, bitmap.height);
    const analysisCanvas = new OffscreenCanvas(aw, ah);
    const actx = analysisCanvas.getContext("2d", { willReadFrequently: true });
    actx.drawImage(bitmap, 0, 0, aw, ah);
    const analysisData = actx.getImageData(0, 0, aw, ah).data;

    const features = extractFeatures(analysisData);

    if (taskState.cancelled) return report(taskId, "cancelled", 0);
    report(taskId, "processing", 0.25, { stage: "predict" });

    // 2) "ИИ": маленькая обученная модель предсказывает параметры коррекции
    const model = await getModel();
    const rawOutput = model.predict(features);
    const params = paramsFromModel(rawOutput);

    if (taskState.cancelled) return report(taskId, "cancelled", 0);
    report(taskId, "processing", 0.35, { stage: "apply", params });

    // 3) Вспомогательный алгоритм применяет параметры к полному разрешению
    const fullCanvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const fctx = fullCanvas.getContext("2d", { willReadFrequently: true });
    fctx.drawImage(bitmap, 0, 0);
    const imageData = fctx.getImageData(0, 0, bitmap.width, bitmap.height);

    const finished = await applyCorrection(imageData.data, params, async (progress) => {
      report(taskId, "processing", 0.35 + progress * 0.55, { stage: "apply" });
      // yield to the event loop so cancel messages / progress are timely
      await new Promise((r) => setTimeout(r, 0));
      return !taskState.cancelled;
    });

    if (!finished || taskState.cancelled) {
      return report(taskId, "cancelled", 0);
    }

    report(taskId, "processing", 0.94, { stage: "encode" });
    fctx.putImageData(imageData, 0, 0);
    const blob = await fullCanvas.convertToBlob({ type: "image/jpeg", quality: 0.92 });

    report(taskId, "done", 1, {
      resultBlob: blob,
      width: bitmap.width,
      height: bitmap.height,
      params,
    });
  } catch (err) {
    report(taskId, "error", 0, { error: String(err && err.message ? err.message : err) });
  } finally {
    activeTasks.delete(taskId);
  }
}

async function decodeInput(file, mimeType, fileName) {
  if (isHeic({ type: mimeType, name: fileName })) {
    try {
      // Safari can sometimes decode HEIC natively via createImageBitmap first.
      const bitmap = await createImageBitmap(file);
      return { bitmap };
    } catch {
      const { width, height, data } = await decodeHeic(await file.arrayBuffer());
      const canvas = new OffscreenCanvas(width, height);
      const ctx = canvas.getContext("2d");
      ctx.putImageData(new ImageData(data, width, height), 0, 0);
      const bitmap = await createImageBitmap(canvas);
      return { bitmap };
    }
  }
  const bitmap = await createImageBitmap(file);
  return { bitmap };
}
