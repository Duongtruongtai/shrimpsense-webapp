// Module 2 (client-side port): suy luan YOLOv11n qua onnxruntime-web
// (chay TRONG trinh duyet, khong qua server - xem Muc 1.4 bai bao).
// Tien xu ly (letterbox resize ve 640x640, chuan hoa [0,1], HWC->CHW) va
// hau xu ly (giai ma output [1,5,8400], loc theo conf, NMS trong 1 manh)
// tuong duong voi pipeline Python/ultralytics.

const MODEL_INPUT_SIZE = 640;

// patchRgba: Uint8ClampedArray RGBA, patchW/patchH: kich thuoc goc cua
// manh (co the khac 640x640 o manh cuoi cung sat bien anh). Letterbox ve
// 640x640 (giu ty le, pad mau xam 114 nhu ultralytics mac dinh).
export function letterbox(patchRgba, patchW, patchH, targetSize = MODEL_INPUT_SIZE) {
  const scale = Math.min(targetSize / patchW, targetSize / patchH);
  const newW = Math.round(patchW * scale);
  const newH = Math.round(patchH * scale);
  const padX = Math.floor((targetSize - newW) / 2);
  const padY = Math.floor((targetSize - newH) / 2);

  // Nearest-neighbor resize (du nhanh, du chinh xac cho muc dich suy luan;
  // co the thay bang bilinear neu can do chinh xac cao hon).
  const resized = new Uint8ClampedArray(targetSize * targetSize * 4).fill(114);
  for (let y = 0; y < newH; y++) {
    const srcY = Math.min(patchH - 1, Math.floor(y / scale));
    for (let x = 0; x < newW; x++) {
      const srcX = Math.min(patchW - 1, Math.floor(x / scale));
      const srcIdx = (srcY * patchW + srcX) * 4;
      const dstIdx = ((y + padY) * targetSize + (x + padX)) * 4;
      resized[dstIdx] = patchRgba[srcIdx];
      resized[dstIdx + 1] = patchRgba[srcIdx + 1];
      resized[dstIdx + 2] = patchRgba[srcIdx + 2];
      resized[dstIdx + 3] = 255;
    }
  }
  return { data: resized, scale, padX, padY };
}

// Chuyen RGBA letterboxed -> Float32Array CHW [1,3,640,640], chuan hoa [0,1]
export function toTensorCHW(rgba, size = MODEL_INPUT_SIZE) {
  const chw = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let i = 0; i < plane; i++) {
    chw[i] = rgba[i * 4] / 255; // R
    chw[plane + i] = rgba[i * 4 + 1] / 255; // G
    chw[2 * plane + i] = rgba[i * 4 + 2] / 255; // B
  }
  return chw;
}

function iou(a, b) {
  const xx1 = Math.max(a[0], b[0]);
  const yy1 = Math.max(a[1], b[1]);
  const xx2 = Math.min(a[2], b[2]);
  const yy2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
  const areaA = (a[2] - a[0]) * (a[3] - a[1]);
  const areaB = (b[2] - b[0]) * (b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function simpleNms(boxes, scores, iouThresh = 0.5) {
  const order = [...Array(boxes.length).keys()].sort((a, b) => scores[b] - scores[a]);
  const keep = [];
  const suppressed = new Set();
  for (const i of order) {
    if (suppressed.has(i)) continue;
    keep.push(i);
    for (const j of order) {
      if (j === i || suppressed.has(j)) continue;
      if (iou(boxes[i], boxes[j]) > iouThresh) suppressed.add(j);
    }
  }
  return keep;
}

// output: Float32Array hoac mang tu ort.Tensor.data, shape [1,5,8400] ->
// (cx,cy,w,h,conf) cho moi trong 8400 anchor. Tra ve danh sach box da
// giai NMS trong pham vi 1 manh, da quy doi ve toa do GOC cua manh
// (truoc letterbox), theo (scale, padX, padY).
export function decodeYoloOutput(outputData, numAnchors, confThresh, scale, padX, padY) {
  const boxes = [];
  const scores = [];
  for (let i = 0; i < numAnchors; i++) {
    const conf = outputData[4 * numAnchors + i];
    if (conf < confThresh) continue;
    const cx = outputData[0 * numAnchors + i];
    const cy = outputData[1 * numAnchors + i];
    const w = outputData[2 * numAnchors + i];
    const h = outputData[3 * numAnchors + i];
    // Toa do trong khong gian 640x640 (co padding) -> bo padding -> chia scale
    const x1 = (cx - w / 2 - padX) / scale;
    const y1 = (cy - h / 2 - padY) / scale;
    const x2 = (cx + w / 2 - padX) / scale;
    const y2 = (cy + h / 2 - padY) / scale;
    boxes.push([x1, y1, x2, y2]);
    scores.push(conf);
  }
  if (boxes.length === 0) return { boxes: [], scores: [] };
  const keep = simpleNms(boxes, scores, 0.5);
  return { boxes: keep.map((i) => boxes[i]), scores: keep.map((i) => scores[i]) };
}

// Chay suy luan tren 1 manh (patch) RGBA, tra ve box/score o toa do GOC
// cua manh. `session` la ort.InferenceSession da load san.
export async function inferPatch(session, ort, patchRgba, patchW, patchH, confThresh = 0.25) {
  const { data: letterboxed, scale, padX, padY } = letterbox(patchRgba, patchW, patchH);
  const chw = toTensorCHW(letterboxed);
  const tensor = new ort.Tensor("float32", chw, [1, 3, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
  const feeds = { [session.inputNames[0]]: tensor };
  const results = await session.run(feeds);
  const output = results[session.outputNames[0]];
  const numAnchors = output.dims[2];
  return decodeYoloOutput(output.data, numAnchors, confThresh, scale, padX, padY);
}
