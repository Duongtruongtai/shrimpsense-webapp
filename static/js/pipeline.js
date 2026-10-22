// Pipeline tong hop client-side (chay TRONG trinh duyet dien thoai, qua
// onnxruntime-web - xem Muc 1.4 bai bao): Module 1 (tiling) + Module 2
// (YOLO ONNX) + Module 3 (geometric-adjacency merge) + Module 4 (Otsu +
// minAreaRect). Tuong duong ham analyze_image() trong
// webapp/app/core_pipeline.py (ban Python, dung cho script nghien cuu /
// doi chieu ket qua), nhung o day moi buoc chay ngay trong trinh duyet,
// KHONG gui anh len server.

import { generateTiles, geometricAdjacencyMerge } from "./merge.js";
import { inferPatch } from "./yolo.js";
import { rotatedRectMeasure } from "./sizing.js";

export const TRAIN_PATCH_SIZE = 640;

export const COLOR_SMALL = "#FF8C00";
export const COLOR_MEDIUM = "#00C800";
export const COLOR_LARGE = "#FF0000";
export const COLOR_FALLBACK = "#FFA500";

function classifySize(normArea, smallMax, mediumMax) {
  if (normArea < smallMax) return { label: "nho", color: COLOR_SMALL };
  if (normArea < mediumMax) return { label: "vua", color: COLOR_MEDIUM };
  return { label: "lon", color: COLOR_LARGE };
}

// Lay ImageData RGBA tu mot vung (x0,y0,x1,y1) cua canvas nguon.
function getPatchRgba(sourceCtx, x0, y0, x1, y1) {
  const w = x1 - x0;
  const h = y1 - y0;
  return { data: sourceCtx.getImageData(x0, y0, w, h).data, w, h };
}

// imageCanvasCtx: CanvasRenderingContext2D cua anh goc (da ve len canvas).
// session/ort: onnxruntime-web session + module ort da load.
// thresholds: { tertile_small_max, tertile_medium_max } tu size_thresholds.json
export async function analyzeImageClientSide(imageCanvasCtx, imgW, imgH, session, ort, thresholds, options = {}) {
  const { conf = 0.25, window = 640, overlap = 0.2, onProgress = null } = options;

  let allBoxes = [];
  let allScores = [];
  let tiles;
  let strategy;

  if (imgH <= window && imgW <= window) {
    const { data } = getPatchRgba(imageCanvasCtx, 0, 0, imgW, imgH);
    const r = await inferPatch(session, ort, data, imgW, imgH, conf);
    allBoxes = r.boxes;
    allScores = r.scores;
    tiles = [[0, 0, imgW, imgH]];
    strategy = "single_pass";
  } else {
    tiles = generateTiles(imgH, imgW, window, overlap);
    for (let i = 0; i < tiles.length; i++) {
      const [x0, y0, x1, y1] = tiles[i];
      const { data, w, h } = getPatchRgba(imageCanvasCtx, x0, y0, x1, y1);
      const r = await inferPatch(session, ort, data, w, h, conf);
      for (let k = 0; k < r.boxes.length; k++) {
        const [bx1, by1, bx2, by2] = r.boxes[k];
        allBoxes.push([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0]);
        allScores.push(r.scores[k]);
      }
      if (onProgress) onProgress({ stage: "detect", tileIndex: i, totalTiles: tiles.length });
    }
    strategy = "tiled";
  }

  const numRaw = allBoxes.length;
  let finalBoxes = allBoxes;
  let finalScores = allScores;
  if (strategy === "tiled") {
    const merged = geometricAdjacencyMerge(allBoxes, allScores, {
      tiles,
      canvasShape: [imgH, imgW],
    });
    finalBoxes = merged.boxes;
    finalScores = merged.scores;
    if (finalBoxes.length === 0 && allBoxes.length > 0) {
      // phuong an du phong: giu nguyen single-pass toan anh neu tiling khong ra gi
      const { data } = getPatchRgba(imageCanvasCtx, 0, 0, imgW, imgH);
      const r = await inferPatch(session, ort, data, imgW, imgH, conf);
      finalBoxes = r.boxes;
      finalScores = r.scores;
      strategy = "single_pass";
    }
  }

  const counts = { nho: 0, vua: 0, lon: 0 };
  const relativeSizesPx = [];
  let fallbackCount = 0;
  const detections = [];

  for (let i = 0; i < finalBoxes.length; i++) {
    const [x1, y1, x2, y2] = finalBoxes[i];
    const bw = x2 - x1;
    const bh = y2 - y1;
    const padX = bw * 0.15;
    const padY = bh * 0.15;
    const cx1 = Math.max(0, Math.round(x1 - padX));
    const cy1 = Math.max(0, Math.round(y1 - padY));
    const cx2 = Math.min(imgW, Math.round(x2 + padX));
    const cy2 = Math.min(imgH, Math.round(y2 + padY));
    const roiW = cx2 - cx1;
    const roiH = cy2 - cy1;
    let roiRgba = new Uint8ClampedArray(0);
    if (roiW > 0 && roiH > 0) {
      roiRgba = imageCanvasCtx.getImageData(cx1, cy1, roiW, roiH).data;
    }
    const measure = rotatedRectMeasure(roiRgba, roiW, roiH, bw, bh);
    if (measure.fallback) fallbackCount++;

    const normArea = measure.areaPx2 / (TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE);
    const { label, color } = classifySize(normArea, thresholds.tertile_small_max, thresholds.tertile_medium_max);
    counts[label]++;
    relativeSizesPx.push(measure.length);

    detections.push({
      box: [x1, y1, x2, y2],
      length: measure.length,
      width: measure.width,
      angleDeg: measure.angleDeg,
      fallback: measure.fallback,
      sizeLabel: label,
      color,
    });
  }

  const total = finalBoxes.length;
  const mean = relativeSizesPx.length ? relativeSizesPx.reduce((a, b) => a + b, 0) / relativeSizesPx.length : 0;
  const variance = relativeSizesPx.length > 1
    ? relativeSizesPx.reduce((a, b) => a + (b - mean) ** 2, 0) / relativeSizesPx.length
    : 0;
  const std = Math.sqrt(variance);
  const cvPercent = mean ? (std / mean) * 100 : 0;

  return {
    totalCount: total,
    sizeCounts: counts,
    sizePercent: {
      nho: total ? (counts.nho / total) * 100 : 0,
      vua: total ? (counts.vua / total) * 100 : 0,
      lon: total ? (counts.lon / total) * 100 : 0,
    },
    meanRelativeSizePx: mean,
    stdRelativeSizePx: std,
    cvPercent,
    imageWidth: imgW,
    imageHeight: imgH,
    inferenceStrategy: strategy,
    numTiles: tiles.length,
    numRawDetectionsBeforeMerge: numRaw,
    rotationFallbackCount: fallbackCount,
    detections,
  };
}
