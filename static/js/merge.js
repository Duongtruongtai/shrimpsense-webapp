// Module 1 + 3 (client-side port): sinh luoi cua so truot chong lap +
// Hard-NMS + hop nhat hinh hoc phi IoU (geometric adjacency, seam-restricted
// + rang buoc hinh thai hoc). Port 1:1 tu webapp/app/core_pipeline.py
// (ham generate_tiles / hard_nms_indices / geometric_adjacency_merge),
// giu nguyen thuat toan va tham so mac dinh da duoc kiem chung thuc
// nghiem (xem scripts/ablation_study_nxn.py va outputs/benchmark/
// ablation_*_fixed.json) de dam bao hanh vi giong het ban Python.

export const TRAIN_PATCH_SIZE = 640;

// Nguong hinh thai hoc suy ra TU DU LIEU (p99.5 cua dien tich/aspect ratio
// tren 147.567 nhan that CHI CUA TAP TRAIN, xem research/scripts/
// compute_morph_thresholds.py) - PHAI khop voi gia tri trong core_pipeline.py.
const AREA_NORM_P995 = 0.007334;
const ASPECT_RATIO_P995 = 3.238;
export const DEFAULT_MAX_MERGED_AREA_PX2 = AREA_NORM_P995 * TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE;
export const DEFAULT_MAX_MERGED_ASPECT_RATIO = ASPECT_RATIO_P995;
export const DEFAULT_SEAM_MARGIN = 128.0; // = S * alpha = 640 * 0.2 (do rong vung chong lap)

export function generateTiles(imgH, imgW, window = 640, overlap = 0.2) {
  const stride = Math.max(1, Math.floor(window * (1 - overlap)));
  const xs = new Set();
  const ys = new Set();
  for (let x = 0; x <= Math.max(imgW - window, 0); x += stride) xs.add(x);
  for (let y = 0; y <= Math.max(imgH - window, 0); y += stride) ys.add(y);
  if (xs.size === 0 || Math.max(...xs) + window < imgW) xs.add(Math.max(imgW - window, 0));
  if (ys.size === 0 || Math.max(...ys) + window < imgH) ys.add(Math.max(imgH - window, 0));
  const xsSorted = [...xs].sort((a, b) => a - b);
  const ysSorted = [...ys].sort((a, b) => a - b);
  const tiles = [];
  for (const y0 of ysSorted) {
    for (const x0 of xsSorted) {
      tiles.push([x0, y0, Math.min(x0 + window, imgW), Math.min(y0 + window, imgH)]);
    }
  }
  return tiles;
}

function iouOne(a, boxesB) {
  // a: [x1,y1,x2,y2]; boxesB: array cua [x1,y1,x2,y2]
  return boxesB.map((b) => {
    const xx1 = Math.max(a[0], b[0]);
    const yy1 = Math.max(a[1], b[1]);
    const xx2 = Math.min(a[2], b[2]);
    const yy2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, xx2 - xx1) * Math.max(0, yy2 - yy1);
    const areaA = (a[2] - a[0]) * (a[3] - a[1]);
    const areaB = (b[2] - b[0]) * (b[3] - b[1]);
    const union = areaA + areaB - inter;
    return union > 0 ? inter / union : 0.0;
  });
}

export function hardNmsIndices(boxes, scores, iouThresh = 0.5) {
  const n = boxes.length;
  if (n === 0) return [];
  const order = [...Array(n).keys()].sort((a, b) => scores[b] - scores[a]);
  const suppressed = new Array(n).fill(false);
  const keep = [];
  for (const i of order) {
    if (suppressed[i]) continue;
    keep.push(i);
    const remaining = order.filter((j) => !suppressed[j]);
    const remBoxes = remaining.map((j) => boxes[j]);
    const ious = iouOne(boxes[i], remBoxes);
    remaining.forEach((j, k) => {
      if (ious[k] > iouThresh) suppressed[j] = true;
    });
    suppressed[i] = true; // da xu ly xong i (giu lai, khong xet lai)
  }
  return keep;
}

// Tra ve {adjacent, seamKind, gapMid} - xem _collinear_adjacent trong
// core_pipeline.py.
function collinearAdjacent(a, b, gapMax, overlapMin) {
  const [ax1, ay1, ax2, ay2] = a;
  const [bx1, by1, bx2, by2] = b;
  const ah = Math.max(ay2 - ay1, 1e-6);
  const bh = Math.max(by2 - by1, 1e-6);
  const aw = Math.max(ax2 - ax1, 1e-6);
  const bw = Math.max(bx2 - bx1, 1e-6);

  const gapX = Math.max(bx1 - ax2, ax1 - bx2, 0.0);
  const vertOverlap = Math.max(0.0, Math.min(ay2, by2) - Math.max(ay1, by1));
  const vertOverlapRatio = vertOverlap / Math.min(ah, bh);
  const sideBySide = gapX <= gapMax && vertOverlapRatio >= overlapMin;
  const gapXMid = ax2 <= bx1 ? (ax2 + bx1) / 2.0 : (bx2 + ax1) / 2.0;

  const gapY = Math.max(by1 - ay2, ay1 - by2, 0.0);
  const horizOverlap = Math.max(0.0, Math.min(ax2, bx2) - Math.max(ax1, bx1));
  const horizOverlapRatio = horizOverlap / Math.min(aw, bw);
  const stacked = gapY <= gapMax && horizOverlapRatio >= overlapMin;
  const gapYMid = ay2 <= by1 ? (ay2 + by1) / 2.0 : (by2 + ay1) / 2.0;

  if (sideBySide) return { adjacent: true, seamKind: "vertical_seam", gapMid: gapXMid };
  if (stacked) return { adjacent: true, seamKind: "horizontal_seam", gapMid: gapYMid };
  return { adjacent: false, seamKind: null, gapMid: null };
}

export function seamCoordsFromTiles(tiles, canvasW, canvasH) {
  const xs = new Set();
  const ys = new Set();
  for (const [x0, y0, x1, y1] of tiles) {
    if (x0 > 0) xs.add(x0);
    if (x1 < canvasW) xs.add(x1);
    if (y0 > 0) ys.add(y0);
    if (y1 < canvasH) ys.add(y1);
  }
  return { xSeams: [...xs].sort((a, b) => a - b), ySeams: [...ys].sort((a, b) => a - b) };
}

function nearAnySeam(coord, seamCoords, margin) {
  return seamCoords.some((s) => Math.abs(coord - s) <= margin);
}

function passesMorphologicalConstraint(box, maxAreaPx2, maxAspectRatio) {
  const w = Math.max(box[2] - box[0], 1e-6);
  const h = Math.max(box[3] - box[1], 1e-6);
  const area = w * h;
  const aspect = Math.max(w, h) / Math.min(w, h);
  return area <= maxAreaPx2 && aspect <= maxAspectRatio;
}

// boxes: Array<[x1,y1,x2,y2]>, scores: Array<number>
// options: { hardIouThresh, gapMax, overlapMin, tiles, canvasShape: [h,w],
//            seamMargin, maxMergedAreaPx2, maxMergedAspectRatio }
export function geometricAdjacencyMerge(boxes, scores, options = {}) {
  const {
    hardIouThresh = 0.5,
    gapMax = 20.0,
    overlapMin = 0.5,
    tiles = null,
    canvasShape = null,
    seamMargin = DEFAULT_SEAM_MARGIN,
    maxMergedAreaPx2 = DEFAULT_MAX_MERGED_AREA_PX2,
    maxMergedAspectRatio = DEFAULT_MAX_MERGED_ASPECT_RATIO,
  } = options;

  if (boxes.length === 0) return { boxes: [], scores: [] };

  const keepIdx = hardNmsIndices(boxes, scores, hardIouThresh);
  const survivors = keepIdx.map((i) => boxes[i]);
  const survScores = keepIdx.map((i) => scores[i]);
  const n = survivors.length;

  let xSeams = null;
  let ySeams = null;
  if (tiles !== null && canvasShape !== null) {
    const [canvasH, canvasW] = canvasShape;
    const seams = seamCoordsFromTiles(tiles, canvasW, canvasH);
    xSeams = seams.xSeams;
    ySeams = seams.ySeams;
  }

  const candidatePairs = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const { adjacent, seamKind, gapMid } = collinearAdjacent(survivors[i], survivors[j], gapMax, overlapMin);
      if (!adjacent) continue;
      if (xSeams !== null) {
        if (seamKind === "vertical_seam" && !nearAnySeam(gapMid, xSeams, seamMargin)) continue;
        if (seamKind === "horizontal_seam" && !nearAnySeam(gapMid, ySeams, seamMargin)) continue;
      }
      candidatePairs.push([i, j]);
    }
  }

  const parent = [...Array(n).keys()];
  function find(i) {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  function union(i, j) {
    const ri = find(i);
    const rj = find(j);
    if (ri !== rj) parent[ri] = rj;
  }

  for (const [i, j] of candidatePairs) {
    const ri = find(i);
    const rj = find(j);
    if (ri === rj) continue;
    const allIdx = [];
    for (let k = 0; k < n; k++) {
      if (find(k) === ri || find(k) === rj) allIdx.push(k);
    }
    const allBoxes = allIdx.map((k) => survivors[k]);
    const unionBox = [
      Math.min(...allBoxes.map((b) => b[0])),
      Math.min(...allBoxes.map((b) => b[1])),
      Math.max(...allBoxes.map((b) => b[2])),
      Math.max(...allBoxes.map((b) => b[3])),
    ];
    if (passesMorphologicalConstraint(unionBox, maxMergedAreaPx2, maxMergedAspectRatio)) {
      union(i, j);
    }
  }

  const clusters = new Map();
  for (let i = 0; i < n; i++) {
    const root = find(i);
    if (!clusters.has(root)) clusters.set(root, []);
    clusters.get(root).push(i);
  }

  const mergedBoxes = [];
  const mergedScores = [];
  for (const members of clusters.values()) {
    const memberBoxes = members.map((i) => survivors[i]);
    mergedBoxes.push([
      Math.min(...memberBoxes.map((b) => b[0])),
      Math.min(...memberBoxes.map((b) => b[1])),
      Math.max(...memberBoxes.map((b) => b[2])),
      Math.max(...memberBoxes.map((b) => b[3])),
    ]);
    mergedScores.push(Math.max(...members.map((i) => survScores[i])));
  }

  return { boxes: mergedBoxes, scores: mergedScores };
}
