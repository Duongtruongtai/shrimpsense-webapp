// Module 4 (client-side port): do kich thuoc bat bien goc xoay bang Otsu
// threshold + contour lon nhat + hinh chu nhat xoay nho nhat (minAreaRect
// tuong duong). Port thuan JS, KHONG phu thuoc OpenCV.js (nhe hon cho
// PWA) - port tu webapp/app/core_pipeline.py ham rotated_rect_measure().
//
// grayData: Uint8ClampedArray (hoac mang so) do dai w*h, muc xam [0,255].

export function toGrayscale(rgba, w, h) {
  const gray = new Uint8ClampedArray(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    // Cong thuc luminance chuan (khop xap xi voi cv2.cvtColor BGR2GRAY)
    gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  }
  return gray;
}

function gaussianBlur3x3(gray, w, h) {
  // Kernel Gaussian 3x3 xap xi cv2.GaussianBlur(gray, (3,3), 0)
  const kernel = [1, 2, 1, 2, 4, 2, 1, 2, 1];
  const kSum = 16;
  const out = new Uint8ClampedArray(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0;
      let ki = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.min(h - 1, Math.max(0, y + dy));
          const xx = Math.min(w - 1, Math.max(0, x + dx));
          sum += gray[yy * w + xx] * kernel[ki];
          ki++;
        }
      }
      out[y * w + x] = Math.round(sum / kSum);
    }
  }
  return out;
}

// Thuat toan Otsu: tim nguong t toi da hoa phuong sai giua hai lop.
export function otsuThreshold(gray) {
  const hist = new Array(256).fill(0);
  for (const v of gray) hist[v]++;
  const total = gray.length;

  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];

  let sumB = 0;
  let wB = 0;
  let maxVar = 0;
  let threshold = 0;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const varBetween = wB * wF * (mB - mF) * (mB - mF);
    if (varBetween > maxVar) {
      maxVar = varBetween;
      threshold = t;
    }
  }
  return threshold;
}

// Nhi phan hoa nghich dao (THRESH_BINARY_INV): pixel < threshold -> 1 (tien canh)
function binarizeInverse(gray, threshold) {
  const mask = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) mask[i] = gray[i] < threshold ? 1 : 0;
  return mask;
}

// Morphological opening 3x3 (erode roi dilate), 1 lan lap - loai nhieu nho
function morphOpen3x3(mask, w, h) {
  const erode = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let allOne = true;
      for (let dy = -1; dy <= 1 && allOne; dy++) {
        for (let dx = -1; dx <= 1 && allOne; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy < 0 || yy >= h || xx < 0 || xx >= w || mask[yy * w + xx] === 0) allOne = false;
        }
      }
      erode[y * w + x] = allOne ? 1 : 0;
    }
  }
  const dilate = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let anyOne = false;
      for (let dy = -1; dy <= 1 && !anyOne; dy++) {
        for (let dx = -1; dx <= 1 && !anyOne; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy >= 0 && yy < h && xx >= 0 && xx < w && erode[yy * w + xx] === 1) anyOne = true;
        }
      }
      dilate[y * w + x] = anyOne ? 1 : 0;
    }
  }
  return dilate;
}

// Tim thanh phan lien thong lon nhat (4-connectivity, BFS) - tra ve danh
// sach toa do {x,y} cua thanh phan do.
function largestConnectedComponent(mask, w, h) {
  const visited = new Uint8Array(w * h);
  let best = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (mask[idx] === 0 || visited[idx]) continue;
      const comp = [];
      const queue = [[x, y]];
      visited[idx] = 1;
      while (queue.length) {
        const [cx, cy] = queue.pop();
        comp.push([cx, cy]);
        const neighbors = [
          [cx + 1, cy],
          [cx - 1, cy],
          [cx, cy + 1],
          [cx, cy - 1],
        ];
        for (const [nx, ny] of neighbors) {
          if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
          const nIdx = ny * w + nx;
          if (mask[nIdx] === 1 && !visited[nIdx]) {
            visited[nIdx] = 1;
            queue.push([nx, ny]);
          }
        }
      }
      if (comp.length > best.length) best = comp;
    }
  }
  return best;
}

// Convex hull (Andrew's monotone chain). points: [[x,y], ...]
export function convexHull(points) {
  if (points.length < 3) return points.slice();
  const pts = points.slice().sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop();
  upper.pop();
  return lower.concat(upper);
}

// Hinh chu nhat xoay nho nhat bao quanh convex hull (rotating calipers).
// Tra ve { center: [cx,cy], size: [length, width], angleDeg }.
export function minAreaRect(hullPoints) {
  if (hullPoints.length === 0) {
    return { center: [0, 0], size: [0, 0], angleDeg: 0 };
  }
  if (hullPoints.length === 1) {
    return { center: hullPoints[0], size: [0, 0], angleDeg: 0 };
  }
  if (hullPoints.length === 2) {
    const [p0, p1] = hullPoints;
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const length = Math.hypot(dx, dy);
    const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
    return { center: [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2], size: [length, 0], angleDeg: angle };
  }

  let best = null;
  const n = hullPoints.length;
  for (let i = 0; i < n; i++) {
    const p1 = hullPoints[i];
    const p2 = hullPoints[(i + 1) % n];
    const edgeAngle = Math.atan2(p2[1] - p1[1], p2[0] - p1[0]);
    const cosA = Math.cos(-edgeAngle);
    const sinA = Math.sin(-edgeAngle);

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [px, py] of hullPoints) {
      const rx = px * cosA - py * sinA;
      const ry = px * sinA + py * cosA;
      if (rx < minX) minX = rx;
      if (rx > maxX) maxX = rx;
      if (ry < minY) minY = ry;
      if (ry > maxY) maxY = ry;
    }
    const w = maxX - minX;
    const h = maxY - minY;
    const area = w * h;
    if (best === null || area < best.area) {
      // tam hinh chu nhat trong he toa do xoay, roi xoay nguoc lai ve goc
      const cxR = (minX + maxX) / 2;
      const cyR = (minY + maxY) / 2;
      const cosB = Math.cos(edgeAngle);
      const sinB = Math.sin(edgeAngle);
      const cx = cxR * cosB - cyR * sinB;
      const cy = cxR * sinB + cyR * cosB;
      best = { area, center: [cx, cy], w, h, angleDeg: (edgeAngle * 180) / Math.PI };
    }
  }
  return { center: best.center, size: [best.w, best.h], angleDeg: best.angleDeg };
}

// ham chinh: tuong duong rotated_rect_measure() trong core_pipeline.py.
// roiRgba: Uint8ClampedArray RGBA cua vung ROI da cat (da mo rong padding).
// Tra ve { length, width, angleDeg, areaPx2, fallback }.
export function rotatedRectMeasure(roiRgba, roiW, roiH, bw, bh) {
  if (roiW === 0 || roiH === 0) {
    return { length: bw, width: bh, angleDeg: 0, areaPx2: bw * bh, fallback: true };
  }
  const gray = toGrayscale(roiRgba, roiW, roiH);
  const blurred = gaussianBlur3x3(gray, roiW, roiH);
  const t = otsuThreshold(blurred);
  const mask = binarizeInverse(blurred, t);
  const opened = morphOpen3x3(mask, roiW, roiH);

  const comp = largestConnectedComponent(opened, roiW, roiH);
  const roiArea = roiW * roiH;
  if (comp.length === 0 || comp.length < 0.03 * roiArea) {
    return { length: bw, width: bh, angleDeg: 0, areaPx2: bw * bh, fallback: true };
  }

  const hull = convexHull(comp);
  const rect = minAreaRect(hull);
  const length = Math.max(rect.size[0], rect.size[1]);
  const width = Math.min(rect.size[0], rect.size[1]);
  if (length <= 0 || width <= 0) {
    return { length: bw, width: bh, angleDeg: 0, areaPx2: bw * bh, fallback: true };
  }
  return { length, width, angleDeg: rect.angleDeg, areaPx2: length * width, fallback: false };
}
