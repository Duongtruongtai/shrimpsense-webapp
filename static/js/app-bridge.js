// Cau noi giua script.js (classic script, giao dien) va pipeline suy
// luan client-side (ES module). Nap model ONNX + size_thresholds.json
// MOT LAN (lazy, cache trong bo nho), chay toan bo pipeline NGAY TRONG
// TRINH DUYET (khong goi /api/detect), ve annotation len canvas, va tra
// ve ket qua theo DUNG cau truc JSON cu (snake_case) ma renderResult()
// trong script.js dang mong doi - de khong phai sua lai giao dien.
import { analyzeImageClientSide } from "./pipeline.js";

const MODEL_URL = "/static/app-models/yolo11n_best.onnx";
const THRESHOLDS_URL = "/static/app-models/size_thresholds.json";
const CALIBRATION_URL = "/static/app-models/calibration.json";

let sessionPromise = null;
let thresholdsPromise = null;
let calibrationPromise = null;

// He so quy doi px->mm la TUY CHON: chi ton tai sau khi chay 1 LAN
// scripts/calibrate_station.py tren tram chup (xem Muc 3.7 bai bao). Vi
// camera co dinh, khong can hieu chinh lai moi anh - file nay co the
// khong ton tai (404), do la trang thai BINH THUONG (chua hieu chinh),
// khong phai loi.
function loadCalibration() {
  if (!calibrationPromise) {
    calibrationPromise = fetch(CALIBRATION_URL)
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null);
  }
  return calibrationPromise;
}

function getOrt() {
  if (!window.ort) {
    throw new Error("Thư viện onnxruntime-web chưa tải xong. Kiểm tra kết nối mạng ở lần mở app đầu tiên.");
  }
  return window.ort;
}

export function ensureModelLoaded(onStatus) {
  if (!sessionPromise) {
    const ort = getOrt();
    ort.env.wasm.numThreads = 1; // on dinh hon tren nhieu dien thoai (tranh loi SharedArrayBuffer/COOP-COEP)
    if (onStatus) onStatus("Đang tải mô hình AI (chỉ lần đầu)...");
    sessionPromise = ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] });
  }
  if (!thresholdsPromise) {
    thresholdsPromise = fetch(THRESHOLDS_URL).then((r) => r.json());
  }
  return Promise.all([sessionPromise, thresholdsPromise, loadCalibration()]);
}

function fileToCanvas(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(img.src);
      resolve({ canvas, ctx, width: canvas.width, height: canvas.height });
    };
    img.onerror = () => reject(new Error("Không đọc được ảnh. Vui lòng thử ảnh JPG/PNG khác."));
    img.src = URL.createObjectURL(file);
  });
}

function drawRotatedBox(ctx, box, length, width, angleDeg, fallback, color) {
  const [x1, y1, x2, y2] = box;
  ctx.strokeStyle = fallback ? "#FFA500" : color;
  ctx.lineWidth = 1;
  if (fallback || !length || !width) {
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    return;
  }
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const rad = (angleDeg * Math.PI) / 180;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(rad);
  ctx.strokeRect(-length / 2, -width / 2, length, width);
  ctx.restore();
}

function drawLegend(ctx, imgW, total, counts) {
  const barW = Math.min(imgW, 420);
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, barW, 22);
  ctx.fillStyle = "#FFFFFF";
  ctx.font = "13px sans-serif";
  ctx.textBaseline = "middle";
  ctx.fillText(`Tổng: ${total}  Nhỏ: ${counts.nho}  Vừa: ${counts.vua}  Lớn: ${counts.lon}`, 4, 13);
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

export async function runDetectionClientSide(file, conf, onStatus) {
  const [session, thresholds, calibration] = await ensureModelLoaded(onStatus);
  const ortModule = window.ort;
  if (onStatus) onStatus("Đang phân tích ảnh...");

  const { canvas, ctx, width, height } = await fileToCanvas(file);

  const inferenceStart = performance.now();
  const result = await analyzeImageClientSide(ctx, width, height, session, ortModule, thresholds, {
    conf,
    onProgress: onStatus
      ? ({ tileIndex, totalTiles }) => onStatus(`Đang xử lý mảnh ${tileIndex + 1}/${totalTiles}...`)
      : undefined,
  });

  const inferenceMs = performance.now() - inferenceStart;

  for (const det of result.detections) {
    drawRotatedBox(ctx, det.box, det.length, det.width, det.angleDeg, det.fallback, det.color);
  }
  drawLegend(ctx, width, result.totalCount, result.sizeCounts);

  const annotatedDataUrl = canvas.toDataURL("image/jpeg", 0.9);
  const annotatedBase64 = annotatedDataUrl.split(",")[1];

  // Quy doi mm CHI co neu tram da hieu chinh 1 lan qua scripts/calibrate_station.py
  // (xem Muc 3.7 bai bao) - calibration === null la trang thai BINH THUONG
  // truoc khi hieu chinh, khong phai loi.
  const pxToMm = calibration ? calibration.px_to_mm : null;

  const payload = {
    annotated_image_base64: annotatedBase64,
    total_count: result.totalCount,
    size_counts: result.sizeCounts,
    size_percent: {
      nho: round2(result.sizePercent.nho),
      vua: round2(result.sizePercent.vua),
      lon: round2(result.sizePercent.lon),
    },
    relative_sizes_px: result.detections.map((d) => round2(d.length)),
    mean_relative_size_px: round2(result.meanRelativeSizePx),
    std_relative_size_px: round2(result.stdRelativeSizePx),
    cv_percent: round2(result.cvPercent),
    image_width: result.imageWidth,
    image_height: result.imageHeight,
    model_used: "yolo11n",
    inference_strategy: result.inferenceStrategy,
    num_tiles: result.numTiles,
    num_raw_detections_before_merge: result.numRawDetectionsBeforeMerge,
    rotation_fallback_count: result.rotationFallbackCount,
    sizing_method: "rotated_min_area_rect",
    client_inference_latency_ms: Math.round(inferenceMs),
    calibrated: pxToMm !== null,
  };

  if (pxToMm !== null) {
    payload.mean_relative_size_mm = round2(result.meanRelativeSizePx * pxToMm);
    payload.relative_sizes_mm = result.detections.map((d) => round2(d.length * pxToMm));
    payload.px_to_mm = pxToMm;
  }

  return payload;
}

window.ShrimpSenseInfer = { runDetectionClientSide, ensureModelLoaded };
