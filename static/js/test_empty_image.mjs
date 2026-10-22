// Kiem tra pipeline khong crash khi anh KHONG co ca the nao (vd chup
// nham khay rong, hoac conf qua cao) - truong hop de gap khi test truoc
// khi co tom that.
import * as ort from "onnxruntime-node";
import { createCanvas } from "canvas";
import { analyzeImageClientSide } from "./pipeline.js";

const MODEL_PATH = "../../app/models/yolo11n_best.onnx";
const THRESHOLDS = { tertile_small_max: 0.0006835937500000001, tertile_medium_max: 0.00103271484375 };

const session = await ort.InferenceSession.create(MODEL_PATH);

// Anh trang tron, 1280x1280 (kich hoat duong tiling) - khong co gi de phat hien
const canvas = createCanvas(1280, 1280);
const ctx = canvas.getContext("2d");
ctx.fillStyle = "#ffffff";
ctx.fillRect(0, 0, 1280, 1280);

const result = await analyzeImageClientSide(ctx, 1280, 1280, session, ort, THRESHOLDS);
console.log("total_count:", result.totalCount);
console.log("mean:", result.meanRelativeSizePx, "cv:", result.cvPercent);
console.log("strategy:", result.inferenceStrategy);

if (Number.isNaN(result.meanRelativeSizePx) || Number.isNaN(result.cvPercent)) {
  console.error("FAIL: NaN trong ket qua khi khong co phat hien nao");
  process.exit(1);
}
console.log("OK: anh rong khong lam crash pipeline, khong co NaN.");

// Anh rat nho (duoi 640px, kich hoat single-pass) - cung phai khong crash
const canvas2 = createCanvas(100, 80);
const ctx2 = canvas2.getContext("2d");
ctx2.fillStyle = "#ffffff";
ctx2.fillRect(0, 0, 100, 80);
const result2 = await analyzeImageClientSide(ctx2, 100, 80, session, ort, THRESHOLDS);
console.log("\nAnh nho 100x80 - total_count:", result2.totalCount, "strategy:", result2.inferenceStrategy);
if (Number.isNaN(result2.meanRelativeSizePx)) {
  console.error("FAIL: NaN voi anh rat nho");
  process.exit(1);
}
console.log("OK: anh rat nho khong crash.");
