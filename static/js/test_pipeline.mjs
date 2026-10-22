// Kiem chung toan bo pipeline client-side (analyzeImageClientSide) tren
// canvas mosaic 2x2, so sanh voi ket qua analyze_image() (Python) da
// chay truoc do: total_count=476, strategy="tiled".
import * as ort from "onnxruntime-node";
import { createCanvas, loadImage } from "canvas";
import { analyzeImageClientSide } from "./pipeline.js";

const MODEL_PATH = "../../app/models/yolo11n_best.onnx";
const IMAGE_PATH = "./test_rois/mosaic_2x2.png";
const THRESHOLDS = { tertile_small_max: 0.0006835937500000001, tertile_medium_max: 0.00103271484375 };

const session = await ort.InferenceSession.create(MODEL_PATH);
const img = await loadImage(IMAGE_PATH);
const canvas = createCanvas(img.width, img.height);
const ctx = canvas.getContext("2d");
ctx.drawImage(img, 0, 0);

console.log(`Image: ${img.width}x${img.height}`);
const t0 = performance.now();
const result = await analyzeImageClientSide(ctx, img.width, img.height, session, ort, THRESHOLDS);
const t1 = performance.now();

console.log(`Strategy: ${result.inferenceStrategy}, tiles: ${result.numTiles}`);
console.log(`Raw detections before merge: ${result.numRawDetectionsBeforeMerge}`);
console.log(`Total count: ${result.totalCount} (Python reference: 476)`);
console.log(`Size counts:`, result.sizeCounts);
console.log(`Fallback count: ${result.rotationFallbackCount}`);
console.log(`Total pipeline time: ${(t1 - t0).toFixed(0)} ms (desktop CPU via onnxruntime-node, Node 20)`);

const relErr = Math.abs(result.totalCount - 476) / 476;
console.log(`\nRelative count error vs Python: ${(relErr * 100).toFixed(1)}%`);
if (relErr > 0.1) {
  console.error("FAIL: total count too far from Python reference");
  process.exit(1);
}
console.log("OK: client-side JS pipeline matches Python reference closely.");
