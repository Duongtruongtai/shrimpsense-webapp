// Kiem chung inferPatch() tren anh that bang onnxruntime-node (tuong
// duong API voi onnxruntime-web dung trong trinh duyet), so sanh so
// luong phat hien voi ket qua Python/ultralytics da biet (133 ca the
// tren anh patch_10_IMG20240109164333... o conf=0.25, single-pass).
import * as ort from "onnxruntime-node";
import { createCanvas, loadImage } from "canvas";
import { inferPatch } from "./yolo.js";

const MODEL_PATH = "../../app/models/yolo11n_best.onnx";
const IMAGE_PATH = "../../../Dataset/test/images/patch_10_IMG20240109164333_jpg.rf.2f724f79e3e4326119d83a704f77a256.jpg";

const session = await ort.InferenceSession.create(MODEL_PATH);
console.log("Model loaded. inputNames=", session.inputNames, "outputNames=", session.outputNames);

const img = await loadImage(IMAGE_PATH);
const canvas = createCanvas(img.width, img.height);
const ctx = canvas.getContext("2d");
ctx.drawImage(img, 0, 0);
const { data } = ctx.getImageData(0, 0, img.width, img.height);

const t0 = performance.now();
const { boxes, scores } = await inferPatch(session, ort, data, img.width, img.height, 0.25);
const t1 = performance.now();

console.log(`Image ${img.width}x${img.height}: detected ${boxes.length} boxes in ${(t1 - t0).toFixed(1)} ms`);
console.log("Expected (Python/ultralytics, conf=0.25): 133 boxes");
console.log("Sample boxes:", boxes.slice(0, 3).map((b) => b.map((v) => v.toFixed(1))));

const relErr = Math.abs(boxes.length - 133) / 133;
console.log(`Relative count error: ${(relErr * 100).toFixed(1)}%`);
if (relErr > 0.15) {
  console.error("FAIL: detection count too far from Python reference");
  process.exit(1);
}
console.log("OK: JS ONNX decode pipeline produces a comparable detection count.");
