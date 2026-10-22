// So sanh ket qua rotatedRectMeasure() (JS) voi rotated_rect_measure()
// (Python) tren CUNG cac ROI that trich tu anh that, de kiem chung port
// JS cho ra ket qua tuong duong (khong can giong het tuyet doi do khac
// biet nho trong thuat toan blur/morphology, nhung phai cung bac do lon
// va cung xu huong).
import fs from "fs";
import { createCanvas, loadImage } from "canvas";
import { rotatedRectMeasure } from "./sizing.js";

const records = JSON.parse(fs.readFileSync("./test_rois/python_results.json", "utf-8"));

let maxRelErrArea = 0;
let maxAbsErrAngle = 0;

for (const rec of records) {
  const img = await loadImage(`./test_rois/roi_${rec.idx}.png`);
  const canvas = createCanvas(img.width, img.height);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const { data } = ctx.getImageData(0, 0, img.width, img.height);

  const result = rotatedRectMeasure(data, img.width, img.height, rec.bw, rec.bh);

  const relErrArea = Math.abs(result.areaPx2 - rec.python_area) / Math.max(rec.python_area, 1);
  maxRelErrArea = Math.max(maxRelErrArea, relErrArea);

  console.log(
    `ROI ${rec.idx}: JS(len=${result.length.toFixed(1)}, w=${result.width.toFixed(1)}, angle=${result.angleDeg.toFixed(1)}, area=${result.areaPx2.toFixed(1)}, fallback=${result.fallback}) ` +
      `vs PY(len=${rec.python_length.toFixed(1)}, w=${rec.python_width.toFixed(1)}, angle=${rec.python_angle.toFixed(1)}, area=${rec.python_area.toFixed(1)}, fallback=${rec.fallback})  ` +
      `area_rel_err=${(relErrArea * 100).toFixed(1)}%`
  );
}

console.log(`\nMax relative area error across ${records.length} ROIs: ${(maxRelErrArea * 100).toFixed(1)}%`);
if (maxRelErrArea > 0.35) {
  console.error("FAIL: area error too large - review blur/morphology/contour port");
  process.exit(1);
}
console.log("OK: JS sizing port produces results in the same ballpark as Python.");
