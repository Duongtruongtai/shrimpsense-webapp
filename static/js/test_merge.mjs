// Kiem chung don vi cho merge.js - PHAI khop ket qua voi
// scripts/test_geometric_merge.py (ban Python) de dam bao hai ban co
// hanh vi giong het nhau.
import {
  geometricAdjacencyMerge,
  DEFAULT_MAX_MERGED_AREA_PX2,
  DEFAULT_MAX_MERGED_ASPECT_RATIO,
} from "./merge.js";

function assert(cond, msg) {
  if (!cond) throw new Error("FAIL: " + msg);
}

console.log(`DEFAULT_MAX_MERGED_AREA_PX2 = ${DEFAULT_MAX_MERGED_AREA_PX2.toFixed(1)}`);
console.log(`DEFAULT_MAX_MERGED_ASPECT_RATIO = ${DEFAULT_MAX_MERGED_ASPECT_RATIO.toFixed(3)}\n`);

// Case 1
{
  const boxes = [[100, 200, 125, 220], [126, 201, 150, 219]];
  const scores = [0.8, 0.75];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores);
  assert(mb.length === 1, `Case 1 phai gop thanh 1 box, duoc ${mb.length}`);
  assert(JSON.stringify(mb[0]) === JSON.stringify([100, 200, 150, 220]), `Case 1 box sai: ${mb[0]}`);
  console.log("[OK] Case 1 (manh hop le, khong truyen tiles): gop dung thanh 1 box.");
}

// Case 2
{
  const boxes = [[100, 200, 150, 220], [400, 500, 450, 520]];
  const scores = [0.8, 0.75];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores);
  assert(mb.length === 2, `Case 2 phai giu nguyen 2 box, duoc ${mb.length}`);
  console.log("[OK] Case 2 (hai ca the cach xa nhau): giu nguyen 2 box.");
}

// Case 3
{
  const boxes = [[100, 200, 150, 220], [152, 400, 200, 420]];
  const scores = [0.8, 0.75];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores);
  assert(mb.length === 2, `Case 3 phai giu nguyen 2 box, duoc ${mb.length}`);
  console.log("[OK] Case 3 (ke nhau nhung khac hang): giu nguyen 2 box.");
}

// Case 4
{
  const boxes = [[100, 200, 150, 220], [102, 201, 152, 221]];
  const scores = [0.9, 0.6];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores);
  assert(mb.length === 1, `Case 4 phai gop thanh 1 box, duoc ${mb.length}`);
  console.log("[OK] Case 4 (trung lap IoU cao, Hard-NMS xu ly): gop dung.");
}

// Case 5
{
  const boxes = [[100, 200, 140, 215], [142, 201, 182, 214]];
  const scores = [0.8, 0.75];
  const unionW = 182 - 100;
  const unionH = 215 - 200;
  assert(
    unionW * unionH > DEFAULT_MAX_MERGED_AREA_PX2 ||
      Math.max(unionW, unionH) / Math.min(unionW, unionH) > DEFAULT_MAX_MERGED_ASPECT_RATIO,
    "test case 5 khong con vuot nguong sinh hoc"
  );
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores);
  assert(mb.length === 2, `Case 5 phai TU CHOI gop, duoc ${mb.length} box`);
  console.log("[OK] Case 5 (vi pham rang buoc hinh thai hoc): tu choi gop dung.");
}

// Case 6
{
  const tilesFar = [
    [0, 0, 640, 640],
    [400, 0, 1040, 640],
  ];
  const canvasShape = [640, 1040];
  const boxes = [[100, 200, 125, 220], [126, 201, 150, 219]];
  const scores = [0.8, 0.75];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores, {
    tiles: tilesFar,
    canvasShape,
    seamMargin: 30.0,
  });
  assert(mb.length === 2, `Case 6 phai TU CHOI gop (xa seam), duoc ${mb.length} box`);
  console.log("[OK] Case 6 (hop le nhung xa duong bien cat): tu choi gop dung (seam-restricted).");
}

// Case 7
{
  const tilesNear = [
    [0, 0, 125, 640],
    [125, 0, 250, 640],
  ];
  const canvasShape2 = [640, 250];
  const boxes = [[100, 200, 125, 220], [126, 201, 150, 219]];
  const scores = [0.8, 0.75];
  const { boxes: mb } = geometricAdjacencyMerge(boxes, scores, {
    tiles: tilesNear,
    canvasShape: canvasShape2,
    seamMargin: 30.0,
  });
  assert(mb.length === 1, `Case 7 phai gop thanh 1 box (gan seam), duoc ${mb.length} box`);
  console.log("[OK] Case 7 (hop le VA gan duong bien cat): gop dung (seam-restricted).");
}

console.log("\nTat ca kiem chung don vi PASSED.");
