"""
Xac thuc tren anh khay that (khong ghep canvas): chay 5 cau hinh nhu Bang 2
(baseline resize 640 + Hard-NMS; tiling + Hard-NMS / Soft-NMS / WBF / Geometric-Adjacency)
tren tung anh, voi ca nguong hinh thai cu (train+valid+test) va moi (chi train).

Detect tren tile chi chay MOT lan moi anh; cac cach gop dung chung ket qua do.
Luu so dem tung anh vao outputs/benchmark/real_tray_counts.json.

Chay: python scripts/real_tray_validation.py <anh1> <anh2> ...   (mac dinh: cac thu muc anh khay)
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from app.core_pipeline import TRAIN_PATCH_SIZE, generate_tiles, geometric_adjacency_merge, load_model, soft_nms, wbf_merge  # noqa: E402
from ablation_study_nxn import hard_nms  # noqa: E402

P = TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE
THR = {"old_all_splits": (0.007402 * P, 3.247), "new_train_only": (0.007334 * P, 3.238)}


def main(paths):
    model = load_model("yolo11n")
    out = []
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print("skip", path); continue
        h, w = img.shape[:2]
        base = len(model.predict(img, verbose=False, device="cpu", conf=0.25, imgsz=640, max_det=3000)[0].boxes)
        tiles = generate_tiles(h, w, window=640, overlap=0.2)
        boxes, scores = [], []
        for (x0, y0, x1, y1) in tiles:
            r = model.predict(img[y0:y1, x0:x1], verbose=False, device="cpu", conf=0.25, max_det=3000)[0]
            for b in r.boxes:
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0]); scores.append(float(b.conf[0]))
        boxes, scores = np.array(boxes).reshape(-1, 4), np.array(scores)
        row = {"image": os.path.relpath(path, ROOT).replace("\\", "/"), "size": [w, h], "tiles": len(tiles),
               "raw": len(boxes), "baseline": base}
        if len(boxes):
            row["hard_nms"] = len(hard_nms(boxes, scores, iou_thresh=0.5))
            row["soft_nms"] = len(soft_nms(boxes, scores, sigma=0.5, score_thresh=0.25))
            row["wbf"] = len(wbf_merge(boxes, scores, iou_thresh=0.55)[0])
            for k, (a, ar) in THR.items():
                row[f"geom_{k}"] = len(geometric_adjacency_merge(
                    boxes, scores, hard_iou_thresh=0.5, gap_max=20.0, overlap_min=0.5, tiles=tiles,
                    canvas_shape=(h, w), seam_margin=128.0, max_merged_area_px2=a, max_merged_aspect_ratio=ar)[0])
        else:
            row.update(hard_nms=0, soft_nms=0, wbf=0, geom_old_all_splits=0, geom_new_train_only=0)
        out.append(row)
        print(row, flush=True)
    dst = os.path.join(ROOT, "outputs", "benchmark", "real_tray_counts.json")
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Da luu:", dst)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        for pat in ["data_tom/tray_photos_jpg/*.jpg", "calibration/*.jpg", "data_tom/tom_mat_do_day/*.jpg", "Tom_Test/*.jpg"]:
            args += sorted(glob.glob(os.path.join(ROOT, pat)))
    main(args)
