"""
Ablation study cho bai toan DEM, so sanh 3 cau hinh theo dung yeu cau cua
GVHD:
  Baseline:   YOLOv11n goc, resize ca anh ve 640x640, NMS cung (mac dinh
              cua Ultralytics).
  Cai tien 1: YOLOv11n + cat manh chong lap (Tiling) + NMS cung de gop bien.
  Cai tien 2: YOLOv11n + cat manh chong lap (Tiling) + Soft-NMS de gop
              bien (he thong de xuat).

Vi dataset hien tai chi co anh patch 640x640 (chua co anh goc do phan
giai cao), moi cau hinh duoc kiem chung tren cac "anh lon mo phong":
ghep 2x2 TU 4 ANH THAT KHAC NHAU (co nhan that) thanh 1 canvas 1280x1280,
GT = tong GT cua 4 anh nguon. Day la gioi han ro rang can neu trong bai
bao (xem outputs/benchmark/ablation_study.json, "note"); anh goc do
phan giai cao can nguoi dung tu chup bang dien thoai (xem
scripts/evaluate_real_photos.py).

Chay: python scripts/ablation_study.py
"""
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import (  # noqa: E402
    generate_tiles,
    load_model,
    soft_nms,
)


def ground_truth_count(label_path):
    if not os.path.exists(label_path):
        return 0
    count = 0
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            n = len(parts)
            if n == 5 or (n >= 7 and n % 2 == 1):
                count += 1
    return count


def hard_nms(boxes, scores, iou_thresh=0.5):
    """NMS cung chuan: loai bo hoan toan box co IoU > nguong voi box diem
    cao hon, khong giam diem nhu Soft-NMS."""
    if len(boxes) == 0:
        return []
    idxs = np.argsort(-scores)
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in idxs:
        if suppressed[i]:
            continue
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[idxs, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[idxs, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[idxs, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[idxs, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[idxs, 2] - boxes[idxs, 0]) * (boxes[idxs, 3] - boxes[idxs, 1])
        iou = inter / np.maximum(area_i + area_o - inter, 1e-9)
        suppressed[idxs[iou > iou_thresh]] = True
    return keep


def build_canvas(img_paths, label_paths):
    imgs = [cv2.imread(p) for p in img_paths]
    h, w = imgs[0].shape[:2]
    canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
    canvas[0:h, 0:w] = imgs[0]
    canvas[0:h, w : 2 * w] = imgs[1]
    canvas[h : 2 * h, 0:w] = imgs[2]
    canvas[h : 2 * h, w : 2 * w] = imgs[3]
    gt = sum(ground_truth_count(lp) for lp in label_paths)
    return canvas, gt


def run_baseline(model, canvas, conf=0.25):
    r = model.predict(canvas, verbose=False, device="cpu", conf=conf, imgsz=640, max_det=3000)[0]
    return len(r.boxes)


def run_tiling(model, canvas, conf, merge_fn, **merge_kwargs):
    h, w = canvas.shape[:2]
    tiles = generate_tiles(h, w, window=640, overlap=0.2)
    all_boxes, all_scores = [], []
    for (x0, y0, x1, y1) in tiles:
        patch = canvas[y0:y1, x0:x1]
        r = model.predict(patch, verbose=False, device="cpu", conf=conf, max_det=3000)[0]
        for b in r.boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            all_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            all_scores.append(float(b.conf[0]))
    if not all_boxes:
        return 0
    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    keep = merge_fn(all_boxes, all_scores, **merge_kwargs)
    return len(keep)


def main(n_canvases=10, seed=42):
    model = load_model("yolo11n")
    img_dir = os.path.join(ROOT, "Dataset", "test", "images")
    label_dir = os.path.join(ROOT, "Dataset", "test", "labels")

    all_imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    # chi giu anh co GT > 0 de tranh canvas toan nen trong
    valid_imgs = []
    for p in all_imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        lp = os.path.join(label_dir, f"{name}.txt")
        if ground_truth_count(lp) > 0:
            valid_imgs.append((p, lp))

    rng = random.Random(seed)
    rng.shuffle(valid_imgs)

    results = []
    for i in range(n_canvases):
        group = valid_imgs[i * 4 : i * 4 + 4]
        if len(group) < 4:
            break
        img_paths = [g[0] for g in group]
        label_paths = [g[1] for g in group]
        canvas, gt = build_canvas(img_paths, label_paths)

        pred_baseline = run_baseline(model, canvas)
        pred_tiling_hard = run_tiling(model, canvas, conf=0.25, merge_fn=hard_nms, iou_thresh=0.5)
        pred_tiling_soft = run_tiling(model, canvas, conf=0.25, merge_fn=soft_nms, sigma=0.5, score_thresh=0.25)

        results.append(
            {
                "canvas_id": i,
                "gt": gt,
                "baseline": pred_baseline,
                "tiling_hard_nms": pred_tiling_hard,
                "tiling_soft_nms": pred_tiling_soft,
            }
        )
        print(
            f"canvas {i}: GT={gt}  Baseline={pred_baseline}  "
            f"Tiling+HardNMS={pred_tiling_hard}  Tiling+SoftNMS={pred_tiling_soft}"
        )

    def metrics_for(key):
        gts = np.array([r["gt"] for r in results], dtype=float)
        preds = np.array([r[key] for r in results], dtype=float)
        errors = preds - gts
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mape = float(np.mean(np.abs(errors) / gts) * 100)
        return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "MAPE_percent": round(mape, 3)}

    summary = {
        "num_canvases": len(results),
        "canvas_size": "1280x1280 (ghep 2x2 tu 4 anh that khac nhau, GT = tong GT 4 anh nguon)",
        "Baseline (resize 640, NMS cung)": metrics_for("baseline"),
        "Cai tien 1 (Tiling + NMS cung)": metrics_for("tiling_hard_nms"),
        "Cai tien 2 - He thong de xuat (Tiling + Soft-NMS)": metrics_for("tiling_soft_nms"),
        "per_canvas": results,
        "note": (
            "Anh lon la ghep 2x2 tu anh that co nhan (chua phai anh goc do phan giai "
            "cao chup truc tiep tu dien thoai) - xem gioi han trong bao cao."
        ),
    }

    print("\n=== TONG KET ABLATION STUDY ===")
    for k in ["Baseline (resize 640, NMS cung)", "Cai tien 1 (Tiling + NMS cung)", "Cai tien 2 - He thong de xuat (Tiling + Soft-NMS)"]:
        print(k, "->", summary[k])

    out_path = os.path.join(ROOT, "outputs", "benchmark", "ablation_study.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Da luu:", out_path)


if __name__ == "__main__":
    main()
