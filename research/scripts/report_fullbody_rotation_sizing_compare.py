"""
CHI PHUC VU BAO CAO - so sanh Module 4 (do kich thuoc bat bien goc xoay)
GIUA model detector cu (chi phat hien box dau-only, Tom V11/best.pt) VA
model moi (huan luyen tren datatom_gan_nhan_toan_than, phat hien box
toan than, outputs/models_report_only/fullbody_v1/weights/best.pt).

Khong dung toi/khong ghi de bat ky file nao app dang doc (Tom V11/best.pt,
webapp/app/models/*, outputs/benchmark/size_thresholds.json). Tat ca ket
qua ghi ra file moi, ten rieng.

Logic do: voi moi box YOLO phat hien, cat vung anh trong box +/- 15% le,
Otsu threshold + tim contour lon nhat + cv2.minAreaRect -> (length,
width, angle) that cua con tom trong vung crop do (giong het
rotation_invariant_sizing.py). Neu box dau vao chi la box dau-only, vung
crop +/-15% khong du bao trum phan duoi -> do sai (ngan hon thuc te).

Chay: python scripts/report_fullbody_rotation_sizing_compare.py
"""
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qstyle as qs
from rotation_invariant_sizing import axis_aligned_area


def rotated_rect_measure_v2(img, x1, y1, x2, y2, pad_ratio=0.15):
    """Ban cai tien cua rotated_rect_measure: thay Otsu toan cuc (de bo sot
    duoi tom qua mo/tuong phan thap) bang tach nen cuc bo (local background
    subtraction, giong ky thuat dung o buoc gan nhan toan than) + noi lien
    (morphological close) truoc khi do minAreaRect. CHI DUNG CHO BAO CAO,
    khong thay the ham goc trong rotation_invariant_sizing.py."""
    h_img, w_img = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = bw * pad_ratio, bh * pad_ratio
    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(w_img, int(x2 + pad_x))
    cy2 = min(h_img, int(y2 + pad_y))
    crop = img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    ch, cw = gray.shape
    k = max(9, (min(ch, cw) // 3) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    darkness = cv2.subtract(bg, gray)

    if darkness.max() < 4:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True
    thresh_val, _ = cv2.threshold(darkness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(thresh_val * 0.5, 4)
    mask = (darkness >= thresh_val).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.015 * crop.shape[0] * crop.shape[1]:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(largest)
    length, width = max(rw, rh), min(rw, rh)
    if length <= 0 or width <= 0:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    return length, width, angle, length * width, False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_MODEL_PATH = os.path.join(ROOT, "Tôm V11", "best.pt")
NEW_MODEL_PATH = os.path.join(ROOT, "outputs", "models_report_only", "fullbody_v1", "weights", "best.pt")

OUT_ANNOT = os.path.join(ROOT, "outputs", "annotated")
OUT_BENCH = os.path.join(ROOT, "outputs", "benchmark")


def run_model_demo(model, img, label, box_color):
    """Chay 1 model tren anh, tra ve (anh_overlay, danh_sach_records)."""
    results = model.predict(img, verbose=False, device="cpu", conf=0.25)[0]
    overlay = img.copy()
    records = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        axis_area = axis_aligned_area(x1, y1, x2, y2)
        length, width, angle, rot_area, fallback = rotated_rect_measure_v2(img, x1, y1, x2, y2)
        records.append(
            {
                "axis_w_px": round(x2 - x1, 1),
                "axis_h_px": round(y2 - y1, 1),
                "rotated_length_px": round(length, 1),
                "rotated_width_px": round(width, 1),
                "fallback_used": fallback,
            }
        )
        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), qs.hex_to_bgr(box_color), 1)
        if not fallback:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            rect = ((cx, cy), (length, width), angle)
            pts = cv2.boxPoints(rect).astype(int)
            cv2.drawContours(overlay, [pts], 0, qs.hex_to_bgr(qs.EMERALD), 1)

    overlay = qs.put_text_vn(overlay, label, (10, 15), box_color, font_size=20, bold=True)
    return overlay, records


def compare_one_image(old_model, new_model, img_path, out_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    old_overlay, old_records = run_model_demo(old_model, img, "(a) Model cu - box dau-only", qs.CRIMSON)
    new_overlay, new_records = run_model_demo(new_model, img, "(b) Model moi - box toan than", qs.EMERALD)

    combo = np.hstack([old_overlay, new_overlay])
    cv2.imwrite(out_path, combo)

    def summarize(records):
        lengths = [r["rotated_length_px"] for r in records if not r["fallback_used"]]
        box_lengths = [max(r["axis_w_px"], r["axis_h_px"]) for r in records]
        return {
            "num_detections": len(records),
            "fallback_count": sum(1 for r in records if r["fallback_used"]),
            "mean_box_length_px": round(float(np.mean(box_lengths)), 1) if box_lengths else None,
            "median_box_length_px": round(float(np.median(box_lengths)), 1) if box_lengths else None,
            "mean_rotated_length_px": round(float(np.mean(lengths)), 1) if lengths else None,
            "median_rotated_length_px": round(float(np.median(lengths)), 1) if lengths else None,
        }

    return {
        "image": os.path.basename(img_path),
        "old_model_headonly": summarize(old_records),
        "new_model_fullbody": summarize(new_records),
    }


def main():
    os.makedirs(OUT_ANNOT, exist_ok=True)
    os.makedirs(OUT_BENCH, exist_ok=True)

    old_model = YOLO(OLD_MODEL_PATH)
    new_model = YOLO(NEW_MODEL_PATH)

    targets = [
        os.path.join(ROOT, "Dataset", "test", "images", "patch_0_2_png.rf.180e4f74196dfedf3e9b2539055972cc.jpg"),
        os.path.join(
            ROOT, "Dataset", "test", "images", "patch_10_IMG20240109164333_jpg.rf.2f724f79e3e4326119d83a704f77a256.jpg"
        ),
    ]

    all_summaries = []
    for img_path in targets:
        if not os.path.exists(img_path):
            print("Bo qua (khong tim thay):", img_path)
            continue
        name = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(OUT_ANNOT, f"rotation_compare_fullbody_{name[:20]}.jpg")
        summary = compare_one_image(old_model, new_model, img_path, out_path)
        if summary:
            all_summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_json = os.path.join(OUT_BENCH, "rotation_invariant_fullbody_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print("Da luu:", out_json)


if __name__ == "__main__":
    main()
