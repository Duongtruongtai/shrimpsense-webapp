"""
Module 4 (mot phan): Do kich thuoc bat bien goc xoay cho tung ca the tom
giong, khong can train lai model.

Van de: khung bao truc ngang (axis-aligned bbox) phinh to 3-4 lan khi con
tom nam cheo goc ~45 do so voi khi nam ngang/doc, lam sai lech hoan toan
viec phan loai kich thuoc va tinh CV.

Giai phap (Cach 1 trong goi y cua giao vien - khong can train lai):
  1. Cat vung anh ben trong moi bbox YOLO da phat hien.
  2. Phan doan nhi phan bang Otsu thresholding (nen khay sang, tom sam mau
     -> phan tach tot bang nguong Otsu don gian, khong can model segmentation).
  3. Tim contour lon nhat, dung cv2.minAreaRect() de lay hinh chu nhat xoay
     nho nhat bao quanh con tom -> (length, width, angle) thuc, bat bien
     voi goc xoay trong anh.
  4. Dien tich bat bien = length x width (tu minAreaRect) thay vi w_bbox x
     h_bbox (truc ngang).

Chay: python scripts/rotation_invariant_sizing.py
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qstyle as qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "Tôm V11", "best.pt")


def axis_aligned_area(x1, y1, x2, y2):
    return (x2 - x1) * (y2 - y1)


def rotated_rect_measure(img, x1, y1, x2, y2, pad_ratio=0.15):
    """Tra ve (length, width, angle_deg, area_rotated, used_fallback) cho
    mot bbox, dung Otsu + minAreaRect. Neu khong tach duoc contour hop le,
    fallback ve chinh bbox truc ngang (used_fallback=True)."""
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
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # lam sach nhieu nho
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.03 * crop.shape[0] * crop.shape[1]:
        # contour qua nho/nhieu -> khong tin cay, fallback
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    (cx, cy), (rw, rh), angle = cv2.minAreaRect(largest)
    length, width = max(rw, rh), min(rw, rh)
    if length <= 0 or width <= 0:
        return bw, bh, 0.0, axis_aligned_area(x1, y1, x2, y2), True

    return length, width, angle, length * width, False


def demo_compare(image_path, out_path, conf=0.25):
    model = YOLO(MODEL_PATH)
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    results = model.predict(img, verbose=False, device="cpu", conf=conf)[0]

    img_axis = img.copy()
    img_rot = img.copy()

    records = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        axis_area = axis_aligned_area(x1, y1, x2, y2)
        length, width, angle, rot_area, fallback = rotated_rect_measure(img, x1, y1, x2, y2)

        inflation = axis_area / rot_area if rot_area > 0 else 1.0
        records.append(
            {
                "axis_area_px2": round(axis_area, 1),
                "rotated_area_px2": round(rot_area, 1),
                "inflation_ratio": round(inflation, 2),
                "angle_deg": round(angle, 1),
                "fallback_used": fallback,
            }
        )

        cv2.rectangle(img_axis, (int(x1), int(y1)), (int(x2), int(y2)), qs.hex_to_bgr(qs.CRIMSON), 2)

        if not fallback:
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            rect = ((cx, cy), (length, width), angle)
            box_pts = cv2.boxPoints(rect).astype(int)
            cv2.drawContours(img_rot, [box_pts], 0, qs.hex_to_bgr(qs.EMERALD), 2)
        else:
            cv2.rectangle(img_rot, (int(x1), int(y1)), (int(x2), int(y2)), qs.hex_to_bgr(qs.AMBER), 2)

    combo = np.hstack([img_axis, img_rot])
    combo = qs.put_text_vn(combo, "(a) Khung bao vuông góc AABB", (10, 15), qs.CRIMSON, font_size=20, bold=True)
    combo = qs.put_text_vn(
        combo, "(b) minAreaRect bất biến góc xoay", (w + 10, 15), qs.EMERALD, font_size=20, bold=True
    )
    cv2.imwrite(out_path, combo)

    inflations = [r["inflation_ratio"] for r in records if not r["fallback_used"]]
    fallback_count = sum(1 for r in records if r["fallback_used"])
    summary = {
        "image": os.path.basename(image_path),
        "num_detections": len(records),
        "fallback_count": fallback_count,
        "mean_inflation_ratio": round(float(np.mean(inflations)), 3) if inflations else None,
        "max_inflation_ratio": round(float(np.max(inflations)), 3) if inflations else None,
        "records": records,
    }
    return summary


def main():
    out_dir = os.path.join(ROOT, "outputs", "annotated")
    os.makedirs(out_dir, exist_ok=True)

    targets = [
        "patch_0_2_png.rf.180e4f74196dfedf3e9b2539055972cc",
        "patch_10_IMG20240109164333_jpg.rf.2f724f79e3e4326119d83a704f77a256",
    ]
    all_summaries = []
    for name in targets:
        img_path = os.path.join(ROOT, "Dataset", "test", "images", f"{name}.jpg")
        if not os.path.exists(img_path):
            continue
        out_path = os.path.join(out_dir, f"rotation_compare_{name[:20]}.jpg")
        summary = demo_compare(img_path, out_path)
        all_summaries.append(summary)
        print(
            f"{name}: {summary['num_detections']} detections, "
            f"mean_inflation={summary['mean_inflation_ratio']}, "
            f"max_inflation={summary['max_inflation_ratio']}, "
            f"fallback={summary['fallback_count']}"
        )

    out_json = os.path.join(ROOT, "outputs", "benchmark", "rotation_invariant_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)
    print("Da luu:", out_json)


if __name__ == "__main__":
    main()
