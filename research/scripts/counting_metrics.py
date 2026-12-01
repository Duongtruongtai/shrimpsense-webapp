"""
Tinh cac chi so danh gia BAI TOAN DEM (khac voi mAP - von la chi so cua
bai toan phat hien doi tuong): MAE, RMSE, MAPE va "Do chinh xac dem"
(100% - MAPE), so sanh so luong du doan vs so luong nhan that tren toan
bo tap test (197 anh).

Chay: python scripts/counting_metrics.py
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import load_model, run_tiled_detection  # noqa: E402
import cv2  # noqa: E402


def ground_truth_count(label_path):
    """Dem so dong nhan hop le, ho tro CA bbox thuong (5 token: class cx
    cy w h) LAN polygon (>=11 token le: class x1 y1 x2 y2 ...). Phien
    ban truoc chi dem dong polygon va bo sot ~97% nhan dang bbox - da
    sua (xem compute_size_thresholds.py de biet chi tiet loi nay)."""
    if not os.path.exists(label_path):
        return None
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


def main():
    model = load_model("yolo11n")
    img_dir = os.path.join(ROOT, "Dataset", "test", "images")
    label_dir = os.path.join(ROOT, "Dataset", "test", "labels")

    pairs = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(label_dir, f"{name}.txt")
        gt = ground_truth_count(label_path)
        if gt is None or gt == 0:
            continue
        img = cv2.imread(img_path)
        boxes, scores, num_raw, tiles, strategy = run_tiled_detection(model, img, conf=0.25)
        pred = len(boxes)
        pairs.append({"image": name, "gt": gt, "pred": pred, "error": pred - gt})

    gts = np.array([p["gt"] for p in pairs], dtype=float)
    preds = np.array([p["pred"] for p in pairs], dtype=float)
    errors = preds - gts
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(abs_errors / gts) * 100)
    accuracy = 100 - mape

    # sai so > 5% tren bao nhieu % so anh (de doi chieu voi "cam ket sai so <5%")
    pct_error_per_image = abs_errors / gts * 100
    within_5pct = float(np.mean(pct_error_per_image <= 5) * 100)

    result = {
        "num_images": len(pairs),
        "total_gt": int(gts.sum()),
        "total_pred": int(preds.sum()),
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE_percent": round(mape, 3),
        "counting_accuracy_percent": round(accuracy, 3),
        "images_within_5pct_error": round(within_5pct, 2),
        "per_image": pairs,
    }

    print(f"So anh: {result['num_images']}")
    print(f"Tong GT: {result['total_gt']}, Tong du doan: {result['total_pred']}")
    print(f"MAE: {result['MAE']}")
    print(f"RMSE: {result['RMSE']}")
    print(f"MAPE: {result['MAPE_percent']}%")
    print(f"Do chinh xac dem (100-MAPE): {result['counting_accuracy_percent']}%")
    print(f"% anh co sai so <=5%: {result['images_within_5pct_error']}%")

    out_path = os.path.join(ROOT, "outputs", "benchmark", "counting_metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Da luu:", out_path)


if __name__ == "__main__":
    main()
