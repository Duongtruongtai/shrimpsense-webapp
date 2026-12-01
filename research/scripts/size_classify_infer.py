"""
Chay detection (YOLOv8n hoac YOLOv11n) + phan loai kich thuoc (nho/vua/lon)
dua tren dien tich khung bao du doan, ve ket qua ra anh de dung lam hinh
minh hoa trong bao cao.

Chay: python scripts/size_classify_infer.py --model v11 --num-images 8
"""
import argparse
import glob
import json
import os
import random

import cv2
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATHS = {
    "v8": os.path.join(ROOT, "Tôm V8", "best.pt"),
    "v11": os.path.join(ROOT, "Tôm V11", "best.pt"),
}

# BGR (opencv)
COLOR_SMALL = (255, 140, 0)    # cam
COLOR_MEDIUM = (0, 200, 0)     # xanh la
COLOR_LARGE = (0, 0, 255)      # do


def load_thresholds():
    path = os.path.join(ROOT, "outputs", "benchmark", "size_thresholds.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def classify_size(norm_area, small_max, medium_max):
    if norm_area < small_max:
        return "nho", COLOR_SMALL
    if norm_area < medium_max:
        return "vua", COLOR_MEDIUM
    return "lon", COLOR_LARGE


def annotate_image(model, img_path, small_max, medium_max, out_path):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    results = model.predict(img_path, verbose=False, device="cpu")[0]

    counts = {"nho": 0, "vua": 0, "lon": 0}
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        norm_area = ((x2 - x1) * (y2 - y1)) / (w * h)
        label, color = classify_size(norm_area, small_max, medium_max)
        counts[label] += 1
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)

    total = sum(counts.values())
    legend = f"Tong: {total}  Nho(cam): {counts['nho']}  Vua(xanh): {counts['vua']}  Lon(do): {counts['lon']}"
    cv2.rectangle(img, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(img, legend, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, img)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["v8", "v11"], default="v11")
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    thresholds = load_thresholds()
    small_max = thresholds["tertile_small_max"]
    medium_max = thresholds["tertile_medium_max"]

    model = YOLO(MODEL_PATHS[args.model])

    all_images = sorted(glob.glob(os.path.join(ROOT, "Dataset", "test", "images", "*.jpg")))
    random.Random(args.seed).shuffle(all_images)
    test_images = all_images[: args.num_images]
    out_dir = os.path.join(ROOT, "outputs", "annotated")
    os.makedirs(out_dir, exist_ok=True)

    summary = []
    for img_path in test_images:
        name = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(out_dir, f"{name}_{args.model}_size.jpg")
        counts = annotate_image(model, img_path, small_max, medium_max, out_path)
        summary.append({"image": name, "model": args.model, **counts})
        print(f"{name}: {counts} -> {out_path}")

    summary_path = os.path.join(ROOT, "outputs", "benchmark", f"size_infer_summary_{args.model}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Da luu tom tat: {summary_path}")


if __name__ == "__main__":
    main()
