# -*- coding: utf-8 -*-
"""Logic nhan dien + dem + phan loai kich thuoc tom giong.

Tai su dung dung logic da kiem chung trong scripts/size_classify_infer.py
cua du an nghien cuu goc - dam bao ket qua tren web app nhat quan voi so
lieu da bao cao trong Bao_cao_ShrimpSense.docx.
"""
import base64
import json
import os
import statistics
from functools import lru_cache

import cv2
import numpy as np
from ultralytics import YOLO

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")

MODEL_FILES = {
    "yolov8n": os.path.join(MODELS_DIR, "yolov8n_best.pt"),
    "yolo11n": os.path.join(MODELS_DIR, "yolo11n_best.pt"),
}

# BGR (opencv)
COLOR_SMALL = (255, 140, 0)
COLOR_MEDIUM = (0, 200, 0)
COLOR_LARGE = (0, 0, 255)


@lru_cache(maxsize=1)
def load_thresholds():
    path = os.path.join(MODELS_DIR, "size_thresholds.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def load_model(model_key: str) -> YOLO:
    if model_key not in MODEL_FILES:
        raise ValueError(f"Model khong hop le: {model_key}")
    return YOLO(MODEL_FILES[model_key])


def classify_size(norm_area, small_max, medium_max):
    if norm_area < small_max:
        return "nho", COLOR_SMALL
    if norm_area < medium_max:
        return "vua", COLOR_MEDIUM
    return "lon", COLOR_LARGE


def run_detection(image_bytes: bytes, model_key: str = "yolo11n", conf: float = 0.25):
    """Chay detect tren anh (bytes), tra ve anh da ve khung + thong ke.

    Tra ve dict:
      annotated_image_base64: anh JPEG da chu thich, dang base64 (khong tien to data URI)
      total_count: tong so tom giong dem duoc
      size_counts: {"nho": int, "vua": int, "lon": int}
      size_percent: {"nho": float, "vua": float, "lon": float}
      relative_sizes_px: list[float]  # canh tuong duong sqrt(area) tinh bang px, de ve histogram
      mean_relative_size_px, std_relative_size_px, cv_percent: thong ke mo ta
    """
    thresholds = load_thresholds()
    small_max = thresholds["tertile_small_max"]
    medium_max = thresholds["tertile_medium_max"]

    model = load_model(model_key)

    file_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Khong doc duoc anh. Vui long thu anh JPG/PNG khac.")

    h, w = img.shape[:2]
    results = model.predict(img, verbose=False, device="cpu", conf=conf)[0]

    counts = {"nho": 0, "vua": 0, "lon": 0}
    relative_sizes_px = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        norm_area = ((x2 - x1) * (y2 - y1)) / (w * h)
        label, color = classify_size(norm_area, small_max, medium_max)
        counts[label] += 1
        relative_sizes_px.append(((x2 - x1) * (y2 - y1)) ** 0.5)
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, max(1, round(min(w, h) / 400)))

    total = sum(counts.values())
    percent = {k: (round(v / total * 100, 1) if total else 0.0) for k, v in counts.items()}

    mean_size = round(statistics.mean(relative_sizes_px), 2) if relative_sizes_px else 0.0
    std_size = round(statistics.pstdev(relative_sizes_px), 2) if len(relative_sizes_px) > 1 else 0.0
    cv_percent = round((std_size / mean_size * 100), 1) if mean_size else 0.0

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    return {
        "annotated_image_base64": annotated_b64,
        "total_count": total,
        "size_counts": counts,
        "size_percent": percent,
        "relative_sizes_px": [round(v, 2) for v in relative_sizes_px],
        "mean_relative_size_px": mean_size,
        "std_relative_size_px": std_size,
        "cv_percent": cv_percent,
        "image_width": w,
        "image_height": h,
        "model_used": model_key,
    }
