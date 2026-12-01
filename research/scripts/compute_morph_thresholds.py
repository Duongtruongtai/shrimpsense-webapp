"""
Tinh nguong rang buoc hinh thai hoc (morphological constraint) cho
Geometric-Adjacency: P99.5 cua dien tich chuan hoa (A) va ty le khung (AR)
cua nhan that - CHI TREN TAP TRAIN (khong dung nhan valid/test).

Dinh nghia (khop voi _passes_morphological_constraint trong core_pipeline.py):
  - Nhan bbox 5 token (class cx cy w h, chuan hoa 0-1): A = w*h, AR = max(w,h)/min(w,h)
  - Nhan da giac (class x1 y1 x2 y2 ...): A = dien tich da giac (Shoelace),
    AR tinh tren khung bao cua da giac.
  A la dien tich chuan hoa theo patch 640x640 (A * 640^2 = px^2).

Ket qua (Dataset Roboflow mlpro 2025):
  train      : 147.567 nhan -> P99.5(A) = 0.007334, P99.5(AR) = 3.238   <- dung trong code
  train+valid+test: 168.708 nhan -> P99.5(A) = 0.007402, P99.5(AR) = 3.247 (ban cu, co ro ri nhan test)

Chay: python scripts/compute_morph_thresholds.py
Luu: outputs/benchmark/morph_thresholds.json
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def shoelace(xs, ys):
    return abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0


def load(splits):
    areas, ars = [], []
    for split in splits:
        for f in glob.glob(os.path.join(ROOT, "Dataset", split, "labels", "*.txt")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    p = line.split()
                    if len(p) == 5:
                        w, h = float(p[3]), float(p[4])
                        a = w * h
                    elif len(p) >= 7 and len(p) % 2 == 1:
                        c = np.array(list(map(float, p[1:])))
                        xs, ys = c[0::2], c[1::2]
                        w, h = xs.max() - xs.min(), ys.max() - ys.min()
                        a = shoelace(xs, ys)
                    else:
                        continue
                    if w <= 0 or h <= 0:
                        continue
                    areas.append(a)
                    ars.append(max(w, h) / min(w, h))
    return np.array(areas), np.array(ars)


def main():
    out = {}
    for name, splits in [("train", ["train"]), ("train_valid_test", ["train", "valid", "test"])]:
        a, r = load(splits)
        pa, pr = float(np.percentile(a, 99.5)), float(np.percentile(r, 99.5))
        out[name] = {
            "num_labels": int(len(a)),
            "P99.5_area_norm": round(pa, 6),
            "P99.5_area_px2_on_640": round(pa * 640 * 640, 1),
            "P99.5_aspect_ratio": round(pr, 3),
        }
        print(name, out[name])
    out["used_in_code"] = "train"
    path = os.path.join(ROOT, "outputs", "benchmark", "morph_thresholds.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Da luu:", path)


if __name__ == "__main__":
    main()
