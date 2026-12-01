"""
Tinh nguong phan loai kich thuoc tom giong (nho/vua/lon) tu dien tich
nhan co san trong Dataset/*/labels, khong can gan nhan moi.

QUAN TRONG - sua loi nghiem trong: ban truoc cua script nay chi xu ly
nhan dang da giac (>=11 token/dong) va BO QUA nhan dang bbox thuong (5
token: class cx cy w h), vo tinh loai bo 97,3% so luong nhan (164.128 /
168.708 dong). Ket qua la nguong kich thuoc truoc day chi tinh tren
4.580 nhan da giac - mot mau con rat nho va co the thien lech, khong
dai dien cho toan bo dataset. Ban nay xu ly DUNG ca hai dinh dang:
  - 5 token (class cx cy w h): bbox thuong, dien tich = w * h.
  - >=11 token le (class x1 y1 x2 y2 ... da giac dong): dung cong thuc
    Shoelace de tinh dien tich da giac that.

Ket qua duoc luu vao outputs/benchmark/size_thresholds.json de cac
script khac (vd. size_classify_infer.py, webapp/app/core_pipeline.py)
dung lai.

Chay: python scripts/compute_size_thresholds.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def polygon_area(coords):
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2.0


def parse_line_area(parts):
    """Tra ve dien tich chuan hoa cua 1 dong nhan, ho tro ca bbox (5
    token) va polygon (>=11 token le), hoac None neu dinh dang la (vi du
    dong rong/loi)."""
    n = len(parts)
    if n == 5:
        # class cx cy w h
        w, h = float(parts[3]), float(parts[4])
        return w * h
    if n >= 7 and n % 2 == 1:
        # class x1 y1 x2 y2 ... (da giac dong, so toa do chan)
        coords = list(map(float, parts[1:]))
        return polygon_area(coords)
    return None


def main():
    areas = []
    format_counts = {"bbox_5tok": 0, "polygon": 0, "skipped": 0}
    for split in ["train", "valid", "test"]:
        label_dir = os.path.join(ROOT, "Dataset", split, "labels")
        for f in glob.glob(os.path.join(label_dir, "*.txt")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    area = parse_line_area(parts)
                    if area is None:
                        format_counts["skipped"] += 1
                        continue
                    format_counts["bbox_5tok" if len(parts) == 5 else "polygon"] += 1
                    areas.append(area)

    print(f"Phan bo dinh dang nhan: {format_counts}")

    areas = np.array(areas)
    p33, p66 = np.percentile(areas, [33.33, 66.67])
    percentiles = {
        str(p): float(v)
        for p, v in zip([10, 25, 50, 75, 90], np.percentile(areas, [10, 25, 50, 75, 90]))
    }

    result = {
        "num_instances": int(len(areas)),
        "area_normalized_mean": float(areas.mean()),
        "area_normalized_std": float(areas.std()),
        "tertile_small_max": float(p33),
        "tertile_medium_max": float(p66),
        "percentiles": percentiles,
        "note": "area la dien tich chuan hoa (ti le tren tong dien tich anh patch 640x640)",
    }

    out_dir = os.path.join(ROOT, "outputs", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "size_thresholds.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"So instance: {result['num_instances']}")
    print(f"Nguong nho/vua: {p33:.6f}")
    print(f"Nguong vua/lon: {p66:.6f}")
    print(f"Da luu: {out_path}")


if __name__ == "__main__":
    main()
