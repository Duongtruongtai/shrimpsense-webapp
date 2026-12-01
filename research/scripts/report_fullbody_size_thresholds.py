"""
CHI PHUC VU BAI BAO - khong duoc app dung toi (khac file voi
outputs/benchmark/size_thresholds.json ma webapp/app/core_pipeline.py
dang doc).

Tinh lai nguong phan loai kich thuoc (nho/vua/lon) tu dien tich nhan
TOAN THAN trong datatom_gan_nhan_toan_than/*/labels. Vi tat ca nhan
trong bo du lieu nay da duoc chuan hoa ve dung 1 dinh dang bbox (class
cx cy w h, dien tich = w*h), nen khong can xu ly lan dinh dang polygon
nhu scripts/compute_size_thresholds.py (ban goc cho Dataset/ con lan
97% nhan dau-only).

Chay: python scripts/report_fullbody_size_thresholds.py
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, "datatom_gan_nhan_toan_than")
OUT_PATH = os.path.join(ROOT, "outputs", "benchmark", "size_thresholds_fullbody_report.json")


def main():
    areas = []
    for split in ["train", "valid", "test"]:
        label_dir = os.path.join(DATASET_DIR, split, "labels")
        for f in glob.glob(os.path.join(label_dir, "*.txt")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    w, h = float(parts[3]), float(parts[4])
                    areas.append(w * h)

    areas = np.array(areas)
    p33, p66 = np.percentile(areas, [33.33, 66.67])
    percentiles = {
        str(p): float(v)
        for p, v in zip([10, 25, 50, 75, 90], np.percentile(areas, [10, 25, 50, 75, 90]))
    }

    result = {
        "source_dataset": "datatom_gan_nhan_toan_than (toan than, dau->duoi)",
        "num_instances": int(len(areas)),
        "area_normalized_mean": float(areas.mean()),
        "area_normalized_std": float(areas.std()),
        "tertile_small_max": float(p33),
        "tertile_medium_max": float(p66),
        "percentiles": percentiles,
        "note": "area la dien tich chuan hoa (ti le tren tong dien tich anh). CHI DUNG CHO BAO CAO, khong dung cho app.",
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"So instance (toan than): {result['num_instances']}")
    print(f"Nguong nho/vua: {p33:.6f}")
    print(f"Nguong vua/lon: {p66:.6f}")
    print(f"Da luu (CHI CHO BAO CAO): {OUT_PATH}")


if __name__ == "__main__":
    main()
