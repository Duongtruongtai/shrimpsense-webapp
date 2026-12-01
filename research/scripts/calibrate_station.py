"""
Hieu chinh pixel -> mm MOT LAN cho tram chup bien (Muc 3.7 bai bao).

Vi camera gan CO DINH tren tram chup (khoang cach/goc khong doi giua cac
lan chup, xem Muc 1.4), he so quy doi k (mm/pixel) CHI CAN tinh MOT LAN
khi lap dat/hieu chinh tram, khong can lai moi anh chup. Script nay:
  1. Doc 1 anh co the ArUco trong khung hinh (dat canh khay, cung mat
     phang voi tom).
  2. Chay detect_aruco_scale() (ham da kiem chung trong core_pipeline.py)
     de tinh k.
  3. Ghi k vao webapp/static/app-models/calibration.json - file nay duoc
     pipeline client-side (JS) doc va dung de hien thi ca mm lan pixel
     cho MOI anh chup sau do, khong can phat hien ArUco lai moi lan.

QUAN TRONG: chi can chay lai script nay neu di chuyen/thao lap lai
camera. Neu khong co the ArUco that, co the kiem tra toan bo quy trinh
bang anh ArUco tong hop qua --self-test (xem scripts/test_aruco_calibration.py).

Chay:
    python scripts/calibrate_station.py anh_co_aruco.jpg --marker-mm 20
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import detect_aruco_scale  # noqa: E402

CALIBRATION_OUT = os.path.join(ROOT, "webapp", "static", "app-models", "calibration.json")


def read_image_any_format(path):
    """cv2.imread khong doc duoc HEIC/HEIF (dinh dang mac dinh cua anh chup
    tren iPhone) - thu lai bang Pillow + pillow-heif, giong cach
    core_pipeline.analyze_image() da lam cho luong web."""
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        from PIL import Image

        pil_img = Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Duong dan anh chup co the ArUco trong khung hinh")
    parser.add_argument("--marker-mm", type=float, default=20.0, help="Kich thuoc canh the ArUco that (mm), mac dinh 20")
    args = parser.parse_args()

    img = read_image_any_format(args.image)
    if img is None:
        print(f"LOI: khong doc duoc anh '{args.image}'")
        sys.exit(1)

    k, marker_id = detect_aruco_scale(img, marker_length_mm=args.marker_mm)
    if k is None:
        print("KHONG tim thay the ArUco nao trong anh. Kiem tra lai:")
        print("  - The co nam gon trong khung hinh, khong bi che/mo khong?")
        print("  - The co dung bo tu dien DICT_4X4_50 khong (file calibration/aruco_marker_id0_20mm.png)?")
        sys.exit(1)

    print(f"Tim thay marker id={marker_id}")
    print(f"He so quy doi k = {k:.6f} mm/px")
    print(f"Vi du: mot ca the dai 350 px se duoc hien thi la {350 * k:.2f} mm")

    os.makedirs(os.path.dirname(CALIBRATION_OUT), exist_ok=True)
    payload = {
        "px_to_mm": k,
        "marker_id": marker_id,
        "marker_length_mm": args.marker_mm,
        "source_image": os.path.basename(args.image),
        "note": "He so nay ap dung cho MOI anh chup sau do tu CUNG mot tram chup (camera co dinh). "
        "Neu di chuyen/thao lap lai camera, chay lai script nay.",
    }
    with open(CALIBRATION_OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu: {CALIBRATION_OUT}")
    print("Tu gio, ung dung web se tu dong hien thi ca mm lan pixel cho moi anh chup.")


if __name__ == "__main__":
    main()
