"""
Kiem chung don vi (sanity check) cho detect_aruco_scale() / calibrate_px_to_mm()
trong webapp/app/core_pipeline.py, dung anh ArUco TONG HOP (khong phai anh
chup thuc te - xem han che Muc 5.4 va huong phat trien Muc 6.2 bai bao: chua
co anh that nao trong bo du lieu Roboflow chua vat chuan trong khung hinh).

Muc dich: chung minh code hieu chinh pixel->mm chay dung ve mat ky thuat,
khong phai chung minh do chinh xac tren dieu kien chup thuc te.

Chay: python scripts/test_aruco_calibration.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import detect_aruco_scale, px_to_mm  # noqa: E402


def main():
    marker_px = 200
    marker_mm = 20.0  # vat chuan gia dinh: the ArUco 20x20 mm
    expected_k = marker_mm / marker_px

    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker_img = cv2.aruco.generateImageMarker(dictionary, 0, marker_px)
    canvas = np.full((400, 400), 255, dtype=np.uint8)
    canvas[100 : 100 + marker_px, 100 : 100 + marker_px] = marker_img
    canvas_bgr = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    k, marker_id = detect_aruco_scale(canvas_bgr, marker_length_mm=marker_mm)
    assert marker_id == 0, f"Khong nhan dien dung marker_id: {marker_id}"
    rel_err = abs(k - expected_k) / expected_k
    assert rel_err < 0.02, f"He so k sai lech qua lon: k={k}, expected={expected_k}"
    print(f"[OK] Marker id={marker_id}, k={k:.5f} mm/px (ky vong ~{expected_k:.5f}, sai lech {rel_err*100:.2f}%)")

    sample_length_px = 350.0  # vi du mot ca the tom dai 350px trong cung anh
    length_mm = px_to_mm(sample_length_px, k)
    print(f"[OK] Quy doi vi du: {sample_length_px} px -> {length_mm:.2f} mm")

    blank = np.full((300, 300, 3), 255, dtype=np.uint8)
    k_none, id_none = detect_aruco_scale(blank, marker_length_mm=marker_mm)
    assert k_none is None and id_none is None, "Phai tra ve (None, None) khi khong co marker"
    print("[OK] Anh khong co marker -> tra ve (None, None) dung nhu ky vong")

    print("\nTat ca kiem chung don vi PASSED.")


if __name__ == "__main__":
    main()
