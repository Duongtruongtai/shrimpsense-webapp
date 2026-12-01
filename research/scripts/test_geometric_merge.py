"""
Kiem chung don vi cho geometric_adjacency_merge() (ban nang cap, co gioi
han pham vi duong bien va rang buoc hinh thai hoc) trong
webapp/app/core_pipeline.py.

Chay: python scripts/test_geometric_merge.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import (  # noqa: E402
    DEFAULT_MAX_MERGED_AREA_PX2,
    DEFAULT_MAX_MERGED_ASPECT_RATIO,
    geometric_adjacency_merge,
)


def main():
    print(f"DEFAULT_MAX_MERGED_AREA_PX2 = {DEFAULT_MAX_MERGED_AREA_PX2:.1f}")
    print(f"DEFAULT_MAX_MERGED_ASPECT_RATIO = {DEFAULT_MAX_MERGED_ASPECT_RATIO:.3f}\n")

    # Case 1: hai manh THUC SU cua CUNG mot ca the bi chia doi (gap ngang
    # nho, cung do cao, kich thuoc hop sau khi gop nam trong nguong sinh
    # hoc) -> phai gop thanh 1, ke ca khi KHONG truyen tiles (tuong thich nguoc)
    boxes1 = np.array([[100, 200, 125, 220], [126, 201, 150, 219]], dtype=float)
    scores1 = np.array([0.8, 0.75])
    mb1, ms1 = geometric_adjacency_merge(boxes1, scores1)
    assert len(mb1) == 1, f"Case 1 phai gop thanh 1 box, duoc {len(mb1)}"
    assert mb1[0].tolist() == [100, 200, 150, 220], mb1[0]
    print("[OK] Case 1 (manh hop le, khong truyen tiles): gop dung thanh 1 box.")

    # Case 2: hai ca the that su rieng biet, cach xa nhau -> khong duoc gop
    boxes2 = np.array([[100, 200, 150, 220], [400, 500, 450, 520]], dtype=float)
    scores2 = np.array([0.8, 0.75])
    mb2, ms2 = geometric_adjacency_merge(boxes2, scores2)
    assert len(mb2) == 2, f"Case 2 phai giu nguyen 2 box, duoc {len(mb2)}"
    print("[OK] Case 2 (hai ca the cach xa nhau): giu nguyen 2 box, khong gop nham.")

    # Case 3: hai box ke nhau ngang nhung khac hang (khong collinear) -> khong gop
    boxes3 = np.array([[100, 200, 150, 220], [152, 400, 200, 420]], dtype=float)
    scores3 = np.array([0.8, 0.75])
    mb3, ms3 = geometric_adjacency_merge(boxes3, scores3)
    assert len(mb3) == 2, f"Case 3 phai giu nguyen 2 box, duoc {len(mb3)}"
    print("[OK] Case 3 (ke nhau nhung khac hang): giu nguyen 2 box, khong gop nham.")

    # Case 4: hai box trung lap manh (IoU cao, truong hop NMS thong thuong) -> Hard-NMS buoc 1 da gop
    boxes4 = np.array([[100, 200, 150, 220], [102, 201, 152, 221]], dtype=float)
    scores4 = np.array([0.9, 0.6])
    mb4, ms4 = geometric_adjacency_merge(boxes4, scores4)
    assert len(mb4) == 1, f"Case 4 phai gop thanh 1 box qua Hard-NMS, duoc {len(mb4)}"
    print("[OK] Case 4 (trung lap IoU cao): da duoc Hard-NMS buoc 1 xu ly dung.")

    # Case 5 (MOI - rang buoc hinh thai hoc): hai ca the THAT SU rieng biet
    # nhung tinh co lien ke hinh hoc (khe ho nho, chong lap truc vuong goc
    # cao) - neu gop lai se tao khung bao qua to/dai so voi 1 ca the don
    # le thuc te (vuot nguong p99.5) -> PHAI tu choi gop, giu nguyen 2 box
    boxes5 = np.array([[100, 200, 140, 215], [142, 201, 182, 214]], dtype=float)
    scores5 = np.array([0.8, 0.75])
    union_w = 182 - 100
    union_h = 215 - 200
    assert union_w * union_h > DEFAULT_MAX_MERGED_AREA_PX2 or max(union_w, union_h) / min(union_w, union_h) > DEFAULT_MAX_MERGED_ASPECT_RATIO, (
        "test case 5 khong con vuot nguong sinh hoc - can dieu chinh lai so lieu test"
    )
    mb5, ms5 = geometric_adjacency_merge(boxes5, scores5)
    assert len(mb5) == 2, f"Case 5 phai TU CHOI gop do vi pham rang buoc hinh thai hoc, duoc {len(mb5)} box"
    print("[OK] Case 5 (lien ke hinh hoc nhung vi pham kich thuoc sinh hoc): tu choi gop dung.")

    # Case 6 (MOI - gioi han pham vi duong bien): hai manh hop le ve hinh
    # dang (nhu Case 1) nhung nam SAU trong long mot tile, CACH XA moi
    # duong bien cat (seam) thuc su -> khi co truyen `tiles`, PHAI tu choi
    # gop (vi day nhieu kha nang la 2 ca the rieng biet ngau nhien dung
    # gan nhau trong long anh, khong phai do bi cat mang chia doi)
    tiles_far = [(0, 0, 640, 640), (400, 0, 1040, 640)]  # seam that su o x=640 hoac x=400 (bien trong)
    canvas_shape = (640, 1040)
    boxes6 = np.array([[100, 200, 125, 220], [126, 201, 150, 219]], dtype=float)
    scores6 = np.array([0.8, 0.75])
    mb6, ms6 = geometric_adjacency_merge(boxes6, scores6, tiles=tiles_far, canvas_shape=canvas_shape, seam_margin=30.0)
    assert len(mb6) == 2, f"Case 6 phai TU CHOI gop do qua xa moi seam, duoc {len(mb6)} box"
    print("[OK] Case 6 (hinh dang hop le nhung xa moi duong bien cat): tu choi gop dung (seam-restricted).")

    # Case 7 (MOI - gioi han pham vi duong bien, truong hop duong): cung
    # cap box nhu Case 1/6, nhung lan nay khe ho NAM GAN mot duong bien
    # cat thuc su (seam o x=125, trung voi vi tri khe ho) -> PHAI gop
    tiles_near = [(0, 0, 125, 640), (125, 0, 250, 640)]  # seam noi bo chinh xac tai x=125
    canvas_shape2 = (640, 250)
    boxes7 = np.array([[100, 200, 125, 220], [126, 201, 150, 219]], dtype=float)
    scores7 = np.array([0.8, 0.75])
    mb7, ms7 = geometric_adjacency_merge(boxes7, scores7, tiles=tiles_near, canvas_shape=canvas_shape2, seam_margin=30.0)
    assert len(mb7) == 1, f"Case 7 phai gop thanh 1 box do gan seam that su, duoc {len(mb7)} box"
    print("[OK] Case 7 (hinh dang hop le VA gan duong bien cat that su): gop dung (seam-restricted).")

    print("\nTat ca kiem chung don vi PASSED.")


if __name__ == "__main__":
    main()
