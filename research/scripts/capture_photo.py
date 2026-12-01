"""
Cong cu chup anh truc tiep tu webcam cua tram chup bien, dung cho:
  - Anh hieu chinh ArUco (1 anh co the trong khung)
  - Cac anh validate mm / dem tom giong thuc te (nhieu anh)

Cach dung:
  python scripts/capture_photo.py --out calibration/calib.jpg
  python scripts/capture_photo.py --out validation/tom_01.jpg
  python scripts/capture_photo.py --out validation/tom_ --sequence 20

Phim tat trong cua so xem truoc:
  SPACE = chup va luu anh
  ESC   = thoat (khong chup nua)
Neu dung --sequence N, chuong trinh tu dong danh so tom_01.jpg, tom_02.jpg, ...
va tiep tuc cho ban chup lien tuc cho den khi du N anh hoac bam ESC som.
"""
import argparse
import os
import time
import cv2


def open_camera(index):
    """Thu nhieu backend + ep dinh dang MJPG, doc thu vai khung (co do tre
    "lam nong") truoc khi chap nhan that bai. Nhieu webcam USB UVC gui du
    lieu nen MJPG mac dinh; neu khong ep fourcc, mot so driver Windows
    (MSMF/DSHOW) khong tu thuong luong duoc va grabFrame loi im lang."""
    backends = [
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("ANY", cv2.CAP_ANY),
    ]
    for name, backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        time.sleep(0.5)  # thoi gian "lam nong" camera sau khi mo
        for _ in range(10):
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"Da mo webcam thanh cong voi backend {name}.")
                return cap
            time.sleep(0.1)
        cap.release()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Duong dan file anh (--sequence) hoac tien to ten file (--sequence)")
    parser.add_argument("--camera", type=int, default=0, help="Chi so webcam (mac dinh 0, doi sang 1/2 neu may co nhieu camera)")
    parser.add_argument("--sequence", type=int, default=1, help="So luong anh can chup lien tuc (mac dinh 1)")
    args = parser.parse_args()

    cap = open_camera(args.camera)
    if cap is None:
        print(
            f"LOI: khong doc duoc khung hinh tu webcam so {args.camera} voi bat ky backend nao "
            "(DSHOW/MSMF/ANY). Thu --camera 1, hoac kiem tra webcam co hoat dong trong app "
            "Camera co san cua Windows khong truoc khi chay lai script nay."
        )
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    saved = 0
    target = args.sequence
    single_file = target == 1 and not args.out.endswith(("_", "/", "\\"))

    print("Cua so xem truoc da mo. SPACE = chup, ESC = thoat.")
    while saved < target:
        ok, frame = cap.read()
        if not ok:
            print("LOI: khong doc duoc khung hinh tu webcam.")
            break

        label = f"Da chup: {saved}/{target}  (SPACE=chup, ESC=thoat)"
        display = frame.copy()
        cv2.putText(display, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("ShrimpSense - Xem truoc webcam", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("Da thoat theo yeu cau.")
            break
        if key == 32:  # SPACE
            if single_file:
                path = args.out
            else:
                path = f"{args.out}{saved + 1:02d}.jpg"
            cv2.imwrite(path, frame)
            saved += 1
            print(f"Da luu: {path}  ({saved}/{target})")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Hoan tat. Tong so anh da chup: {saved}")


if __name__ == "__main__":
    main()
