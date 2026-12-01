"""
Mo rong nhan "chi gan o dau" trong Dataset/ thanh nhan toan than (dau->duoi),
roi gop voi data_tung_con_gan_nhan/ thanh mot bo du lieu hoan chinh tai
datatom_gan_nhan_toan_than/.

Cach hoat dong:
  1. Dataset/ hien co 2 kieu nhan: bbox nho chi quanh dau (~97% so luong) va
     mot so it polygon da bao tron toan than (dung lam du lieu day "giao vien").
  2. Mot model YOLO nho ("teacher") duoc huan luyen tu cac polygon toan than
     do (xem train_fullbody_teacher.py) de hoc du hinh dang toan than tom.
  3. Script nay chay model teacher tren tung anh cua Dataset, ghep moi box
     dau hien co voi du doan toan than gan nhat (box du doan phai chua diem
     tam cua box dau), va thay box dau bang box toan than neu hop le.
     Nhan nao khong ghep duoc se duoc GIU NGUYEN (khong doan bua).
  4. Anh + nhan cua data_tung_con_gan_nhan/ (da la toan than san) duoc copy
     thang vao bo du lieu gop, chia theo ti le train/valid/test tuong tu.
  5. Ket qua ghi ra <output>/{train,valid,test}/{images,labels} + data.yaml.

Dung lai:
    python scripts/build_fullbody_dataset.py --teacher-weights <best.pt>
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO / "Dataset"
INDIVIDUAL_DIR = REPO / "data_tung_con_gan_nhan" / "done_labels"
DEFAULT_OUT = REPO / "datatom_gan_nhan_toan_than"

CLASS_NAME = "shrimp_larvae"

MIN_CONF = 0.20
MAX_GROWTH_AREA_RATIO = 80.0   # predicted box area / original head-box area upper bound
MIN_GROWTH_AREA_RATIO = 0.9    # predicted box must not be smaller than the head box


def load_label_lines(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [l for l in f.read().strip().split("\n") if l.strip()]


def parse_line(line):
    vals = list(map(float, line.split()))
    cls = int(vals[0])
    rest = vals[1:]
    if len(rest) == 4:
        return cls, "bbox", rest
    return cls, "poly", rest


def bbox_px(cx, cy, w, h, iw, ih):
    cx *= iw; cy *= ih; w *= iw; h *= ih
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def poly_to_aabb_norm(coords):
    xs = coords[0::2]
    ys = coords[1::2]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def extend_image_labels(model, img_path, label_path, stats):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    ih, iw = img.shape[:2]

    lines = load_label_lines(label_path)
    objs = [parse_line(l) for l in lines]

    pred = model.predict(img, conf=MIN_CONF, verbose=False)[0]
    pred_boxes = []
    if pred.boxes is not None and len(pred.boxes) > 0:
        xyxy = pred.boxes.xyxy.cpu().numpy()
        conf = pred.boxes.conf.cpu().numpy()
        order = np.argsort(-conf)
        for i in order:
            pred_boxes.append({"xyxy": xyxy[i], "conf": float(conf[i]), "used": False})

    out_lines = []
    for cls, kind, data in objs:
        if kind == "poly":
            cx, cy, w, h = poly_to_aabb_norm(data)
            out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            stats["already_fullbody"] += 1
            continue

        cx, cy, w, h = data
        x0, y0, x1, y1 = bbox_px(cx, cy, w, h, iw, ih)
        head_cx_px, head_cy_px = (x0 + x1) / 2, (y0 + y1) / 2
        head_area = max(1.0, (x1 - x0) * (y1 - y0))

        best = None
        best_dist = None
        for pb in pred_boxes:
            if pb["used"]:
                continue
            bx0, by0, bx1, by1 = pb["xyxy"]
            if not (bx0 <= head_cx_px <= bx1 and by0 <= head_cy_px <= by1):
                continue
            pred_area = (bx1 - bx0) * (by1 - by0)
            ratio = pred_area / head_area
            if ratio < MIN_GROWTH_AREA_RATIO or ratio > MAX_GROWTH_AREA_RATIO:
                continue
            bcx, bcy = (bx0 + bx1) / 2, (by0 + by1) / 2
            dist = (bcx - head_cx_px) ** 2 + (bcy - head_cy_px) ** 2
            if best is None or dist < best_dist:
                best, best_dist = pb, dist

        if best is not None:
            best["used"] = True
            bx0, by0, bx1, by1 = best["xyxy"]
            ncx = (bx0 + bx1) / 2 / iw
            ncy = (by0 + by1) / 2 / ih
            nw = (bx1 - bx0) / iw
            nh = (by1 - by0) / ih
            out_lines.append(f"{cls} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
            stats["extended"] += 1
        else:
            out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            stats["kept_head_only"] += 1

    return out_lines


def process_dataset_split(model, split, out_dir, stats):
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"
    out_img = out_dir / split / "images"
    out_lbl = out_dir / split / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    for n, img_path in enumerate(images, 1):
        label_path = lbl_dir / f"{img_path.stem}.txt"
        out_lines = extend_image_labels(model, img_path, label_path, stats)
        if out_lines is None:
            continue
        shutil.copy(img_path, out_img / img_path.name)
        with open(out_lbl / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
        if n % 200 == 0:
            print(f"  [{split}] {n}/{len(images)}")
    print(f"[{split}] done: {len(images)} images")


def merge_individual_photos(out_dir, stats, seed=0):
    img_dir = INDIVIDUAL_DIR / "images"
    lbl_dir = INDIVIDUAL_DIR / "labels"
    images = sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
    rng = random.Random(seed)
    rng.shuffle(images)

    n = len(images)
    n_val = max(1, round(n * 0.10))
    n_test = max(1, round(n * 0.10))
    split_for = {}
    for i, p in enumerate(images):
        if i < n_val:
            split_for[p] = "valid"
        elif i < n_val + n_test:
            split_for[p] = "test"
        else:
            split_for[p] = "train"

    for img_path, split in split_for.items():
        label_path = lbl_dir / f"{img_path.stem}.txt"
        lines = load_label_lines(label_path)
        out_lines = []
        for line in lines:
            cls, kind, data = parse_line(line)
            if kind == "bbox":
                cx, cy, w, h = data
            else:
                cx, cy, w, h = poly_to_aabb_norm(data)
            out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        out_img = out_dir / split / "images"
        out_lbl = out_dir / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        shutil.copy(img_path, out_img / img_path.name)
        with open(out_lbl / f"{img_path.stem}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines) + ("\n" if out_lines else ""))
        stats["from_individual_photos"] += 1


def write_data_yaml(out_dir):
    content = f"""path: {out_dir.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['{CLASS_NAME}']
"""
    with open(out_dir / "data.yaml", "w", encoding="utf-8") as f:
        f.write(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-weights", required=True, help="Duong dan toi best.pt cua model teacher toan than")
    ap.add_argument("--output", default=str(DEFAULT_OUT))
    ap.add_argument("--splits", nargs="+", default=["train", "valid", "test"])
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.teacher_weights)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"extended": 0, "kept_head_only": 0, "already_fullbody": 0, "from_individual_photos": 0}

    for split in args.splits:
        print(f"=== Dataset split: {split} ===")
        process_dataset_split(model, split, out_dir, stats)

    print("=== Merging data_tung_con_gan_nhan ===")
    merge_individual_photos(out_dir, stats)

    write_data_yaml(out_dir)

    print("\n--- SUMMARY ---")
    for k, v in stats.items():
        print(f"{k}: {v}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
