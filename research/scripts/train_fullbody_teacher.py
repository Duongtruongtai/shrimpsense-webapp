"""
Huan luyen mot model YOLO nho ("teacher") de hoc nhan dien toan than tom
(dau->duoi), dua tren cac file nhan polygon toan than da co san trong
Dataset/train/labels (cac file ma TOAN BO cac dong deu la polygon, khong
lan bbox dau-rieng).

Model nay duoc dung boi build_fullbody_dataset.py de suy luan va mo rong
cac nhan "chi co dau" con lai trong Dataset/ thanh nhan toan than.

Dung lai:
    python scripts/train_fullbody_teacher.py --epochs 150
"""

import argparse
import random
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET_TRAIN = REPO / "Dataset" / "train"


def poly_to_aabb(coords):
    xs = coords[0::2]
    ys = coords[1::2]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def build_teacher_dataset(out_dir, val_frac=0.15, seed=0):
    labels_dir = DATASET_TRAIN / "labels"
    images_dir = DATASET_TRAIN / "images"

    pure_poly_files = []
    for f in labels_dir.iterdir():
        lines = [l for l in f.read_text(encoding="utf-8").strip().split("\n") if l.strip()]
        if lines and all(len(l.split()) > 5 for l in lines):
            pure_poly_files.append(f.name)

    rng = random.Random(seed)
    rng.shuffle(pure_poly_files)
    n_val = max(5, int(len(pure_poly_files) * val_frac))
    val_files = set(pure_poly_files[:n_val])
    train_files = pure_poly_files[n_val:]

    for split, files in [("train", train_files), ("val", val_files)]:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in files:
            base = f[:-4]
            img_src = images_dir / f"{base}.jpg"
            if not img_src.exists():
                continue
            shutil.copy(img_src, out_dir / "images" / split / img_src.name)
            lines = [l for l in (labels_dir / f).read_text(encoding="utf-8").strip().split("\n") if l.strip()]
            out_lines = []
            for line in lines:
                vals = list(map(float, line.split()))
                cls = int(vals[0])
                cx, cy, w, h = poly_to_aabb(vals[1:])
                out_lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            (out_dir / "labels" / split / f"{base}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['shrimp_fullbody']\n",
        encoding="utf-8",
    )
    n_train = len(list((out_dir / "images" / "train").glob("*.jpg")))
    n_val_actual = len(list((out_dir / "images" / "val").glob("*.jpg")))
    print(f"Teacher dataset: {n_train} train / {n_val_actual} val images (from {len(pure_poly_files)} pure full-body label files)")
    return yaml_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base-weights", default=str(REPO / "Tôm V11" / "yolo11n.pt"))
    ap.add_argument("--work-dir", default=str(REPO / "scripts" / "_fullbody_teacher_data"))
    ap.add_argument("--project", default=str(REPO / "scripts" / "_fullbody_teacher_runs"))
    ap.add_argument("--name", default="fullbody_teacher")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    yaml_path = build_teacher_dataset(work_dir)

    from ultralytics import YOLO
    model = YOLO(args.base_weights)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project=args.project,
        name=args.name,
        workers=0,
        patience=40,
        plots=True,
    )
    print(f"\nTrained weights: {Path(args.project) / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
