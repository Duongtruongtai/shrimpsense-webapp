"""
Chay lai cac bien the Geometric-Adjacency phuc vu ban sua theo phan bien (JSLHU).

Dung DUNG cach dung canvas cua scripts/ablation_study_nxn.py (cung seed, cung
tap test, cung tiling 640/0.2, conf=0.25, max_det=3000), chay detect tren tile
MOT lan cho moi canvas roi ap dung cac bien the gop:

  ga_all_splits   : nguong P99.5 ban cu (tinh tren train+valid+test)
                    -> phai tai tao dung MAE cua ablation_*_fixed.json
  ga_train_only   : nguong P99.5 tinh CHI tren tap train (= gia tri hien tai trong code)
  global_no_constr: gop lien ke toan cuc (tiles=None) + tat rang buoc hinh thai
  global_morph    : gop toan cuc (tiles=None) + rang buoc hinh thai (nguong train)
  seam_no_morph   : gioi han seam +-128 px, tat rang buoc hinh thai

Khong ghi de file ket qua cu; luu vao outputs/benchmark/ablation_revision_<n>x<n>.json

Chay: python scripts/ablation_revision_variants.py 3 10 42
"""
import json
import os
import random
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from app.core_pipeline import TRAIN_PATCH_SIZE, generate_tiles, geometric_adjacency_merge, load_model  # noqa: E402
from ablation_study_nxn import build_canvas, ground_truth_count  # noqa: E402
import glob  # noqa: E402

P = TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE
# P99.5 tinh lai bang scripts (dien tich da giac = Shoelace, AR = max/min cua khung bao)
THR_ALL = (0.007402 * P, 3.247)    # train+valid+test, 168.708 nhan (= hang so trong code)
THR_TRAIN = (0.007334 * P, 3.238)  # chi train, 147.567 nhan
INF = (float("inf"), float("inf"))

VARIANTS = {
    "ga_all_splits": dict(seam=True, thr=THR_ALL),
    "ga_train_only": dict(seam=True, thr=THR_TRAIN),
    "global_no_constr": dict(seam=False, thr=INF),
    "global_morph": dict(seam=False, thr=THR_TRAIN),
    "seam_no_morph": dict(seam=True, thr=INF),
}


def detect_tiles(model, canvas, conf=0.25):
    h, w = canvas.shape[:2]
    tiles = generate_tiles(h, w, window=640, overlap=0.2)
    boxes, scores = [], []
    for (x0, y0, x1, y1) in tiles:
        r = model.predict(canvas[y0:y1, x0:x1], verbose=False, device="cpu", conf=conf, max_det=3000)[0]
        for b in r.boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            scores.append(float(b.conf[0]))
    return np.array(boxes), np.array(scores), tiles, (h, w)


def count(boxes, scores, tiles, shape, seam, thr):
    kw = dict(hard_iou_thresh=0.5, gap_max=20.0, overlap_min=0.5, seam_margin=128.0,
              max_merged_area_px2=thr[0], max_merged_aspect_ratio=thr[1])
    if seam:
        kw.update(tiles=tiles, canvas_shape=shape)
    return len(geometric_adjacency_merge(boxes, scores, **kw)[0])


def main(grid_n, n_canvases, seed):
    model = load_model("yolo11n")
    img_dir = os.path.join(ROOT, "Dataset", "test", "images")
    label_dir = os.path.join(ROOT, "Dataset", "test", "labels")
    valid_imgs = []
    for p in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        lp = os.path.join(label_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
        if ground_truth_count(lp) > 0:
            valid_imgs.append((p, lp))
    per = grid_n * grid_n
    needed = per * n_canvases
    rng = random.Random(seed)
    if needed <= len(valid_imgs):
        rng.shuffle(valid_imgs)
        pool = valid_imgs
    else:
        pool = [valid_imgs[rng.randrange(len(valid_imgs))] for _ in range(needed)]

    rows = []
    for i in range(n_canvases):
        group = pool[i * per:(i + 1) * per]
        if len(group) < per:
            break
        canvas, gt = build_canvas([g[0] for g in group], [g[1] for g in group], grid_n)
        boxes, scores, tiles, shape = detect_tiles(model, canvas)
        row = {"canvas_id": i, "gt": gt, "raw_detections": len(boxes)}
        for name, v in VARIANTS.items():
            row[name] = count(boxes, scores, tiles, shape, **v) if len(boxes) else 0
        rows.append(row)
        print(row, flush=True)

    gts = np.array([r["gt"] for r in rows], float)
    summary = {"grid": grid_n, "num_canvases": len(rows), "seed": seed,
               "thresholds": {"all_splits": [0.007402, 3.247], "train_only": [0.007334, 3.238]}}
    for name in VARIANTS:
        pr = np.array([r[name] for r in rows], float)
        e = pr - gts
        summary[name] = {
            "MAE": round(float(np.mean(np.abs(e))), 3),
            "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 3),
            "MAPE_percent": round(float(np.mean(np.abs(e) / gts) * 100), 3),
            "coverage_recall_proxy_percent": round(float(np.mean(np.minimum(pr, gts) / gts) * 100), 3),
        }
        print(name, summary[name])
    summary["per_canvas"] = rows
    out = os.path.join(ROOT, "outputs", "benchmark", f"ablation_revision_{grid_n}x{grid_n}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Da luu:", out)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 3, int(a[1]) if len(a) > 1 else 10, int(a[2]) if len(a) > 2 else 42)
