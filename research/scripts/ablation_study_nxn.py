"""
Generalized ablation study (baseline vs Tiling+HardNMS vs Tiling+Soft-NMS)
for an arbitrary grid size (n x n), re-run after the max_det=300 bug fix.

Baseline and tiling both explicitly pass max_det=3000 (see run_baseline /
run_tiling) so results are NOT affected by the Ultralytics default
max_det=300 cap that previously truncated counts on dense canvases.

Usage: python scripts/ablation_study_nxn.py <grid_n> <n_canvases> [seed]
Example: python scripts/ablation_study_nxn.py 3 10 42
"""
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp

from app.core_pipeline import generate_tiles, geometric_adjacency_merge, load_model, soft_nms, wbf_merge  # noqa: E402


def ground_truth_count(label_path):
    if not os.path.exists(label_path):
        return 0
    count = 0
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            n = len(parts)
            if n == 5 or (n >= 7 and n % 2 == 1):
                count += 1
    return count


def hard_nms(boxes, scores, iou_thresh=0.5):
    if len(boxes) == 0:
        return []
    idxs = np.argsort(-scores)
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in idxs:
        if suppressed[i]:
            continue
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[idxs, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[idxs, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[idxs, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[idxs, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[idxs, 2] - boxes[idxs, 0]) * (boxes[idxs, 3] - boxes[idxs, 1])
        iou = inter / np.maximum(area_i + area_o - inter, 1e-9)
        suppressed[idxs[iou > iou_thresh]] = True
    return keep


def build_canvas(img_paths, label_paths, grid_n):
    imgs = [cv2.imread(p) for p in img_paths]
    h, w = imgs[0].shape[:2]
    canvas = np.zeros((h * grid_n, w * grid_n, 3), dtype=np.uint8)
    k = 0
    for gy in range(grid_n):
        for gx in range(grid_n):
            canvas[gy * h : (gy + 1) * h, gx * w : (gx + 1) * w] = imgs[k]
            k += 1
    gt = sum(ground_truth_count(lp) for lp in label_paths)
    return canvas, gt


def run_baseline(model, canvas, conf=0.25):
    r = model.predict(canvas, verbose=False, device="cpu", conf=conf, imgsz=640, max_det=3000)[0]
    return len(r.boxes)


def run_tiling(model, canvas, conf, merge_fn, pass_tile_context=False, **merge_kwargs):
    h, w = canvas.shape[:2]
    tiles = generate_tiles(h, w, window=640, overlap=0.2)
    all_boxes, all_scores = [], []
    for (x0, y0, x1, y1) in tiles:
        patch = canvas[y0:y1, x0:x1]
        r = model.predict(patch, verbose=False, device="cpu", conf=conf, max_det=3000)[0]
        for b in r.boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            all_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            all_scores.append(float(b.conf[0]))
    if not all_boxes:
        return 0
    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    if pass_tile_context:
        merge_kwargs = dict(merge_kwargs, tiles=tiles, canvas_shape=(h, w))
    keep = merge_fn(all_boxes, all_scores, **merge_kwargs)
    return len(keep)


def main(grid_n=3, n_canvases=10, seed=42):
    model = load_model("yolo11n")
    img_dir = os.path.join(ROOT, "Dataset", "test", "images")
    label_dir = os.path.join(ROOT, "Dataset", "test", "labels")

    all_imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    valid_imgs = []
    for p in all_imgs:
        name = os.path.splitext(os.path.basename(p))[0]
        lp = os.path.join(label_dir, f"{name}.txt")
        if ground_truth_count(lp) > 0:
            valid_imgs.append((p, lp))

    per_canvas_n = grid_n * grid_n
    needed = per_canvas_n * n_canvases
    rng = random.Random(seed)

    if needed <= len(valid_imgs):
        rng.shuffle(valid_imgs)
        pool = valid_imgs
    else:
        # not enough distinct images: sample with replacement across canvases
        pool = [valid_imgs[rng.randrange(len(valid_imgs))] for _ in range(needed)]

    results = []
    for i in range(n_canvases):
        group = pool[i * per_canvas_n : i * per_canvas_n + per_canvas_n]
        if len(group) < per_canvas_n:
            break
        img_paths = [g[0] for g in group]
        label_paths = [g[1] for g in group]
        canvas, gt = build_canvas(img_paths, label_paths, grid_n)

        pred_baseline = run_baseline(model, canvas)
        pred_tiling_hard = run_tiling(model, canvas, conf=0.25, merge_fn=hard_nms, iou_thresh=0.5)
        pred_tiling_soft = run_tiling(model, canvas, conf=0.25, merge_fn=soft_nms, sigma=0.5, score_thresh=0.25)
        pred_tiling_wbf = run_tiling(
            model, canvas, conf=0.25,
            merge_fn=lambda b, s, **kw: list(range(len(wbf_merge(b, s, **kw)[0]))),
            iou_thresh=0.55,
        )
        pred_tiling_geom = run_tiling(
            model, canvas, conf=0.25,
            merge_fn=lambda b, s, **kw: list(range(len(geometric_adjacency_merge(b, s, **kw)[0]))),
            pass_tile_context=True,
            hard_iou_thresh=0.5, gap_max=20.0, overlap_min=0.5, seam_margin=128.0,
        )

        results.append(
            {
                "canvas_id": i,
                "gt": gt,
                "baseline": pred_baseline,
                "tiling_hard_nms": pred_tiling_hard,
                "tiling_soft_nms": pred_tiling_soft,
                "tiling_wbf": pred_tiling_wbf,
                "tiling_geometric_adjacency": pred_tiling_geom,
            }
        )
        print(
            f"canvas {i}: GT={gt}  Baseline={pred_baseline}  "
            f"Tiling+HardNMS={pred_tiling_hard}  Tiling+SoftNMS={pred_tiling_soft}  "
            f"Tiling+WBF={pred_tiling_wbf}  Tiling+GeomAdj={pred_tiling_geom}"
        )

    def metrics_for(key):
        gts = np.array([r["gt"] for r in results], dtype=float)
        preds = np.array([r[key] for r in results], dtype=float)
        errors = preds - gts
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        mape = float(np.mean(np.abs(errors) / gts) * 100)
        recall_proxy = float(np.mean(np.minimum(preds, gts) / gts) * 100)
        return {
            "MAE": round(mae, 3),
            "RMSE": round(rmse, 3),
            "MAPE_percent": round(mape, 3),
            "coverage_recall_proxy_percent": round(recall_proxy, 3),
        }

    canvas_px = grid_n * 640
    summary = {
        "grid": grid_n,
        "canvas_px": canvas_px,
        "num_canvases": len(results),
        "sampling": "with_replacement" if needed > len(valid_imgs) else "without_replacement",
        "Baseline (resize 640, Hard-NMS, max_det=3000)": metrics_for("baseline"),
        "Tiling + Hard-NMS": metrics_for("tiling_hard_nms"),
        "Tiling + Soft-NMS": metrics_for("tiling_soft_nms"),
        "Tiling + WBF": metrics_for("tiling_wbf"),
        "Tiling + Geometric-Adjacency (non-IoU)": metrics_for("tiling_geometric_adjacency"),
        "per_canvas": results,
        "note": (
            f"Canvas {grid_n}x{grid_n} ghep tu anh that co nhan (640x640 moi anh), "
            "max_det=3000 cho ca baseline va tiling (da sua bug max_det=300). "
            "WBF (Weighted Boxes Fusion, Solovyev et al. 2021, iou_thresh=0.55) "
            "them vao de kiem chung gia thuyet Muc 5.1: hop nhat box bang trung binh "
            "co trong so co giam duoc dem du so voi Hard/Soft-NMS (dua tren IoU) khong. "
            "Geometric-Adjacency (geometric_adjacency_merge trong core_pipeline.py) la "
            "co che hop nhat PHI IoU duoc trien khai de kiem chung thuc nghiem huong "
            "khac phuc de xuat o Muc 5.1/6.2: Hard-NMS truoc, roi gop them cac cap box "
            "lien ke hinh hoc (khe ho nho, chong lap truc vuong goc cao) ma IoU khong "
            "phat hien duoc."
        ),
    }

    print(f"\n=== TONG KET ABLATION {grid_n}x{grid_n} ===")
    for k in [
        "Baseline (resize 640, Hard-NMS, max_det=3000)",
        "Tiling + Hard-NMS",
        "Tiling + Soft-NMS",
        "Tiling + WBF",
        "Tiling + Geometric-Adjacency (non-IoU)",
    ]:
        print(k, "->", summary[k])

    out_path = os.path.join(ROOT, "outputs", "benchmark", f"ablation_{grid_n}x{grid_n}_fixed.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Da luu:", out_path)


if __name__ == "__main__":
    grid_n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n_canvases = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    main(grid_n, n_canvases, seed)
