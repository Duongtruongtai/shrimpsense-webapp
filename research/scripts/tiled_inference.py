"""
Module 1 + 3: Suy luan tren anh lon bang cua so truot chong lap (overlapping
sliding-window tiling) + anh xa toa do toan cuc + khu trung lap bien bang
Soft-NMS (Gaussian).

Thuat toan (dung ky hieu nhu trong phan Phuong phap cua bao cao):
  - Cua so cat S = 640 px, he so chong lap alpha = 0.2 -> stride = S*(1-alpha)
  - Voi anh dau vao bat ky kich thuoc H_orig x W_orig, sinh luoi cac manh
    P_k, moi manh luu kem toa do goc (x0_k, y0_k).
  - Chay YOLO tren tung manh rieng le -> du doan cuc bo.
  - Anh xa ve toa do toan cuc: x_global = x_local + x0_k.
  - Mot ca the nam o vung giao giua 2 manh se bi phat hien > 1 lan. Khu
    trung lap bang Soft-NMS (Bodla et al., 2017), giam diem tin cay theo
    ham Gauss thay vi xoa cung nhu NMS thuong (tranh xoa nham 2 ca the
    that su dang boi sat nhau):
        c_i <- c_i * exp(-IoU(b_max, b_i)^2 / sigma)

Chay demo: python scripts/tiled_inference.py
"""
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qstyle as qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_tiles(img_h, img_w, window=640, overlap=0.2):
    """Sinh danh sach (x0, y0, x1, y1) cac mang cua so truot, dam bao phu
    het bien phai/duoi cua anh (mang cuoi cung duoc dich vao trong neu can)."""
    stride = int(window * (1 - overlap))
    xs = list(range(0, max(img_w - window, 0) + 1, stride))
    ys = list(range(0, max(img_h - window, 0) + 1, stride))
    if not xs or xs[-1] + window < img_w:
        xs.append(max(img_w - window, 0))
    if not ys or ys[-1] + window < img_h:
        ys.append(max(img_h - window, 0))
    xs = sorted(set(xs))
    ys = sorted(set(ys))

    tiles = []
    for y0 in ys:
        for x0 in xs:
            x1 = min(x0 + window, img_w)
            y1 = min(y0 + window, img_h)
            tiles.append((x0, y0, x1, y1))
    return tiles


def iou(box_a, boxes_b):
    """IoU giua 1 box va mang N box. box dang [x1,y1,x2,y2]."""
    xx1 = np.maximum(box_a[0], boxes_b[:, 0])
    yy1 = np.maximum(box_a[1], boxes_b[:, 1])
    xx2 = np.minimum(box_a[2], boxes_b[:, 2])
    yy2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def soft_nms(boxes, scores, sigma=0.5, score_thresh=0.3, iou_cutoff=None):
    """Soft-NMS (Gaussian) - cong thuc c_i <- c_i * exp(-IoU^2/sigma).
    boxes: ndarray (N,4) [x1,y1,x2,y2]; scores: ndarray (N,).
    Tra ve chi so (indices) cac box giu lai sau khi giam diem va loc
    nguong score_thresh."""
    boxes = boxes.copy()
    scores = scores.copy()
    n = len(scores)
    indices = np.arange(n)
    keep = []

    while len(indices) > 0:
        order = np.argsort(-scores[indices])
        indices = indices[order]
        best = indices[0]
        keep.append(best)
        rest = indices[1:]
        if len(rest) == 0:
            break
        ious = iou(boxes[best], boxes[rest])
        decay = np.exp(-(ious ** 2) / sigma)
        scores[rest] = scores[rest] * decay
        mask = scores[rest] > score_thresh
        indices = rest[mask]

    return [i for i in keep if scores[i] > score_thresh]


def run_tiled_detection(model, image, window=640, overlap=0.2, conf=0.25, sigma=0.5, soft_nms_score_thresh=0.3):
    """Module 1+2+3 day du: cat anh thanh cac mang chong lap, chay YOLO
    tung mang, anh xa ve toa do toan cuc, khu trung lap bang Soft-NMS.

    Tra ve: global_boxes (N,4), global_scores (N,), num_raw_detections
    (truoc khi khu trung lap - de so sanh)."""
    h, w = image.shape[:2]
    tiles = generate_tiles(h, w, window=window, overlap=overlap)

    all_boxes = []
    all_scores = []
    for (x0, y0, x1, y1) in tiles:
        patch = image[y0:y1, x0:x1]
        results = model.predict(patch, verbose=False, device="cpu", conf=conf)[0]
        for box in results.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            score = float(box.conf[0])
            all_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            all_scores.append(score)

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros((0,)), 0, tiles

    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    num_raw = len(all_boxes)

    keep_idx = soft_nms(all_boxes, all_scores, sigma=sigma, score_thresh=soft_nms_score_thresh)
    return all_boxes[keep_idx], all_scores[keep_idx], num_raw, tiles


def draw_boxes(image, boxes, color, thickness=1):
    out = image.copy()
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out


def main():
    model_path = os.path.join(ROOT, "Tôm V11", "best.pt")
    model = YOLO(model_path)

    img_path = os.path.join(
        ROOT, "Dataset", "test", "images",
        "patch_10_IMG20240109164333_jpg.rf.2f724f79e3e4326119d83a704f77a256.jpg",
    )
    image = cv2.imread(img_path)

    # Demo: tu tai cat anh 640x640 co san thanh cac mang nho hon (320px,
    # chong lap 20%) de kiem chung co che tiling + gop bien tren du lieu
    # that (khong co san anh goc do phan giai cao hon trong dataset hien tai).
    demo_window = 320
    demo_overlap = 0.2

    boxes_merged, scores_merged, num_raw, tiles = run_tiled_detection(
        model, image, window=demo_window, overlap=demo_overlap, conf=0.25, sigma=0.5
    )

    # So sanh: khong tiling (chay 1 lan tren ca anh)
    whole_results = model.predict(image, verbose=False, device="cpu", conf=0.25)[0]
    num_whole = len(whole_results.boxes)

    print(f"So manh (tiles) voi window={demo_window}px, overlap={demo_overlap}: {len(tiles)}")
    print(f"So phat hien tho (truoc gop, cong don tat ca manh): {num_raw}")
    print(f"So phat hien SAU Soft-NMS gop bien: {len(boxes_merged)}")
    print(f"So phat hien khi chay 1 lan tren ca anh (khong tiling, doi chung): {num_whole}")

    out_dir = os.path.join(ROOT, "outputs", "annotated")
    os.makedirs(out_dir, exist_ok=True)

    img_tiles_vis = image.copy()
    for (x0, y0, x1, y1) in tiles:
        cv2.rectangle(img_tiles_vis, (x0, y0), (x1 - 1, y1 - 1), qs.hex_to_bgr(qs.CYAN), 2)
    img_tiles_vis = qs.put_text_vn(
        img_tiles_vis,
        f"Lưới cửa sổ trượt {demo_window}×{demo_window}px, chồng lấp {int(demo_overlap * 100)}% ({len(tiles)} mảnh)",
        (10, 15),
        qs.NAVY,
        font_size=20,
    )
    cv2.imwrite(os.path.join(out_dir, "tiling_grid.jpg"), img_tiles_vis)

    raw_boxes = []
    for (x0, y0, x1, y1) in tiles:
        patch = image[y0:y1, x0:x1]
        results = model.predict(patch, verbose=False, device="cpu", conf=0.25)[0]
        for box in results.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            raw_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
    img_before = draw_boxes(image, raw_boxes, qs.hex_to_bgr(qs.CRIMSON), thickness=2)
    img_after = draw_boxes(image, boxes_merged, qs.hex_to_bgr(qs.EMERALD), thickness=2)

    combo = np.hstack([img_before, img_after])
    combo = qs.put_text_vn(combo, f"(a) Trước Soft-NMS: {num_raw} khung bao", (10, 15), qs.CRIMSON, font_size=20, bold=True)
    combo = qs.put_text_vn(
        combo,
        f"(b) Sau Soft-NMS: {len(boxes_merged)} khung bao",
        (image.shape[1] + 10, 15),
        qs.EMERALD,
        font_size=20,
        bold=True,
    )
    cv2.imwrite(os.path.join(out_dir, "tiling_merge_comparison.jpg"), combo)

    import json

    summary = {
        "demo_window_px": demo_window,
        "demo_overlap": demo_overlap,
        "num_tiles": len(tiles),
        "num_raw_detections_before_merge": num_raw,
        "num_detections_after_soft_nms": int(len(boxes_merged)),
        "num_detections_single_pass_baseline": num_whole,
        "duplicate_reduction_count": num_raw - len(boxes_merged),
    }
    with open(os.path.join(ROOT, "outputs", "benchmark", "tiling_merge_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Da luu outputs/benchmark/tiling_merge_summary.json va anh minh hoa.")


if __name__ == "__main__":
    main()
