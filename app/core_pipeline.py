# -*- coding: utf-8 -*-
"""
Pipeline suy luan day du cho ShrimpSense - ket hop 3 dong gop khoa hoc:

  Module 1+3: Suy luan tren anh lon bang cua so truot chong lap (S=640,
  alpha=0.2) + anh xa toa do toan cuc + khu trung lap bien bang Soft-NMS
  (Gaussian). Neu anh dau vao <= 640px ca hai chieu, chay truc tiep 1 lan
  (khong can tiling).

  Module 4: Do kich thuoc bat bien goc xoay cho tung ca the, dung Otsu
  threshold + cv2.minAreaRect() tren vung cat quanh moi bbox, thay vi
  dung dien tich bbox truc ngang (von phinh to 3-4 lan khi tom nam cheo).

Day la module loi dung chung cho ca web app (app/main.py) va cac script
phan tich/bao cao trong thu muc goc cua du an.
"""
import base64
import io
import json
import os
import statistics
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(APP_DIR, "models")
TRAIN_PATCH_SIZE = 640  # kich thuoc patch dung de train model + tinh nguong kich thuoc goc

MODEL_FILES = {
    "yolov8n": os.path.join(MODELS_DIR, "yolov8n_best.pt"),
    "yolo11n": os.path.join(MODELS_DIR, "yolo11n_best.pt"),
}

# Luu y: OpenCV dung thu tu BGR (khong phai RGB) cho moi ham ve.
COLOR_SMALL = (0, 140, 255)  # BGR -> hien thi mau cam
COLOR_MEDIUM = (0, 200, 0)  # BGR -> xanh la
COLOR_LARGE = (0, 0, 255)  # BGR -> do
COLOR_FALLBACK_OUTLINE = (0, 165, 255)  # BGR -> cam nhat (vien fallback)


@lru_cache(maxsize=1)
def load_thresholds():
    path = os.path.join(MODELS_DIR, "size_thresholds.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=2)
def load_model(model_key: str) -> YOLO:
    if model_key not in MODEL_FILES:
        raise ValueError(f"Model khong hop le: {model_key}")
    return YOLO(MODEL_FILES[model_key])


# ---------------- Module 1 + 3: tiling + Soft-NMS merge ----------------

def generate_tiles(img_h, img_w, window=640, overlap=0.2):
    stride = max(1, int(window * (1 - overlap)))
    xs = list(range(0, max(img_w - window, 0) + 1, stride))
    ys = list(range(0, max(img_h - window, 0) + 1, stride))
    if not xs or xs[-1] + window < img_w:
        xs.append(max(img_w - window, 0))
    if not ys or ys[-1] + window < img_h:
        ys.append(max(img_h - window, 0))
    xs, ys = sorted(set(xs)), sorted(set(ys))
    return [(x0, y0, min(x0 + window, img_w), min(y0 + window, img_h)) for y0 in ys for x0 in xs]


def _iou(box_a, boxes_b):
    xx1 = np.maximum(box_a[0], boxes_b[:, 0])
    yy1 = np.maximum(box_a[1], boxes_b[:, 1])
    xx2 = np.minimum(box_a[2], boxes_b[:, 2])
    yy2 = np.minimum(box_a[3], boxes_b[:, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def soft_nms(boxes, scores, sigma=0.5, score_thresh=0.3):
    """Soft-NMS (Gaussian): c_i <- c_i * exp(-IoU(b_max,b_i)^2 / sigma)."""
    boxes = boxes.copy()
    scores = scores.copy()
    indices = np.arange(len(scores))
    keep = []
    while len(indices) > 0:
        order = np.argsort(-scores[indices])
        indices = indices[order]
        best = indices[0]
        keep.append(best)
        rest = indices[1:]
        if len(rest) == 0:
            break
        ious = _iou(boxes[best], boxes[rest])
        scores[rest] = scores[rest] * np.exp(-(ious ** 2) / sigma)
        indices = rest[scores[rest] > score_thresh]
    return [i for i in keep if scores[i] > score_thresh]


def wbf_merge(boxes, scores, iou_thresh=0.55):
    """Weighted Boxes Fusion (Solovyev et al., 2021), ban don-model: thay vi
    loai bo/suy giam diem theo IoU (Hard/Soft-NMS), moi box moi duoc so
    sanh voi box trung binh (fused) hien tai cua tung cum; neu IoU vuot
    nguong, box duoc nhap vao cum va toa do cum duoc tinh lai bang trung
    binh co trong so theo diem tin cay. Muc tieu: voi vat the manh/dai bi
    duong cat tile chia doi (IoU giua hai phan rat thap, xem Muc 5.1), WBF
    van co co hoi hop nhat chung thanh mot box duy nhat thay vi giu ca hai
    nhu hai ca the rieng biet (nhu Hard/Soft-NMS lam)."""
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,))
    order = np.argsort(-scores)
    boxes = boxes[order]
    scores = scores[order]

    cluster_boxes = []   # list cua list box trong moi cum
    cluster_scores = []  # list cua list diem trong moi cum
    fused = []            # box dai dien (trung binh co trong so) cua moi cum

    for b, s in zip(boxes, scores):
        best_cluster, best_iou = -1, 0.0
        if fused:
            ious = _iou(b, np.array(fused))
            best_cluster = int(np.argmax(ious))
            best_iou = float(ious[best_cluster])
        if best_iou > iou_thresh:
            cluster_boxes[best_cluster].append(b)
            cluster_scores[best_cluster].append(s)
            ws = np.array(cluster_scores[best_cluster])
            bs = np.array(cluster_boxes[best_cluster])
            fused[best_cluster] = (bs * ws[:, None]).sum(axis=0) / ws.sum()
        else:
            cluster_boxes.append([b])
            cluster_scores.append([s])
            fused.append(b.copy())

    fused_boxes = np.array(fused)
    fused_scores = np.array([float(np.mean(cs)) for cs in cluster_scores])
    return fused_boxes, fused_scores


def _single_pass_detect(model, image, conf):
    results = model.predict(image, verbose=False, device="cpu", conf=conf, max_det=3000)[0]
    boxes = np.array([b.xyxy[0].tolist() for b in results.boxes]) if len(results.boxes) else np.zeros((0, 4))
    scores = np.array([float(b.conf[0]) for b in results.boxes]) if len(results.boxes) else np.zeros((0,))
    return boxes, scores


def _tiled_pass_detect(model, image, window, overlap, conf, sigma, soft_nms_score_thresh):
    h, w = image.shape[:2]
    tiles = generate_tiles(h, w, window=window, overlap=overlap)
    all_boxes, all_scores = [], []
    for (x0, y0, x1, y1) in tiles:
        patch = image[y0:y1, x0:x1]
        results = model.predict(patch, verbose=False, device="cpu", conf=conf, max_det=3000)[0]
        for box in results.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            all_boxes.append([bx1 + x0, by1 + y0, bx2 + x0, by2 + y0])
            all_scores.append(float(box.conf[0]))

    if not all_boxes:
        return np.zeros((0, 4)), np.zeros((0,)), 0, tiles

    all_boxes = np.array(all_boxes)
    all_scores = np.array(all_scores)
    keep_idx = soft_nms(all_boxes, all_scores, sigma=sigma, score_thresh=soft_nms_score_thresh)
    return all_boxes[keep_idx], all_scores[keep_idx], len(all_boxes), tiles


def run_tiled_detection(model, image, window=640, overlap=0.2, conf=0.25, sigma=0.5, soft_nms_score_thresh=0.3):
    """Chon chien luoc suy luan thich ung.

    Thuc nghiem tren anh thuc te cho thay: voi anh co kich thuoc khong qua
    lon (vai lan kich thuoc patch train 640px), chay 1 lan truc tiep
    (single-pass, YOLO tu letterbox-resize) cho ket qua TOT HON cat manh
    chong lap - vi cat manh lam gian doan ngu canh khong gian va Soft-NMS
    o bien manh co the loai nham. Nguoc lai, voi anh that su lon (nhieu
    lan 640px), cat manh van thang ro rang vi single-pass phai thu nho
    anh qua nhieu, mat chi tiet cac ca the nho.

    Vi khong co mot nguong kich thuoc "dung" tuyet doi (phu thuoc khoang
    cach chup, mat do...), ham nay chay CA HAI chien luoc khi anh lon hon
    1 patch, roi GIU LAI chien luoc tim duoc nhieu ca the hon - single-pass
    luon re (~50ms) nen chi phi them khong dang ke so voi loi ich on dinh."""
    h, w = image.shape[:2]
    if h <= window and w <= window:
        boxes, scores = _single_pass_detect(model, image, conf)
        return boxes, scores, len(boxes), [(0, 0, w, h)], "single_pass"

    sp_boxes, sp_scores = _single_pass_detect(model, image, conf)
    tiled_boxes, tiled_scores, tiled_raw, tiles = _tiled_pass_detect(
        model, image, window, overlap, conf, sigma, soft_nms_score_thresh
    )

    if len(sp_boxes) >= len(tiled_boxes):
        return sp_boxes, sp_scores, len(sp_boxes), [(0, 0, w, h)], "single_pass"
    return tiled_boxes, tiled_scores, tiled_raw, tiles, "tiled"


# ---------------- Module 4: rotation-invariant sizing ----------------

def rotated_rect_measure(img, x1, y1, x2, y2, pad_ratio=0.15):
    """Otsu threshold + cv2.minAreaRect -> (length, width, angle, area,
    used_fallback). Fallback ve bbox truc ngang neu khong tach duoc contour."""
    h_img, w_img = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = bw * pad_ratio, bh * pad_ratio
    cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    cx2, cy2 = min(w_img, int(x2 + pad_x)), min(h_img, int(y2 + pad_y))
    crop = img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return bw, bh, 0.0, bw * bh, True

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return bw, bh, 0.0, bw * bh, True

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.03 * crop.shape[0] * crop.shape[1]:
        return bw, bh, 0.0, bw * bh, True

    (_, _), (rw, rh), angle = cv2.minAreaRect(largest)
    length, width = max(rw, rh), min(rw, rh)
    if length <= 0 or width <= 0:
        return bw, bh, 0.0, bw * bh, True
    return length, width, angle, length * width, False


def calibrate_px_to_mm(reference_length_px, reference_length_mm):
    """He so quy doi k (mm/pixel) = L_mm / L_px cua mot vat chuan da biet
    kich thuoc thuc (vi du canh khay dem hoac the ArUco), dat cung mat
    phang tieu cu voi tom luc chup. Xem cong thuc (8)-(9), Muc 3.7 bai bao.

    LUU Y: ham nay chua duoc kiem chung bang du lieu anh co vat chuan
    thuc trong nghien cuu hien tai (xem han che Muc 5.4) - he so k phai
    duoc do lai cho moi thiet lap camera/khoang cach chup cu the."""
    if reference_length_px <= 0:
        raise ValueError("reference_length_px phai > 0")
    return reference_length_mm / reference_length_px


def px_to_mm(length_px, k):
    """Quy doi chieu dai tu pixel sang mm: Length_mm = length_px * k."""
    return length_px * k


def classify_size(norm_area, small_max, medium_max):
    if norm_area < small_max:
        return "nho", COLOR_SMALL
    if norm_area < medium_max:
        return "vua", COLOR_MEDIUM
    return "lon", COLOR_LARGE


# ---------------- Pipeline tong hop (dung cho API + script) ----------------

# YOLOv11n duoc chon la model san xuat duy nhat sau khi so sanh thuc
# nghiem: mAP tren tap test tuong duong YOLOv8n, it tham so/GFLOPs hon,
# va khi suy luan single-pass dung (xem run_tiled_detection) cho recall
# cao hon ro ret tren anh thuc te ngoai dataset (256 vs 245 ca the tren
# cung 1 anh kiem thu, o diem van hanh toi uu cua moi model).
PRODUCTION_MODEL_KEY = "yolo11n"


def analyze_image(
    image_bytes: bytes,
    conf: float = 0.25,
    tiling_window: int = 640,
    tiling_overlap: float = 0.2,
):
    thresholds = load_thresholds()
    small_max = thresholds["tertile_small_max"]
    medium_max = thresholds["tertile_medium_max"]

    model = load_model(PRODUCTION_MODEL_KEY)

    file_bytes = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        # cv2.imdecode khong doc duoc HEIC/HEIF (dinh dang mac dinh cua anh
        # chon tu Thu vien anh tren iPhone, khac voi anh JPEG chup truc
        # tiep qua input[capture]) - thu lai bang Pillow + pillow-heif.
        try:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            img = None
    if img is None:
        raise ValueError("Khong doc duoc anh. Vui long thu anh JPG/PNG khac.")
    h, w = img.shape[:2]

    # soft_nms_score_thresh phai bam theo conf nguoi dung chon, neu khong
    # Soft-NMS se luon loc bo moi box co diem < 0.3 bat ke conf la bao
    # nhieu (vi Soft-NMS chi LAM GIAM diem, khong bao gio tang) - khien
    # thanh truot nguong tin cay tren giao dien mat tac dung voi conf < 0.3.
    boxes, scores, num_raw, tiles, strategy = run_tiled_detection(
        model, img, window=tiling_window, overlap=tiling_overlap, conf=conf, soft_nms_score_thresh=conf
    )

    counts = {"nho": 0, "vua": 0, "lon": 0}
    relative_sizes_px = []
    fallback_count = 0

    for (x1, y1, x2, y2) in boxes:
        length, width, angle, rot_area, fallback = rotated_rect_measure(img, x1, y1, x2, y2)
        if fallback:
            fallback_count += 1
        norm_area = rot_area / (TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE)
        label, color = classify_size(norm_area, small_max, medium_max)
        counts[label] += 1
        relative_sizes_px.append(length)

        if fallback:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_FALLBACK_OUTLINE, 1)
        else:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            rect = ((cx, cy), (length, width), angle)
            pts = cv2.boxPoints(rect).astype(int)
            cv2.drawContours(img, [pts], 0, color, 1)

    total = sum(counts.values())
    percent = {k: (round(v / total * 100, 1) if total else 0.0) for k, v in counts.items()}
    mean_size = round(statistics.mean(relative_sizes_px), 2) if relative_sizes_px else 0.0
    std_size = round(statistics.pstdev(relative_sizes_px), 2) if len(relative_sizes_px) > 1 else 0.0
    cv_percent = round((std_size / mean_size * 100), 1) if mean_size else 0.0

    legend = f"Tong: {total}  Nho: {counts['nho']}  Vua: {counts['vua']}  Lon: {counts['lon']}"
    cv2.rectangle(img, (0, 0), (min(w, 420), 22), (0, 0, 0), -1)
    cv2.putText(img, legend, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    annotated_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    return {
        "annotated_image_base64": annotated_b64,
        "total_count": total,
        "size_counts": counts,
        "size_percent": percent,
        "relative_sizes_px": [round(v, 2) for v in relative_sizes_px],
        "mean_relative_size_px": mean_size,
        "std_relative_size_px": std_size,
        "cv_percent": cv_percent,
        "image_width": w,
        "image_height": h,
        "model_used": PRODUCTION_MODEL_KEY,
        "inference_strategy": strategy,
        "num_tiles": len(tiles),
        "num_raw_detections_before_merge": int(num_raw),
        "rotation_fallback_count": fallback_count,
        "sizing_method": "rotated_min_area_rect",
    }
