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
from __future__ import annotations

import base64
import io
import json
import os
import statistics
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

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
def load_model(model_key: str) -> "YOLO":
    # Import tai cho (khong o dau file) de server khoi dong nhe, khong keo
    # theo PyTorch/Ultralytics tru khi endpoint du phong /api/detect thuc
    # su duoc goi - tranh OOM tren host free RAM thap (vd Render free).
    from ultralytics import YOLO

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


def _collinear_adjacent(a, b, gap_max, overlap_min):
    """Kiem tra 2 box co phai la hai manh "lien ke hinh hoc" cua cung mot
    ca the bi chia doi hay khong - PHI IoU, dua tren khoang cach khe ho va
    ty le chong lap doc truc vuong goc, thay vi dien tich giao nhau truc
    tiep (xem Muc 5.1):

    Truong hop 1 (ke nhau theo chieu ngang, bi chia boi duong cat doc):
      khe ho ngang nho (gap_x <= gap_max) VA chong lap doc cao
      (vert_overlap_ratio >= overlap_min).
    Truong hop 2 (ke nhau theo chieu doc, bi chia boi duong cat ngang):
      khe ho doc nho (gap_y <= gap_max) VA chong lap ngang cao
      (horiz_overlap_ratio >= overlap_min).

    Tra ve True neu mot trong hai truong hop thoa man, cung voi toa do
    diem giua cua khe ho (gap midpoint) cho moi truong hop - dung de kiem
    tra khe ho co nam gan mot duong bien cat mang (seam) thuc su hay
    khong (xem _near_any_seam / seam_margin)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw, ah = max(ax2 - ax1, 1e-6), max(ay2 - ay1, 1e-6)
    bw, bh = max(bx2 - bx1, 1e-6), max(by2 - by1, 1e-6)

    gap_x = max(bx1 - ax2, ax1 - bx2, 0.0)
    vert_overlap = max(0.0, min(ay2, by2) - max(ay1, by1))
    vert_overlap_ratio = vert_overlap / min(ah, bh)
    side_by_side = gap_x <= gap_max and vert_overlap_ratio >= overlap_min
    gap_x_mid = (ax2 + bx1) / 2.0 if ax2 <= bx1 else (bx2 + ax1) / 2.0

    gap_y = max(by1 - ay2, ay1 - by2, 0.0)
    horiz_overlap = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    horiz_overlap_ratio = horiz_overlap / min(aw, bw)
    stacked = gap_y <= gap_max and horiz_overlap_ratio >= overlap_min
    gap_y_mid = (ay2 + by1) / 2.0 if ay2 <= by1 else (by2 + ay1) / 2.0

    if side_by_side:
        return True, "vertical_seam", gap_x_mid
    if stacked:
        return True, "horizontal_seam", gap_y_mid
    return False, None, None


def seam_coords_from_tiles(tiles, canvas_w, canvas_h):
    """Tinh toa do cac duong bien cat mang (seam) NOI BO tu danh sach tile
    (x0,y0,x1,y1) do generate_tiles() sinh ra - bo qua bien ngoai cung cua
    canvas (x=0, x=canvas_w, y=0, y=canvas_h) vi do khong phai duong cat.
    Tra ve (x_seams, y_seams), moi cai la list toa do da sap xep."""
    xs, ys = set(), set()
    for (x0, y0, x1, y1) in tiles:
        if x0 > 0:
            xs.add(x0)
        if x1 < canvas_w:
            xs.add(x1)
        if y0 > 0:
            ys.add(y0)
        if y1 < canvas_h:
            ys.add(y1)
    return sorted(xs), sorted(ys)


def _near_any_seam(coord, seam_coords, margin):
    return any(abs(coord - s) <= margin for s in seam_coords)


# Nguong hinh thai hoc (morphological constraint) suy ra TU DU LIEU: p99.5
# cua dien tich va ty le khung-rong (aspect ratio) tinh CHI TREN TAP TRAIN
# (147.567 nhan trong Dataset/train/labels; KHONG dung nhan valid/test) -
# xem research/scripts/compute_morph_thresholds.py va research/outputs/benchmark/morph_thresholds.json.
# Nhan da giac: dien tich = Shoelace, AR tinh tren khung bao cua da giac.
# Dien tich chuan hoa theo patch TRAIN_PATCH_SIZE x TRAIN_PATCH_SIZE (640).
# (Ban truoc dung 0.007402 / 3.247 tinh tren ca train+valid+test.)
# Muc dich: tu choi mot phep gop hinh hoc neu khung bao KET QUA lon/dai
# hon han bat ky ca the don le thuc te nao tung quan sat duoc trong tap
# nhan - dau hieu cho thay day la 2 ca the THAT SU khac nhau bi gop nham,
# chu khong phai 2 manh cua CUNG mot ca the bi cat doi.
_AREA_NORM_P995 = 0.007334
_ASPECT_RATIO_P995 = 3.238
DEFAULT_MAX_MERGED_AREA_PX2 = _AREA_NORM_P995 * TRAIN_PATCH_SIZE * TRAIN_PATCH_SIZE
DEFAULT_MAX_MERGED_ASPECT_RATIO = _ASPECT_RATIO_P995


def _passes_morphological_constraint(box, max_area_px2, max_aspect_ratio):
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    area = w * h
    aspect = max(w, h) / min(w, h)
    return area <= max_area_px2 and aspect <= max_aspect_ratio


def geometric_adjacency_merge(
    boxes,
    scores,
    hard_iou_thresh=0.5,
    gap_max=20.0,
    overlap_min=0.5,
    tiles=None,
    canvas_shape=None,
    seam_margin=128.0,
    max_merged_area_px2=DEFAULT_MAX_MERGED_AREA_PX2,
    max_merged_aspect_ratio=DEFAULT_MAX_MERGED_ASPECT_RATIO,
):
    """Hop nhat khung bao PHI IoU (ban da nang cap, xem Muc 5.1): thay vi
    chi dua vao IoU de xac dinh trung lap, ham nay gop them cac cap khung
    bao LIEN KE HINH HOC (collinear adjacency) - nam sat canh nhau, chong
    lap cao theo truc vuong goc voi huong chia cat - von khong the gop
    boi Hard/Soft-NMS/WBF do IoU giua chung xap xi 0.

    Phien ban dau tien (khong co seam_margin/tiles, khong co rang buoc
    hinh thai hoc) ap dung tieu chi lien ke TOAN CUC tren moi cap box con
    lai sau Hard-NMS, gay ra ty le gop nham cac ca the rieng biet nam sat
    nhau (recall giam con 90,6-91,6% - xem ket qua thuc nghiem truoc do).
    Ban nay khac phuc bang HAI rang buoc bo sung:

      1) Gioi han pham vi duong bien (seam-restricted merge): CHI xet gop
         hinh hoc cho cac cap box co khe ho nam trong khoang +-seam_margin
         px tinh tu MOT duong cat mang (seam) thuc su - suy ra tu danh
         sach `tiles` (x0,y0,x1,y1) va kich thuoc canvas `canvas_shape`
         (h, w). Neu `tiles` khong duoc truyen vao, buoc nay bi BO QUA
         (tuong thich nguoc, dung cho kiem thu don vi khong co ngu canh
         tile cu the).
      2) Rang buoc hinh thai hoc (morphological constraint): SAU khi hop
         nhat mot cap/chum, kiem tra dien tich va ty le khung-rong cua
         khung bao hop so voi nguong p99.5 suy ra tu 147.567 nhan that tap train
         (DEFAULT_MAX_MERGED_AREA_PX2 / DEFAULT_MAX_MERGED_ASPECT_RATIO).
         Neu vuot nguong, TU CHOI phep gop va giu nguyen 2 box rieng biet.

    Tra ve (merged_boxes, merged_scores)."""
    if len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,))

    keep_idx = hard_nms_indices(boxes, scores, iou_thresh=hard_iou_thresh)
    survivors = boxes[keep_idx]
    surv_scores = scores[keep_idx]
    n = len(survivors)

    x_seams, y_seams = (None, None)
    if tiles is not None and canvas_shape is not None:
        canvas_h, canvas_w = canvas_shape[0], canvas_shape[1]
        x_seams, y_seams = seam_coords_from_tiles(tiles, canvas_w, canvas_h)

    # Buoc 1: xac dinh cac cap (i, j) DU DIEU KIEN de thu gop (lien ke
    # hinh hoc + [neu co tiles] gan mot seam thuc su).
    candidate_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            adjacent, seam_kind, gap_mid = _collinear_adjacent(survivors[i], survivors[j], gap_max, overlap_min)
            if not adjacent:
                continue
            if x_seams is not None:
                if seam_kind == "vertical_seam" and not _near_any_seam(gap_mid, x_seams, seam_margin):
                    continue
                if seam_kind == "horizontal_seam" and not _near_any_seam(gap_mid, y_seams, seam_margin):
                    continue
            candidate_pairs.append((i, j))

    # Buoc 2: union-find CHI tren cac cap da qua loc o Buoc 1, nhung chi
    # THUC SU hop nhat (union) neu khung bao hop thoa ran buoc hinh thai
    # hoc - neu khong, giu i va j tach biet (khong goi union).
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i, j in candidate_pairs:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        # danh gia khung bao hop cua CA HAI cum hien tai (khong chi i,j
        # rieng le) de rang buoc hinh thai hoc phan anh dung ket qua cuoi
        cluster_i = [k for k in range(n) if find(k) == ri]
        cluster_j = [k for k in range(n) if find(k) == rj]
        all_idx = cluster_i + cluster_j
        all_boxes = survivors[all_idx]
        union_box = [
            all_boxes[:, 0].min(),
            all_boxes[:, 1].min(),
            all_boxes[:, 2].max(),
            all_boxes[:, 3].max(),
        ]
        if _passes_morphological_constraint(union_box, max_merged_area_px2, max_merged_aspect_ratio):
            union(i, j)
        # neu khong thoa, BO QUA cap nay (khong gop) - vong lap tiep tuc
        # xet cac cap con lai, co the van gop duoc nhung cum khac hop le

    clusters = {}
    for i in range(n):
        clusters.setdefault(find(i), []).append(i)

    merged_boxes, merged_scores = [], []
    for members in clusters.values():
        member_boxes = survivors[members]
        merged_boxes.append(
            [
                member_boxes[:, 0].min(),
                member_boxes[:, 1].min(),
                member_boxes[:, 2].max(),
                member_boxes[:, 3].max(),
            ]
        )
        merged_scores.append(float(surv_scores[members].max()))

    return np.array(merged_boxes), np.array(merged_scores)


def hard_nms_indices(boxes, scores, iou_thresh=0.5):
    """Hard-NMS tieu chuan, tra ve chi so (indices) cac box giu lai -
    dung chung cho geometric_adjacency_merge va cac script ablation."""
    if len(boxes) == 0:
        return []
    idxs = np.argsort(-scores)
    keep = []
    suppressed = np.zeros(len(boxes), dtype=bool)
    for i in idxs:
        if suppressed[i]:
            continue
        keep.append(i)
        ious = _iou(boxes[i], boxes[idxs])
        suppressed[idxs[ious > iou_thresh]] = True
    return keep


def _single_pass_detect(model, image, conf):
    results = model.predict(image, verbose=False, device="cpu", conf=conf, max_det=3000)[0]
    boxes = np.array([b.xyxy[0].tolist() for b in results.boxes]) if len(results.boxes) else np.zeros((0, 4))
    scores = np.array([float(b.conf[0]) for b in results.boxes]) if len(results.boxes) else np.zeros((0,))
    return boxes, scores


def _tiled_pass_detect(model, image, window, overlap, conf, seam_margin=128.0):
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
    merged_boxes, merged_scores = geometric_adjacency_merge(
        all_boxes, all_scores, tiles=tiles, canvas_shape=(h, w), seam_margin=seam_margin
    )
    return merged_boxes, merged_scores, len(all_boxes), tiles


def run_tiled_detection(model, image, window=640, overlap=0.2, conf=0.25, seam_margin=128.0):
    """Chon chien luoc suy luan thich ung.

    LICH SU: ban dau ham nay chay CA single-pass LAN cat manh+Soft-NMS roi
    giu lai chien luoc cho nhieu phat hien hon, vi thuc nghiem Muc 4.3 (voi
    Hard/Soft-NMS/WBF) cho thay cat manh LUON dem du so voi single-pass -
    "nhieu hon" dong nghia "te hon", nen phai dung so sanh nay de phong ve.

    Sau khi nang cap co che hop nhat sang Geometric-Adjacency co gioi han
    duong bien + rang buoc hinh thai hoc (xem geometric_adjacency_merge),
    thuc nghiem lai tren cung bo ablation cho thay cat manh + Geometric-
    Adjacency VUOT QUA single-pass o CA HAI muc mat do thu nghiem (MAE
    6,5 so 12,8 o 2x2; 10,9 so 26,8 o 3x3 - xem outputs/benchmark/
    ablation_*_fixed.json), nen khong con can "phong ve" bang cach so
    sanh so luong nua - cat manh duoc dung truc tiep cho moi anh lon hon
    1 patch. LUU Y: ket qua nay dua tren canvas mosaic tong hop (controlled
    density stress-test, xem Muc 4.3/5.4 bai bao), CHUA duoc xac thuc tren
    anh goc do phan giai cao chup truc tiep tu camera dien thoai - neu
    hanh vi thuc te khac biet dang ke, khoi phuc lai so sanh song song
    voi single-pass lam phuong an du phong."""
    h, w = image.shape[:2]
    if h <= window and w <= window:
        boxes, scores = _single_pass_detect(model, image, conf)
        return boxes, scores, len(boxes), [(0, 0, w, h)], "single_pass"

    tiled_boxes, tiled_scores, tiled_raw, tiles = _tiled_pass_detect(
        model, image, window, overlap, conf, seam_margin=seam_margin
    )

    if len(tiled_boxes) == 0:
        # phuong an du phong an toan: tiling khong phat hien duoc gi (vd loi
        # mo hinh tren mot manh), thu lai single-pass thay vi tra ve rong
        sp_boxes, sp_scores = _single_pass_detect(model, image, conf)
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

    LUU Y: he so k phai duoc do lai cho moi thiet lap camera/khoang cach
    chup cu the (khong co gia tri pho quat)."""
    if reference_length_px <= 0:
        raise ValueError("reference_length_px phai > 0")
    return reference_length_mm / reference_length_px


def px_to_mm(length_px, k):
    """Quy doi chieu dai tu pixel sang mm: Length_mm = length_px * k."""
    return length_px * k


def detect_aruco_scale(img, marker_length_mm, dict_type=cv2.aruco.DICT_4X4_50):
    """Tu dong do he so quy doi k (mm/px) tu mot the ArUco vuong dat trong
    khung hinh, thay vi nhap tay reference_length_px. Dung cv2.aruco de
    phat hien 4 goc marker, lay trung binh do dai 4 canh lam reference_length_px
    roi goi calibrate_px_to_mm. Xem cong thuc (8)-(9), Muc 3.7 bai bao.

    Tra ve (k, marker_id) neu phat hien duoc, hoac (None, None) neu khong
    co marker nao trong anh.

    LUU Y QUAN TRONG: ham nay chua duoc kiem chung bang anh thuc te co
    gan vat chuan trong nghien cuu hien tai (bo du lieu Roboflow dung de
    danh gia pipeline khong co ArUco marker trong khung hinh) - day la
    han che duoc neu ro o Muc 5.4 va huong phat trien o Muc 6.2."""
    dictionary = cv2.aruco.getPredefinedDictionary(dict_type)
    detector_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, detector_params)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(corners) == 0:
        return None, None

    marker_corners = corners[0][0]  # (4, 2): toa do 4 goc marker dau tien phat hien duoc
    side_lengths = [
        float(np.linalg.norm(marker_corners[i] - marker_corners[(i + 1) % 4])) for i in range(4)
    ]
    reference_length_px = float(np.mean(side_lengths))
    k = calibrate_px_to_mm(reference_length_px, marker_length_mm)
    first_id = ids[0]
    marker_id = int(first_id[0]) if hasattr(first_id, "__len__") else int(first_id)
    return k, marker_id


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

    boxes, scores, num_raw, tiles, strategy = run_tiled_detection(
        model, img, window=tiling_window, overlap=tiling_overlap, conf=conf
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
