"""
Ve cac bieu do dung cho bao cao (params/FLOPs/latency, phan bo kich thuoc,
duong cong huan luyen mAP) tu du lieu da co san (results.csv, benchmark
csv, nhan Dataset/*/labels). Luu anh PNG vao outputs/charts/.

Thiet ke theo quy chuan Scopus Q1 (xem scripts/qstyle.py).

Chay: python scripts/make_charts.py
"""
import csv
import glob
import os

import matplotlib.pyplot as plt
import numpy as np

import qstyle as qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "charts")
os.makedirs(OUT, exist_ok=True)


def load_benchmark_csv():
    path = os.path.join(ROOT, "outputs", "benchmark", "model_benchmark.csv")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chart_model_comparison(rows):
    """Hinh 7: so sanh params / GFLOPs / dung luong file / do tre CPU
    giua YOLOv8n va YOLOv11n, 4 panel danh nhan (a)-(d)."""
    names = [r["model"] for r in rows]
    colors = [qs.MODEL_COLORS.get(n, qs.SLATE_BLUE) for n in names]
    metrics = [
        ("params", "Số tham số", 1e6, "Triệu tham số"),
        ("gflops", "GFLOPs", 1, "GFLOPs"),
        ("file_size_mb", "Kích thước file (MB)", 1, "MB"),
        ("cpu_latency_ms", "Độ trễ CPU (ms)", 1, "ms"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(qs.COL2_W_IN, 3.0))
    for i, (ax, (key, title, div, ylabel)) in enumerate(zip(axes, metrics)):
        vals = [float(r[key]) / div for r in rows]
        bars = ax.bar(names, vals, color=colors, edgecolor="#1A1A1A", linewidth=0.6)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        qs.panel_label(ax, "abcd"[i], loc=(-0.15, 1.12))
    fig.suptitle("So sánh YOLOv8n và YOLOv11n: chi phí tính toán và tốc độ suy luận", fontsize=10.5, y=0.98)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.72, bottom=0.14, wspace=0.65)
    out_path = os.path.join(OUT, "model_comparison.png")
    fig.savefig(out_path, dpi=qs.DPI)
    plt.close(fig)
    print("Saved:", out_path)


def polygon_area(coords):
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) / 2.0


def parse_line_area(parts):
    n = len(parts)
    if n == 5:
        w, h = float(parts[3]), float(parts[4])
        return w * h
    if n >= 7 and n % 2 == 1:
        coords = list(map(float, parts[1:]))
        return polygon_area(coords)
    return None


def load_all_areas():
    areas = []
    for split in ["train", "valid", "test"]:
        label_dir = os.path.join(ROOT, "Dataset", split, "labels")
        for f in glob.glob(os.path.join(label_dir, "*.txt")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    a = parse_line_area(parts)
                    if a is not None:
                        areas.append(a)
    return np.array(areas)


def chart_size_distribution():
    """Hinh 5: thay the bieu do tron (vo nghia vi tam phan vi luon chia
    dung 3 phan bang nhau) bang histogram phan bo dien tich thuc te, co
    hai duong nguong tam phan vi chong len - the hien ca hinh dang phan
    bo lan vi tri nguong phan loai."""
    areas = load_all_areas()
    n = len(areas)
    p33, p66 = np.percentile(areas, [33.33, 66.67])
    x_clip = np.percentile(areas, 99.5)  # cat duoi 0.5% gia tri ngoai lai o duoi de xem ro vung mat do cao

    fig, ax = plt.subplots(figsize=(qs.COL1_W_IN * 1.35, 3.6))
    ax.hist(areas[areas <= x_clip], bins=80, color=qs.SLATE_BLUE, edgecolor="white", linewidth=0.3, alpha=0.9)
    ax.axvline(p33, color=qs.CRIMSON, linestyle="--", linewidth=1.4, label=f"Ngưỡng Nhỏ/Vừa = {p33:.4f}")
    ax.axvline(p66, color=qs.EMERALD, linestyle="--", linewidth=1.4, label=f"Ngưỡng Vừa/Lớn = {p66:.4f}")
    ax.set_xlabel("Diện tích khung bao chuẩn hóa (tỉ lệ trên patch 640×640)")
    ax.set_ylabel("Số lượng nhãn")
    n_str = f"{n:,}".replace(",", ".")
    ax.set_title(f"Phân bố diện tích tôm giống theo nhãn huấn luyện\n(n = {n_str}, đã cắt 0.5% ngoại lai đuôi phân bố)", fontsize=9.5)
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path = os.path.join(OUT, "size_distribution.png")
    fig.savefig(out_path, dpi=qs.DPI)
    plt.close(fig)
    print("Saved:", out_path, f"(n={n}, p33={p33:.6f}, p66={p66:.6f})")


def chart_training_curves():
    for tag, folder in [("YOLOv8n", "Tôm V8"), ("YOLOv11n", "Tôm V11")]:
        path = os.path.join(ROOT, folder, "results.csv")
        epochs, map50, map5095, precision, recall = [], [], [], [], []
        with open(path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row = {k.strip(): v for k, v in row.items()}
                epochs.append(int(float(row["epoch"])))
                map50.append(float(row["metrics/mAP50(B)"]))
                map5095.append(float(row["metrics/mAP50-95(B)"]))
                precision.append(float(row["metrics/precision(B)"]))
                recall.append(float(row["metrics/recall(B)"]))

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, map50, label="mAP50", color=qs.SLATE_BLUE)
        ax.plot(epochs, map5095, label="mAP50-95", color=qs.EMERALD)
        ax.plot(epochs, precision, label="Precision", color=qs.AMBER, alpha=0.8)
        ax.plot(epochs, recall, label="Recall", color=qs.CRIMSON, alpha=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Giá trị")
        ax.set_title(f"Đường cong huấn luyện - {tag}")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        out_path = os.path.join(OUT, f"training_curve_{tag}.png")
        fig.savefig(out_path, dpi=qs.DPI)
        plt.close(fig)
        print("Saved:", out_path)


def main():
    rows = load_benchmark_csv()
    chart_model_comparison(rows)
    chart_size_distribution()
    chart_training_curves()


if __name__ == "__main__":
    main()
