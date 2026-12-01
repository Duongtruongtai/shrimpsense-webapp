"""Ve so do khoi quy trinh he thong (4 module: Tiling -> Inference -> Merge
-> Rotation-invariant sizing) dung lam Hinh 1 trong bao cao.

Thiet ke theo quy chuan Scopus Q1 (xem scripts/qstyle.py): bang mau khoa
hoc gioi han 3-4 mau, font Arial co dau tieng Viet day du, khong nhung
caption vao trong anh (caption dat trong tai lieu Word)."""
import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

import qstyle as qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "charts")
os.makedirs(OUT, exist_ok=True)


def box(ax, xy, w, h, text, fc, ec, fontsize=8.5, text_color="#1A1A1A"):
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.6, edgecolor=ec, facecolor=fc
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, color=text_color, wrap=True)


def arrow(ax, start, end, color="#333333"):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5, mutation_scale=14))


def main():
    fig, ax = plt.subplots(figsize=(qs.COL2_W_IN, 7.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 9)
    ax.axis("off")

    gray_ec, gray_fc = qs.NEUTRAL_GRAY, "#F0F0F0"
    navy_ec, navy_fc = qs.SLATE_BLUE, qs.LIGHT_FILL
    amber_ec, amber_fc = "#C77D1E", "#FDEBD3"
    emerald_ec, emerald_fc = qs.EMERALD, "#E3F4F1"

    # Input (căn tâm thẳng hàng với cột Module 1-4, center x = 2.8)
    box(ax, (1.3, 7.8), 3.0, 0.8, "Ảnh đầu vào\n(điện thoại gắn cố định\ntại trạm chụp biên)", fc=gray_fc, ec=gray_ec)

    # Module 1
    box(
        ax, (0.3, 6.3), 5.0, 1.1,
        "MODULE 1: Sinh lưới cửa sổ trượt chồng lấp\nS = 640 px, α = 0,2 → stride = 512 px",
        fc=navy_fc, ec=navy_ec,
    )
    box(
        ax, (6.0, 7.1), 5.2, 0.7,
        "Nếu H, W ≤ 640: bỏ qua cắt mảnh,\nchạy trực tiếp một lượt (Module 2)",
        fc=gray_fc, ec=gray_ec, fontsize=8,
    )

    # Module 2
    box(
        ax, (0.3, 4.8), 5.0, 1.1,
        "MODULE 2: Suy luận YOLOv8n/YOLOv11n\ntrên từng mảnh P_k (640×640)",
        fc=amber_fc, ec=amber_ec,
    )

    # Module 3
    box(
        ax, (0.3, 3.3), 5.0, 1.3,
        "MODULE 3: x_global = x_local + x0_k;\nGeometric-Adjacency (seam-restricted +\nràng buộc hình thái học) khử trùng lặp,\nphi IoU — thay Hard/Soft-NMS/WBF",
        fc=navy_fc, ec=navy_ec, fontsize=7.8,
    )

    # Module 4
    box(
        ax, (0.3, 1.5), 5.0, 1.5,
        "MODULE 4: Đo kích thước bất biến\ngóc xoay (Otsu + cv2.minAreaRect)\n→ phân loại Nhỏ/Vừa/Lớn + CV%",
        fc=emerald_fc, ec=emerald_ec,
    )

    # Edge deployment eval branch (dung lai bang mau Amber de khong vuot qua 4 mau)
    box(
        ax, (6.0, 3.3), 5.2, 3.6,
        "ĐÁNH GIÁ TRIỂN KHAI EDGE\n\n"
        "Export PyTorch FP32 → ONNX FP16 → ONNX INT8\n\n"
        "Đo: kích thước file, độ trễ CPU,\nmAP50 / mAP50-95 trên tập test độc lập\ncho cả 3 mức lượng tử hóa × 2 mô hình\n\n"
        "→ Phân tích đánh đổi kích thước/\ntốc độ/độ chính xác",
        fc=amber_fc, ec=amber_ec, fontsize=8.5,
    )

    # Output
    box(
        ax, (0.3, 0.2), 10.9, 1.0,
        "OUTPUT: Số lượng đếm được, phân loại kích thước (Nhỏ/Vừa/Lớn),\n"
        "ảnh minh họa khung xoay, CV% độ đồng đều → Web App (PWA, chạy client-side\n"
        "qua ONNX Runtime Web ngay trên trình duyệt của Edge PC tại trạm chụp biên)",
        fc="#FFF2CC", ec="#B8860B", fontsize=8.5,
    )

    arrow(ax, (2.8, 7.8), (2.8, 7.4))
    arrow(ax, (2.8, 6.3), (2.8, 5.9))
    arrow(ax, (2.8, 4.8), (2.8, 4.6))
    arrow(ax, (2.8, 3.3), (2.8, 3.0))
    arrow(ax, (2.8, 1.5), (2.8, 1.2))
    arrow(ax, (8.6, 3.3), (8.6, 1.2))

    fig.tight_layout()
    out_path = os.path.join(OUT, "pipeline_diagram_v2.png")
    fig.savefig(out_path, dpi=qs.DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
