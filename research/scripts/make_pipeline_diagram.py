"""Ve so do khoi quy trinh he thong (tu ve, khong vi pham ban quyen) de dung
lam Hinh 1 trong bao cao - tuong tu Figure 2 cua bai tham khao nhung phan
anh dung pipeline cua du an nay (2 model + nhanh phan loai kich thuoc +
danh gia edge)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "charts")
os.makedirs(OUT, exist_ok=True)


def box(ax, xy, w, h, text, fc="#EAF2FB", ec="#2C5F8A"):
    rect = mpatches.FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.4, edgecolor=ec, facecolor=fc
    )
    ax.add_patch(rect)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=9, wrap=True)


def arrow(ax, start, end):
    ax.annotate(
        "", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.4, mutation_scale=14)
    )


def main():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8)
    ax.axis("off")

    box(ax, (0.4, 6.6), 2.6, 1.0, "Anh goc tom giong\n(camera / dien thoai)")
    box(ax, (3.6, 6.6), 2.6, 1.0, "Cat patch 640x640\n(region segmentation)")
    box(ax, (6.8, 6.6), 3.8, 1.0, "Du lieu train/valid/test\n4.140 / 386 / 197 anh")

    box(ax, (0.4, 4.8), 3.5, 1.1, "Huan luyen YOLOv8n", fc="#FDEBD3", ec="#C77D1E")
    box(ax, (4.3, 4.8), 3.5, 1.1, "Huan luyen YOLOv11n", fc="#FDEBD3", ec="#C77D1E")

    box(ax, (0.4, 3.0), 3.5, 1.1, "Danh gia mAP/Precision/Recall\ntren tap test doc lap")
    box(ax, (4.3, 3.0), 3.5, 1.1, "Do params / GFLOPs /\nkich thuoc file / latency CPU")
    box(ax, (8.2, 3.0), 2.4, 1.1, "Export ONNX\n+ so sanh")

    box(ax, (0.4, 1.2), 3.9, 1.1, "Nhanh phan loai kich thuoc\n(dien tich box -> nho/vua/lon)", fc="#E4F5E1", ec="#2E8B3D")
    box(ax, (4.6, 1.2), 6.0, 1.1, "Bao cao ket qua: so luong dem duoc,\nphan bo kich thuoc, khuyen nghi kien truc trien khai Edge AI", fc="#F7E7F7", ec="#7A3E8C")

    arrow(ax, (1.7, 6.6), (1.7, 5.9))
    arrow(ax, (3.0, 7.1), (3.6, 7.1))
    arrow(ax, (6.2, 7.1), (6.8, 7.1))

    arrow(ax, (8.7, 6.6), (2.15, 5.9))
    arrow(ax, (8.7, 6.6), (6.05, 5.9))

    arrow(ax, (2.15, 4.8), (2.15, 4.1))
    arrow(ax, (6.05, 4.8), (6.05, 4.1))

    arrow(ax, (2.15, 3.0), (2.35, 2.3))
    arrow(ax, (6.05, 3.0), (6.05, 2.3))

    arrow(ax, (3.9, 3.55), (4.3, 3.55))
    arrow(ax, (7.8, 3.55), (8.2, 3.55))

    arrow(ax, (4.3, 1.75), (4.6, 1.75))
    arrow(ax, (6.05, 3.0), (7.6, 2.3))

    fig.suptitle("Hinh 1. So do quy trinh he thong ShrimpSense", fontsize=11, y=0.02)
    fig.tight_layout()
    out_path = os.path.join(OUT, "pipeline_diagram.png")
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
