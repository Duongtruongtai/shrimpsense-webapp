"""
Ve lai Hinh 6 (dung luong + do tre theo muc luong tu hoa) va Hinh 8
(diem hieu suat trien khai tong hop) tu du lieu da co san trong
outputs/benchmark/quantization_comparison.json va efficiency_score.json.

Thiet ke theo quy chuan Scopus Q1 (xem scripts/qstyle.py). Chi dung 3
dinh dang khop voi Bang 5 trong bai bao: PyTorch FP32, ONNX FP16, ONNX
INT8 (bo qua dong ONNX FP32 phu trong file json, khong xuat hien trong
bang so lieu chinh thuc cua bai bao).

Chay: python scripts/make_quant_efficiency_charts.py
"""
import json
import os

import matplotlib.pyplot as plt

import qstyle as qs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "charts")
BENCH = os.path.join(ROOT, "outputs", "benchmark")
os.makedirs(OUT, exist_ok=True)

FORMATS_KEEP = ["PyTorch FP32", "ONNX FP16", "ONNX INT8"]
FORMAT_LABEL = {"PyTorch FP32": "FP32", "ONNX FP16": "FP16", "ONNX INT8": "INT8"}
MODELS = ["YOLOv8n", "YOLOv11n"]


def chart_quantization():
    with open(os.path.join(BENCH, "quantization_comparison.json"), encoding="utf-8") as f:
        rows = json.load(f)
    by_model = {m: {r["format"]: r for r in rows if r["model"] == m} for m in MODELS}

    fig, axes = plt.subplots(1, 2, figsize=(qs.COL2_W_IN * 0.8, 3.6))
    x = range(len(MODELS))
    width = 0.26

    panels = [
        (axes[0], "size_mb", "Kích thước file (MB)", "a"),
        (axes[1], "latency_ms", "Độ trễ suy luận CPU (ms)", "b"),
    ]
    legend_handles = []
    for ax, key, title, label in panels:
        panel_max = max(by_model[m][fmt][key] for m in MODELS for fmt in FORMATS_KEEP)
        for i, fmt in enumerate(FORMATS_KEEP):
            vals = [by_model[m][fmt][key] for m in MODELS]
            pos = [xi + (i - 1) * width for xi in x]
            bars = ax.bar(pos, vals, width=width, color=qs.QUANT_COLORS[FORMAT_LABEL[fmt]], label=FORMAT_LABEL[fmt],
                           edgecolor="#1A1A1A", linewidth=0.6)
            if ax is axes[0]:
                legend_handles.append(bars)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, panel_max * 1.18)
        ax.set_xticks(list(x))
        ax.set_xticklabels(MODELS)
        ax.set_title(title, fontsize=9.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        qs.panel_label(ax, label, loc=(-0.12, 1.12))
    fig.legend(legend_handles, [FORMAT_LABEL[f] for f in FORMATS_KEEP], loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.8))
    fig.suptitle("So sánh mức lượng tử hóa: kích thước file và độ trễ suy luận (CPU x86)", fontsize=10, y=0.97)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.62, bottom=0.12, wspace=0.3)
    out_path = os.path.join(OUT, "quantization_comparison.png")
    fig.savefig(out_path, dpi=qs.DPI)
    plt.close(fig)
    print("Saved:", out_path)


def chart_efficiency_score():
    with open(os.path.join(BENCH, "efficiency_score.json"), encoding="utf-8") as f:
        scores = json.load(f)
    names = list(scores.keys())
    vals = [scores[n] for n in names]
    colors = [qs.MODEL_COLORS.get(n, qs.SLATE_BLUE) for n in names]

    fig, ax = plt.subplots(figsize=(qs.COL1_W_IN * 1.15, 3.6))
    bars = ax.bar(names, vals, color=colors, width=0.5, edgecolor="#1A1A1A", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    best_idx = vals.index(max(vals))
    bars[best_idx].set_linewidth(1.8)
    bars[best_idx].set_edgecolor(qs.EMERALD)
    ax.set_ylabel("Điểm hiệu suất triển khai (E_score)")
    ax.set_title("Điểm hiệu suất triển khai ES\n(cao hơn = tối ưu hơn)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path = os.path.join(OUT, "efficiency_score.png")
    fig.savefig(out_path, dpi=qs.DPI)
    plt.close(fig)
    print("Saved:", out_path)


def main():
    chart_quantization()
    chart_efficiency_score()


if __name__ == "__main__":
    main()
