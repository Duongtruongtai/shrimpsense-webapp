"""
Export YOLOv8n va YOLOv11n sang ONNX, so sanh kich thuoc file va latency
CPU giua PyTorch (.pt) va ONNX Runtime (.onnx) - buoc toi uu dau tien cho
huong Edge AI (giam kich thuoc / tang toc do suy luan truoc khi luong tu
hoa INT8 hoac chuyen sang TFLite/NCNN cho thiet bi di dong that).

Chay: python scripts/export_onnx_benchmark.py
"""
import csv
import glob
import os
import time

from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODELS = {
    "YOLOv8n": os.path.join(ROOT, "Tôm V8", "best.pt"),
    "YOLOv11n": os.path.join(ROOT, "Tôm V11", "best.pt"),
}


def benchmark_latency(predict_fn, warmup=3, iters=20):
    for _ in range(warmup):
        predict_fn()
    t0 = time.time()
    for _ in range(iters):
        predict_fn()
    t1 = time.time()
    return (t1 - t0) / iters * 1000


def main():
    sample_img = sorted(glob.glob(os.path.join(ROOT, "Dataset", "valid", "images", "*.jpg")))[0]
    rows = []

    for name, pt_path in MODELS.items():
        print(f"--- {name} ---")
        pt_model = YOLO(pt_path)
        pt_latency = benchmark_latency(lambda: pt_model.predict(sample_img, verbose=False, device="cpu"))
        pt_size_mb = os.path.getsize(pt_path) / (1024 * 1024)

        onnx_path = pt_model.export(format="onnx", imgsz=640, simplify=True, dynamic=False)
        onnx_model = YOLO(onnx_path)
        onnx_latency = benchmark_latency(lambda: onnx_model.predict(sample_img, verbose=False, device="cpu"))
        onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)

        rows.append(
            {
                "model": name,
                "format": "PyTorch (.pt)",
                "file_size_mb": round(pt_size_mb, 3),
                "cpu_latency_ms": round(pt_latency, 2),
            }
        )
        rows.append(
            {
                "model": name,
                "format": "ONNX",
                "file_size_mb": round(onnx_size_mb, 3),
                "cpu_latency_ms": round(onnx_latency, 2),
            }
        )
        print(rows[-2])
        print(rows[-1])

    out_dir = os.path.join(ROOT, "outputs", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "onnx_comparison.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Da luu: {out_path}")


if __name__ == "__main__":
    main()
