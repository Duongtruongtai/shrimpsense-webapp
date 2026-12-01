"""
Do thong so trien khai (params, GFLOPs, kich thuoc file, latency CPU) cho
YOLOv8n va YOLOv11n da train, luu bang ket qua ra outputs/benchmark/.

Luu y: latency o day do tren CPU cua may phat trien (khong phai thiet bi
edge that su) - dung nhu mot proxy ban dau. Neu co Raspberry Pi / dien
thoai / Jetson, nen chay lai script tuong tu tren thiet bi do de co so
lieu dai dien cho de tai "Edge AI tren thiet bi gia re".

Chay: python scripts/benchmark_models.py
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


def get_model_info(model):
    """Bat log cua Ultralytics de lay dung so 'layers' theo cach dem cua ho
    (vd. '129 layers' cho YOLOv8n), thay vi dem module long nhau tho."""
    import logging
    import re

    from ultralytics.utils import LOGGER

    captured = []

    class _Capture(logging.Handler):
        def emit(self, record):
            captured.append(record.getMessage())

    handler = _Capture()
    LOGGER.addHandler(handler)
    try:
        model.info(detailed=False, verbose=True)
    finally:
        LOGGER.removeHandler(handler)

    text = " ".join(captured)
    layers = params = gflops = None
    m = re.search(r"([\d,]+)\s+layers", text)
    if m:
        layers = int(m.group(1).replace(",", ""))
    m = re.search(r"([\d,]+)\s+parameters", text)
    if m:
        params = int(m.group(1).replace(",", ""))
    m = re.search(r"([\d.]+)\s+GFLOPs", text)
    if m:
        gflops = float(m.group(1))

    if params is None:
        params = sum(p.numel() for p in model.model.parameters())
    if gflops is None:
        from ultralytics.utils.torch_utils import get_flops

        gflops = round(get_flops(model.model, imgsz=640), 2)
    return layers, params, gflops


def benchmark_latency(model, img_path, warmup=3, iters=20):
    for _ in range(warmup):
        model.predict(img_path, verbose=False, device="cpu")
    t0 = time.time()
    for _ in range(iters):
        model.predict(img_path, verbose=False, device="cpu")
    t1 = time.time()
    avg_ms = (t1 - t0) / iters * 1000
    return avg_ms


def main():
    sample_img = sorted(glob.glob(os.path.join(ROOT, "Dataset", "valid", "images", "*.jpg")))[0]
    rows = []
    for name, path in MODELS.items():
        model = YOLO(path)
        layers, params, gflops = get_model_info(model)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        latency_ms = benchmark_latency(model, sample_img)
        rows.append(
            {
                "model": name,
                "layers": layers,
                "params": params,
                "gflops": gflops,
                "file_size_mb": round(size_mb, 3),
                "cpu_latency_ms": round(latency_ms, 2),
                "cpu_fps": round(1000 / latency_ms, 2),
            }
        )
        print(rows[-1])

    out_dir = os.path.join(ROOT, "outputs", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "model_benchmark.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Da luu: {out_path}")


if __name__ == "__main__":
    main()
