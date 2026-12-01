"""
Benchmark lượng tử hóa đa nền tảng phần cứng (Cross-Platform Hardware-Aware
Quantization Benchmark) - giải quyết Checklist 3: thay vì chỉ đo trên MỘT
CPU x86, script này chạy GIỐNG HỆT trên bất kỳ máy nào (Windows/macOS/
Linux, Intel/AMD/Apple Silicon) và dùng onnxruntime.InferenceSession TRỰC
TIẾP với danh sách Execution Provider ưu tiên theo thứ tự, để THỰC SỰ
tận dụng NPU/GPU chuyên dụng nếu máy có (CoreML trên Apple Silicon,
CUDA/DirectML trên GPU rời) - khác với scripts/export_onnx_benchmark.py
và benchmark_models.py vốn luôn ép buộc device="cpu" qua Ultralytics.

QUAN TRỌNG: yêu cầu bản ONNX FP32/FP16/INT8 đã có sẵn trong
webapp/app/models/ (đã export tu YOLOv11n/YOLOv8n). Script KHONG train
lai hay export lai mAP - do chinh xac (mAP50) khong phu thuoc phan cung,
chi do_LAI o 1 may la du (da co trong Bang 1/5 bai bao); script nay CHI
do lai do tre (latency) va ghi lai provider thuc su duoc dung tren TUNG
may.

Chay GIONG HET tren moi may (Windows PC, iMac, AMD Mini PC...):
    python scripts/cross_platform_quant_benchmark.py

Ket qua luu vao outputs/benchmark/cross_platform_<hostname>_<platform>.json
- dat ten file tu dong theo may dang chay, khong bi ghi de giua cac may.
Sau khi chay xong tren ca 3 may, gui lai 3 file JSON de tong hop vao bai bao.
"""
import json
import os
import platform
import socket
import time

import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "webapp", "app", "models")

# Thu tu uu tien Execution Provider: dat cac EP phan cung chuyen dung LEN
# TRUOC CPUExecutionProvider. onnxruntime se tu dong chon EP dau tien kha
# dung trong danh sach nay cho tung node/op (fallback ve CPU cho cac op
# khong duoc EP do ho tro).
PROVIDER_PRIORITY = [
    "CoreMLExecutionProvider",  # Apple Silicon Neural Engine (macOS)
    "CUDAExecutionProvider",  # NVIDIA GPU
    "TensorrtExecutionProvider",  # NVIDIA GPU (TensorRT, nhanh hon CUDA EP thuan neu co)
    "DmlExecutionProvider",  # DirectML - GPU tren Windows (AMD/Intel/NVIDIA)
    "ROCMExecutionProvider",  # AMD GPU tren Linux (ROCm)
    "CPUExecutionProvider",  # fallback pho quat, luon co san
]

MODEL_FILES = {
    "YOLOv8n": {
        "PyTorch FP32": None,  # do rieng qua benchmark_models.py (khong phai .onnx)
        "ONNX FP32": os.path.join(MODELS_DIR, "yolov8n_best.onnx") if os.path.exists(os.path.join(MODELS_DIR, "yolov8n_best.onnx")) else None,
        "ONNX FP16": os.path.join(MODELS_DIR, "yolov8n_best_fp16.onnx"),
        "ONNX INT8": os.path.join(MODELS_DIR, "yolov8n_best_int8.onnx"),
    },
    "YOLOv11n": {
        "ONNX FP32": os.path.join(MODELS_DIR, "yolo11n_best.onnx") if os.path.exists(os.path.join(MODELS_DIR, "yolo11n_best.onnx")) else None,
        "ONNX FP16": os.path.join(MODELS_DIR, "yolo11n_best_fp16.onnx"),
        "ONNX INT8": os.path.join(MODELS_DIR, "yolo11n_best_int8.onnx"),
    },
}


def get_machine_info():
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
    }


def benchmark_session(onnx_path, warmup=5, iters=30):
    import numpy as np

    available = ort.get_available_providers()
    requested_providers = [p for p in PROVIDER_PRIORITY if p in available]
    if not requested_providers:
        requested_providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(onnx_path, providers=requested_providers)
    actual_providers = session.get_providers()

    input_meta = session.get_inputs()[0]
    input_shape = [d if isinstance(d, int) else 1 for d in input_meta.shape]
    dummy = np.random.rand(*input_shape).astype(np.float32)
    input_name = input_meta.name

    for _ in range(warmup):
        session.run(None, {input_name: dummy})

    t0 = time.perf_counter()
    for _ in range(iters):
        session.run(None, {input_name: dummy})
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) / iters * 1000

    return {
        "requested_providers": requested_providers,
        "actual_providers": actual_providers,
        "latency_ms": round(latency_ms, 3),
        "file_size_mb": round(os.path.getsize(onnx_path) / (1024 * 1024), 3),
    }


def main():
    machine_info = get_machine_info()
    print("=== Thong tin may ===")
    for k, v in machine_info.items():
        print(f"  {k}: {v}")
    print()

    results = []
    for model_name, formats in MODEL_FILES.items():
        for fmt_name, path in formats.items():
            if path is None or not os.path.exists(path):
                print(f"[BO QUA] {model_name} / {fmt_name}: khong tim thay file {path}")
                continue
            print(f"--- {model_name} / {fmt_name} ---")
            r = benchmark_session(path)
            r["model"] = model_name
            r["format"] = fmt_name
            results.append(r)
            print(f"  latency={r['latency_ms']} ms  size={r['file_size_mb']} MB  "
                  f"actual_providers={r['actual_providers']}")

    out_dir = os.path.join(ROOT, "outputs", "benchmark")
    os.makedirs(out_dir, exist_ok=True)
    safe_host = "".join(c if c.isalnum() else "_" for c in machine_info["hostname"])
    safe_plat = "".join(c if c.isalnum() else "_" for c in platform.system())
    out_path = os.path.join(out_dir, f"cross_platform_{safe_host}_{safe_plat}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"machine_info": machine_info, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nDa luu: {out_path}")
    print("Gui file nay lai de tong hop vao Bang so sanh da nen tang trong bai bao.")


if __name__ == "__main__":
    main()
