"""Hinh minh hoa gioi han pham vi mat do: anh goc (a) va ket qua chay thang
pipeline production hien tai (b) tren mot thau tom giong mat do cuc cao
(hang tram-nghin ca the), ngoai pham vi da xac thuc o Muc 4.3 (13-33 con/anh).
Dung lam Hinh 10 trong bao cao (xem Muc 5.4)."""
import base64
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "webapp"))
sys.path.append(os.path.dirname(ROOT))  # khi chay tu research/ trong repo shrimpsense-webapp
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import qstyle as qs
from app.core_pipeline import analyze_image

OUT = os.path.join(ROOT, "outputs", "charts")
os.makedirs(OUT, exist_ok=True)

SRC = os.path.join(
    ROOT, "data_tom", "tom_mat_do_day",
    "1792310998409_2326017435290524745_2326017435290524745_a6be9d5f2b31825893fd69f67545b29a.jpg",
)

with open(SRC, "rb") as f:
    img_bytes = f.read()
result = analyze_image(img_bytes)
total = result["total_count"]

raw_rgb = np.array(Image.open(SRC).convert("RGB"))
annotated_bgr = cv2.imdecode(np.frombuffer(base64.b64decode(result["annotated_image_base64"]), dtype=np.uint8), cv2.IMREAD_COLOR)
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

fig, axes = plt.subplots(1, 2, figsize=(qs.COL2_W_IN, qs.COL2_W_IN * 0.62))

axes[0].imshow(raw_rgb)
axes[0].set_title("Ảnh gốc: thau tôm giống mật độ cực cao", pad=16)
axes[0].axis("off")
qs.panel_label(axes[0], "a", loc=(-0.08, 1.14))

axes[1].imshow(annotated_rgb)
axes[1].set_title(f"Pipeline production chạy thẳng (Tổng đếm được: {total})", pad=16)
axes[1].axis("off")
qs.panel_label(axes[1], "b", loc=(-0.08, 1.14))

fig.tight_layout()
out_path = os.path.join(OUT, "dense_density_limitation.png")
fig.savefig(out_path, dpi=qs.DPI, bbox_inches="tight")
plt.close(fig)
print("Saved:", out_path, "total_count=", total, "raw_before_merge=", result["num_raw_detections_before_merge"])
