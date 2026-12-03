---
title: ShrimpSense
emoji: 🦐
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
---

# ShrimpSense — Quản lý hồ giống & đếm tôm giống bằng AI (PWA cho iPhone)

## Phần nghiên cứu

Mã nguồn thực nghiệm, tham số và file kết quả của bài báo **"ShrimpSense: Pipeline Edge AI đếm và đo
kích thước tôm giống bất biến góc xoay tại trạm chụp biên"** (Tạp chí Khoa học Lạc Hồng) nằm trong thư mục
[`research/`](research/README.md). Xem [`research/README.md`](research/README.md).

> **Deploy trên Hugging Face Spaces (khuyến nghị thay cho Render free):**
> Render free chỉ có 512MB RAM, không đủ cho PyTorch + Ultralytics YOLO khi
> suy luận ảnh thật — server bị kill (OOM) và trả lỗi 502 mỗi khi nhận
> ảnh. Hugging Face Spaces (SDK Docker, tier CPU Basic miễn phí) cấp 16GB
> RAM, dùng đúng `Dockerfile` hiện có của repo, không cần sửa code. Tạo
> Space mới tại huggingface.co/new-space, chọn SDK "Docker", mục "Sync
> with a GitHub repository" trỏ vào repo này — Space sẽ tự build lại mỗi
> khi có commit mới trên `main`, giống hệt cách Render đang hoạt động.

Web app đếm và phân loại kích thước tôm giống bằng YOLOv11n, tích hợp quản
lý hồ giống (thêm/xóa hồ, lịch sử thả giống), đóng gói dạng Progressive
Web App để cài lên iPhone như một ứng dụng thật (không cần App Store).

## Model sản xuất: YOLOv11n (đã kiểm chứng, không còn cho chọn giữa 2 model)

Sau khi test thực nghiệm trên cả tập test lẫn ảnh thật ngoài dataset,
**YOLOv11n được chốt làm model duy nhất** dùng trong app (không còn
dropdown chọn YOLOv8n/YOLOv11n như bản trước):

| Tiêu chí | YOLOv8n | YOLOv11n |
|---|---|---|
| mAP50 (tập test) | 96,66% | 96,52% |
| mAP50-95 (tập test) | 67,55% | **67,81%** |
| Tham số / GFLOPs | 3,01M / 8,2 | **2,59M / 6,5** (nhẹ hơn) |
| Số cá thể phát hiện trên ảnh thật ngoài dataset, ở điểm vận hành tối ưu của mỗi model | 245 (imgsz=928) | **256 (imgsz=640)** |

YOLOv11n vừa nhẹ hơn, vừa đạt recall cao hơn trên ảnh thực tế khi dùng
đúng chiến lược suy luận (xem mục dưới) — nên được chọn làm model chính
thức.

### Phát hiện quan trọng: từ "chạy cả hai, giữ cái nào đếm nhiều hơn" đến gộp hình học có kiểm soát

Phiên bản đầu của tiling (cắt mảnh + Hard/Soft-NMS/WBF — xem Mục 4.3 bài
báo) luôn đếm dư so với suy luận một lượt (single-pass), vì NMS/WBF đều
dựa trên IoU và không thể gộp lại hai khung bao một phần của cùng một cá
thể bị đường cắt mảnh chia đôi (IoU giữa chúng ≈ 0 — xem Mục 5.1). Vì
vậy bản cũ phải "phòng vệ" bằng cách chạy cả hai chiến lược rồi giữ lại
chiến lược tìm được NHIỀU cá thể hơn — vốn là một phép đo gián tiếp, dễ
sai khi tiling đơn giản là đếm dư chứ không đếm đúng hơn.

Bản hiện tại thay thế bước gộp bằng `geometric_adjacency_merge()`: Hard-
NMS trước, sau đó chỉ gộp các khung bao (i) nằm trong dải ±128px quanh
một đường biên cắt mảnh thật sự (seam-restricted, không áp dụng toàn
cục) và (ii) tạo ra khung bao hợp có diện tích/tỷ lệ khung-rộng còn nằm
trong phân bố kích thước tôm giống thật (morphological constraint, suy
từ 147.567 nhãn tập train) — PHI IoU, dựa trên khoảng cách khe hở và độ
liền kề hình học. Kết quả thực nghiệm lại trên đúng bộ ablation (canvas
mosaic 2×2/3×3): MAE giảm còn 6,5/11,0 (so với đường cơ sở 12,8/26,8 và
so với 23,6–51,2 của mọi biến thể dựa trên IoU), recall ~99,6–99,8%. Nhờ
đó `core_pipeline.run_tiled_detection()` không còn cần so sánh số lượng
giữa hai chiến lược nữa — cắt mảnh được dùng trực tiếp cho mọi ảnh lớn
hơn 1 patch train, chỉ dự phòng về single-pass khi tiling không tìm được
gì (ví dụ lỗi mô hình trên một mảnh). Lưu ý: kết quả này dựa trên canvas
mosaic tổng hợp (controlled density stress-test), chưa được xác thực
trên ảnh gốc độ phân giải cao chụp trực tiếp từ camera điện thoại.

## Tính năng chính

- **3 cách đưa ảnh vào**: Chụp ảnh (camera sau), chọn ảnh từ thư viện,
  hoặc quay video (tự động trích khung hình gần cuối video để phân
  tích).
- **Đo kích thước bất biến góc xoay**: Otsu threshold + `cv2.minAreaRect`
  thay vì bbox trục ngang (vốn phóng đại 3–4 lần khi tôm nằm nghiêng).
- **Quản lý hồ giống**: thêm/xóa hồ; mỗi hồ có nút "📷 Đếm tôm giống"
  riêng; sau khi đếm có thể lưu thành một lần thả giống trong lịch sử
  (tên giống tôm, số lượng — mặc định lấy từ kết quả AI nhưng có thể
  sửa tay, ngày thả) — ví dụ "100.000 con tôm thẻ giống, ngày thả
  07/10/2027". Dữ liệu lưu trong SQLite cục bộ (`app/data/shrimpsense.db`,
  không commit lên Git).
- **PWA cài lên iPhone**: Safari → Chia sẻ → "Thêm vào Màn hình chính" →
  chạy như app thật, icon riêng, toàn màn hình.

## Chạy thử trên máy (local)

Yêu cầu: Python 3.10+.

```bash
cd webapp
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Mở trình duyệt: http://localhost:8000

## Dùng trên iPhone — 2 cách

### Cách 1: Link public tạm thời (nhanh nhất, không cần cấu hình)

```bash
# Terminal 1: chạy server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: mở tunnel HTTPS công khai (dùng cloudflared, không cần tài khoản)
cloudflared tunnel --url http://127.0.0.1:8000
```

Cloudflared in ra một link dạng `https://<tên-ngẫu-nhiên>.trycloudflare.com`
— mở link đó thẳng trên Safari iPhone, dùng được ngay từ bất kỳ đâu có
mạng (không cần cùng WiFi). **Lưu ý: link này chỉ tồn tại khi lệnh
`cloudflared` còn chạy, và là link công khai tạm thời** (ai có link đều
truy cập được) — chỉ dùng để demo/test, dừng lệnh là link hết hạn.

### Cách 2: Cùng mạng WiFi (ổn định hơn để dùng lâu dài)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Tìm IP LAN máy tính (`ipconfig`, dòng "IPv4 Address", dạng `192.168.x.x`),
trên iPhone (cùng WiFi) mở `http://<IP-máy-tính>:8000`.

### Cài thành app trên màn hình chính

Dù dùng cách 1 hay 2, trên Safari: bấm nút **Chia sẻ** → **"Thêm vào Màn
hình chính"** → icon "ShrimpSense" xuất hiện, mở lên chạy toàn màn hình
như app thật. (Cache ngoại tuyến của service worker chỉ hoạt động với
link HTTPS ở Cách 1 — qua IP LAN ở Cách 2 vẫn cài/dùng được, chỉ không
cache được lúc mất mạng.)

## Cấu trúc

```
webapp/
├── app/
│   ├── main.py          FastAPI: "/" (giao diện), /api/detect, /api/ponds, /api/ponds/{id}/history...
│   ├── core_pipeline.py Chiến lược suy luận thích ứng + Soft-NMS + đo kích thước bất biến góc xoay
│   ├── db.py             SQLite: quản lý hồ giống + lịch sử thả giống
│   └── models/            yolov8n_best.pt, yolo11n_best.pt (v8n giữ lại để tham khảo/so sánh sau này)
├── static/                Giao diện nhiều màn hình (danh sách hồ / chi tiết hồ / chụp-đếm / kết quả)
│                          + manifest.json, sw.js, icons/ (PWA)
├── sample_images/         3 ảnh mẫu để demo nhanh
├── requirements.txt
├── Dockerfile
└── .gitignore
```

## API chính

- `GET /api/ponds` — danh sách hồ (kèm tổng số lần thả, tổng số lượng).
- `POST /api/ponds` `{name, note?}` — tạo hồ.
- `DELETE /api/ponds/{id}` — xóa hồ (xóa luôn lịch sử).
- `GET /api/ponds/{id}/history` — lịch sử thả giống của 1 hồ.
- `POST /api/ponds/{id}/stocking` `{species_name, quantity, stocking_date, ai_count_result?}` — lưu 1 lần thả giống.
- `POST /api/detect` (multipart: `file`, `conf`) — đếm + phân loại kích thước; trả về `total_count`,
  `size_counts`, `size_percent`, `cv_percent`, `annotated_image_base64`, `inference_strategy`
  (`single_pass` hoặc `tiled`), `num_tiles`, `rotation_fallback_count`.

## Chạy bằng Docker

```bash
cd webapp
docker build -t shrimpsense-webapp .
docker run -p 8000:8000 shrimpsense-webapp
```

## Deploy để có link cố định (khuyến nghị — thay cho cloudflared tunnel)

Link cloudflared chỉ tạm thời: nó chết ngay khi máy chạy server tắt, ngủ,
mất mạng, hoặc tiến trình bị dừng — **không dùng để cài app lâu dài trên
iPhone được**. Muốn icon trên Màn hình chính luôn mở được app, cần deploy
lên một dịch vụ chạy 24/7 thật sự. Repo này đã có sẵn `Dockerfile` +
`render.yaml` nên deploy lên Render.com chỉ mất 1-2 phút:

1. Mở: **https://render.com/deploy?repo=https://github.com/Duongtruongtai/shrimpsense-webapp**
   (đăng nhập bằng tài khoản GitHub của bạn — cùng tài khoản chứa repo này;
   lần đầu Render sẽ xin quyền truy cập repo private, bạn cần bấm chấp thuận).
2. Render tự đọc `render.yaml` và `Dockerfile`, không cần chỉnh gì thêm →
   bấm **Apply/Deploy**.
3. Sau khi build xong (~3-5 phút lần đầu), Render cho một link cố định
   dạng `https://shrimpsense-webapp.onrender.com` — mở link đó trên
   Safari iPhone, "Thêm vào Màn hình chính" như cũ.

**Lưu ý quan trọng với gói Free của Render:**
- Service "ngủ" sau ~15 phút không có ai truy cập, lần mở tiếp theo sẽ
  mất ~30-60 giây để "thức dậy" — không phải lỗi, chỉ cần đợi.
- Gói Free **không có persistent disk**: mỗi lần service ngủ-rồi-thức
  hoặc deploy lại, dữ liệu SQLite (hồ/lịch sử thả giống) **sẽ bị xóa**.
  Nếu cần dữ liệu tồn tại lâu dài, nâng cấp gói trả phí rồi bỏ comment
  phần `disk:` trong `render.yaml`.

## Hướng phát triển tiếp theo

- Hiệu chỉnh camera (khoảng cách chụp/vật tham chiếu) để quy đổi kích
  thước tương đối sang mm thật.
- Lượng tử hóa model (FP16/INT8) và export Core ML để chạy suy luận
  trực tiếp trên thiết bị (on-device), không qua backend Python.
- Trích nhiều khung hình từ video (hiện chỉ lấy 1 khung gần cuối) và
  lấy trung bình/khung tốt nhất để đếm chính xác hơn.
- Thêm xác thực người dùng nếu triển khai cho nhiều người dùng thật.
