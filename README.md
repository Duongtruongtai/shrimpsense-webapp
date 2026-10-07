# ShrimpSense Web App — Đếm & Phân loại kích thước tôm giống (PWA, dùng được trên iPhone)

Web app minh họa 2 đóng góp kỹ thuật cốt lõi của đồ án ShrimpSense:

1. **Pipeline suy luận cắt mảnh chồng lấp (overlapping tiling) + gộp biên bằng Soft-NMS** — ảnh
   lớn hơn 640px (ví dụ ảnh chụp thẳng từ camera điện thoại) được tự động cắt thành các mảnh
   640×640 chồng lấp 20%, chạy YOLO trên từng mảnh, ánh xạ về tọa độ toàn cục rồi khử trùng lặp ở
   biên mảnh bằng Soft-NMS (Gaussian) thay vì NMS cứng.
2. **Đo kích thước bất biến góc nghiêng** — thay vì dùng diện tích khung bao trục ngang (phình to
   3–4 lần khi tôm nằm chéo góc), ứng dụng tách vùng tôm bên trong mỗi khung bao bằng Otsu
   threshold rồi dùng `cv2.minAreaRect` để lấy kích thước thật không phụ thuộc hướng nằm của tôm.

Ứng dụng được đóng gói như một **Progressive Web App (PWA)**: có thể "Thêm vào Màn hình chính"
trên iPhone để dùng như app thật (icon riêng, mở toàn màn hình, không thanh địa chỉ) mà không cần
qua App Store/Xcode.

**Lưu ý quan trọng:** kích thước hiển thị là **pixel tương đối** (không quy đổi ra mm/gam thật) vì
chưa có hiệu chỉnh khoảng cách camera / tỷ lệ pixel-trên-mm — xem "Hướng phát triển" bên dưới.

## Cài lên iPhone như một app (PWA — không cần App Store)

1. Chạy server và đảm bảo iPhone truy cập được (xem mục "Dùng camera điện thoại" bên dưới để lấy
   địa chỉ, hoặc dùng link deploy public nếu đã có).
2. Trên iPhone, mở link đó bằng **Safari** (bắt buộc Safari — Chrome/Facebook trên iOS không hỗ
   trợ "Add to Home Screen" kiểu PWA).
3. Bấm nút **Chia sẻ** (hình vuông mũi tên đi lên) ở thanh dưới → chọn **"Thêm vào MH chính"** (Add
   to Home Screen) → Thêm.
4. Icon "ShrimpSense" xuất hiện ngoài màn hình chính như một app thật — mở lên sẽ chạy toàn màn
   hình, không có thanh địa chỉ trình duyệt, nút Chụp ảnh mở thẳng camera sau.

Lưu ý: tính năng cache-ngoại-tuyến (service worker) chỉ hoạt động khi truy cập qua **HTTPS** hoặc
`localhost` (giới hạn bảo mật của trình duyệt) — khi chạy qua IP LAN (`http://192.168.x.x`), app
vẫn cài và dùng được bình thường, chỉ không cache được để mở nhanh hơn lúc mất mạng.

## Chạy thử trên máy (local)

Yêu cầu: Python 3.10+.

```bash
cd webapp
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Mở trình duyệt: http://localhost:8000

Có 3 ảnh mẫu có sẵn trong `sample_images/` để bấm thử ngay mà không cần
ảnh riêng. Trên máy tính, nút "Chụp ảnh" sẽ mở webcam (nếu trình duyệt
hỗ trợ); nút "Chọn từ thư viện" mở hộp thoại chọn file như bình thường.

## Dùng camera điện thoại để chụp và phân tích trực tiếp

Web app đã hỗ trợ mở thẳng camera sau của điện thoại khi bấm nút "📷 Chụp
ảnh" (dùng thuộc tính `capture="environment"` của HTML, được hầu hết
trình duyệt di động — Chrome/Safari trên Android/iOS — hỗ trợ sẵn, không
cần cài app riêng).

Để điện thoại truy cập được server đang chạy trên máy tính (cùng mạng
WiFi):

```bash
# Chạy server, mở cho toàn mạng LAN thay vì chỉ localhost
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Sau đó tìm địa chỉ IP LAN của máy tính (Windows: `ipconfig`, tìm dòng
"IPv4 Address", thường dạng `192.168.x.x`), rồi trên điện thoại (đã kết
nối **cùng WiFi** với máy tính) mở trình duyệt và truy cập:

```
http://<IP-máy-tính>:8000
```

Ví dụ: `http://192.168.1.63:8000` (IP thực tế của bạn có thể khác, kiểm
tra lại bằng `ipconfig`).

Nếu muốn truy cập từ điện thoại ở **bất kỳ đâu** (không cùng WiFi), cần
deploy server lên một dịch vụ public (xem mục "Deploy" bên dưới) — khi
đó mọi bước chụp ảnh/phân tích đều thực hiện được trực tiếp trên điện
thoại qua trình duyệt, không cần mở máy tính.

## Chạy bằng Docker

```bash
cd webapp
docker build -t shrimpsense-webapp .
docker run -p 8000:8000 shrimpsense-webapp
```

## Cấu trúc

```
webapp/
├── app/
│   ├── main.py          FastAPI: route "/" (giao diện), "/api/detect", "/api/samples"
│   ├── core_pipeline.py Tiling chồng lấp + Soft-NMS + đo kích thước bất biến góc xoay (minAreaRect)
│   └── models/           2 file model đã train (yolov8n_best.pt, yolo11n_best.pt) + ngưỡng kích thước
├── static/               Giao diện web (HTML/CSS/JS thuần) + manifest.json, sw.js, icons/ (PWA)
├── sample_images/        3 ảnh mẫu để demo nhanh
├── requirements.txt
├── Dockerfile
└── .gitignore
```

## API

`POST /api/detect` — multipart form:
- `file`: ảnh (JPG/PNG, tối đa 15MB)
- `model`: `yolo11n` (mặc định) hoặc `yolov8n`
- `conf`: ngưỡng tin cậy (0.05–0.8, mặc định 0.25)

Trả về JSON: `total_count`, `size_counts` (nho/vua/lon), `size_percent`,
`relative_sizes_px`, `mean_relative_size_px`, `cv_percent`,
`annotated_image_base64` (ảnh JPEG đã vẽ khung xoay, base64), `num_tiles`
(số mảnh đã cắt — >1 nghĩa là pipeline tiling đã kích hoạt),
`num_raw_detections_before_merge` (số phát hiện trước khi gộp Soft-NMS),
`rotation_fallback_count` (số cá thể phải dùng bbox trục ngang do không
tách được contour bằng Otsu).

## Deploy để có link demo công khai (tùy chọn)

Repo này có sẵn `Dockerfile` nên deploy được lên bất kỳ dịch vụ nào hỗ
trợ Docker miễn phí, ví dụ:

- **Render.com** — New → Web Service → Connect repo này → Render tự
  nhận Dockerfile → Deploy.
- **Hugging Face Spaces** (chọn Docker Space) — push repo lên Space là
  chạy được ngay, có sẵn link public dạng `huggingface.co/spaces/...`.
- **Railway.app** — tương tự Render, connect GitHub repo và deploy.

Các bước tạo tài khoản/kết nối dịch vụ trên cần bạn tự thao tác (cần
đăng nhập tài khoản cá nhân), nhưng code trong repo đã sẵn sàng deploy
ngay không cần chỉnh sửa gì thêm.

## Hướng phát triển tiếp theo

- Hiệu chỉnh camera (biết khoảng cách chụp + độ phân giải, hoặc đặt vật
  tham chiếu có kích thước biết trước trong khung hình) để quy đổi kích
  thước tương đối sang mm thật.
- Lượng tử hóa model (INT8/FP16) và export TFLite/Core ML để chạy suy
  luận trực tiếp trên thiết bị (on-device), không cần gọi qua backend
  Python — đúng tinh thần "Edge AI offline" của thuyết minh đề tài.
- Thêm xác thực người dùng + lưu lịch sử các lần đếm nếu muốn phát triển
  thành sản phẩm quản lý trại nuôi đầy đủ.
