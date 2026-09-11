# ShrimpSense Web App — Đếm & Phân loại kích thước tôm giống

Web app minh họa phần lõi AI của đồ án ShrimpSense: tải/chụp ảnh tôm
giống → phát hiện bằng YOLOv8n hoặc YOLOv11n (đã huấn luyện) → đếm số
lượng, phân loại kích thước tương đối (nhỏ/vừa/lớn) và vẽ biểu đồ phân
bố. Giao diện lấy cảm hứng từ màn hình "Đếm tôm giống" của các app quản
lý trại nuôi tôm thương mại, nhưng chỉ tập trung vào tính năng AI liên
quan trực tiếp tới đồ án (không có quản lý ao/đơn hàng/nhà cung cấp).

**Lưu ý quan trọng:** ứng dụng hiển thị kích thước theo **pixel tương
đối** (cạnh tương đương √diện tích khung bao), KHÔNG quy đổi ra mm/gam
thật, vì dữ liệu ảnh hiện chưa có thông tin hiệu chỉnh khoảng cách
camera / tỷ lệ pixel-trên-mm. Muốn có số đo thật (mm/mg) cần bổ sung
hiệu chỉnh camera (xem phần "Hướng phát triển" bên dưới).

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
│   ├── inference.py     Load model YOLO, chạy detect, phân loại kích thước
│   └── models/           2 file model đã train (yolov8n_best.pt, yolo11n_best.pt) + ngưỡng kích thước
├── static/               Giao diện web (HTML/CSS/JS thuần, không cần build tool)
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
`annotated_image_base64` (ảnh JPEG đã vẽ khung, base64).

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
- Lượng tử hóa model (INT8/FP16) hoặc export TFLite/NCNN để chạy trực
  tiếp trên điện thoại/Raspberry Pi thay vì gọi qua backend Python.
- Thêm xác thực người dùng + lưu lịch sử các lần đếm nếu muốn phát triển
  thành sản phẩm quản lý trại nuôi đầy đủ.
