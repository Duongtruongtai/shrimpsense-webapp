# ShrimpSense – mã nguồn thực nghiệm của bài báo

Thư mục này chứa các script thí nghiệm, benchmark và file kết quả dùng trong bài
báo ShrimpSense (Geometric-Adjacency). Mã pipeline dùng trong ứng dụng nằm ở
`../app/core_pipeline.py` (Python) và `../static/js/merge.js` (bản PWA chạy phía trình duyệt).

## Tham số của Geometric-Adjacency

| Tham số | Giá trị | Ý nghĩa | Vị trí |
|---|---|---|---|
| `gap_max` (g_max) | 20 px | khe hở tối đa giữa hai khung, đo trên tọa độ ảnh gốc | `app/core_pipeline.py`, `geometric_adjacency_merge` |
| `overlap_min` (o_min) | 0,5 | độ dài chồng lấp theo trục vuông góc chia cho cạnh ngắn hơn của hai khung (không đơn vị) | như trên |
| `seam_margin` | 128 px | dải ± quanh đường cắt mảnh thực sự (= S·α = 640·0,2) | như trên |
| `hard_iou_thresh` | 0,5 | ngưỡng IoU cho bước Hard-NMS | như trên |
| P99,5(A) `_AREA_NORM_P995` | 0,007334 (≈ 3.004 px² trên mảnh 640×640) | diện tích chuẩn hóa tối đa của khung sau khi gộp | `app/core_pipeline.py` |
| P99,5(AR) `_ASPECT_RATIO_P995` | 3,238 | tỷ lệ khung max(w,h)/min(w,h) tối đa sau khi gộp | như trên |

Hai ngưỡng P99,5 được tính **chỉ trên tập train** (147.567 nhãn) bằng
`scripts/compute_morph_thresholds.py`, rồi gõ cố định trong code trước khi đánh giá.
Với nhãn đa giác, diện tích tính bằng công thức Shoelace, còn tỷ lệ khung tính trên khung bao
của đa giác. Kết quả lưu ở `outputs/benchmark/morph_thresholds.json`.
Phiên bản trước dùng 0,007402 / 3,247, tính trên cả train, valid và test (168.708 nhãn).
Khi đổi sang ngưỡng chỉ tính trên train, MAE trên canvas 3×3 đổi từ 10,9 thành 11,0, còn trên 2×2 giữ nguyên 6,5.

## Tái lập kết quả

1. Tải bộ dữ liệu "Shrimp larvae detection Dataset" (Roboflow Universe, mlpro, 2025),
   định dạng YOLO, giải nén vào `research/Dataset/{train,valid,test}/{images,labels}`.
2. `pip install -r ../requirements.txt`
3. Chạy từ thư mục `research/`:

```bash
python scripts/compute_morph_thresholds.py        # ngưỡng P99,5 (chỉ train)
python scripts/test_geometric_merge.py            # kiểm thử đơn vị Geometric-Adjacency
python scripts/ablation_study_nxn.py 2 10 42      # Bảng 3, canvas 2×2
python scripts/ablation_study_nxn.py 3 10 42      # Bảng 3, canvas 3×3
python scripts/ablation_revision_variants.py 3 10 42   # các biến thể (gộp toàn cục, chỉ seam, ...)
```

Các script tự tìm package `app` ở thư mục cha (gốc repo) nên chạy được trực tiếp trong repo.

## Kết quả chính (`outputs/benchmark/`)

| Cấu hình | MAE 2×2 | MAE 3×3 | Recall proxy 2×2 / 3×3 |
|---|---|---|---|
| Geometric-Adjacency đầy đủ (seam ±128 px + ràng buộc hình thái) | 6,5 | 11,0 | 99,8% / 99,6% |
| Gộp toàn cục, không ràng buộc (phiên bản đầu) | 17,8 | 25,9 | 90,6% / 91,6% |
| Gộp toàn cục + ràng buộc hình thái | 13,4 | 15,5 | 93,5% / 95,6% |
| Chỉ seam ±128 px, không ràng buộc hình thái | 7,7 | 7,9 | 98,7% / 99,2% |

Chi tiết theo từng canvas ở `ablation_{2x2,3x3}_fixed.json` và `ablation_revision_{2x2,3x3}.json`.

## Xác thực trên 6 ảnh khay thật (chạy lại ngày 02/12/2026)

Ảnh `data_tom/tray_photos_jpg/tray_01–05, tray_24` (ảnh chụp tại trạm, không đưa lên repo), đếm tay ghi ở
`data_tom/dem_tay/dem_tay.csv`. Bộ ảnh này **thay cho** bộ 6 ảnh của Bảng 3 cũ (13/17/17/17/19/33), vì không còn
xác định được bộ ảnh cũ. Chạy lại:

```bash
python scripts/real_tray_validation.py data_tom/tray_photos_jpg/tray_0{1,2,3,4,5}.jpg data_tom/tray_photos_jpg/tray_24.jpg
python scripts/real_tray_metrics.py
```

Số đếm từng ảnh: `outputs/benchmark/real_tray_counts.json`; MAE/RMSE/MAPE (n = 6 và n = 5, bỏ tray_24):
`outputs/benchmark/real_tray_metrics.json`.

> **Lưu ý về phép thử n = 5:** bài báo chỉ báo cáo kết quả **n = 6**. Phép thử n = 5 (bỏ tray_24) đã bị
> bỏ khỏi bài, vì tiêu chí loại ảnh được đặt ra sau khi đã có kết quả. Số liệu n = 5 vẫn được giữ trong
> `real_tray_metrics.json`, cột `loai_khi_n5` của `dem_tay.csv` và `scripts/real_tray_metrics.py` chỉ để
> lưu vết, không dùng trong bài.

Điều kiện đường cắt của Geometric-Adjacency: **điểm giữa khe hở** giữa hai khung nằm trong ±128 px quanh một
đường cắt mảnh (`_near_any_seam(gap_mid, …)` trong `app/core_pipeline.py`), không phải hai tâm khung.
