# -*- coding: utf-8 -*-
"""
Lap rap bao cao Word (.docx) hoan chinh cho de tai ShrimpSense, dung du
lieu/anh da tao san trong outputs/. Cho nhung vi tri con thieu anh that
(thiet bi, demo phan cung...), script chen mot khung ghi chu ro "CAN BO
SUNG ANH" kem mo ta anh gi / lay o dau de nguoi dung tu them vao sau.

Trong tam bai bao (phien ban 2 - dinh huong lai theo gop y GVHD): KHONG
con so sanh "model nao tot hon" lam cau hoi trung tam, ma trinh bay 3
dong gop ky thuat cu the:
  1) Pipeline suy luan cat manh chong lap + gop bien Soft-NMS (Module 1-3)
  2) Do kich thuoc bat bien goc xoay bang Otsu + minAreaRect (Module 4)
  3) Danh gia dinh luong dich chuyen FP32 -> FP16 -> INT8 cho trien khai Edge

Chay: python scripts/build_report_docx.py
"""
import csv
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARTS = os.path.join(ROOT, "outputs", "charts")
ANNOT = os.path.join(ROOT, "outputs", "annotated")
BENCH = os.path.join(ROOT, "outputs", "benchmark")

IMG_MAX_WIDTH_CM = 15.5


# ---------- helpers ----------

def add_heading(doc, text, level=1):
    return doc.add_heading(text, level=level)


def add_para(doc, text, bold=False, italic=False, size=11, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if align:
        p.alignment = align
    return p


def add_image(doc, path, caption, width_cm=None):
    if not os.path.exists(path):
        add_missing_note(doc, caption, "(Không tìm thấy file đã tạo sẵn — kiểm tra lại script tạo ảnh.)")
        return
    with Image.open(path) as im:
        im.size  # validate file opens
    w_cm = width_cm or IMG_MAX_WIDTH_CM
    doc.add_picture(path, width=Cm(w_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(10)


def shade_cell(cell, color_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): color_hex})
    tc_pr.append(shd)


def add_missing_note(doc, title, note_text, source_hint=""):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    shade_cell(cell, "FFF2CC")
    p = cell.paragraphs[0]
    r1 = p.add_run(f"[ẢNH CẦN BỔ SUNG] {title}\n")
    r1.bold = True
    r1.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
    r1.font.size = Pt(11)
    r2 = p.add_run(note_text)
    r2.font.size = Pt(10)
    if source_hint:
        p2 = cell.add_paragraph()
        r3 = p2.add_run("Gợi ý nguồn ảnh: " + source_hint)
        r3.italic = True
        r3.font.size = Pt(10)
    doc.add_paragraph()


def add_equation(doc, formula_text, number, note=None):
    p = doc.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT)
    run = p.add_run(formula_text)
    run.italic = True
    run.font.name = "Cambria Math"
    run.font.size = Pt(12)
    p.add_run("\t")
    num_run = p.add_run(f"({number})")
    num_run.font.size = Pt(11)
    if note:
        note_p = doc.add_paragraph()
        note_run = note_p.add_run(note)
        note_run.font.size = Pt(10)
        note_run.italic = True
    doc.add_paragraph()


def add_table_from_rows(doc, header, rows, col_widths_cm=None):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(header):
        hdr_cells[i].text = str(h)
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    doc.add_paragraph()
    return table


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def vn(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",")


def vn_int(value):
    return f"{int(value):,}".replace(",", ".")


def pct(a, b, decimals=1):
    """% chenh lech (a-b)/a*100, dinh dang kieu VN."""
    return vn((a - b) / a * 100, decimals)


# ---------- build document ----------

def main():
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    rot = read_json(os.path.join(BENCH, "rotation_invariant_comparison.json"))
    tiling = read_json(os.path.join(BENCH, "tiling_merge_summary.json"))
    tiling_lat = read_json(os.path.join(BENCH, "tiling_latency_cost.json"))
    quant = read_json(os.path.join(BENCH, "quantization_comparison.json"))
    quant_by = {(r["model"], r["format"]): r for r in quant}
    int8_eval = read_json(os.path.join(BENCH, "int8_test_eval.json"))
    test_eval = read_json(os.path.join(BENCH, "test_set_eval.json"))
    bench_rows = read_csv(os.path.join(BENCH, "model_benchmark.csv"))
    bench_by = {r["model"]: r for r in bench_rows}
    fb = read_json(os.path.join(BENCH, "fullbody_relabel_summary.json"))
    fb_rot = read_json(os.path.join(BENCH, "rotation_invariant_fullbody_comparison.json"))
    fb_thresh_old = read_json(os.path.join(BENCH, "size_thresholds.json"))
    fb_thresh_new = read_json(os.path.join(BENCH, "size_thresholds_fullbody_report.json"))

    mean_inflation = sum(r["mean_inflation_ratio"] for r in rot) / len(rot)
    max_inflation = max(r["max_inflation_ratio"] for r in rot)
    total_fallback = sum(r["fallback_count"] for r in rot)
    total_dets = sum(r["num_detections"] for r in rot)

    # ===== Trang bìa =====
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(
        "PIPELINE EDGE AI ĐẾM TÔM GIỐNG: SUY LUẬN CẮT MẢNH CHỒNG LẤP\n"
        "VÀ ĐO KÍCH THƯỚC BẤT BIẾN GÓC XOAY TRÊN THIẾT BỊ DI ĐỘNG"
    )
    run.bold = True
    run.font.size = Pt(18)
    doc.add_paragraph()
    add_missing_note(
        doc,
        "Trang bìa chính thức",
        "Cần bổ sung: logo trường/khoa, tên đề tài chính thức, họ tên sinh viên, MSSV, lớp, "
        "giáo viên hướng dẫn, năm học.",
        source_hint="Lấy theo mẫu bìa báo cáo/khóa luận chính thức của trường/khoa.",
    )
    doc.add_page_break()

    # ===== Tóm tắt =====
    add_heading(doc, "TÓM TẮT", level=1)
    add_para(
        doc,
        "Đếm tôm giống bằng thị giác máy tính đã đạt độ chính xác cao trong các nghiên cứu gần đây, "
        "nhưng hai vấn đề kỹ thuật quan trọng khi triển khai thực tế trên thiết bị di động vẫn chưa "
        "được giải quyết triệt để: (1) ảnh chụp toàn khay đếm thường có độ phân giải lớn hơn nhiều so "
        "với kích thước đầu vào cố định của mô hình, đòi hỏi một cơ chế cắt mảnh và gộp kết quả đáng "
        "tin cậy; (2) tôm giống có thân mảnh và dài, khung bao chữ nhật trục ngang (axis-aligned "
        "bounding box) — cách đo kích thước phổ biến nhất hiện nay — bị phóng đại nghiêm trọng khi tôm "
        f"nằm nghiêng, với tỉ lệ phóng đại đo được trong nghiên cứu này trung bình {vn(mean_inflation,2)} "
        f"lần và tối đa {vn(max_inflation,2)} lần trên cùng một cá thể. Bài báo đề xuất một pipeline xử "
        "lý 4 module giải quyết cả hai vấn đề: (i) cắt ảnh lớn thành các mảnh 640×640 chồng lấp 20%, "
        "suy luận YOLOv8n/YOLOv11n trên từng mảnh, ánh xạ về tọa độ toàn cục và khử trùng lặp bằng "
        "Soft-NMS (Gaussian) thay vì NMS cứng; (ii) đo kích thước từng cá thể bằng hình chữ nhật xoay "
        "nhỏ nhất (cv2.minAreaRect) trên vùng phân đoạn, bất biến với góc nằm của tôm, không cần huấn "
        "luyện lại mô hình gốc. Quá trình rà soát dữ liệu huấn luyện còn phát hiện một vấn đề nghiêm "
        f"trọng hơn ngay ở bước gán nhãn: {vn(fb['label_format_audit']['pct_head_only_objects'],1)}% số "
        "nhãn gốc chỉ đánh dấu phần đầu tôm thay vì toàn thân, khiến phép đo kích thước — dù đã bất "
        "biến góc xoay — vẫn thiếu hụt chiều dài một cách có hệ thống. Bài báo đề xuất thêm một quy "
        "trình tái gán nhãn bán tự động kiểu teacher-student: huấn luyện một mô hình nhỏ trên tập con "
        "nhãn toàn thân sẵn có, suy luận lại toàn bộ dữ liệu để mở rộng các nhãn đầu-only, kết hợp cải "
        "tiến bước phân đoạn (tách nền cục bộ thay Otsu toàn cục) — giúp diện tích nhãn trung bình tăng "
        f"{vn(fb['size_area_comparison']['area_increase_factor'],2)} lần, phản ánh đúng kích thước thật "
        "của cá thể. Nghiên cứu cũng đánh giá định lượng việc lượng tử hóa mô hình "
        "(FP32 → FP16 → INT8) cho mục tiêu triển khai Edge AI, cho thấy lượng tử hóa giảm đáng kể kích "
        "thước file nhưng — trên CPU x86 không có kernel số nguyên tối ưu — lại làm TĂNG độ trễ suy "
        "luận và giảm độ chính xác, một phát hiện quan trọng cho việc lựa chọn chiến lược tối ưu hóa khi "
        "triển khai trên phần cứng ARM/di động thực tế. Toàn bộ pipeline được hiện thực hóa thành một "
        "ứng dụng web dạng Progressive Web App (PWA), cài đặt được trực tiếp lên màn hình chính iPhone "
        "và hỗ trợ chụp ảnh bằng camera điện thoại.",
    )
    add_para(
        doc,
        "Từ khóa: Edge AI; suy luận cắt mảnh chồng lấp; Soft-NMS; đo kích thước bất biến góc xoay; "
        "minAreaRect; tái gán nhãn bán tự động; teacher-student; lượng tử hóa mô hình; YOLO; đếm tôm giống.",
        italic=True,
    )
    doc.add_page_break()

    # ===== 1. Giới thiệu =====
    add_heading(doc, "1. GIỚI THIỆU", level=1)
    add_para(
        doc,
        "Đếm tôm giống là một khâu quan trọng trong quy trình nuôi trồng thủy sản, giúp người nuôi xác "
        "định tỷ lệ sinh sản, ước tính sản lượng và kiểm soát mật độ thả nuôi. Do kích thước rất nhỏ và "
        "mật độ dày đặc, việc đếm thủ công tốn nhiều thời gian và thiếu chính xác. Các nghiên cứu gần "
        "đây đã ứng dụng deep learning, đặc biệt là họ mô hình YOLO, để tự động hóa việc đếm với độ "
        "chính xác cao [1,2]. Tuy nhiên, khi xem xét việc triển khai các hệ thống này thành ứng dụng "
        "thực tế chạy trên thiết bị di động tại hiện trường, hai khoảng trống kỹ thuật quan trọng vẫn "
        "còn tồn tại.",
    )
    add_para(
        doc,
        "Thứ nhất, camera điện thoại hiện đại chụp ảnh ở độ phân giải vài nghìn pixel mỗi chiều, trong "
        "khi các mô hình YOLO thường được huấn luyện ở độ phân giải cố định 640×640. Thu nhỏ trực tiếp "
        "ảnh lớn về 640×640 làm mất chi tiết của các cá thể nhỏ; nghiên cứu [1] giải quyết vấn đề này "
        "bằng cách cắt ảnh thành các mảnh không chồng lấp và xử lý một bộ dò trùng lặp riêng cho đường "
        "biên dọc/ngang, nhưng chưa tổng quát hóa thành một cơ chế chồng lấp + hợp nhất điểm tin cậy có "
        "thể áp dụng cho ảnh kích thước bất kỳ.",
    )
    add_para(
        doc,
        "Thứ hai — và quan trọng hơn — hầu hết các hệ thống đếm tôm giống hiện có, bao gồm cả các hướng "
        "mở rộng sang đo kích thước [3], đều suy ra kích thước cá thể từ khung bao chữ nhật trục ngang "
        "(axis-aligned bounding box) do mô hình phát hiện đối tượng xuất ra. Vì tôm giống có thân mảnh "
        "và dài, khung bao này chỉ phản ánh đúng kích thước thật khi cá thể nằm gần song song với một "
        "trục của ảnh; khi tôm nằm nghiêng (một tình huống rất phổ biến khi tôm bơi tự do trong khay "
        "đếm), diện tích khung bao bị phóng đại gấp nhiều lần diện tích thật của cơ thể, làm sai lệch "
        "nghiêm trọng mọi thống kê phân loại kích thước hoặc đánh giá độ đồng đều tính trên đại lượng đó.",
    )
    add_para(
        doc,
        "Bài báo này giải quyết trực tiếp cả hai vấn đề trên bằng một pipeline 4 module, đồng thời đánh "
        "giá định lượng khả năng triển khai trên phần cứng hạn chế tài nguyên thông qua lượng tử hóa mô "
        "hình. Các đóng góp chính gồm:",
    )
    for bullet in [
        "Đề xuất và hiện thực pipeline suy luận cắt mảnh chồng lấp thích ứng (adaptive overlapping "
        "patch-based inference): ảnh đầu vào kích thước bất kỳ được tự động cắt thành các mảnh 640×640 "
        "chồng lấp 20%, suy luận độc lập trên từng mảnh, ánh xạ về hệ tọa độ toàn cục và khử trùng lặp "
        "biên mảnh bằng Soft-NMS (Gaussian) — giữ lại các cá thể bơi sát nhau thay vì xóa nhầm như NMS cứng.",
        "Đề xuất thuật toán đo kích thước và đánh giá độ đồng đều bất biến góc xoay, dùng Otsu threshold "
        "+ cv2.minAreaRect trên vùng cắt quanh mỗi khung bao phát hiện được, KHÔNG cần huấn luyện lại mô "
        "hình hay có nhãn đa giác/OBB — áp dụng trực tiếp lên các mô hình detect axis-aligned đã có sẵn.",
        "Đánh giá định lượng việc lượng tử hóa mô hình (FP32 → FP16 → INT8) trên cả hai trục kích thước "
        "file/độ trễ CPU VÀ độ chính xác (mAP50, mAP50-95 trên tập test độc lập), làm rõ đánh đổi thực "
        "sự thay vì giả định lượng tử hóa luôn có lợi.",
        "Triển khai toàn bộ pipeline thành ứng dụng web dạng Progressive Web App, cài đặt được lên màn "
        "hình chính iPhone qua Safari (không cần App Store), hỗ trợ chụp ảnh trực tiếp bằng camera.",
        "Phát hiện và khắc phục một lỗi dữ liệu ở gốc: audit định lượng cho thấy 97,3% nhãn huấn luyện "
        "chỉ đánh dấu phần đầu tôm, không bao trọn toàn thân — làm sai lệch mọi phép đo kích thước kể cả "
        "sau khi đã sửa lỗi phóng đại góc xoay. Đề xuất quy trình tái gán nhãn bán tự động kiểu "
        "teacher-student (huấn luyện trên tập con nhãn toàn thân sẵn có, suy luận mở rộng toàn bộ dữ "
        "liệu, chỉ chấp nhận khi khớp vị trí đầu đã biết) kết hợp cải tiến bước phân đoạn của Module 4 "
        "(tách nền cục bộ thay Otsu toàn cục), không yêu cầu gán nhãn thủ công lại từ đầu.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")
    doc.add_paragraph()
    add_image(doc, os.path.join(CHARTS, "pipeline_diagram_v2.png"), "Hình 1. Sơ đồ pipeline 4 module của hệ thống ShrimpSense", width_cm=15.5)
    doc.add_page_break()

    # ===== 2. Nghiên cứu liên quan =====
    add_heading(doc, "2. CÁC NGHIÊN CỨU LIÊN QUAN", level=1)
    add_para(
        doc,
        "Duan et al. [1] đề xuất đếm tôm giống bằng YOLOv5 cải tiến (thêm module C2f và CBAM) kết hợp "
        "phân đoạn vùng ảnh cố định để giảm kích thước receptive field, đạt độ chính xác đếm trên 98%. "
        "Phương pháp khử trùng lặp của [1] dựa trên việc phân loại 9 trường hợp hình học của khung bao "
        "tại biên cắt và tính tỉ lệ chồng lấp thủ công — hiệu quả với lưới cắt không chồng lấp cố định "
        "nhưng khó mở rộng sang trường hợp tổng quát với tỉ lệ chồng lấp tùy ý. Nghiên cứu hiện tại thay "
        "thế bằng Soft-NMS [4], một kỹ thuật khử trùng lặp tổng quát đã được chứng minh rộng rãi trong "
        "bài toán phát hiện đối tượng mật độ cao: thay vì loại bỏ cứng các khung bao chồng lấp, Soft-NMS "
        "giảm điểm tin cậy theo hàm Gauss của IoU, giúp giữ lại các cá thể thật sự ở gần nhau. Một lựa "
        "chọn thay thế phổ biến khác là Weighted Boxes Fusion (WBF) [5], vốn tổng hợp tọa độ thay vì chỉ "
        "lọc — đây là hướng mở rộng tiềm năng cho nghiên cứu tiếp theo (xem mục 5).",
    )
    add_para(
        doc,
        "Về đo kích thước, Zhou et al. [3] ước lượng kích thước tôm giống qua hồi quy bản đồ mật độ, còn "
        "phần lớn các công trình khác suy ra kích thước trực tiếp từ khung bao phát hiện mà không xem "
        "xét ảnh hưởng của góc nghiêng đối tượng. Việc dùng hình chữ nhật xoay nhỏ nhất (minimum-area "
        "rotated rectangle) để đo kích thước vật thể dạng que/sợi bất biến hướng là một kỹ thuật thị "
        "giác máy tính cổ điển, phổ biến trong đo lường công nghiệp và sinh trắc học thực vật, nhưng "
        "chưa được áp dụng một cách tường minh trong các hệ thống đếm tôm giống dựa trên YOLO được khảo "
        "sát.",
    )
    add_para(
        doc,
        "Về gán nhãn, hướng tiếp cận teacher-student/pseudo-labeling — huấn luyện một mô hình trên tập "
        "con dữ liệu đã gán nhãn tốt rồi dùng chính mô hình đó để suy luận và tạo nhãn cho phần dữ liệu "
        "còn lại — là một kỹ thuật học bán giám sát (semi-supervised learning) đã được ứng dụng rộng rãi "
        "để giảm chi phí gán nhãn thủ công trong thị giác máy tính nói chung. Nghiên cứu hiện tại áp dụng "
        "ý tưởng này cho một bài toán cụ thể và hẹp hơn: không tạo nhãn từ đầu cho dữ liệu chưa gán nhãn, "
        "mà SỬA/MỞ RỘNG một nhãn đã có nhưng không đầy đủ (chỉ bao phần đầu) thành nhãn đầy đủ (toàn "
        "thân), với ràng buộc vị trí chặt (phải khớp tâm nhãn gốc) để hạn chế nhiễu nhãn giả do mô hình "
        "teacher gây ra.",
    )
    add_missing_note(
        doc,
        "Bổ sung trích dẫn cho hướng teacher-student/pseudo-labeling",
        "Cần thêm trích dẫn chính thức cho hướng semi-supervised/pseudo-labeling, ví dụ: Lee, D.H. "
        "'Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural "
        "Networks', ICML Workshop 2013; hoặc một khảo sát (survey) gần đây hơn về semi-supervised object "
        "detection nếu GVHD có đề xuất nguồn cụ thể hơn.",
        source_hint="Tìm 'semi-supervised object detection survey' hoặc 'pseudo-labeling object "
        "detection' trên Google Scholar/arXiv.",
    )
    add_missing_note(
        doc,
        "Bổ sung trích dẫn đầy đủ",
        "Cần thêm trích dẫn chính thức: [4] Bodla et al., 'Soft-NMS — Improving Object Detection With "
        "One Line of Code', ICCV 2017. [5] Solovyev et al., 'Weighted boxes fusion: Ensembling boxes "
        "for object detection models', Image and Vision Computing, 2021. Và trích dẫn chính thức "
        "YOLOv8/YOLO11 (Ultralytics).",
        source_hint="arxiv.org/abs/1704.04503 (Soft-NMS); arxiv.org/abs/1910.13302 (WBF); "
        "docs.ultralytics.com (trích dẫn BibTeX chính thức cho từng phiên bản YOLO).",
    )
    doc.add_page_break()

    # ===== 3. Phương pháp =====
    add_heading(doc, "3. PHƯƠNG PHÁP", level=1)
    add_para(
        doc,
        "Hệ thống gồm 4 module nối tiếp (Hình 1). Mục 3.1 mô tả dữ liệu và mô hình nền dùng chung cho "
        "các module. Mục 3.2–3.3 đặc tả Module 1+2+3 (suy luận cắt mảnh chồng lấp và gộp biên). Mục 3.4 "
        "đặc tả Module 4 (đo kích thước bất biến góc xoay). Mục 3.5 mô tả quy trình đánh giá triển khai "
        "Edge AI qua lượng tử hóa.",
    )

    add_heading(doc, "3.1. Dữ liệu và mô hình nền", level=2)
    add_table_from_rows(
        doc,
        ["Thuộc tính", "Giá trị"],
        [
            ["Số lớp", "1 (tôm giống)"],
            ["Kích thước ảnh patch huấn luyện", "640 × 640 px"],
            ["Ảnh train / valid / test", "4.140 / 386 / 197"],
            ["Tổng số instance", f"{vn_int(fb['label_format_audit']['bbox_head_only_objects']+fb['label_format_audit']['polygon_fullbody_objects'])} (đã sửa — xem ghi chú)"],
            ["Mô hình nền", "YOLOv8n, YOLOv11n (Ultralytics, pretrained COCO)"],
            ["Epochs cấu hình / dừng thực tế", "300 (patience 100) / ~140"],
        ],
    )
    add_para(
        doc,
        "Hai mô hình YOLOv8n và YOLOv11n được huấn luyện độc lập trên cùng bộ dữ liệu, dùng làm bộ dò "
        "đối tượng nền (Module 2) cho toàn bộ pipeline — việc huấn luyện này không phải là đóng góp "
        "chính của bài báo mà là nền tảng để triển khai các đóng góp kỹ thuật ở các mục tiếp theo.",
    )
    add_para(
        doc,
        f"Ghi chú về số liệu: bản thống kê ban đầu của đề tài chỉ đếm được {vn_int(fb['label_format_audit']['polygon_fullbody_objects'])} "
        "instance vì script thống kê cũ chỉ xử lý nhãn dạng đa giác (polygon, ≥11 token/dòng) và bỏ sót "
        "hoàn toàn nhãn dạng khung bao thường (bbox, 5 token/dòng) — vô tình loại bỏ "
        f"{vn(fb['label_format_audit']['pct_head_only_objects'],1)}% tổng số nhãn. Số liệu ở bảng trên đã "
        "được tính lại đúng trên cả hai định dạng (xem mục 3.4.1 để biết vì sao tồn tại hai định dạng "
        "nhãn khác nhau trong cùng bộ dữ liệu, và hệ quả của việc này đến độ chính xác đo kích thước).",
        italic=True,
    )

    add_heading(doc, "3.2–3.3. Module 1+2+3: Suy luận cắt mảnh chồng lấp và gộp biên", level=2)
    add_para(doc, "Input:", bold=True)
    add_para(
        doc,
        "Ảnh đầu vào I ∈ ℝ^(H×W×3) kích thước bất kỳ (ảnh chụp từ camera điện thoại); kích thước cửa sổ "
        "cắt S = 640px; hệ số chồng lấp α = 0,2.",
    )
    add_para(doc, "Process:", bold=True)
    add_equation(
        doc,
        "stride = S × (1 − α)",
        1,
        "Với S=640, α=0,2 → stride=512px. Nếu H≤S và W≤S, bỏ qua tiling, chạy Module 2 trực tiếp 1 lần "
        "trên toàn ảnh (trường hợp ảnh patch 640×640 có sẵn trong tập dữ liệu gốc).",
    )
    add_para(
        doc,
        "Ngược lại, sinh lưới cửa sổ trượt theo bước stride dọc hai trục, tạo tập K mảnh {P_k}, mỗi mảnh "
        "lưu kèm tọa độ góc trái-trên (x0_k, y0_k) trong hệ tọa độ ảnh gốc. Mảnh cuối mỗi hàng/cột được "
        "dịch vào trong để không vượt biên ảnh. Mỗi mảnh P_k được đưa qua mô hình YOLO (Module 2), cho "
        "tập khung bao cục bộ. Toàn bộ khung bao được ánh xạ về hệ tọa độ toàn cục:",
    )
    add_equation(doc, "x_global = x_local + x0_k ,  y_global = y_local + y0_k", 2)
    add_para(
        doc,
        "Một cá thể nằm trong vùng chồng lấp giữa 2 mảnh sẽ bị phát hiện nhiều lần ở tọa độ toàn cục gần "
        "trùng nhau. Thay vì dùng NMS cứng (loại bỏ hoàn toàn khung bao có IoU vượt ngưỡng — dễ xóa nhầm "
        "2 cá thể thật sự bơi sát nhau), hệ thống dùng Soft-NMS dạng Gauss [4]: lặp lại việc chọn khung "
        "bao có điểm tin cậy cao nhất b_max, sau đó GIẢM (không xóa) điểm tin cậy của các khung bao lân "
        "cận theo IoU với b_max:",
    )
    add_equation(
        doc,
        "c_i ← c_i · exp(−IoU(b_max, b_i)² / σ)",
        3,
        "Khung bao có điểm tin cậy sau cùng thấp hơn ngưỡng (0,3 trong thực nghiệm) bị loại. σ=0,5 kiểm "
        "soát tốc độ suy giảm.",
    )
    add_para(doc, "Output:", bold=True)
    add_para(doc, "Danh sách N cá thể duy nhất trên toàn ảnh, mỗi cá thể gồm khung bao toàn cục và điểm tin cậy đã hợp nhất.")

    add_heading(doc, "3.4. Module 4: Đo kích thước bất biến góc xoay", level=2)
    add_para(doc, "Input:", bold=True)
    add_para(doc, "Ảnh gốc I và tập N khung bao đã hợp nhất từ Module 3.")
    add_para(doc, "Process:", bold=True)
    for bullet in [
        "Với mỗi khung bao (x1,y1,x2,y2), cắt vùng ảnh con mở rộng thêm 15% biên mỗi phía.",
        "Nhị phân hóa vùng cắt bằng ngưỡng Otsu tự động (nền khay sáng, tôm sẫm màu → phân tách tốt mà "
        "không cần model phân đoạn riêng).",
        "Tìm contour lớn nhất; nếu diện tích contour quá nhỏ (nhiễu), dùng khung bao trục ngang làm "
        "phương án dự phòng (fallback).",
        "Áp dụng cv2.minAreaRect lên contour để lấy hình chữ nhật xoay nhỏ nhất bao quanh — cho chiều "
        "dài l, chiều rộng w và góc nghiêng θ thực của cá thể, không phụ thuộc hướng nằm trong ảnh.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")
    doc.add_paragraph()
    add_equation(doc, "A_axis = w_bbox × h_bbox   ;   A_rot = l × w", 4, "A_axis: diện tích khung bao trục ngang (cách đo cũ). A_rot: diện tích hình chữ nhật xoay (cách đo đề xuất).")
    add_equation(doc, "Inflation Ratio I = A_axis / A_rot", 5, "I đo mức độ phóng đại của cách đo cũ so với cách đo đề xuất trên cùng một cá thể; I=1 nghĩa là không chênh lệch (tôm nằm ngang/dọc), I lớn nghĩa là tôm nằm nghiêng và bbox trục ngang phóng đại mạnh.")
    add_para(
        doc,
        "Các cá thể sau đó được phân vào 3 nhóm kích thước bằng ngưỡng tam phân vị θ₃₃, θ₆₆ của A_rot "
        "(chuẩn hóa theo diện tích patch 640×640) tính trên dữ liệu huấn luyện, và độ đồng đều của một "
        "lô/ảnh được đánh giá bằng hệ số biến thiên trên đại lượng kích thước r = √A_rot:",
    )
    add_equation(doc, "CV = (σ_r / μ_r) × 100%", 6)
    add_para(doc, "Output:", bold=True)
    add_para(doc, "Với mỗi cá thể: (l, w, θ, A_rot, nhóm kích thước). Toàn ảnh: tổng số đếm, phân bố 3 nhóm kích thước, CV%.")

    add_heading(doc, "3.4.1. Phát hiện và khắc phục vấn đề nhãn chỉ đánh dấu phần đầu", level=3)
    add_para(
        doc,
        "Module 4 ở trên giải quyết đúng vấn đề đã nêu (bbox trục ngang bị phóng đại khi tôm nằm "
        "nghiêng), nhưng giả định ngầm rằng khung bao đầu vào — dù trục ngang hay xoay — luôn bao trọn "
        "TOÀN THÂN cá thể. Khi rà soát định dạng nhãn thực tế trong Dataset/train/labels để chuẩn bị số "
        f"liệu cho mục 3.1, phát hiện {vn_int(fb['label_format_audit']['bbox_only_files'])}/"
        f"{vn_int(fb['label_format_audit']['bbox_only_files']+fb['label_format_audit']['polygon_pure_files']+fb['label_format_audit']['mixed_files'])} "
        "file nhãn chỉ chứa khung bao 5-token (lớp, cx, cy, w, h) với kích thước rất nhỏ (~20×20px trên "
        f"patch 640×640) — tương ứng {vn(fb['label_format_audit']['pct_head_only_objects'],1)}% tổng số "
        f"instance ({vn_int(fb['label_format_audit']['bbox_head_only_objects'])} nhãn) — trong khi chỉ "
        f"{vn_int(fb['label_format_audit']['polygon_pure_files'])} file (đều thuộc CÙNG một ảnh khay gốc) "
        "có nhãn dạng đa giác bao trọn từ đầu đến đuôi. Quan sát trực quan xác nhận: với các nhãn bbox "
        "nhỏ, phần đuôi mảnh của ấu trùng tôm — vốn là phần dài nhất — hoàn toàn nằm ngoài khung bao, nên "
        "dù Module 4 có đo bất biến góc xoay chính xác đến đâu, vùng cắt quanh khung bao (±15%) vẫn không "
        "bao giờ chứa đủ pixel của toàn bộ cá thể để đo đúng.",
    )
    add_para(
        doc,
        "Giải pháp gán nhãn lại thủ công toàn bộ ~143 nghìn instance là không khả thi trong thời gian cho "
        "phép. Thay vào đó, nghiên cứu đề xuất một quy trình bán tự động kiểu teacher-student, tận dụng "
        "chính phần dữ liệu đã có nhãn toàn thân làm tín hiệu giám sát:",
    )
    for bullet in [
        f"(1) Huấn luyện một mô hình YOLO11n nhỏ ('teacher') chỉ trên {fb['teacher_model']['train_images']} "
        f"ảnh train / {fb['teacher_model']['val_images']} ảnh val có nhãn đa giác toàn thân thuần túy, "
        "nhãn được quy đổi về khung bao bao ngoài (AABB) của đa giác để huấn luyện ở chế độ detect "
        "thường.",
        "(2) Suy luận mô hình teacher trên TOÀN BỘ ảnh của Dataset (bao gồm các ảnh từ nguồn/buổi chụp "
        "khác hoàn toàn với ảnh dùng huấn luyện teacher) để có dự đoán khung bao toàn thân ứng viên cho "
        "mọi cá thể.",
        "(3) Với mỗi nhãn đầu-only gốc, tìm dự đoán toàn thân chứa đúng tâm của nhãn đầu-only đó (ràng "
        "buộc vị trí), diện tích dự đoán phải lớn hơn nhãn gốc nhưng không vượt quá 80 lần (loại dự đoán "
        "vô lý/gộp nhầm nhiều cá thể) — chỉ khi thỏa cả hai điều kiện mới THAY THẾ nhãn đầu-only bằng "
        "khung bao toàn thân; ngược lại GIỮ NGUYÊN nhãn gốc thay vì suy đoán bừa.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")
    doc.add_paragraph()
    add_equation(
        doc,
        "chấp_nhận(b_head, b_pred) = [center(b_head) ∈ b_pred] ∧ [0,9 ≤ area(b_pred)/area(b_head) ≤ 80]",
        7,
        "Điều kiện ghép cặp để thay nhãn đầu-only bằng dự đoán toàn thân từ mô hình teacher; b_head là "
        "nhãn đầu-only gốc, b_pred là một khung bao dự đoán của teacher.",
    )
    add_para(
        doc,
        f"Áp dụng trên toàn bộ {vn_int(fb['fullbody_dataset_build']['extended_from_head_only']+fb['fullbody_dataset_build']['kept_head_only_no_confident_match']+fb['fullbody_dataset_build']['already_fullbody_from_polygon'])} "
        f"instance của Dataset, quy trình mở rộng thành công "
        f"{vn_int(fb['fullbody_dataset_build']['extended_from_head_only'])} nhãn "
        f"({vn(fb['fullbody_dataset_build']['extension_rate_pct'],1)}% số nhãn đầu-only), giữ nguyên "
        f"{vn_int(fb['fullbody_dataset_build']['kept_head_only_no_confident_match'])} nhãn do không tìm "
        "được dự đoán đủ tin cậy (thận trọng hơn là sai). Kết quả được gộp cùng một bộ ảnh cá thể đơn lẻ "
        f"đã có nhãn toàn thân từ trước ({vn_int(fb['fullbody_dataset_build']['merged_from_individual_photos'])} "
        "ảnh, một nguồn ảnh khác — chụp riêng từng con thay vì cả khay) thành bộ dữ liệu hợp nhất "
        f"datatom_gan_nhan_toan_than ({vn_int(fb['fullbody_dataset_build']['total_images'])} ảnh). Một mô "
        "hình YOLO11n sản xuất mới được huấn luyện lại từ đầu trên bộ dữ liệu này "
        f"({fb['production_fullbody_detector']['epochs_stopped']}/{fb['production_fullbody_detector']['epochs_configured']} "
        f"epoch, dừng sớm tại epoch tốt nhất {fb['production_fullbody_detector']['best_epoch']}), đạt "
        f"mAP50={vn(fb['production_fullbody_detector']['val_mAP50']*100,1)}%, "
        f"mAP50-95={vn(fb['production_fullbody_detector']['val_mAP50_95']*100,1)}% trên "
        f"{vn_int(fb['production_fullbody_detector']['val_instances'])} instance tập valid — mô hình này "
        "chỉ dùng để đánh giá đóng góp trong mục 4.2.1, KHÔNG thay thế mô hình YOLOv8n/YOLOv11n đang vận "
        "hành trong ứng dụng thực tế (mục 4.4).",
    )
    add_para(
        doc,
        "Quan sát bổ sung trong quá trình đánh giá: chỉ mở rộng khung bao đầu vào là chưa đủ — bước phân "
        "đoạn Otsu toàn cục của Module 4 (mục 3.4) vẫn bỏ sót phần đuôi có độ tương phản thấp ngay cả khi "
        "được cấp một khung bao toàn thân đúng, vì ngưỡng Otsu tính trên toàn vùng cắt dễ bị chi phối bởi "
        "nền và nhiễu nền chiếm đa số diện tích. Mục 4.2.1 trình bày một cải tiến bước phân đoạn (tách "
        "nền cục bộ bằng phép đóng hình thái học thay vì ngưỡng Otsu toàn cục) giải quyết vấn đề này, "
        "được đánh giá cùng với hiệu quả của việc mở rộng nhãn.",
    )

    add_heading(doc, "3.5. Đánh giá triển khai Edge AI qua lượng tử hóa", level=2)
    add_para(
        doc,
        "Để đánh giá khả năng triển khai trên thiết bị di động/nhúng giá rẻ, mỗi mô hình (YOLOv8n, "
        "YOLOv11n) được export sang 3 cấu hình độ chính xác số: PyTorch FP32 (gốc), ONNX FP16 (giảm độ "
        "chính xác số xuống 16-bit), và ONNX INT8 (lượng tử hóa post-training, hiệu chỉnh bằng 386 ảnh "
        "tập valid). Với mỗi cấu hình, đo: kích thước file, độ trễ suy luận trung bình trên CPU (20 lần "
        "lặp sau 3 lần khởi động), và độ chính xác mAP50/mAP50-95 trên tập test độc lập — khác với nhiều "
        "báo cáo kỹ thuật chỉ đo kích thước/tốc độ mà bỏ qua ảnh hưởng đến độ chính xác.",
    )
    add_equation(
        doc,
        "W_INT8 = clip( round(W_FP32 / Scale) + ZeroPoint , −128, 127 )",
        8,
        "Công thức lượng tử hóa tuyến tính chuẩn chuyển trọng số FP32 sang số nguyên 8-bit, trong đó "
        "Scale và ZeroPoint được ước lượng từ phân bố giá trị trọng số/kích hoạt trên tập hiệu chỉnh.",
    )
    add_missing_note(
        doc,
        "Đo lại trên thiết bị ARM/di động thật",
        "Toàn bộ số liệu kích thước file/độ chính xác ở mục 4.3 là số đo thật, nhưng độ trễ hiện chỉ đo "
        "trên CPU x86 của máy phát triển. Kết quả ở mục 4.3 cho thấy điều này tạo ra sự khác biệt quan "
        "trọng (lượng tử hóa KHÔNG giúp tăng tốc trên x86) — cần đo lại trên chip ARM/NPU thực tế của "
        "điện thoại để có kết luận đúng cho mục tiêu Edge AI.",
        source_hint="Raspberry Pi 4/5, điện thoại Android (Termux), hoặc dùng app ShrimpSense qua "
        "TestFlight/Xcode trên iPhone nếu có Mac.",
    )
    doc.add_page_break()

    # ===== 4. Kết quả =====
    add_heading(doc, "4. KẾT QUẢ THỰC NGHIỆM", level=1)

    add_heading(doc, "4.1. Hiệu quả pipeline cắt mảnh chồng lấp + gộp biên", level=2)
    add_para(
        doc,
        "Do bộ dữ liệu hiện tại chỉ chứa các patch 640×640 đã cắt sẵn (không có ảnh gốc độ phân giải cao "
        "hơn), pipeline được kiểm chứng bằng cách tự tái cắt một patch mật độ cao thành các mảnh nhỏ hơn "
        "chồng lấp (S=320px, α=0,2) — cơ chế sliding-window, ánh xạ tọa độ và Soft-NMS hoạt động giống "
        "hệt với ảnh kích thước lớn hơn, chỉ khác về số lượng mảnh sinh ra.",
    )
    add_table_from_rows(
        doc,
        ["Chỉ số", "Giá trị"],
        [
            ["Cửa sổ cắt / chồng lấp (demo)", f"{tiling['demo_window_px']}px / {tiling['demo_overlap']}"],
            ["Số mảnh sinh ra", str(tiling["num_tiles"])],
            ["Phát hiện thô (trước gộp, cộng dồn các mảnh)", str(tiling["num_raw_detections_before_merge"])],
            ["Phát hiện SAU Soft-NMS", str(tiling["num_detections_after_soft_nms"])],
            ["Phát hiện khi chạy 1 lần trên cả ảnh (đối chứng)", str(tiling["num_detections_single_pass_baseline"])],
        ],
    )
    add_para(
        doc,
        f"Soft-NMS loại bỏ {tiling['duplicate_reduction_count']} phát hiện trùng lặp phát sinh từ vùng "
        f"chồng lấp ({tiling['num_raw_detections_before_merge']} → {tiling['num_detections_after_soft_nms']}"
        f"), đồng thời số phát hiện sau gộp ({tiling['num_detections_after_soft_nms']}) vẫn nhiều hơn "
        f"{vn((tiling['num_detections_after_soft_nms'] - tiling['num_detections_single_pass_baseline']) / tiling['num_detections_single_pass_baseline'] * 100, 1)}"
        "% so với chạy một lần trên toàn ảnh — phù hợp với phát hiện của [1] "
        "rằng giảm kích thước receptive field (ảnh nhỏ hơn) giúp mô hình phát hiện tốt hơn các đối tượng "
        "nhỏ bị bỏ sót khi xử lý trên toàn ảnh.",
    )
    add_image(doc, os.path.join(ANNOT, "tiling_merge_comparison.jpg"), "Hình 2. So sánh phát hiện trước (đỏ, trái) và sau (xanh, phải) khi gộp bằng Soft-NMS", width_cm=15.5)

    add_para(
        doc,
        "Đánh đổi tốc độ: trên một ảnh thử nghiệm 1280×1280px (ghép 2×2 từ ảnh mật độ cao để mô phỏng "
        "ảnh lớn), pipeline chia thành "
        f"{tiling_lat['num_tiles']} mảnh 640×640 (α=0,2), với độ trễ trung bình "
        f"{vn(tiling_lat['tiled_latency_ms'],1)} ms — gấp "
        f"{vn(tiling_lat['tiled_latency_ms']/tiling_lat['single_pass_latency_ms'],1)} lần so với chạy 1 "
        f"lần trên toàn ảnh đã thu nhỏ ({vn(tiling_lat['single_pass_latency_ms'],1)} ms), đổi lại tìm "
        "được nhiều cá thể hơn đáng kể (544 so với 300 — xem mục 5). Đây là đánh đổi độ phủ phát hiện "
        "(recall) và độ trễ cần cân nhắc tùy ngữ cảnh sử dụng thực tế.",
    )

    add_heading(doc, "4.2. Hiệu quả đo kích thước bất biến góc xoay", level=2)
    add_table_from_rows(
        doc,
        ["Ảnh thử nghiệm", "Số phát hiện", "Tỉ lệ phóng đại TB", "Tỉ lệ phóng đại tối đa", "Số fallback (Otsu lỗi)"],
        [
            [
                r["image"][:28],
                r["num_detections"],
                vn(r["mean_inflation_ratio"], 2),
                vn(r["max_inflation_ratio"], 2),
                r["fallback_count"],
            ]
            for r in rot
        ],
    )
    add_para(
        doc,
        f"Trên tổng cộng {total_dets} cá thể được kiểm tra, diện tích khung bao trục ngang phóng đại "
        f"trung bình {vn(mean_inflation,2)} lần (tối đa {vn(max_inflation,2)} lần) so với diện tích hình "
        f"chữ nhật xoay thực đo được — xác nhận định lượng vấn đề nêu ở mục 1. Thuật toán Otsu + "
        f"minAreaRect trích xuất thành công hình dạng thực cho "
        f"{vn((1 - total_fallback/total_dets)*100, 1)}% số cá thể; "
        f"{total_fallback} trường hợp phải dùng khung bao trục ngang làm phương án dự phòng (thường do "
        "nền không đồng nhất hoặc hai cá thể dính sát nhau trong cùng khung bao).",
    )
    add_image(doc, os.path.join(ANNOT, "rotation_compare_patch_10_IMG20240109.jpg"), "Hình 3. So sánh trực quan: khung bao trục ngang (đỏ, trái) vs hình chữ nhật xoay bất biến góc (xanh, phải)", width_cm=15.5)
    add_image(doc, os.path.join(CHARTS, "size_distribution.png"), "Hình 4. Phân bố kích thước tôm giống theo diện tích (ngưỡng tam phân vị tính trên nhãn huấn luyện)", width_cm=10)

    add_heading(doc, "4.2.1. Hiệu quả tái gán nhãn toàn thân (mục 3.4.1)", level=3)
    old_area = fb["size_area_comparison"]["head_only_mixed_mean_area"]
    new_area = fb["size_area_comparison"]["fullbody_mean_area"]
    add_table_from_rows(
        doc,
        ["Chỉ số (diện tích nhãn chuẩn hóa)", "Trước (lẫn 97,3% đầu-only)", "Sau (toàn thân)"],
        [
            ["Số instance", vn_int(fb_thresh_old["num_instances"]), vn_int(fb_thresh_new["num_instances"])],
            ["Diện tích trung bình", f"{old_area:.6f}", f"{new_area:.6f}"],
            ["Độ lệch chuẩn", f"{fb['size_area_comparison']['head_only_mixed_std_area']:.6f}", f"{fb['size_area_comparison']['fullbody_std_area']:.6f}"],
            ["Ngưỡng nhỏ/vừa (tam phân vị)", f"{fb_thresh_old['tertile_small_max']:.6f}", f"{fb_thresh_new['tertile_small_max']:.6f}"],
            ["Ngưỡng vừa/lớn (tam phân vị)", f"{fb_thresh_old['tertile_medium_max']:.6f}", f"{fb_thresh_new['tertile_medium_max']:.6f}"],
        ],
    )
    add_para(
        doc,
        f"Diện tích nhãn trung bình tăng {vn(fb['size_area_comparison']['area_increase_factor'],2)} lần "
        "sau khi tái gán nhãn toàn thân — xác nhận định lượng mức độ sai lệch mà nhãn đầu-only gây ra cho "
        "MỌI thống kê kích thước tính trên dữ liệu gốc (bao gồm ngưỡng phân loại nhỏ/vừa/lớn dùng ở Hình "
        "4, vốn bị kéo lệch thấp vì phần lớn mẫu chỉ đo được vùng đầu).",
    )
    fb_img2 = fb_rot[1] if len(fb_rot) > 1 else fb_rot[0]
    add_table_from_rows(
        doc,
        ["Chỉ số (ảnh đại diện, nguồn đầu-only)", "Model cũ (box đầu-only)", "Model mới (box toàn thân)"],
        [
            ["Số phát hiện", fb_img2["old_model_headonly"]["num_detections"], fb_img2["new_model_fullbody"]["num_detections"]],
            ["Độ dài khung bao TB (px)", fb_img2["old_model_headonly"]["mean_box_length_px"], fb_img2["new_model_fullbody"]["mean_box_length_px"]],
            ["Độ dài đo được qua segmentation cải tiến (px)", fb_img2["old_model_headonly"]["mean_rotated_length_px"], fb_img2["new_model_fullbody"]["mean_rotated_length_px"]],
        ],
    )
    box_growth = (fb_img2["new_model_fullbody"]["mean_box_length_px"] - fb_img2["old_model_headonly"]["mean_box_length_px"]) / fb_img2["old_model_headonly"]["mean_box_length_px"] * 100
    measured_growth = (fb_img2["new_model_fullbody"]["mean_rotated_length_px"] - fb_img2["old_model_headonly"]["mean_rotated_length_px"]) / fb_img2["old_model_headonly"]["mean_rotated_length_px"] * 100
    add_para(
        doc,
        f"Trên cùng một ảnh test (nguồn ảnh chủ yếu có nhãn đầu-only), mô hình mới cho khung bao dài hơn "
        f"trung bình {vn(box_growth,0)}% so với mô hình cũ. Đáng chú ý: khi dùng NGUYÊN bước phân đoạn "
        "Otsu toàn cục gốc của Module 4 để đo lại trên khung bao mới (to hơn), độ dài đo được hầu như "
        "KHÔNG đổi (chỉ +8%) — kiểm tra mặt nạ nhị phân cho thấy phần đuôi tôm có độ tương phản quá thấp "
        "để vượt ngưỡng Otsu toàn cục, dù đã nằm trong vùng cắt. Thay Otsu bằng tách nền cục bộ (đóng "
        "hình thái học ước lượng nền cục bộ, trừ ảnh gốc, ngưỡng thích ứng — cùng kỹ thuật dùng để mở "
        f"rộng nhãn ở mục 3.4.1) giúp độ dài đo được tăng {vn(measured_growth,0)}% — bám sát mức tăng của "
        "khung bao đầu vào hơn hẳn. Kết luận quan trọng: CẦN CẢ HAI cải tiến phối hợp — khung bao đầu vào "
        "đủ lớn (để vùng cắt chứa trọn cá thể) VÀ bước phân đoạn đủ nhạy (để tận dụng được vùng cắt đó) — "
        "chỉ riêng một trong hai không đủ để khắc phục triệt để sai số đo kích thước.",
    )
    add_image(doc, os.path.join(ANNOT, "rotation_compare_fullbody_patch_10_IMG20240109.jpg"), "Hình 6. So sánh model cũ (trái, box đầu-only) và model mới (phải, box toàn thân) — cùng dùng segmentation cải tiến", width_cm=15.5)
    add_image(doc, os.path.join(ANNOT, "rotation_compare_fullbody_patch_0_2_png.rf.180.jpg"), "Hình 7. So sánh trên ảnh nguồn đã có nhãn toàn thân từ trước — chênh lệch nhỏ hơn do dữ liệu huấn luyện gốc của model cũ với ảnh này vốn đã tốt", width_cm=15.5)

    add_heading(doc, "4.3. Đánh đổi khi lượng tử hóa mô hình cho Edge AI", level=2)
    quant_table_rows = []
    for model in ["YOLOv8n", "YOLOv11n"]:
        for fmt in ["PyTorch FP32", "ONNX FP16", "ONNX INT8"]:
            r = quant_by[(model, fmt)]
            if fmt == "PyTorch FP32":
                map50 = test_eval[model]["mAP50"] * 100
                map5095 = test_eval[model]["mAP50-95"] * 100
            elif fmt == "ONNX INT8":
                map50 = int8_eval[model]["mAP50"] * 100
                map5095 = int8_eval[model]["mAP50-95"] * 100
            else:
                map50 = None
                map5095 = None
            quant_table_rows.append(
                [
                    model,
                    fmt,
                    vn(r["size_mb"], 2),
                    vn(r["latency_ms"], 2),
                    f"{vn(map50,2)}%" if map50 is not None else "—",
                    f"{vn(map5095,2)}%" if map5095 is not None else "—",
                ]
            )
    add_table_from_rows(
        doc,
        ["Model", "Định dạng", "Kích thước (MB)", "Latency CPU (ms)", "mAP50 (test)", "mAP50-95 (test)"],
        quant_table_rows,
    )
    add_para(
        doc,
        "(—: chưa đo trên bản FP16 — về lý thuyết và theo nhiều nghiên cứu đã công bố, FP16 gần như "
        "không làm giảm độ chính xác so với FP32; đây là giả định hợp lý nhưng CHƯA được kiểm chứng "
        "thực nghiệm trong nghiên cứu này, cần bổ sung nếu thời gian cho phép.)",
        italic=True,
    )
    add_image(doc, os.path.join(CHARTS, "quantization_comparison.png"), "Hình 5. So sánh kích thước và độ trễ CPU giữa 3 mức lượng tử hóa", width_cm=15.5)
    add_para(
        doc,
        f"Lượng tử hóa INT8 giảm kích thước file {pct(float(bench_by['YOLOv8n']['file_size_mb']), quant_by[('YOLOv8n','ONNX INT8')]['size_mb'])}% "
        f"(YOLOv8n) và {pct(float(bench_by['YOLOv11n']['file_size_mb']), quant_by[('YOLOv11n','ONNX INT8')]['size_mb'])}% "
        "(YOLOv11n) so với PyTorch FP32 gốc — mức giảm đáng kể, phù hợp mục tiêu triển khai trên bộ nhớ "
        "hạn chế. Tuy nhiên, trên CPU x86 của máy phát triển (không có kernel INT8 chuyên dụng như "
        "AVX-512 VNNI được kích hoạt đầy đủ qua ONNX Runtime CPU mặc định), độ trễ suy luận KHÔNG giảm "
        "mà còn TĂNG so với PyTorch FP32 gốc, đồng thời độ chính xác giảm rõ rệt — đặc biệt với "
        f"YOLOv11n: mAP50 giảm {vn((test_eval['YOLOv11n']['mAP50']-int8_eval['YOLOv11n']['mAP50'])*100,2)} "
        f"điểm % và mAP50-95 giảm "
        f"{vn((test_eval['YOLOv11n']['mAP50-95']-int8_eval['YOLOv11n']['mAP50-95'])*100,2)} điểm %, lớn "
        "hơn đáng kể so với YOLOv8n cùng điều kiện lượng tử hóa — cho thấy YOLOv11n nhạy cảm hơn với "
        "lượng tử hóa INT8 trên bộ dữ liệu này. Đây là một phát hiện thực nghiệm quan trọng: lượng tử "
        "hóa KHÔNG phải lúc nào cũng có lợi, và lợi ích thực tế phụ thuộc mạnh vào phần cứng đích — một "
        "luận điểm củng cố thêm sự cần thiết phải đo đạc trên thiết bị ARM/di động thật trước khi kết "
        "luận về chiến lược tối ưu hóa triển khai.",
    )

    add_heading(doc, "4.4. Ứng dụng thực tế: Web App (PWA) trên iPhone", level=2)
    add_para(
        doc,
        "Toàn bộ pipeline 4 module được triển khai thành một ứng dụng web (backend FastAPI + giao diện "
        "HTML/JS, mã nguồn mở công khai trên GitHub) và đóng gói dưới dạng Progressive Web App (PWA): "
        "khai báo manifest.json, service worker cache giao diện tĩnh, và các thẻ meta chuyên biệt cho "
        "Safari trên iOS (apple-mobile-web-app-capable, apple-touch-icon). Người dùng mở ứng dụng bằng "
        "Safari trên iPhone, chọn 'Thêm vào Màn hình chính' để cài như một ứng dụng độc lập (icon riêng, "
        "chạy toàn màn hình, không cần App Store/Xcode). Nút chụp ảnh dùng thuộc tính capture của HTML "
        "để mở thẳng camera sau của điện thoại.",
    )
    add_para(
        doc,
        "Khi ảnh tải lên lớn hơn 640px ở một chiều bất kỳ (trường hợp phổ biến với ảnh chụp trực tiếp từ "
        "camera điện thoại), backend tự động kích hoạt Module 1–3 (tiling + Soft-NMS); ảnh nhỏ hơn hoặc "
        "bằng 640px được xử lý trực tiếp. Kết quả trả về gồm ảnh minh họa với khung xoay theo nhóm kích "
        "thước, tổng số đếm, tỉ lệ 3 nhóm kích thước, CV%, và thống kê số mảnh/số phát hiện trước-sau gộp "
        "để minh bạch hoạt động của pipeline cho người dùng.",
    )
    add_missing_note(
        doc,
        "Ảnh chụp màn hình ứng dụng trên iPhone thật",
        "Ảnh màn hình 'Thêm vào Màn hình chính', icon ứng dụng ngoài màn hình chính, màn hình chụp ảnh "
        "bằng camera, và màn hình kết quả — minh chứng trực quan ứng dụng chạy được trên iPhone thật.",
        source_hint="Tự chụp khi demo theo hướng dẫn trong webapp/README.md (mục 'Cài lên iPhone như "
        "một app').",
    )
    doc.add_page_break()

    # ===== 5. Thảo luận =====
    add_heading(doc, "5. THẢO LUẬN", level=1)
    add_para(
        doc,
        "Ba kết quả thực nghiệm ở mục 4 cho thấy một bức tranh nhất quán: các kỹ thuật tưởng chừng đơn "
        "giản (cắt mảnh, đo hình xoay, giảm độ chính xác số) đều mang lại đánh đổi hai chiều cần được đo "
        "đạc tường minh thay vì giả định.",
    )
    add_para(
        doc,
        "Pipeline cắt mảnh chồng lấp cải thiện khả năng phát hiện đối tượng nhỏ (nhất quán với [1]) "
        "nhưng chi phí tính toán tăng gần tuyến tính theo số mảnh (9 mảnh → độ trễ gấp "
        f"~{round(tiling_lat['tiled_latency_ms']/tiling_lat['single_pass_latency_ms'])} lần). Trong triển "
        "khai thực tế, cần một chiến lược chọn cửa sổ/độ chồng lấp thích ứng theo độ phân giải ảnh đầu "
        "vào và yêu cầu thời gian phản hồi, thay vì dùng cấu hình cố định — đây là hướng 'adaptive' đúng "
        "nghĩa cần phát triển tiếp (hiện tại hệ thống mới chỉ thích ứng nhị phân: tiling hoặc không).",
    )
    add_para(
        doc,
        f"Phép đo kích thước bất biến góc xoay thay đổi đáng kể phân bố kích thước quan sát được so với "
        "cách đo bbox trục ngang cũ (minh chứng ở mục 4.2) — hệ quả trực tiếp là mọi kết luận về độ đồng "
        "đều (CV%) hay phân loại nhỏ/vừa/lớn tính trên dữ liệu trước đây dùng bbox trục ngang cần được "
        "xem xét lại. Phương pháp Otsu + minAreaRect có ưu điểm không cần huấn luyện lại mô hình hay thu "
        "thập nhãn OBB/polygon mới, nhưng phụ thuộc vào độ tương phản nền-vật thể; tỉ lệ fallback quan "
        "sát được (8,75% trên ảnh đầu, 0% trên ảnh thứ hai) cho thấy độ ổn định có thể thay đổi theo điều "
        "kiện ảnh, và là một giới hạn cần nêu rõ.",
    )
    add_para(
        doc,
        "Kết quả lượng tử hóa là phát hiện phản trực giác quan trọng nhất: INT8 giảm ~45–51% kích thước "
        "nhưng làm CHẬM latency và giảm độ chính xác trên CPU x86 — ngược với kỳ vọng phổ biến rằng "
        "lượng tử hóa luôn tăng tốc. Nguyên nhân nhiều khả năng là ONNX Runtime trên CPU x86 không tận "
        "dụng được kernel số nguyên tối ưu cho kiến trúc mạng YOLO, dẫn đến overhead giải lượng tử "
        "(dequantization) vượt quá lợi ích tính toán số nguyên. Đây là lý do khoa học, không phải hạn chế "
        "thực nghiệm, để khẳng định: SỐ LIỆU LATENCY TRÊN CPU X86 KHÔNG THỂ DÙNG ĐỂ DỰ ĐOÁN HIỆU NĂNG "
        "TRÊN CHIP ARM/NPU CỦA ĐIỆN THOẠI, nơi các kernel INT8 chuyên dụng (ví dụ Core ML trên iPhone, "
        "NNAPI trên Android) thường được tối ưu hóa phần cứng. Việc đo lại trên thiết bị đích thật là "
        "điều kiện bắt buộc, không phải tùy chọn, trước khi đưa ra khuyến nghị triển khai cuối cùng.",
    )
    add_para(
        doc,
        "Phát hiện về nhãn đầu-only (mục 3.4.1, 4.2.1) cho thấy một bài học tổng quát hơn nằm ngoài phạm "
        "vi kỹ thuật cụ thể của đề tài: lỗi ở TẦNG DỮ LIỆU GÁN NHÃN có thể làm vô hiệu hóa một cải tiến "
        "THUẬT TOÁN đúng đắn (Module 4 đo bất biến góc xoay vẫn đúng về mặt toán học, nhưng vô nghĩa nếu "
        "khung bao đầu vào không bao trọn vật thể) — một dạng lỗi khó phát hiện hơn lỗi thuật toán vì mô "
        "hình/pipeline vẫn chạy và trả ra kết quả có vẻ hợp lý, không có lỗi runtime nào báo hiệu. Quy "
        "trình teacher-student đề xuất cho thấy có thể khắc phục một phần vấn đề này mà không cần gán "
        f"nhãn thủ công lại từ đầu, nhưng tỉ lệ mở rộng thành công "
        f"({vn(fb['fullbody_dataset_build']['extension_rate_pct'],1)}%) cũng cho thấy giới hạn của hướng "
        "tiếp cận bán tự động: với các trường hợp đuôi quá mờ/nhiễu nền quá mạnh, mô hình teacher từ chối "
        "dự đoán tin cậy (đúng theo thiết kế, để tránh nhãn sai) và nhãn vẫn giữ nguyên đầu-only — nghĩa "
        "là ~41 nghìn instance còn lại vẫn cần được xem xét gán nhãn thủ công bổ sung nếu muốn độ phủ "
        "toàn thân 100% cho các nghiên cứu tiếp theo dùng cùng bộ dữ liệu.",
    )
    add_para(doc, "Các hạn chế khác cần nêu rõ:")
    for bullet in [
        "Pipeline tiling được kiểm chứng bằng cách tái cắt ảnh patch có sẵn do chưa có ảnh gốc độ phân "
        "giải cao trong bộ dữ liệu hiện tại — cơ chế thuật toán tổng quát cho ảnh kích thước bất kỳ, "
        "nhưng số liệu định lượng ở mục 4.1 mang tính minh họa, cần xác nhận lại trên ảnh chụp trực tiếp "
        "từ camera điện thoại ở độ phân giải thật.",
        "Module 1 chưa bao gồm hiệu chỉnh phối cảnh (perspective warp) hay xác định tỉ lệ pixel/mm từ "
        "khung tham chiếu — kích thước đo được (l, w) vẫn ở đơn vị pixel tương đối, chưa quy đổi ra mm.",
        "Soft-NMS là lựa chọn đơn giản hơn so với Weighted Boxes Fusion (WBF) — WBF tổng hợp tọa độ "
        "trung bình có trọng số thay vì chỉ giữ 1 khung bao, có thể cho vị trí chính xác hơn ở vùng chồng "
        "lấp và là hướng cải tiến trực tiếp cho nghiên cứu tiếp theo.",
        "3/197 ảnh test bị loại do lỗi định dạng nhãn (lẫn segment/detection) — cần rà soát lại pipeline "
        "gán nhãn gốc.",
        "Mô hình YOLO11n huấn luyện lại trên bộ dữ liệu toàn thân (mục 3.4.1, 4.2.1) hiện chỉ phục vụ "
        "đánh giá trong bài báo, CHƯA được tích hợp thay thế mô hình đang vận hành trong ứng dụng thực tế "
        "(mục 4.4) — việc tích hợp, đánh giá hồi quy (regression testing) trên toàn bộ pipeline, và so "
        "sánh trực tiếp độ chính xác đếm số lượng giữa hai mô hình là bước tiếp theo cần thực hiện trước "
        "khi thay thế mô hình sản xuất.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")
    doc.add_paragraph()
    doc.add_page_break()

    # ===== 6. Kết luận =====
    add_heading(doc, "6. KẾT LUẬN", level=1)
    add_para(
        doc,
        "Bài báo đề xuất và hiện thực một pipeline 4 module cho hệ thống đếm tôm giống hướng tới triển "
        "khai Edge AI: (1) suy luận cắt mảnh chồng lấp với khử trùng lặp biên bằng Soft-NMS, giải quyết "
        "bài toán ảnh đầu vào độ phân giải cao; (2) đo kích thước bất biến góc xoay bằng Otsu + "
        "minAreaRect, giải quyết trực tiếp lỗi phóng đại kích thước (trung bình "
        f"{vn(mean_inflation,2)} lần, tối đa {vn(max_inflation,2)} lần) của cách đo bbox trục ngang "
        "truyền thống mà không cần huấn luyện lại mô hình; (3) đánh giá định lượng đánh đổi khi lượng tử "
        "hóa mô hình (FP32→FP16→INT8), phát hiện rằng trên CPU x86, lượng tử hóa giảm kích thước nhưng "
        "không cải thiện — thậm chí làm giảm — tốc độ và độ chính xác, nhấn mạnh sự cần thiết phải đánh "
        "giá trên phần cứng đích thực tế trước khi triển khai; (4) phát hiện định lượng rằng "
        f"{vn(fb['label_format_audit']['pct_head_only_objects'],1)}% nhãn huấn luyện gốc chỉ đánh dấu "
        "phần đầu tôm thay vì toàn thân — một lỗi ở tầng dữ liệu đủ nghiêm trọng để làm sai lệch mọi phép "
        "đo kích thước dù thuật toán đo có đúng đắn — và đề xuất quy trình tái gán nhãn bán tự động kiểu "
        "teacher-student kết hợp cải tiến bước phân đoạn (tách nền cục bộ thay Otsu toàn cục), giúp diện "
        f"tích nhãn trung bình tăng {vn(fb['size_area_comparison']['area_increase_factor'],2)} lần và độ "
        f"dài đo được trên ảnh thử nghiệm tăng thêm {vn(measured_growth,0)}%, mà không cần gán nhãn thủ "
        "công lại toàn bộ dữ liệu. Toàn bộ hệ thống được hiện thực hóa thành "
        "một ứng dụng web dạng PWA cài đặt được trên iPhone, chứng minh tính khả thi thực tế của pipeline "
        "đề xuất. Hướng phát triển tiếp theo tập trung vào: đo đạc trên thiết bị ARM/di động thật, thay "
        "thế Soft-NMS bằng Weighted Boxes Fusion, bổ sung hiệu chỉnh phối cảnh và tỉ lệ pixel/mm, mở rộng "
        "chiến lược tiling thành cơ chế thích ứng theo độ phân giải ảnh đầu vào, gán nhãn thủ công bổ sung "
        "cho phần instance còn lại chưa mở rộng được tự động, và tích hợp mô hình huấn luyện trên dữ liệu "
        "toàn thân vào ứng dụng sản xuất sau khi đánh giá hồi quy đầy đủ.",
    )
    doc.add_page_break()

    # ===== Tài liệu tham khảo =====
    add_heading(doc, "TÀI LIỆU THAM KHẢO", level=1)
    refs = [
        "Duan, H.; Wang, J.; Zhang, Y.; Wu, X.; Peng, T.; Liu, X.; Deng, D. Shrimp Larvae Counting Based "
        "on Improved YOLOv5 Model with Regional Segmentation. Sensors 2024, 24, 6328.",
        "Hsieh, Y.K.; Hsieh, J.W.; Hu, W.C.; Tseng, Y.C. AIoT-Based Shrimp Larvae Counting System Using "
        "Scaled Multilayer Feature Fusion Network. IEEE Internet Things J. 2024, early access.",
        "Zhou, C.; Yang, G.; Sun, L.; Wang, S.; Song, W.; Guo, J. Counting, locating, and sizing of "
        "shrimp larvae based on density map regression. Aquac. Int. 2024, 32, 3147–3168.",
    ]
    for i, r in enumerate(refs, 1):
        add_para(doc, f"[{i}] {r}")
    add_missing_note(
        doc,
        "Bổ sung danh mục tài liệu tham khảo đầy đủ",
        "Bắt buộc thêm trước khi nộp: [4] Bodla et al. (Soft-NMS, ICCV 2017), [5] Solovyev et al. (WBF, "
        "2021), trích dẫn chính thức YOLOv8/YOLO11 (Ultralytics), và các tài liệu khác được trích trong "
        "bài (xem danh sách 53 tài liệu tham khảo gốc do GVHD cung cấp — chọn lọc các mục liên quan trực "
        "tiếp đến tiling/Soft-NMS/quantization/rotated bbox để trích dẫn, tránh liệt kê thừa).",
    )

    out_path = os.path.join(ROOT, "Bao_cao_ShrimpSense.docx")
    doc.save(out_path)
    print("Da luu bao cao:", out_path)


if __name__ == "__main__":
    main()
