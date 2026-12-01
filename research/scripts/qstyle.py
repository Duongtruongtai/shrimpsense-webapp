"""
Quy chuan thiet ke hinh anh dung chung cho toan bo figure cua bao bao
ShrimpSense (chuan Scopus Q1): bang mau khoa hoc, font, kich thuoc cot,
va cac ham tro giup ve chart/overlay OpenCV co dau tieng Viet.

Import module nay o dau moi script ve hinh thay vi dinh nghia mau/font
rieng le, de dam bao toan bo Hinh 1-8 dong nhat phong cach.
"""
import os

import matplotlib
import matplotlib.font_manager as fm

# --- Font: Arial (sans-serif, day du dau tieng Viet) ---------------------
_ARIAL_PATH = "C:/Windows/Fonts/arial.ttf"
_ARIAL_BOLD_PATH = "C:/Windows/Fonts/arialbd.ttf"
if os.path.exists(_ARIAL_PATH):
    fm.fontManager.addfont(_ARIAL_PATH)
    matplotlib.rcParams["font.family"] = "Arial"
else:
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["font.size"] = 9
matplotlib.rcParams["axes.titlesize"] = 10
matplotlib.rcParams["axes.labelsize"] = 9
matplotlib.rcParams["legend.fontsize"] = 8.5
matplotlib.rcParams["xtick.labelsize"] = 8.5
matplotlib.rcParams["ytick.labelsize"] = 8.5
matplotlib.rcParams["axes.unicode_minus"] = False

# --- Bang mau khoa hoc (muc I trong quy chuan thiet ke) -------------------
NAVY = "#003366"          # khoi chuc nang / nen chinh (dam)
SLATE_BLUE = "#2B4C7E"    # khoi chuc nang / nen chinh
CYAN = "#00A8E8"          # nhan manh / luoi / duong phu
CRIMSON = "#D62828"       # canh bao / AABB / khung bao truc ngang / truoc loc
EMERALD = "#2A9D8F"       # ket qua chuan / minAreaRect / sau loc
TEAL = "#00B4D8"          # bien the cua emerald khi can phan biet them
AMBER = "#F4A261"         # trung lap / nhieu / nhanh phu
NEUTRAL_GRAY = "#555555"  # vien trung tinh / anh dau vao / output
LIGHT_FILL = "#EAF2FB"    # nen nhat cho khoi lien quan Navy/Slate

# Bang mau 2-chuoi dung cho so sanh YOLOv8n vs YOLOv11n xuyen suot bai bao
MODEL_COLORS = {"YOLOv8n": SLATE_BLUE, "YOLOv11n": EMERALD}

# Bang mau 3 muc luong tu hoa
QUANT_COLORS = {"FP32": SLATE_BLUE, "FP16": AMBER, "INT8": CRIMSON}

# --- Kich thuoc trang (quy doi cm -> inch) --------------------------------
CM_TO_IN = 1 / 2.54
COL1_W_IN = 8.5 * CM_TO_IN   # do rong 1 cot
COL2_W_IN = 17.5 * CM_TO_IN  # do rong 2 cot (full trang)

DPI = 300

# --- OpenCV/PIL: ve text tieng Viet co dau tren anh overlay ---------------
try:
    from PIL import Image, ImageDraw, ImageFont

    _PIL_OK = True
except ImportError:
    _PIL_OK = False

_FONT_CACHE = {}


def _get_pil_font(size=18, bold=False):
    path = _ARIAL_BOLD_PATH if bold else _ARIAL_PATH
    key = (path, size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
        except Exception:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def hex_to_bgr(hex_color):
    """'#D62828' -> (40, 40, 214) cho cv2 (thu tu BGR)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def put_text_vn(cv2_image, text, org, color_hex, font_size=18, bold=False, bg=True):
    """Ve chu tieng Viet co dau len anh numpy BGR (cv2) bang PIL, tra ve
    anh numpy BGR moi. Neu bg=True, ve mot nen trang mo phia sau de chu
    de doc tren anh thuc te."""
    if not _PIL_OK:
        import cv2

        cv2.putText(cv2_image, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_size / 30, hex_to_bgr(color_hex), 1, cv2.LINE_AA)
        return cv2_image

    import cv2
    import numpy as np

    img_rgb = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img, "RGBA")
    font = _get_pil_font(font_size, bold=bold)

    if bg:
        bbox = draw.textbbox(org, text, font=font)
        pad = 3
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(255, 255, 255, 235),
        )

    h = color_hex.lstrip("#")
    rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    draw.text(org, text, font=font, fill=rgb)

    out = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return out


def panel_label(ax, label, loc=(-0.08, 1.05)):
    """Dan nhan (a), (b), (c)... o goc tren-trai cua mot subplot, theo
    quy chuan sub-figure cua tap chi Scopus Q1."""
    ax.text(
        loc[0], loc[1], f"({label})", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right"
    )
