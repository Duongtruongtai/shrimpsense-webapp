# -*- coding: utf-8 -*-
"""FastAPI backend cho ShrimpSense Web App - dem & phan loai kich thuoc
tom giong bang YOLOv8n / YOLOv11n.

Chay local:
    uvicorn app.main:app --reload --port 8000
Sau do mo trinh duyet: http://localhost:8000
"""
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .core_pipeline import analyze_image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
STATIC_DIR = os.path.join(ROOT_DIR, "static")
SAMPLE_DIR = os.path.join(ROOT_DIR, "sample_images")

app = FastAPI(title="ShrimpSense API", description="Dem & phan loai kich thuoc tom giong bang YOLO")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/sample_images", StaticFiles(directory=SAMPLE_DIR), name="sample_images")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/samples")
def list_samples():
    files = sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    return {"samples": [f"/sample_images/{f}" for f in files]}


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    model: str = Form("yolo11n"),
    conf: float = Form(0.25),
):
    if model not in ("yolov8n", "yolo11n"):
        raise HTTPException(status_code=400, detail="model phai la 'yolov8n' hoac 'yolo11n'")
    if not 0.01 <= conf <= 0.9:
        raise HTTPException(status_code=400, detail="conf phai trong khoang 0.01 - 0.9")

    content = await file.read()
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Anh qua lon (toi da 15MB)")

    try:
        result = analyze_image(content, model_key=model, conf=conf)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return JSONResponse(result)


@app.get("/api/health")
def health():
    return {"status": "ok"}
