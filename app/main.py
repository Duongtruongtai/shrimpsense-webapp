# -*- coding: utf-8 -*-
"""FastAPI backend cho ShrimpSense Web App - dem & phan loai kich thuoc
tom giong bang YOLOv11n, kem quan ly ho giong (them/xoa ho, lich su tha
giong).

Chay local:
    uvicorn app.main:app --reload --port 8000
Sau do mo trinh duyet: http://localhost:8000
"""
import os
from datetime import date

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .core_pipeline import analyze_image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
STATIC_DIR = os.path.join(ROOT_DIR, "static")
SAMPLE_DIR = os.path.join(ROOT_DIR, "sample_images")

app = FastAPI(title="ShrimpSense API", description="Dem & phan loai kich thuoc tom giong bang YOLOv11n")

db.init_db()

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
    conf: float = Form(0.25),
):
    if not 0.01 <= conf <= 0.9:
        raise HTTPException(status_code=400, detail="conf phai trong khoang 0.01 - 0.9")

    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Anh qua lon (toi da 20MB)")

    try:
        result = analyze_image(content, conf=conf)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return JSONResponse(result)


@app.get("/api/health")
def health():
    return {"status": "ok"}


# ---------------- Quan ly ho giong ----------------

class PondCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    note: str | None = Field(None, max_length=500)


class StockingCreate(BaseModel):
    species_name: str = Field(..., min_length=1, max_length=100)
    quantity: int = Field(..., gt=0)
    stocking_date: str = Field(..., description="YYYY-MM-DD")
    note: str | None = Field(None, max_length=500)
    ai_count_result: dict | None = None


@app.get("/api/ponds")
def api_list_ponds():
    return {"ponds": db.list_ponds()}


@app.post("/api/ponds")
def api_create_pond(payload: PondCreate):
    pond_id = db.create_pond(payload.name.strip(), payload.note)
    return db.get_pond(pond_id)


@app.delete("/api/ponds/{pond_id}")
def api_delete_pond(pond_id: int):
    if not db.get_pond(pond_id):
        raise HTTPException(status_code=404, detail="Khong tim thay ho")
    db.delete_pond(pond_id)
    return {"deleted": True}


@app.get("/api/ponds/{pond_id}/history")
def api_pond_history(pond_id: int):
    pond = db.get_pond(pond_id)
    if not pond:
        raise HTTPException(status_code=404, detail="Khong tim thay ho")
    return {"pond": pond, "records": db.list_stocking_records(pond_id)}


@app.post("/api/ponds/{pond_id}/stocking")
def api_create_stocking(pond_id: int, payload: StockingCreate):
    if not db.get_pond(pond_id):
        raise HTTPException(status_code=404, detail="Khong tim thay ho")
    try:
        date.fromisoformat(payload.stocking_date)
    except ValueError:
        raise HTTPException(status_code=400, detail="stocking_date phai dang YYYY-MM-DD")
    record_id = db.create_stocking_record(
        pond_id,
        payload.species_name.strip(),
        payload.quantity,
        payload.stocking_date,
        payload.note,
        payload.ai_count_result,
    )
    return {"id": record_id}


@app.delete("/api/ponds/{pond_id}/stocking/{record_id}")
def api_delete_stocking(pond_id: int, record_id: int):
    ok = db.delete_stocking_record(record_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Khong tim thay ban ghi")
    return {"deleted": True}
