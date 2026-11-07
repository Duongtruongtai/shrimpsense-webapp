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

app = FastAPI(title="ShrimpSense API", description="Dem & phan loai kich thuoc tom giong bang YOLOv11n")

db.init_db()

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/.well-known/assetlinks.json")
def assetlinks():
    return JSONResponse([
        {
            "relation": ["delegate_permission/common.handle_all_urls"],
            "target": {
                "namespace": "android_app",
                "package_name": "com.shrimpsense.twa",
                "sha256_cert_fingerprints": [
                    "C2:E2:98:1C:70:F3:69:42:61:A1:10:D2:65:22:77:36:96:FB:01:60:C1:70:93:2C:74:00:CE:0B:62:F9:00:CB"
                ],
            },
        }
    ])


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
):
    """LUU Y: tu khi chuyen sang suy luan client-side (ONNX Runtime Web,
    xem webapp/static/js/app-bridge.js va Muc 1.4 bai bao), giao dien
    chinh (script.js) KHONG con goi endpoint nay nua - toan bo suy luan
    chay truc tiep trong trinh duyet nguoi dung, khong gui anh len server.
    Endpoint nay duoc GIU LAI lam cong cu du phong/go loi phia server va
    cho cac trinh duyet khong ho tro WebAssembly."""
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


@app.get("/api/history")
def api_all_history():
    """Lich su chup/dem gop tu moi ho, dung cho man hinh "Lich su" tong o
    thanh dieu huong duoi."""
    return {"records": db.list_all_stocking_records()}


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
