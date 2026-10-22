# -*- coding: utf-8 -*-
"""Luu tru quan ly ho giong bang SQLite (file don, khong can cai dich vu
ngoai). Moi "ho" (pond) co nhieu "lan tha giong" (stocking record) - moi
lan tha ghi: ten giong tom, so luong, ngay tha, va tuy chon lien ket voi
mot lan dem AI (anh + ket qua) de co the xem lai."""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "data", "shrimpsense.db")


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ponds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS stocking_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pond_id INTEGER NOT NULL REFERENCES ponds(id) ON DELETE CASCADE,
                species_name TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                stocking_date TEXT NOT NULL,
                note TEXT,
                ai_count_result TEXT,
                created_at TEXT NOT NULL
            )
            """
        )


# ---------------- Ponds ----------------

def list_ponds():
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.note, p.created_at,
                   COUNT(s.id) AS record_count,
                   COALESCE(SUM(s.quantity), 0) AS total_quantity,
                   MAX(s.stocking_date) AS last_stocking_date
            FROM ponds p
            LEFT JOIN stocking_records s ON s.pond_id = p.id
            GROUP BY p.id
            ORDER BY p.created_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def get_pond(pond_id):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM ponds WHERE id = ?", (pond_id,)).fetchone()
        return dict(row) if row else None


def create_pond(name, note=None):
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO ponds (name, note, created_at) VALUES (?, ?, ?)",
            (name, note, _now_iso()),
        )
        return cur.lastrowid


def delete_pond(pond_id):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM ponds WHERE id = ?", (pond_id,))
        return cur.rowcount > 0


# ---------------- Stocking records ----------------

def list_stocking_records(pond_id):
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT * FROM stocking_records
            WHERE pond_id = ?
            ORDER BY stocking_date DESC, created_at DESC
            """,
            (pond_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("ai_count_result"):
                try:
                    d["ai_count_result"] = json.loads(d["ai_count_result"])
                except (ValueError, TypeError):
                    d["ai_count_result"] = None
            out.append(d)
        return out


def create_stocking_record(pond_id, species_name, quantity, stocking_date, note=None, ai_count_result=None):
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO stocking_records
                (pond_id, species_name, quantity, stocking_date, note, ai_count_result, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pond_id,
                species_name,
                quantity,
                stocking_date,
                note,
                json.dumps(ai_count_result, ensure_ascii=False) if ai_count_result else None,
                _now_iso(),
            ),
        )
        return cur.lastrowid


def list_all_stocking_records(limit=200):
    """Lich su chup/dem gop tu MOI ho, moi nhat truoc, dung cho man hinh
    "Lich su" tong o thanh dieu huong duoi (khac voi lich su rieng tung ho
    o man hinh chi tiet ho)."""
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT s.*, p.name AS pond_name
            FROM stocking_records s
            JOIN ponds p ON p.id = s.pond_id
            ORDER BY s.stocking_date DESC, s.created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            if d.get("ai_count_result"):
                try:
                    d["ai_count_result"] = json.loads(d["ai_count_result"])
                except (ValueError, TypeError):
                    d["ai_count_result"] = None
            out.append(d)
        return out


def delete_stocking_record(record_id):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM stocking_records WHERE id = ?", (record_id,))
        return cur.rowcount > 0
