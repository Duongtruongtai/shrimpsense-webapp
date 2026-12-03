"""
Tinh MAE / RMSE / MAPE tren anh khay that tu so dem tay (data_tom/dem_tay/dem_tay.csv)
va so dem may (outputs/benchmark/real_tray_counts.json, sinh boi real_tray_validation.py).

dem_tay.csv: image,so_dem_tay,loai_khi_n5,ghi_chu   (loai_khi_n5 = 1 cho anh bo ra khi tinh n=5)
LUU Y: bai bao chi bao cao n=6. Phep thu n=5 da bi bo vi tieu chi loai anh
duoc dat SAU khi co ket qua; phan tinh n=5 giu lai chi de luu vet.
Chay: python scripts/real_tray_metrics.py
Luu: outputs/benchmark/real_tray_metrics.json va in bang Markdown.
"""
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = [("baseline", "Baseline (resize 640, Hard-NMS)"), ("hard_nms", "Tiling + Hard-NMS"), ("soft_nms", "Tiling + Soft-NMS"),
       ("wbf", "Tiling + WBF"), ("geom_old_all_splits", "Tiling + Geometric-Adjacency (ngưỡng cũ 0,007402 / 3,247)"),
       ("geom_new_train_only", "Tiling + Geometric-Adjacency (ngưỡng mới 0,007334 / 3,238)")]

counts = {r["image"]: r for r in json.load(open(os.path.join(ROOT, "outputs/benchmark/real_tray_counts.json"), encoding="utf-8"))}
rows = []
with open(os.path.join(ROOT, "data_tom/dem_tay/dem_tay.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if not r["so_dem_tay"].strip():
            raise SystemExit(f"Chua dien so dem tay cho {r['image']}")
        rows.append((r["image"], int(r["so_dem_tay"]), r["loai_khi_n5"].strip() == "1"))


def metrics(sel, key):
    e = [counts[i][key] - g for i, g, _ in sel]
    n = len(sel)
    return {"MAE": round(sum(map(abs, e)) / n, 2), "RMSE": round(math.sqrt(sum(x * x for x in e) / n), 2),
            "MAPE_percent": round(sum(abs(x) / g for x, (_, g, _) in zip(e, sel)) * 100 / n, 1)}


s5 = [r for r in rows if not r[2]]
res = {"images": [{"image": i, "gt": g, **{k: counts[i][k] for k, _ in CFG}} for i, g, _ in rows],
       f"n{len(rows)}": {k: metrics(rows, k) for k, _ in CFG}, f"n{len(s5)}": {k: metrics(s5, k) for k, _ in CFG}}
json.dump(res, open(os.path.join(ROOT, "outputs/benchmark/real_tray_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

names = [os.path.basename(i).replace(".jpg", "") for i, _, _ in rows]
print("| Cấu hình | " + " | ".join(f"{n} (GT {g})" for n, (_, g, _) in zip(names, rows)) + " |")
print("|---" * (len(rows) + 1) + "|")
for k, lab in CFG:
    print(f"| {lab} | " + " | ".join(str(counts[i][k]) for i, _, _ in rows) + " |")
print()
for tag, sel in [(f"n = {len(rows)}", rows), (f"n = {len(s5)}", s5)]:
    print(f"**{tag}**\n\n| Cấu hình | MAE | RMSE | MAPE |\n|---|---|---|---|")
    for k, lab in CFG:
        m = metrics(sel, k)
        print(f"| {lab} | {m['MAE']} | {m['RMSE']} | {m['MAPE_percent']}% |".replace(".", ","))
    print()
