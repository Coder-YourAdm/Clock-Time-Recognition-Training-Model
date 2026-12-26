"""把 TickTockVQA parquet 分片解包成图片目录 + labels.csv，并生成样图墙。"""
import os, io, sys, glob
import csv
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

OUT_IMG = sys.argv[1] if len(sys.argv) > 1 else "data/images/train"
OUT_CSV = sys.argv[2] if len(sys.argv) > 2 else "data/labels_train.csv"
os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(os.path.dirname(OUT_CSV) or ".", exist_ok=True)

files = sorted(glob.glob("data_raw/train-*.parquet"))
rows = []
sizes = []
for fp in files:
    pf = pq.ParquetFile(fp)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[
            "hour", "minute", "time_string", "ampm", "image_name", "image_path",
            "source", "clock_type", "design", "environment", "transformation", "image"])
        for r in tbl.to_pylist():
            rows.append(r)

print("total rows:", len(rows))
with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "hour", "minute", "time_string", "ampm", "source",
                "clock_type", "design", "environment", "transformation", "orig_path"])
    for i, r in enumerate(rows):
        ext = os.path.splitext(r["image_path"] or r["image_name"] or "")[1] or ".jpg"
        iid = f"{i:06d}" + ext
        p = os.path.join(OUT_IMG, iid)
        if not os.path.exists(p):
            with open(p, "wb") as g:
                g.write(r["image"]["bytes"])
        w.writerow([iid, r["hour"], r["minute"], r["time_string"], r["ampm"], r["source"],
                    r["clock_type"], "|".join(r["design"] or []), r["environment"],
                    r["transformation"], r["image_path"]])
        try:
            with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                sizes.append(im.size)
        except Exception:
            pass
    print("...", fp, "cum", len(rows), file=sys.stderr)

sizes = np.array(sizes)
print("image size  min:", sizes.min(0), "max:", sizes.max(0), "median:", np.median(sizes, 0))
print("aspect median:", np.median(sizes[:, 0] / sizes[:, 1]))
print("time_string samples:", [r["time_string"] for r in rows[:8]])
print("hour range:", min(r["hour"] for r in rows), max(r["hour"] for r in rows))
print("minute set size:", len(set(r["minute"] for r in rows)))
