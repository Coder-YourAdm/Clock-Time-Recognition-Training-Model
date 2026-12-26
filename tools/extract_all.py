"""把全部 train-*.parquet 分片解包为统一图片目录 + labels_all.csv（分片前缀命名，可增量）。"""
import csv, glob, io, os
import pyarrow.parquet as pq
from PIL import Image

IMG_DIR = "data/images/all"
os.makedirs(IMG_DIR, exist_ok=True)
files = sorted(glob.glob("data_raw/train-*.parquet"))
rows_out = []
for k, fp in enumerate(files):
    try:
        pf = pq.ParquetFile(fp)
    except Exception as e:
        print(f"skip {fp}: {e}")
        continue
    n = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=[
            "hour", "minute", "time_string", "ampm", "image_path", "source",
            "clock_type", "design", "environment", "image"])
        for i, r in enumerate(tbl.to_pylist()):
            iid = f"s{k}_{n:04d}.jpg"
            n += 1
            p = os.path.join(IMG_DIR, iid)
            if not os.path.exists(p):
                with open(p, "wb") as g:
                    g.write(r["image"]["bytes"])
            rows_out.append([iid, r["hour"], r["minute"], r["time_string"], r["ampm"],
                             r["source"], r["clock_type"], "|".join(r["design"] or []),
                             r["environment"], r["image_path"]])
    print(f"{fp}: {n} rows")

with open("data/labels_all.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "hour", "minute", "time_string", "ampm", "source",
                "clock_type", "design", "environment", "orig_path"])
    w.writerows(rows_out)
print("total", len(rows_out))
