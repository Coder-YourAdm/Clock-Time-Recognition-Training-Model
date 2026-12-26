import io, sys, json
import pyarrow.parquet as pq
import numpy as np
from PIL import Image

p = "data_raw/train-00000.parquet"
f = pq.ParquetFile(p)
print("rows:", f.metadata.num_rows)
print("schema:")
print(f.schema_arrow)

t = f.read_row_group(0).to_pylist()
print("first row keys:", list(t[0].keys()))
for k, v in t[0].items():
    if k == "image":
        print(f"  image: <{len(v['bytes'])} bytes>")
    else:
        print(f"  {k}: {v!r}"[:200])
