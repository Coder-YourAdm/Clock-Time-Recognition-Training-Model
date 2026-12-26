import csv, os, sys
import numpy as np, cv2
import clock_core as cc

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
bad = []
for i, r in enumerate(rows):
    p = f"data/images/train/{r['image_id']}"
    img = cv2.imread(p)
    if img is None:
        bad.append((r["image_id"], "unreadable"))
        continue
    h, w = img.shape[:2]
    if min(h, w) < 40:
        bad.append((r["image_id"], f"tiny {w}x{h}"))
        continue
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c = cc.candidate_circles(gray, max_cand=3)
    except Exception as e:
        bad.append((r["image_id"], repr(e)))
    if i % 200 == 0:
        print("scanned", i, flush=True)
print("bad:", len(bad))
for b in bad[:20]:
    print(" ", b)
