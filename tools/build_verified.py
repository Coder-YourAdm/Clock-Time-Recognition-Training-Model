"""
build_verified.py —— 用"经典定位 + 经典读数 + 与标签一致性校验"筛出可信裁剪。
输出 data/verified.csv: image_id,hour,minute,cx,cy,L,score
"""
import csv, os, time, sys
import numpy as np, cv2
import clock_core as cc
import locate

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
out_path = "data/verified.csv"
done = set()
if os.path.exists(out_path):
    for r in csv.DictReader(open(out_path, encoding="utf-8")):
        done.add(r["image_id"])

t0 = time.time()
n_ok = 0
f = open(out_path, "a", newline="", encoding="utf-8")
w = csv.writer(f)
if not done:
    w.writerow(["image_id", "hour", "minute", "cx", "cy", "L", "score", "pred"])

for i, r in enumerate(rows):
    if r["image_id"] in done:
        continue
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, m = int(r["hour"]), int(r["minute"])
    gt = cc.time_to_angles(h, m)
    try:
        cx, cy, L, sc = locate.locate(gray, gt)
    except Exception:
        continue
    if L < 8:
        continue
    crop = cc.crop_from_handlen(gray, cx, cy, L)
    hands = cc.detect_hands(crop)
    if len(hands) < 1:
        w.writerow([r["image_id"], h, m, cx, cy, L, 0.0, ""])
        continue
    angs = (hands[0][0], hands[1][0] if len(hands) > 1 else hands[0][0])
    score = cc.hand_set_score(angs, gt)
    pred = cc.angles_to_time(*angs)
    w.writerow([r["image_id"], h, m, round(cx, 1), round(cy, 1), round(L, 1),
                round(score, 3), cc.fmt_time(*pred)])
    n_ok += score >= 0.5
    if i % 100 == 0:
        f.flush()
        print(f"{i}/{len(rows)}  ok={n_ok}  {time.time()-t0:.0f}s", flush=True)
f.close()
print(f"done. verified(score>=0.5) = {n_ok}")
