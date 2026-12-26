"""验证两步定位 + 经典读数：真实图上的 top-1 准确率。"""
import csv, random, math, time
import numpy as np, cv2
import clock_core as cc
import locate

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
rng = random.Random(11)
sel = rng.sample(rows, 36)

def read_crop(crop):
    hands = cc.detect_hands(crop)
    if len(hands) == 0:
        return None
    if len(hands) == 1:
        return cc.angles_to_time(hands[0][0], hands[0][0])
    return cc.angles_to_time(hands[0][0], hands[1][0])

cell, cols = 240, 6
canvas = np.full(((len(sel) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
ok = 0
t0 = time.time()
for i, r in enumerate(sel):
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt_t = (int(r["hour"]), int(r["minute"]))
    gt = cc.time_to_angles(*gt_t)
    try:
        cx, cy, L, sc = locate.locate(gray, gt)
    except Exception as e:
        cx = cy = L = 0
    crop = cc.crop_from_handlen(gray, cx, cy, max(L, 6))
    pred = read_crop(crop)
    good = pred is not None and cc.fmt_time(*pred) == cc.fmt_time(*gt_t)
    ok += good
    vis = cv2.resize(img, (cell, cell))
    k2 = cell / max(img.shape[:2])
    cv2.circle(vis, (int(cx * k2), int(cy * k2)), int(L / 0.88 / 2.2 * cell / 128 * 0 + L * k2),
               (0, 200, 0) if good else (0, 0, 255), 2)
    t = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    for ang, ln, wd in cc.detect_hands(crop)[:2]:
        a = math.radians(ang)
        rr = int(ln * 59)
        cv2.line(t, (64, 64), (int(64 + rr * math.sin(a)), int(64 - rr * math.cos(a))), (0, 0, 255), 1)
    vis[cell // 2:, cell // 2:] = cv2.resize(t, (cell // 2, cell // 2))
    cv2.putText(vis, cc.fmt_time(*pred) if pred else "--:--", (6, cell - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 0) if good else (0, 0, 255), 2)
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = vis
    cv2.putText(canvas, f"GT {r['hour']}:{r['minute']:0>2}", (x + 6, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite("data/loc_test.jpg", canvas)
dt = time.time() - t0
print(f"exact {ok}/{len(sel)} = {ok/len(sel):.2f}   {dt/len(sel)*1000:.0f} ms/img")
