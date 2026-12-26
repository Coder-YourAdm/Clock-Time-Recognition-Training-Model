"""逐图调试：打印每个候选表盘的读数与匹配分，并输出裁剪+指针叠加图。"""
import csv, sys, math
import numpy as np, cv2
import clock_core as cc

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
targets = [("03", "39"), ("12", "00"), ("10", "10"), ("02", "20")]
picked = []
for h, m in targets:
    for r in rows:
        if r["hour"] == str(int(h)) and r["minute"] == m and r["image_id"] not in [p[0] for p in picked]:
            picked.append((r["image_id"], r))
            break

tiles = []
for iid, r in picked:
    img = cv2.imread(f"data/images/train/{iid}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt = cc.time_to_angles(int(r["hour"]), int(r["minute"]))
    print(f"\n=== {iid} GT {r['hour']}:{r['minute']:0>2} angles={gt} size={img.shape[:2]}")
    for (cx, cy, rad, hs) in cc.candidate_circles(gray)[:6]:
        crop = cc.crop_clock(gray, cx, cy, rad)
        hands = cc.detect_hands(crop)
        sc = cc.hand_set_score((hands[0][0], hands[1][0]), gt) if len(hands) > 1 else -1
        print(f"  c=({cx:.0f},{cy:.0f}) r={rad:.0f} hough={hs:.2f} "
              f"hands={[(round(t[0]), round(t[1],2)) for t in hands]} score={sc:.2f}")
        t = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        for ang, ln, wd in hands[:2]:
            a = math.radians(ang)
            rr = int(ln * 59)
            cv2.line(t, (64, 64), (int(64 + rr * math.sin(a)), int(64 - rr * math.cos(a))), (0, 0, 255), 1)
        cv2.putText(t, f"{sc:.2f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
        tiles.append(t)

cols = 6
cell = 128
canvas = np.full(((len(tiles) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
for i, t in enumerate(tiles):
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = t
cv2.imwrite("data/debug_cands.jpg", canvas)
print("\nwrote data/debug_cands.jpg", canvas.shape)
