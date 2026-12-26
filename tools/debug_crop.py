"""放大检查：locator 裁剪是否正确 + 经典读数是否读对。"""
import csv, math, sys
import numpy as np, cv2
import clock_core as cc
import locate

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
want = [("10", "19"), ("03", "39"), ("12", "00"), ("06", "00"), ("12", "45"), ("02", "55"), ("07", "02")]
picked = []
for h, mm in want:
    for r in rows:
        if r["hour"] == str(int(h)) and r["minute"] == mm and r["image_id"] not in [p[0] for p in picked]:
            picked.append((r["image_id"], r))
            break
picked += [(r["image_id"], r) for r in rows[:3] if r["image_id"] not in [p[0] for p in picked]]
picked = picked[:9]

cell = 256
tiles = []
for iid, r in picked:
    img = cv2.imread(f"data/images/train/{iid}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt = cc.time_to_angles(int(r["hour"]), int(r["minute"]))
    cx, cy, L, sc = locate.locate(gray, gt)
    crop = cc.crop_from_handlen(gray, cx, cy, max(L, 6))
    hands = cc.detect_hands(crop)
    t = cv2.cvtColor(cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    k = cell / 128.0
    for ang, ln, wd in hands[:3]:
        a = math.radians(ang)
        rr = ln * 59 * k
        cv2.line(t, (int(64 * k), int(64 * k)),
                 (int(64 * k + rr * math.sin(a)), int(64 * k - rr * math.cos(a))), (0, 0, 255), 2)
    rt = cc.read_time_classic(crop)
    cv2.putText(t, f"GT {r['hour']}:{r['minute']:0>2}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(t, f"pred {cc.fmt_time(rt[0], rt[1]) if rt else '--'}", (4, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    cv2.putText(t, f"L={L:.0f} img={img.shape[1]}x{img.shape[0]}", (4, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    tiles.append(t)
    print(f"{iid} GT {r['hour']}:{r['minute']:0>2} c=({cx:.0f},{cy:.0f}) L={L:.0f} "
          f"hands={[(round(x[0]),round(x[1],2)) for x in hands]} pred={rt[:2] if rt else None}")

cols = 3
canvas = np.full(((len(tiles) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
for i, t in enumerate(tiles):
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = t
cv2.imwrite("data/debug_crop.jpg", canvas)
print("wrote data/debug_crop.jpg")
