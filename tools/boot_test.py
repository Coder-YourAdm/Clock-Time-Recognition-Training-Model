"""验证"候选表盘 + 极坐标读数"在带 GT 的图上能否挑对、读对。"""
import csv, random, sys, math
import numpy as np, cv2
import clock_core as cc

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
rng = random.Random(7)
sel = rng.sample(rows, 36)

cell = 240
cols = 6
canvas = np.full(((len(sel) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
scores, oks = [], 0
for i, r in enumerate(sel):
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gt = cc.time_to_angles(int(r["hour"]), int(r["minute"]))
    best = None
    for (cx, cy, rad, hs) in cc.candidate_circles(gray):
        crop = cc.crop_clock(gray, cx, cy, rad)
        hands = cc.detect_hands(crop)
        if len(hands) < 2:
            continue
        sc = cc.hand_set_score((hands[0][0], hands[1][0]), gt) - 0.06 * abs(rad / max(gray.shape) - 0.3)
        if best is None or sc > best[0]:
            best = (sc, cx, cy, rad, hands, crop)
    vis = cv2.resize(img, (cell, cell))
    k = cell / max(img.shape[:2])
    if best is None:
        cv2.putText(vis, "NO CAND", (8, cell // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        sc, cx, cy, rad, hands, crop = best
        scores.append(sc)
        cv2.circle(vis, (int(cx * k), int(cy * k)), int(rad * k), (0, 255, 0), 2)
        pred = cc.angles_to_time(hands[0][0], hands[1][0])
        ok = (cc.fmt_time(*pred) == cc.fmt_time(int(r["hour"]), int(r["minute"])))
        oks += ok
        # 小图：裁剪 + 检测结果
        thumb = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        for ang, ln, wd in hands[:2]:
            a = math.radians(ang)
            rr = int(ln * (cc.CROP_OUT * 0.5 * 0.94))
            cv2.line(thumb, (cc.CROP_OUT // 2, cc.CROP_OUT // 2),
                     (int(cc.CROP_OUT // 2 + rr * math.sin(a)), int(cc.CROP_OUT // 2 - rr * math.cos(a))),
                     (0, 255, 0) if ln > 0.55 else (0, 200, 255), 1)
        thumb = cv2.resize(thumb, (cell // 2, cell // 2))
        vis[cell // 2:, cell // 2:] = thumb
        cv2.putText(vis, f"{cc.fmt_time(*pred)} {sc:.2f}", (6, cell - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if ok else (0, 0, 255), 2)
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = vis
    cv2.putText(canvas, f"GT {r['hour']}:{r['minute']:0>2}", (x + 6, y + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
cv2.imwrite("data/boot_test.jpg", canvas)
print(f"cands={len(scores)} correct={oks} rate={oks / max(1, len(scores)):.2f}")
print("score>0.75 share:", np.mean(np.array(scores) > 0.75))
