"""诊断：分离"定位"与"读数"两个环节的瓶颈。"""
import csv, random, math
import numpy as np, cv2
import clock_core as cc
import locate

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
rng = random.Random(3)

# --- A. 钟面占比大的图，用 Hough 最大圆直接裁，检验读数器 ---
big = []
for r in rows:
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cands = cc.candidate_circles(gray, max_cand=1)
    if not cands:
        continue
    cx, cy, rad, _ = cands[0]
    if rad / min(gray.shape) > 0.30:
        big.append((r, gray, cx, cy, rad))
big = rng.sample(big, min(40, len(big)))
print("big-clock images:", len(big))
ok = 0
scores = []
tiles = []
for r, gray, cx, cy, rad in big:
    crop = cc.crop_clock(gray, cx, cy, rad)
    hands = cc.detect_hands(crop)
    gt = cc.time_to_angles(int(r["hour"]), int(r["minute"]))
    if len(hands) >= 2:
        sc = cc.hand_set_score((hands[0][0], hands[1][0]), gt)
        pred = cc.angles_to_time(hands[0][0], hands[1][0])
    elif len(hands) == 1:
        sc = cc.hand_set_score((hands[0][0], hands[0][0]), gt)
        pred = cc.angles_to_time(hands[0][0], hands[0][0])
    else:
        sc, pred = 0.0, None
    scores.append(sc)
    ok += pred is not None and cc.fmt_time(*pred) == cc.fmt_time(int(r["hour"]), int(r["minute"]))
    t = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    for ang, ln, wd in hands[:2]:
        a = math.radians(ang)
        rr = int(ln * 59)
        cv2.line(t, (64, 64), (int(64 + rr * math.sin(a)), int(64 - rr * math.cos(a))), (0, 0, 255), 1)
    cv2.putText(t, r["time_string"][:5], (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 0), 1)
    cv2.putText(t, f"{sc:.2f}", (2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 0), 1)
    tiles.append(t)
np.save("data/_diag_scores.npy", np.array(scores))
print(f"reader on big clocks: exact {ok}/{len(big)} = {ok/len(big):.2f}, "
      f"mean match score {np.mean(scores):.2f}, score>0.8: {np.mean(np.array(scores)>0.8):.2f}")

cols = 8
cell = 128
canvas = np.full(((len(tiles) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
for i, t in enumerate(tiles):
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = t
cv2.imwrite("data/diag_reader.jpg", canvas)
print("wrote data/diag_reader.jpg")
