"""试验：HoughCircles 能否稳定找出钟面，作为定位阶段的弱监督伪标签来源。"""
import csv, random, sys
import numpy as np, cv2

rows = list(csv.DictReader(open("data/labels_train.csv", encoding="utf-8")))
rng = random.Random(1)
sel = rng.sample(rows, 36)

cell = 240
cols = 6
canvas = np.full(((len(sel) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
found = 0
for i, r in enumerate(sel):
    img = cv2.imread(f"data/images/train/{r['image_id']}")
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    s = 512.0 / max(H, W)
    gs = cv2.resize(g, (int(W * s), int(H * s)))
    gs = cv2.GaussianBlur(gs, (5, 5), 1.2)
    circles = cv2.HoughCircles(gs, cv2.HOUGH_GRADIENT, dp=1.5, minDist=gs.shape[0] * 0.4,
                               param1=110, param2=60,
                               minRadius=int(gs.shape[0] * 0.12), maxRadius=int(gs.shape[0] * 0.55))
    vis = cv2.resize(img, (cell, cell))
    if circles is not None:
        found += 1
        c = circles[0][0]
        cx, cy, rad = c[0] / s, c[1] / s, c[2] / s
        k = cell / max(H, W)
        cv2.circle(vis, (int(cx * k), int(cy * k)), int(rad * k), (0, 0, 255), 2)
    y, x = (i // cols) * cell, (i % cols) * cell
    canvas[y:y + cell, x:x + cell] = vis
    cv2.putText(canvas, r["time_string"][:9], (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

cv2.imwrite("data/hough_test.jpg", canvas)
print(f"detected {found}/{len(sel)}")
