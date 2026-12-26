"""生成合成钟面数据集，用于校验 ClockNet 架构能否学会"读数"这件事本身。"""
import csv, math, os, random, sys
import numpy as np, cv2

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
OUT = sys.argv[2] if len(sys.argv) > 2 else "data/synth"
os.makedirs(OUT, exist_ok=True)
rng = random.Random(0)
np.random.seed(0)

rows = []
for i in range(N):
    W = rng.choice([320, 400, 480, 560])
    H = int(W * rng.uniform(0.7, 1.05))
    # 背景：渐变 + 噪声 + 随手画几块几何形
    bg = rng.randint(60, 190)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = bg + (xx / W - 0.5) * rng.uniform(-40, 40) + (yy / H - 0.5) * rng.uniform(-40, 40)
    for _ in range(rng.randint(0, 4)):
        x0, y0 = rng.randint(0, W - 20), rng.randint(0, H - 20)
        cv2.rectangle(img, (x0, y0), (x0 + rng.randint(20, W // 2), y0 + rng.randint(20, H // 2)),
                      rng.randint(40, 210), -1)
    img += np.random.randn(H, W) * rng.uniform(2, 8)
    img = np.clip(img, 0, 255).astype(np.uint8)

    R = int(min(W, H) * rng.uniform(0.10, 0.42))
    cx = rng.randint(R + 4, max(R + 5, W - R - 4))
    cy = rng.randint(R + 4, max(R + 5, H - R - 4))
    face = rng.randint(200, 250)
    ink = rng.randint(10, 70)
    cv2.circle(img, (cx, cy), R, face, -1)
    cv2.circle(img, (cx, cy), R, ink, max(1, R // 35))
    for k in range(12):
        a = math.radians(k * 30)
        p1 = (int(cx + 0.83 * R * math.sin(a)), int(cy - 0.83 * R * math.cos(a)))
        p2 = (int(cx + 0.96 * R * math.sin(a)), int(cy - 0.96 * R * math.cos(a)))
        cv2.line(img, p1, p2, ink, max(1, R // 30))
    hour = rng.randint(1, 12)
    minute = rng.randint(0, 59)
    a_m = minute * 6.0
    a_h = ((hour % 12) * 30.0 + minute * 0.5) % 360.0
    for ang, ln, th in ((a_h, 0.56, max(2, R // 22)), (a_m, 0.86, max(2, R // 30))):
        a = math.radians(ang)
        cv2.line(img, (cx, cy), (int(cx + ln * R * math.sin(a)), int(cy - ln * R * math.cos(a))),
                 ink, th, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(2, R // 22), ink, -1)
    if rng.random() < 0.4:
        k = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    iid = f"syn_{i:05d}.jpg"
    cv2.imwrite(os.path.join(OUT, iid), img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 95)])
    rows.append([iid, hour, minute, f"{hour:02d}:{minute:02d}", cx, cy, R, W, H])

with open(f"{OUT}/labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "hour", "minute", "time_string", "cx", "cy", "R", "W", "H"])
    w.writerows(rows)
print("wrote", N, "->", OUT)
