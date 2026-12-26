"""在人工合成图上校验 score_volume 是否在正确位置取到峰值。"""
import math
import numpy as np, cv2
import clock_core as cc
import locate

def scene(ah, am, W=400, H=300, cx=250, cy=150, R=70, noise=0.0):
    img = np.full((H, W), 190, np.uint8)
    cv2.rectangle(img, (0, 0), (W, H), 170, -1)
    cv2.circle(img, (cx, cy), R, 245, -1)
    cv2.circle(img, (cx, cy), R, 40, 2)
    for i in range(12):
        a = math.radians(i * 30)
        p1 = (int(cx + 0.84 * R * math.sin(a)), int(cy - 0.84 * R * math.cos(a)))
        p2 = (int(cx + 0.95 * R * math.sin(a)), int(cy - 0.95 * R * math.cos(a)))
        cv2.line(img, p1, p2, 30, 2)
    for ang, ln, th in ((ah, 0.55, 4), (am, 0.88, 3)):
        a = math.radians(ang)
        cv2.line(img, (cx, cy), (int(cx + ln * R * math.sin(a)), int(cy + 0 - ln * R * math.cos(a))), 20, th)
    if noise:
        img = np.clip(img.astype(np.float32) + np.random.randn(H, W) * noise, 0, 255).astype(np.uint8)
    return img

for (h, m) in [(10, 9), (7, 40), (2, 15)]:
    ah, am = cc.time_to_angles(h, m)
    img = scene(ah, am)
    props = locate.pseudo_label(img, (ah, am), k=5)
    print(f"GT {h}:{m:02d} true=({250},{150},70)")
    for p in props[:5]:
        print("   ", tuple(round(v, 1) for v in p))
    crop = cc.crop_clock(img, props[0][0], props[0][1], props[0][2])
    print("   read:", cc.read_time_classic(crop))
