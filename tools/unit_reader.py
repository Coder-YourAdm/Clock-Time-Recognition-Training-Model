"""单元测试：自绘已知时间的钟面，检查几何读数是否正确。"""
import math
import numpy as np, cv2
import clock_core as cc

def draw_clock(ah, am, N=256, bg=255, fg=20):
    img = np.full((N, N), bg, np.uint8)
    c = N // 2
    R = int(N * 0.42)
    cv2.circle(img, (c, c), R, fg, 2)
    for i in range(12):
        a = math.radians(i * 30)
        p1 = (int(c + 0.86 * R * math.sin(a)), int(c - 0.86 * R * math.cos(a)))
        p2 = (int(c + 0.96 * R * math.sin(a)), int(c - 0.96 * R * math.cos(a)))
        cv2.line(img, p1, p2, fg, 2)
    for ang, ln, th in ((ah, 0.55, 5), (am, 0.88, 3)):
        a = math.radians(ang)
        cv2.line(img, (c, c), (int(c + ln * R * math.sin(a)), int(c - ln * R * math.cos(a))), fg, th)
    return img

bad = 0
for h, m in [(12, 0), (3, 5), (6, 30), (9, 45), (1, 58), (7, 12), (11, 59), (2, 18), (10, 40), (4, 33)]:
    ah, am = cc.time_to_angles(h, m)
    img = draw_clock(ah, am)
    crop = cc.crop_clock(img, 128, 128, 85)
    r = cc.read_time_classic(crop)
    hands = cc.detect_hands(crop)
    ok = r is not None and cc.fmt_time(r[0], r[1]) == cc.fmt_time(h, m)
    bad += (not ok)
    print(f"GT {cc.fmt_time(h,m)}  pred {None if r is None else cc.fmt_time(r[0],r[1])}  "
          f"hands={[(round(t[0]),round(t[1],2)) for t in hands]}  "
          f"GTang=({ah:.0f},{am:.0f})  {'OK' if ok else 'FAIL'}")
print("fail:", bad)
