"""
make_pseudo.py —— 用时间标签做弱监督，生成表盘粗定位伪标签 (cx, cy, L, score)

原理见 locate.py：已知该图时间 -> 知道两根指针的理论方向 -> 沿这两条射线做径向投票，
能量最高的 (cx, cy, L) 就是表盘。只依赖时间标签，不需要表盘框标注。

输出 data/pseudo.csv：
    image_id, pcx, pcy, pL, pscore      # pcx/pcy 为"图短边归一化"的中心坐标 [-0.5,0.5]
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

import clock_core as cc
import locate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--img", default="data/images/all")
    ap.add_argument("--out", default="data/pseudo.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.data, encoding="utf-8")))
    done = {}
    if os.path.exists(args.out):
        for r in csv.DictReader(open(args.out, encoding="utf-8")):
            done[r["image_id"]] = r

    mode = "a" if done else "w"
    f = open(args.out, mode, newline="", encoding="utf-8")
    w = csv.writer(f)
    if not done:
        w.writerow(["image_id", "pcx", "pcy", "pL", "pscore"])

    t0 = time.time()
    n = 0
    for i, r in enumerate(rows):
        if r["image_id"] in done:
            continue
        gray = cv2.imread(f"{args.img}/{r['image_id']}", cv2.IMREAD_GRAYSCALE)
        if gray is None:
            w.writerow([r["image_id"], 0, 0, 0, 0])
            continue
        H, W = gray.shape[:2]
        gt = cc.time_to_angles(int(r["hour"]), int(r["minute"]))
        try:
            cx, cy, L, sc = locate.locate(gray, gt)
        except Exception:
            cx, cy, L, sc = W / 2, H / 2, m * 0.2, 0.0
        # 换算到"letterbox 384 方形图"下的模型归一化坐标
        hi = 384.0
        s = hi / max(H, W)
        nw, nh = W * s, H * s
        dx, dy = (hi - nw) / 2, (hi - nh) / 2
        px = ((cx * s + dx) / hi - 0.5) * 2
        py = ((cy * s + dy) / hi - 0.5) * 2
        pL = L * s / hi
        w.writerow([r["image_id"], round(px, 4), round(py, 4), round(pL, 4),
                    round(float(sc), 4)])
        n += 1
        if i % 200 == 0:
            f.flush()
            print(f"{i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    f.close()
    print(f"done +{n} -> {args.out}")


if __name__ == "__main__":
    main()
