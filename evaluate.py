"""
evaluate.py —— 在带标签的数据集上评估，并输出可视化对比图

    python evaluate.py --data data/labels_all.csv --img data/images/all \
                       --weights runs/clocknet.pt --vis runs/vis.jpg
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np
import torch

from dataset import ClockDataset, time_from_angles, IMG_SIZE, HI_SIZE
from model import ClockNet, angles_from_vec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--img", default="data/images/all")
    ap.add_argument("--weights", default="runs/model.pt")
    ap.add_argument("--vis", default="runs/vis.jpg")
    ap.add_argument("--n-vis", type=int, default=36)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--split", default="all", choices=["all", "head", "tail", "val"])
    ap.add_argument("--n", type=int, default=0, help="只评估前 N 个（0=全部）")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    ds = ClockDataset(args.data, args.img, train=False)
    rows = ds.rows
    if args.split == "val":          # 与 train.py 完全一致的验证划分（未参与训练）
        import random as _r
        _idx = list(range(len(rows)))
        _r.Random(0).shuffle(_idx)
        idx = _idx[: int(len(rows) * 0.12)]
    elif args.split == "head":
        idx = range(0, len(rows) // 5)
    elif args.split == "tail":
        idx = range(len(rows) * 4 // 5, len(rows))
    else:
        idx = range(len(rows))
    idx = list(idx)
    if args.n:
        idx = idx[: args.n]

    model = ClockNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    n = exact = near = 0
    errs = []
    good_bad = []
    for k in range(0, len(idx), 16):
        chunk = idx[k:k + 16]
        xs, xhs = [], []
        for i in chunk:
            x, x_hi = ds[i][0], ds[i][1]
            xs.append(x); xhs.append(x_hi)
        p_m, p_h, _, (cx, cy, L), _ = model(torch.stack(xs), torch.stack(xhs), return_loc=True)
        a_m = angles_from_vec(p_m).numpy()
        a_h = angles_from_vec(p_h).numpy()
        for j, i in enumerate(chunk):
            r = rows[i]
            th, tm = int(r["hour"]) % 12, int(r["minute"])
            th = 12 if th == 0 else th
            ph, pm = time_from_angles(a_m[j], a_h[j])
            d = abs((pm - tm + 30) % 60 - 30) + 60 * min(abs(ph - th), 12 - abs(ph - th))
            n += 1
            exact += (ph == th and pm == tm)
            near += (d <= 5)
            errs.append(d)
            if len(good_bad) < args.n_vis or d == 0 or d > 30:
                good_bad.append((r["image_id"], th, tm, ph, pm, d, float(cx[j]), float(cy[j])))

    print(f"样本 {n}  完全正确 {exact} ({exact/n*100:.2f}%)  "
          f"误差≤5分钟 {near} ({near/n*100:.2f}%)  中位误差 {np.median(errs):.0f} 分钟")

    # 可视化：左原图（含预测裁剪框），右裁剪块
    cell, cols = 220, 6
    sel = good_bad[:args.n_vis]
    canvas = np.full(((len(sel) + cols - 1) // cols * cell, cols * cell, 3), 255, np.uint8)
    for i, (iid, th, tm, ph, pm, d, cx, cy) in enumerate(sel):
        img = cv2.imread(f"{args.img}/{iid}")
        if img is None:
            continue
        vis = cv2.resize(img, (cell, cell))
        x, x_hi = ds[i][0], ds[i][1]
        with torch.no_grad():
            _, _, _, (c1, c2, L), patch = model(x.unsqueeze(0), x_hi.unsqueeze(0), return_loc=True)
        half = float(L) * 2.5
        h, w = img.shape[:2]
        s = IMG_SIZE / max(h, w)
        nw, nh = w * s, h * s
        dx, dy = (IMG_SIZE - nw) / 2, (IMG_SIZE - nh) / 2
        cxp = ((float(c1) * IMG_SIZE / 2 + IMG_SIZE / 2) - dx) / s
        cyp = ((float(c2) * IMG_SIZE / 2 + IMG_SIZE / 2) - dy) / s
        rp = half * IMG_SIZE / 2 / s
        cv2.rectangle(vis, (int(cxp - rp), int(cyp - rp)), (int(cxp + rp), int(cyp + rp)),
                      (0, 200, 0) if d == 0 else (0, 0, 255), 2)
        thumb = patch[0, 0].numpy()
        thumb = cv2.cvtColor((thumb * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        vis[cell // 2:, cell // 2:] = cv2.resize(thumb, (cell // 2, cell // 2))
        cv2.putText(vis, f"pred {ph:02d}:{pm:02d}", (4, cell - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 170, 0) if d == 0 else (0, 0, 255), 2)
        cv2.putText(vis, f"gt {th:02d}:{tm:02d}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y, xx = (i // cols) * cell, (i % cols) * cell
        canvas[y:y + cell, xx:xx + cell] = vis
    cv2.imwrite(args.vis, canvas)
    print("可视化 ->", args.vis)


if __name__ == "__main__":
    main()
