"""
bootstrap.py —— 用读数头的"预测-真值一致"作为筛子，净化伪标签裁剪集。

流程：
  1) 在全部伪标签裁剪块上训读数头 ReadHead（含噪声）
  2) 对每张图在伪标签位置裁剪 -> 预测时间 -> 与真值比对
     一致（<=5 分钟）说明"这块确实裁到了该钟面且读对了" -> 保留
  3) 输出 data/pseudo_clean.csv（位置可信），供定位头蒸馏 + 读数头训练
"""
import csv
import math
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dataset import letterbox, time_from_angles, HI_SIZE
from model import ReadHead, angles_from_vec

torch.set_num_threads(6)
CROP = 160

rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
ps = {r["image_id"]: r for r in csv.DictReader(open("data/pseudo.csv", encoding="utf-8"))}
rows = [r for r in rows if r["image_id"] in ps]
print("样本", len(rows), flush=True)


def load(i, size=CROP):
    r = rows[i]
    img = cv2.imread("data/images/all/" + r["image_id"], cv2.IMREAD_GRAYSCALE)
    if img is None:
        return np.zeros((size, size), np.uint8), r
    p = ps[r["image_id"]]
    px, py, pL = float(p["pcx"]), float(p["pcy"]), float(p["pL"])
    lb = letterbox(img, HI_SIZE)[0]
    half = max(4.0, pL * 2.5 * HI_SIZE * 0.5)
    M = np.array([[CROP / (2 * half), 0, -(px * 0.5 + 0.5) * HI_SIZE * CROP / (2 * half) + CROP / 2],
                  [0, CROP / (2 * half), -(py * 0.5 + 0.5) * HI_SIZE * CROP / (2 * half) + CROP / 2]],
                 np.float32)
    out = cv2.warpAffine(lb, M, (size, size), flags=cv2.INTER_AREA,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, r


def vecs(r):
    m, h = int(r["minute"]), int(r["hour"])
    am, ah = math.radians(m * 6.0), math.radians(((h % 12) * 30 + m * 0.5) % 360)
    return (torch.tensor([math.sin(am), math.cos(am)]),
            torch.tensor([math.sin(ah), math.cos(ah)]))


def ang_loss(p, t):
    p = p / (p.norm(dim=1, keepdim=True) + 1e-6)
    return ((1 - (p * t).sum(1)) * 0.5).mean()


net = ReadHead(crop=CROP)
WARM = "runs/pretrain_synth.pt"
if len(sys.argv) > 1 and sys.argv[1] != "self":
    sd = torch.load(sys.argv[1], map_location="cpu")
    sub = {k[len("read."):]: v for k, v in sd.items() if k.startswith("read.")}
    net.load_state_dict(sub)
    print(f"载入读数头权重 {sys.argv[1]}（{len(sub)} 个张量）", flush=True)
    WARM_TRAIN = 0
else:
    WARM_TRAIN = 3
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
t0 = time.time()
N = len(rows)
for ep in range(WARM_TRAIN):
    perm = np.random.permutation(N)
    for i in range(0, N, 16):
        ids = perm[i:i + 16]
        xs, vms, vhs = [], [], []
        for j in ids:
            x, r = load(j)
            vm, vh = vecs(r)
            xs.append(torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(0))
            vms.append(vm); vhs.append(vh)
        out = net(torch.stack(xs))
        loss = (2.0 * ang_loss(out[:, 0:2], torch.stack(vms))
                + ang_loss(out[:, 2:4], torch.stack(vhs)))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    print(f"  warm ep{ep+1} loss {loss.item():.3f}  {time.time()-t0:.0f}s", flush=True)

# 逐张预测 + 筛选
net.eval()
acc = []
with torch.no_grad():
    for i in range(0, N, 16):
        ids = list(range(i, min(i + 16, N)))
        xs = []
        for j in ids:
            x, _ = load(j)
            xs.append(torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(0))
        out = net(torch.stack(xs))
        amv = angles_from_vec(out[:, 0:2]).numpy()
        ahv = angles_from_vec(out[:, 2:4]).numpy()
        for k, j in enumerate(ids):
            r = rows[j]
            th, tm = int(r["hour"]), int(r["minute"])
            ph, pm = time_from_angles(amv[k], ahv[k])
            d = abs((pm - tm + 30) % 60 - 30) + 60 * min(abs(ph - th), 12 - abs(ph - th))
            if d <= 5:
                p = ps[r["image_id"]]
                acc.append([r["image_id"], p["pcx"], p["pcy"], p["pL"], 9.9])
print(f"净化后保留 {len(acc)}/{N} = {len(acc)/N*100:.1f}%", flush=True)

with open("data/pseudo_clean.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "pcx", "pcy", "pL", "pscore"])
    w.writerows(acc)
print("-> data/pseudo_clean.csv", flush=True)
