"""
test_reader_synth.py —— 隔离验证读数头：用「真值裁剪框」训练 ReadHead，看能否读出时间。
若这里能学会，说明读数头/损失没问题，之前学不动是"定位冷启动"的问题。
"""
import csv, math, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from model import ReadHead, angles_from_vec
from dataset import time_from_angles
import clock_core as cc

torch.set_num_threads(6)
CROP = 160
rows = list(csv.DictReader(open("data/synth2/labels.csv", encoding="utf-8")))
rng = np.random.RandomState(0)
idx = np.arange(len(rows))
rng.shuffle(idx)
tr, va = idx[:1300], idx[1300:]


def patch(r, size=CROP):
    img = cv2.imread("data/synth2/" + r["image_id"], cv2.IMREAD_GRAYSCALE)
    cx, cy, R = float(r["cx"]), float(r["cy"]), float(r["R"])
    # 用表盘半径 R 裁剪，跨度 2.2R（与训练一致的归一化）
    c = cc.crop_clock(img, cx, cy, R, out=size, span=2.2)
    return c


def batch(idxs):
    ps, vm, vh, hm = [], [], [], []
    for i in idxs:
        r = rows[i]
        p = patch(r).astype(np.float32) / 255.0
        ps.append(torch.from_numpy(p).unsqueeze(0))
        m, h = int(r["minute"]), int(r["hour"])
        am, ah = math.radians(m * 6.0), math.radians(((h % 12) * 30 + m * 0.5) % 360)
        vm.append(torch.tensor([math.sin(am), math.cos(am)]))
        vh.append(torch.tensor([math.sin(ah), math.cos(ah)]))
        hm.append((h % 12, m))
    return torch.stack(ps), torch.stack(vm), torch.stack(vh), hm


def ang_loss(p, t):
    p = p / (p.norm(dim=1, keepdim=True) + 1e-6)
    return ((1 - (p * t).sum(1)) * 0.5).mean()


net = ReadHead(crop=CROP)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
t0 = time.time()
for ep in range(4):
    perm = np.random.permutation(tr)
    tot = 0.0
    for i in range(0, len(perm), 16):
        ids = perm[i:i + 16]
        x, vm, vh, _ = batch(ids)
        out = net(x)
        loss = 2.0 * ang_loss(out[:, 0:2], vm) + ang_loss(out[:, 2:4], vh) + 0.05 * F.l1_loss(out[:, 4:6], torch.tensor([1.0, 0.62]).expand(len(ids), 2))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item()
    # 验证
    net.eval()
    ex = near = n = 0
    med = []
    with torch.no_grad():
        for i in range(0, len(va), 16):
            ids = va[i:i + 16]
            x, _, _, hm = batch(ids)
            out = net(x)
            amv = angles_from_vec(out[:, 0:2]).numpy()
            ahv = angles_from_vec(out[:, 2:4]).numpy()
            for j, (th, tm) in enumerate(hm):
                ph, pm = time_from_angles(amv[j], ahv[j])
                d = abs((pm - tm + 30) % 60 - 30) + 60 * min(abs(ph - th), 12 - abs(ph - th))
                n += 1; ex += (ph == th and pm == tm); near += (d <= 5); med.append(d)
    net.train()
    print(f"ep{ep+1} loss {tot/(len(perm)//16):.3f}  val exact {ex/n*100:.1f}%  "
          f"<=5min {near/n*100:.1f}%  med {np.median(med):.0f}  {time.time()-t0:.0f}s", flush=True)
