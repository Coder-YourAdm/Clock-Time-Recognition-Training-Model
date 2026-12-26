"""隔离验证（真实数据）：用伪标签位置裁剪，只训读数头，看能否读出真实钟表时间。"""
import csv, math, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from model import ReadHead, angles_from_vec
from dataset import time_from_angles, letterbox, HI_SIZE
from clock_core import crop_clock

torch.set_num_threads(6)
CROP = 160
THR = float(__import__("sys").argv[1]) if len(__import__("sys").argv) > 1 else 0.30
EPOCHS = int(__import__("sys").argv[2]) if len(__import__("sys").argv) > 2 else 5

rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
ps = {r["image_id"]: r for r in csv.DictReader(open("data/pseudo.csv", encoding="utf-8"))}
sel = [r for r in rows if r["image_id"] in ps and float(ps[r["image_id"]]["pscore"]) >= THR]
print(f"可用样本 {len(sel)} / {len(rows)} (thr={THR})", flush=True)
rng = np.random.RandomState(0)
idx = np.arange(len(sel)); rng.shuffle(idx)
tr, va = idx[: int(len(idx) * 0.85)], idx[int(len(idx) * 0.85):]


def patch(i):
    r = sel[i]
    img = cv2.imread("data/images/all/" + r["image_id"], cv2.IMREAD_GRAYSCALE)
    H, W = img.shape[:2]
    p = ps[r["image_id"]]
    px, py, pL = float(p["pcx"]), float(p["pcy"]), float(p["pL"])
    lb = letterbox(img, HI_SIZE)[0]
    cx = (px * 0.5 + 0.5) * HI_SIZE
    cy = (py * 0.5 + 0.5) * HI_SIZE
    half = pL * 2.5 * HI_SIZE * 0.5
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    side = int(round(2 * half))
    M = np.array([[CROP / side, 0, -x0 * CROP / side],
                  [0, CROP / side, -y0 * CROP / side]], np.float32)
    return cv2.warpAffine(lb, M, (CROP, CROP), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REPLICATE), r


def batch(idxs):
    xs, vm, vh, hm, imgs = [], [], [], [], []
    for i in idxs:
        x, r = patch(i)
        xs.append(torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(0))
        m, h = int(r["minute"]), int(r["hour"])
        am, ah = math.radians(m * 6.0), math.radians(((h % 12) * 30 + m * 0.5) % 360)
        vm.append(torch.tensor([math.sin(am), math.cos(am)]))
        vh.append(torch.tensor([math.sin(ah), math.cos(ah)]))
        hm.append((h % 12, m))
        imgs.append(x)
    return torch.stack(xs), torch.stack(vm), torch.stack(vh), hm, imgs


def ang_loss(p, t):
    p = p / (p.norm(dim=1, keepdim=True) + 1e-6)
    return ((1 - (p * t).sum(1)) * 0.5).mean()


net = ReadHead(crop=CROP)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
t0 = time.time()
for ep in range(EPOCHS):
    perm = np.random.permutation(tr)
    tot = 0.0
    for i in range(0, len(perm), 16):
        x, vm, vh, _, _ = batch(perm[i:i + 16])
        out = net(x)
        loss = (2.0 * ang_loss(out[:, 0:2], vm) + ang_loss(out[:, 2:4], vh)
                + 0.05 * F.l1_loss(out[:, 4:6], torch.tensor([1.0, 0.62]).expand(len(x), 2)))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tot += loss.item()
    net.eval()
    ex = near = n = 0; med = []
    with torch.no_grad():
        for i in range(0, len(va), 16):
            x, _, _, hm, _ = batch(va[i:i + 16])
            out = net(x)
            amv = angles_from_vec(out[:, 0:2]).numpy(); ahv = angles_from_vec(out[:, 2:4]).numpy()
            for j, (th, tm) in enumerate(hm):
                ph, pm = time_from_angles(amv[j], ahv[j])
                d = abs((pm - tm + 30) % 60 - 30) + 60 * min(abs(ph - th), 12 - abs(ph - th))
                n += 1; ex += (ph == th and pm == tm); near += (d <= 5); med.append(d)
    net.train()
    print(f"ep{ep+1} loss {tot/max(1,len(perm)//16):.3f}  val exact {ex/max(1,n)*100:.1f}%  "
          f"<=5min {near/max(1,n)*100:.1f}%  med {np.median(med):.0f}  {time.time()-t0:.0f}s", flush=True)

# 存几个样例看裁剪质量
x, _, _, hm, imgs = batch(va[:16])
cv2.imwrite("data/real_patches.jpg", np.vstack([np.hstack(imgs[i * 6:(i + 1) * 6])
              for i in range(2) if (i + 1) * 6 <= len(imgs)]))
print("样例 -> data/real_patches.jpg")
