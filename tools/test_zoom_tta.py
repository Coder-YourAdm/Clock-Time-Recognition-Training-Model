"""test_zoom_tta.py —— 在 540 验证集上试：缩放视图 TTA / pool 变体 / 先验，看有无稳定增益"""
import csv
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import cls_fcn as cf  # noqa: E402
from dataset import letterbox  # noqa: E402

torch.set_num_threads(3)
W = sys.argv[1] if len(sys.argv) > 1 else "runs/fcn224b.pt"
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
G_h = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
G_m = np.array([int(rows[i]["minute"]) for i in vi])
grays = [cv2.imread("data/images/all/" + rows[i]["image_id"], cv2.IMREAD_GRAYSCALE) for i in vi]
base = np.stack([letterbox(g, 224)[0] for g in grays])
m = cf.ClsNetFCN()
m.load_state_dict(torch.load(W, map_location="cpu"))
m.eval()


def report(tag, P):
    e, n, k = cf.exact_and_near(P.argmax(1), G_h, G_m)
    print(f"{tag:44s} exact {e:5.2f}% ({k}/540)  <=5min {n:5.2f}%", flush=True)


def warp_scale(arr, s):
    S = 224
    out = np.empty_like(arr)
    M = np.array([[s, 0, (1 - s) * S / 2], [0, s, (1 - s) * S / 2]], np.float32)
    for i in range(len(arr)):
        out[i] = cv2.warpAffine(arr[i], M, (S, S), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    return out


@torch.no_grad()
def probs(arr, shifts=(), pool="mean", batch=16):
    x = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(1)
    ps = [F.softmax(m(x, pool=pool), dim=1)]
    for sh in shifts:
        ps.append(F.softmax(m(torch.roll(x, shifts=sh, dims=(2, 3)), pool=pool), dim=1))
    return torch.stack(ps).mean(0).numpy()


SH = ((10, 0), (-10, 0), (0, 10), (0, -10))
t0 = time.time()
P0 = probs(base)
report("224 pool=mean noTTA", P0)
P5 = probs(base, SH)
report("224 pool=mean TTA5 (base)", P5)
P5p = probs(base, SH, pool="prob")
report("224 pool=prob  TTA5", P5p)

for s in (0.88, 1.12):
    Ps = probs(warp_scale(base, s), SH)
    report(f"224 zoom={s:.2f} TTA5", Ps)
    report(f"  mix base+zoom{s:.2f}", (P5 + Ps) / 2)
    np.save(f"runs/_P_zoom{s:.2f}.npy", Ps)
    print("   t", round(time.time() - t0), flush=True)

# 三视图 x 4shift 全混合
try:
    Pz1 = np.load("runs/_P_zoom0.88.npy")
    Pz2 = np.load("runs/_P_zoom1.12.npy")
    report("mix base+0.88+1.12 (each TTA5)", (P5 + Pz1 + Pz2) / 3)
except Exception as e:
    print("skip", e)
print("done", round(time.time() - t0), "s", flush=True)
