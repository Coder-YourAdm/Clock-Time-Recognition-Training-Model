"""验证集上评估多种 TTA/集成/校准组合。缓存概率到 runs/probs_val.npz"""
import csv, random, numpy as np, torch
import torch.nn.functional as F
from dataset import ClockDataset, letterbox
from train_cls import ClsNet

torch.set_num_threads(5)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
idx = list(range(len(rows))); random.Random(0).shuffle(idx)
va = idx[:int(len(rows) * 0.12)]
G_h = np.array([int(rows[i]["hour"]) for i in va]); G_m = np.array([int(rows[i]["minute"]) for i in va])
ds = ClockDataset("data/labels_all.csv", "data/images/all", train=False)

# 输入视图：lo160 原图；hi384 的来源（缓存）做中心裁剪放大/缩小
lo = np.stack([np.array(ds.lo[i]) for i in va])           # [N,160,160]
hi = np.stack([np.array(ds.hi[i]) for i in va])           # [N,384,384]

def tensor(a):
    return torch.from_numpy(a.astype(np.float32) / 255.0).unsqueeze(1)

def center_crop_resize(arr, frac, out=160):
    N, S, _ = arr.shape
    side = int(round(S * frac)); off = (S - side) // 2
    out_a = np.empty((N, out, out), np.uint8)
    for i in range(N):
        import cv2
        out_a[i] = cv2.resize(arr[i, off:off+side, off:off+side], (out, out), interpolation=cv2.INTER_AREA)
    return out_a

@torch.no_grad()
def probs_of(model, arr, tta=True):
    x = tensor(arr)
    ps = [F.softmax(model(x), 1)]
    if tta:
        for sh in ((8, 0), (-8, 0), (0, 8), (0, -8)):
            ps.append(F.softmax(model(torch.roll(x, shifts=sh, dims=(2, 3))), 1))
    return torch.stack(ps).mean(0).numpy()

m1 = ClsNet(); m1.load_state_dict(torch.load("runs/cls.pt", map_location="cpu")); m1.eval()
m2 = ClsNet(); m2.load_state_dict(torch.load("runs/cls2.pt", map_location="cpu")); m2.eval()

P = {}
P["cls_lo"] = probs_of(m1, lo); P["cls2_lo"] = probs_of(m2, lo)
# 多尺度视图：hi384 中心 100% -> 160（相当于更高清的同一画面）；中心 65% -> 160（放大 1.54x）
P["cls2_hi100"] = probs_of(m2, center_crop_resize(hi, 1.0))
P["cls2_hi65"] = probs_of(m2, center_crop_resize(hi, 0.65))
np.savez("runs/probs_val.npz", **P)

def acc(idx):
    hh = idx // 60; hh = np.where(hh == 0, 12, hh)
    return ((hh == G_h) & (idx % 60 == G_m)).mean() * 100

for k, v in P.items():
    print(f"{k:12s} exact {acc(v.argmax(1)):.2f}%")
print("ens cls+cls2      %.2f%%" % acc((P["cls_lo"] + P["cls2_lo"]).argmax(1)))
print("ens cls+cls2+hi65 %.2f%%" % acc((P["cls_lo"] + P["cls2_lo"] + P["cls2_hi65"]).argmax(1)))
print("ens cls2+hi65     %.2f%%" % acc((P["cls2_lo"] + P["cls2_hi65"]).argmax(1)))
