"""误差分析 + 先验解码评估：在未训练验证集上拆开看 hour / minute 准确率与先验的作用。"""
import csv, math, os, sys
import numpy as np, torch
from dataset import ClockDataset, time_from_angles, IMG_SIZE, HI_SIZE
from model import ClockNet, angles_from_vec

torch.set_num_threads(4)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
idx = list(range(len(rows))); import random; random.Random(0).shuffle(idx)
va = idx[: int(len(rows) * 0.12)]          # 与 train.py 完全一致的验证划分
tr = idx[int(len(rows) * 0.12):]

ds = ClockDataset("data/labels_all.csv", "data/images/all", train=False)
model = ClockNet(); model.load_state_dict(torch.load("runs/model.pt", map_location="cpu")); model.eval()

xs, xhs = [], []
for i in va:
    x, x_hi = ds[i][0], ds[i][1]
    xs.append(x); xhs.append(x_hi)
A_h, A_m = [], []
with torch.no_grad():
    for k in range(0, len(va), 16):
        pm, ph, _, _, _ = model(torch.stack(xs[k:k+16]), torch.stack(xhs[k:k+16]), return_loc=True)
        A_m.append(angles_from_vec(pm).numpy()); A_h.append(angles_from_vec(ph).numpy())
A_m = np.concatenate(A_m); A_h = np.concatenate(A_h)
G_h = np.array([int(rows[i]["hour"]) for i in va])
G_m = np.array([int(rows[i]["minute"]) for i in va])
np.savez("runs/val_pred.npz", a_h=A_h, a_m=A_m, g_h=G_h, g_m=G_m, va=np.array(va))

def decode(a_h, a_m, lam=0.0, prior=None, w_h=1.0, w_m=2.0):
    """对每个样本在 720 个时间点里 argmax：w_m*cos + w_h*cos + lam*log prior"""
    H = np.arange(12)[:, None] * 30.0 + np.arange(60)[None, :] * 0.5   # 12x60
    M = (np.arange(60)[None, :] * 6.0) * np.ones((12, 1))
    best = []
    for i in range(len(a_h)):
        s = w_m * np.cos(np.deg2rad(M - a_m[i])) + w_h * np.cos(np.deg2rad(H - a_h[i]))
        if prior is not None:
            s = s + lam * np.log(prior)
        hi, mi = np.unravel_index(np.argmax(s), s.shape)
        best.append((12 if hi == 0 else hi, mi))
    return np.array(best)

def acc(pred, gh, gm):
    ph = pred[:, 0]; pm = pred[:, 1]
    ex = (ph == gh) & (pm == gm)
    d = np.abs((pm - gm + 30) % 60 - 30) + 60 * np.minimum(np.abs(ph - gh), 12 - np.abs(ph - gh))
    return ex.mean() * 100, (d <= 5).mean() * 100

# 先验只从训练划分统计（不偷看验证集）
cnt = np.zeros((12, 60)) + 0.5
for i in tr:
    cnt[(int(rows[i]["hour"]) % 12), int(rows[i]["minute"])] += 1
prior = cnt / cnt.sum()

print(f"n={len(va)}")
print("model raw decoding (w_m=2,w_h=1, lam=0):  exact %.2f%% <=5min %.2f%%" % acc(decode(A_h, A_m, 0.0), G_h, G_m))
# hour / minute 单独准确率
ph = np.array([time_from_angles(A_m[i], A_h[i]) for i in range(len(va))])
print("hour acc %.1f%%  minute acc %.1f%%" % ((ph[:, 0] == G_h).mean() * 100, (ph[:, 1] == G_m).mean() * 100))
top = np.unravel_index(np.argmax(prior), prior.shape)
print("constant mode %02d:%02d share=%.2f%%" % (top[0] or 12, top[1], prior.max() * 100))
# 先验解码扫 lambda
for lam in (0, 0.5, 1, 2, 3, 5, 8, 12, 20):
    p = decode(A_h, A_m, lam, prior)
    e, n5 = acc(p, G_h, G_m)
    print(f"  lam={lam:>4}: exact {e:.2f}%  <=5min {n5:.2f}%")
