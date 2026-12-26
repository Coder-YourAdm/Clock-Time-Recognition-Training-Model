import csv, numpy as np, torch, torch.nn.functional as F
from dataset import ClockDataset
from train_cls import ClsNet

torch.set_num_threads(4)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
v = np.load("runs/val_pred.npz")
va, G_h, G_m = v["va"].tolist(), v["g_h"], v["g_m"]
ds = ClockDataset("data/labels_all.csv", "data/images/all", train=False)
m = ClsNet(); m.load_state_dict(torch.load("runs/cls.pt", map_location="cpu")); m.eval()
L = []
with torch.no_grad():
    for k in range(0, len(va), 32):
        xs = torch.stack([ds[i][0] for i in va[k:k+32]])
        L.append(m(xs).numpy())
L = np.concatenate(L)                      # [N,720]

tr = list(set(range(len(rows))) - set(va))
cnt = np.zeros((12, 60)) + 0.5
for i in tr:
    cnt[int(rows[i]["hour"]) % 12, int(rows[i]["minute"])] += 1
prior = (cnt / cnt.sum()).ravel()
logp = np.log(prior + 1e-12)

def acc(hh, mm):
    ex = (hh == G_h) & (mm == G_m)
    d = np.abs((mm - G_m + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - G_h), 12 - np.abs(hh - G_h))
    return ex.mean()*100, (d <= 5).mean()*100

def dec(s):
    idx = s.argmax(1)
    hh = idx//60; hh = np.where(hh == 0, 12, hh)
    return hh, idx % 60

print("cls raw:", "%.2f%% %.2f%%" % acc(*dec(L)))
print("const prior mode: %.2f%%" % (100.0*prior.max(),), "%.2f%%" % 100.0)
for lam in (0.5, 1, 2, 3, 5):
    print(f"  cls + {lam}*logprior: %.2f%% <=5min %.2f%%" % acc(*dec(L + lam*logp)))

# 角度证据矩阵（来自回归模型）
a_h, a_m = v["a_h"], v["a_m"]
H = (np.arange(12)[:, None]*30.0 + np.arange(60)[None, :]*0.5).ravel()
M = (np.arange(60)[None, :]*6.0 * np.ones((12, 1))).ravel()
ANG = np.stack([2.0*np.cos(np.deg2rad(M - a_m[i])) + 1.0*np.cos(np.deg2rad(H - a_h[i])) for i in range(len(a_h))])
print("regression angle-only:", "%.2f%% %.2f%%" % acc(*dec(ANG)))
best = (0,)
for T in (0.5, 1.0, 2.0):
    for beta in (0.0, 0.5, 1.0, 2.0, 4.0):
        for lam in (0.5, 1.0, 2.0, 3.0):
            s = L/T + beta*ANG + lam*logp
            e, n5 = acc(*dec(s))
            if e > best[0]: best = (e, n5, T, beta, lam)
print("best blend exact %.2f%% <=5min %.2f%% (T=%.1f beta=%.1f lam=%.1f)" % best)
np.savez("runs/cls_val.npz", L=L, ANG=ANG)
