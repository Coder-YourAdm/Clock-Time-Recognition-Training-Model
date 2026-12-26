import csv, numpy as np, torch, torch.nn.functional as F
from dataset import ClockDataset
from train_cls import ClsNet
torch.set_num_threads(4)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
v = np.load("runs/val_pred.npz")
va, G_h, G_m = v["va"].tolist(), v["g_h"], v["g_m"]
ds = ClockDataset("data/labels_all.csv", "data/images/all", train=False)
m = ClsNet(); m.load_state_dict(torch.load("runs/cls2.pt", map_location="cpu")); m.eval()

def acc(hh, mm):
    ex = (hh == G_h) & (mm == G_m)
    return ex.mean() * 100

def dec(idx):
    hh = idx // 60; hh = np.where(hh == 0, 12, hh)
    return hh, idx % 60

@torch.no_grad()
def logits_of(shift=(0, 0)):
    out = []
    for k in range(0, len(va), 32):
        x = torch.stack([ds[i][0] for i in va[k:k+32]])
        if shift != (0, 0):
            x = torch.roll(x, shifts=(shift[0], shift[1]), dims=(2, 3))
        out.append(m(x))
    return torch.cat(out)

L0 = logits_of((0, 0)).numpy()
P0 = F.softmax(torch.tensor(L0), 1).numpy()
print("cls2 raw: %.2f%%" % acc(*dec(L0.argmax(1))))

# TTA: 4 个平移 + 原图，概率平均
shifts = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]
Ps = [P0]
for sh in shifts[1:]:
    L = logits_of(sh).numpy()
    Ps.append(F.softmax(torch.tensor(L), 1).numpy())
P_tta = np.mean(Ps, 0)
print("cls2 TTA(5) raw: %.2f%%" % acc(*dec(P_tta.argmax(1))))

tr = list(set(range(len(rows))) - set(va))
cnt = np.zeros((12, 60)) + 0.5
for i in tr:
    cnt[int(rows[i]["hour"]) % 12, int(rows[i]["minute"])] += 1
prior = (cnt / cnt.sum()).ravel(); logp = np.log(prior + 1e-12)
for name, P in (("single", P0), ("tta", P_tta)):
    for lam in (0.3, 0.5, 0.8, 1.0, 1.5, 2.0):
        s = np.log(P + 1e-12) + lam * logp
        print(f"  {name} + {lam}*logprior: %.2f%%" % acc(*dec(s.argmax(1))))
