"""tta_more.py —— 验证集上试更多 TTA 视角（CLAHE / 锐化 / gamma）与多视图聚合"""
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

torch.set_num_threads(6)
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
SH = ((10, 0), (-10, 0), (0, 10), (0, -10))


def report(tag, P):
    e, n, k = cf.exact_and_near(P.argmax(1), G_h, G_m)
    print(f"{tag:44s} exact {e:5.2f}% ({k}/540)  <=5min {n:5.2f}%", flush=True)


@torch.no_grad()
def probs_arr(arr, batch=24):
    x = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(1)
    ps = [F.softmax(m(x), dim=1)]
    for sh in SH:
        ps.append(F.softmax(m(torch.roll(x, shifts=sh, dims=(2, 3))), dim=1))
    return torch.stack(ps).mean(0).numpy()


t0 = time.time()
P0 = probs_arr(base)
report("base (224 mean TTA5)", P0)
np.save("runs/_P_base.npy", P0)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
views = {}
views["clahe"] = np.stack([clahe.apply(a) for a in base])
# 锐化：a + 0.8*(a - blur)
sh = []
for a in base:
    b = cv2.GaussianBlur(a, (0, 0), 1.0)
    sh.append(np.clip(a.astype(np.float32) * 1.8 - b.astype(np.float32) * 0.8, 0, 255).astype(np.uint8))
views["sharp"] = np.stack(sh)
# 提亮暗部 gamma 0.8
lut = np.array([((i / 255.0) ** 0.8) * 255 for i in range(256)]).astype(np.uint8)
views["gamma"] = np.stack([cv2.LUT(a, lut) for a in base])

for name, arr in views.items():
    P = probs_arr(arr)
    report(f"{name} TTA5", P)
    report(f"  mix base+{name}", (P0 + P) / 2)
    np.save(f"runs/_P_{name}.npy", P)
    print("   t", round(time.time() - t0), flush=True)

Pc = np.load("runs/_P_clahe.npy"); Ps = np.load("runs/_P_sharp.npy"); Pg = np.load("runs/_P_gamma.npy")
report("mix base+clahe+sharp", (P0 + Pc + Ps) / 3)
report("mix base+all4", (P0 + Pc + Ps + Pg) / 4)
print("done", round(time.time() - t0), "s")
