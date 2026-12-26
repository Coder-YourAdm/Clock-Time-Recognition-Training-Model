"""eval_ens2.py —— 评估 224 与 256 两个 FCN 分类模型（各按自身分辨率）及其概率集成"""
import csv
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import cls_fcn as cf  # noqa: E402
from dataset import letterbox  # noqa: E402

torch.set_num_threads(4)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
G_h = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
G_m = np.array([int(rows[i]["minute"]) for i in vi])
grays = [cv2.imread("data/images/all/" + rows[i]["image_id"], cv2.IMREAD_GRAYSCALE) for i in vi]
arr224 = np.stack([letterbox(g, 224)[0] for g in grays])
arr256 = np.stack([letterbox(g, 256)[0] for g in grays])


def probs(path, arr, size):
    m = cf.ClsNetFCN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    l = cf.logits_of(m, arr, tta=True, pool="mean", size=size)
    return F.softmax(torch.tensor(l), 1).numpy()


def report(tag, P):
    idx = P.argmax(1)
    e, n, k = cf.exact_and_near(idx, G_h, G_m)
    print(f"{tag:38s} exact {e:5.2f}% ({k}/540)  <=5min {n:5.2f}%", flush=True)


P224 = probs("runs/fcn224b.pt", arr224, 224)
report("fcn224b @224 TTA", P224)
P256 = probs("runs/fcn256.pt", arr256, 256)
report("fcn256  @256 TTA", P256)
for w in (0.25, 0.4, 0.5, 0.6, 0.75):
    report(f"blend {w:.2f}*256 + {1-w:.2f}*224", w * P256 + (1 - w) * P224)
for w in (0.3, 0.5, 0.7):
    lp = w * np.log(P256 + 1e-12) + (1 - w) * np.log(P224 + 1e-12)
    report(f"log-blend {w:.1f}*256 + {1-w:.1f}*224", np.exp(lp - lp.max(1, keepdims=True)))
np.savez("runs/ens2_val_probs.npz", P224=P224, P256=P256)
