"""eval_ens.py —— 验证集上评估 160 分类模型 + 224 FCN 模型的概率集成"""
import csv
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import cls_fcn as cf  # noqa: E402

torch.set_num_threads(4)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
val_ids = [l.strip() for l in open("runs/val_ids_540.txt") if l.strip()]
vs = set(val_ids)
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
G_h = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
G_m = np.array([int(rows[i]["minute"]) for i in vi])

old_rows = list(csv.DictReader(open("data/labels_4500_backup.csv", encoding="utf-8")))
old_pos = {r["image_id"]: i for i, r in enumerate(old_rows)}
old_lo = np.load("data/cache/lo.npy", mmap_mode="r")
va160 = np.stack([np.array(old_lo[old_pos[rows[i]["image_id"]]]) for i in vi])
arr224 = np.load("data/cache224/lo.npy", mmap_mode="r")
va224 = np.stack([np.array(arr224[i]) for i in vi])


def report(tag, probs):
    idx = probs.argmax(1)
    e, n, k = cf.exact_and_near(idx, G_h, G_m)
    print(f"{tag:40s} exact {e:5.2f}% ({k}/540)  <=5min {n:5.2f}%", flush=True)


m160 = cf.load_fcn_from_cls("runs/cls3.pt")
m224 = cf.ClsNetFCN()
m224.load_state_dict(torch.load(sys.argv[1] if len(sys.argv) > 1 else "runs/fcn224.pt",
                                map_location="cpu"))

l160 = cf.logits_of(m160, va160, tta=True, pool="logit", size=160)
P160 = F.softmax(torch.tensor(l160), 1).numpy()
report("cls3@160 TTA", P160)

l224 = cf.logits_of(m224, va224, tta=True, pool="mean", size=224)
P224 = F.softmax(torch.tensor(l224), 1).numpy()
report("fcn224 TTA", P224)

for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    report(f"blend {w:.1f}*fcn + {1-w:.1f}*cls3", w * P224 + (1 - w) * P160)

# 也看几何平均（log 空间相加）
for w in (0.3, 0.5, 0.7):
    lp = w * np.log(P224 + 1e-12) + (1 - w) * np.log(P160 + 1e-12)
    report(f"log-blend {w:.1f}*fcn + {1-w:.1f}*cls3", np.exp(lp - lp.max(1, keepdims=True)))

np.savez("runs/ens_val_probs.npz", P160=P160, P224=P224)
