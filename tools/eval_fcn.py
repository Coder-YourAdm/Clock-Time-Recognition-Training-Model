"""eval_fcn.py —— 零样本评估：把 cls3「FCN 化」后在不同分辨率/TTA/池化方式下测验证集"""
import csv
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
import cls_fcn as cf  # noqa: E402
from train_cls import ClsNet  # noqa: E402

torch.set_num_threads(6)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
val_ids = [l.strip() for l in open("runs/val_ids_540.txt") if l.strip()]
vs = set(val_ids)
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]     # 新表顺序
assert len(vi) == 540
G_h = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
G_m = np.array([int(rows[i]["minute"]) for i in vi])


def report(tag, logits):
    e, n, k = cf.exact_and_near(logits.argmax(1), G_h, G_m)
    print(f"{tag:44s} exact {e:5.2f}% ({k}/540)  <=5min {n:5.2f}%", flush=True)


old_rows = list(csv.DictReader(open("data/labels_4500_backup.csv", encoding="utf-8")))
old_pos = {r["image_id"]: i for i, r in enumerate(old_rows)}
old_lo = np.load("data/cache/lo.npy", mmap_mode="r")
va160 = np.stack([np.array(old_lo[old_pos[rows[i]["image_id"]]]) for i in vi])
arr224 = np.load("data/cache224/lo.npy", mmap_mode="r")
va224 = np.stack([np.array(arr224[i]) for i in vi])

m = cf.load_fcn_from_cls("runs/cls3.pt")
m.eval()

# 1) 160 一致性：FCN logit 池化 == 原始 ClsNet 输出
o = ClsNet()
o.load_state_dict(torch.load("runs/cls3.pt", map_location="cpu"))
o.eval()
x = torch.from_numpy(va160[:8].astype(np.float32) / 255.0).unsqueeze(1)
with torch.no_grad():
    a = o(x)
    b = m(x, pool="logit")
print("160 FCN 等价性 max|diff| =", float((a - b).abs().max()), flush=True)

l160 = cf.logits_of(m, va160, tta=True, pool="logit", size=160)
report("cls3@160 FCN(logit) TTA [对照 15.00%]", l160)

# 2) 224 零样本
for pool in ("mean", "prob"):
    t = time.time()
    l0 = cf.logits_of(m, va224, tta=False, pool=pool, size=224)
    report(f"cls3@224 zero-shot pool={pool} noTTA", l0)
    l1 = cf.logits_of(m, va224, tta=True, pool=pool, size=224)
    report(f"cls3@224 zero-shot pool={pool} TTA", l1)
    print("   time", round(time.time() - t, 1), "s", flush=True)
