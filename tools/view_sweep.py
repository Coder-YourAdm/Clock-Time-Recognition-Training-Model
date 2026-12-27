"""view_sweep.py —— 对单个权重做细粒度输入尺度扫描（验证集 540 + 演示集 200）。"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from dataset import letterbox  # noqa: E402
import resnet  # noqa: E402
from tools.eval_checkpoint import detect_arch  # noqa: E402


def load_meta():
    rows = list(csv.DictReader(open(os.path.join(BASE, "data/labels_all.csv"), encoding="utf-8")))
    vs = set(l.strip() for l in open(os.path.join(BASE, "runs/val_ids_540.txt")) if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    gv = (np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi]),
          np.array([int(rows[i]["minute"]) for i in vi]))
    drows = list(csv.DictReader(open(os.path.join(BASE, "demo_test/labels_gt.csv"), encoding="utf-8")))
    gd = (np.array([int(r["hour"]) % 12 or 12 for r in drows]),
          np.array([int(r["minute"]) for r in drows]))
    img_v = [cv2.imread(os.path.join(BASE, "data/images/all/" + rows[i]["image_id"]), cv2.IMREAD_GRAYSCALE) for i in vi]
    img_d = [cv2.imread(os.path.join(BASE, "demo_test/" + r["image_id"]), cv2.IMREAD_GRAYSCALE) for r in drows]
    return gv, gd, img_v, img_d


@torch.no_grad()
def probs_for(model, x, batch=24):
    ps = []
    for k in range(0, len(x), batch):
        ps.append(F.softmax(model(x[k:k + batch]), dim=1))
    return torch.cat(ps).numpy()


def cnt(P, g):
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60)
    mm = idx % 60
    return int(((hh == g[0]) & (mm == g[1])).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--views", required=True)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    gv, gd, img_v, img_d = load_meta()
    sd = torch.load(args.ckpt, map_location="cpu")
    m = resnet.build(detect_arch(sd))
    m.load_state_dict(sd)
    m.eval()
    for s in [int(t) for t in args.views.split(",")]:
        t = time.time()
        xv = torch.from_numpy(np.stack([letterbox(g, s)[0] for g in img_v]).astype(np.float32) / 255.0).unsqueeze(1)
        Pv = probs_for(m, xv)
        xd = torch.from_numpy(np.stack([letterbox(g, s)[0] for g in img_d]).astype(np.float32) / 255.0).unsqueeze(1)
        Pd = probs_for(m, xd)
        print(f"{os.path.basename(args.ckpt)} @{s}: val {cnt(Pv,gv)}/540 ({cnt(Pv,gv)/5.4:.2f}%)  demo {cnt(Pd,gd)}/200 ({cnt(Pd,gd)/2:.2f}%)  [{time.time()-t:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
