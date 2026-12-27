"""soup.py —— ResNet34 同源微调权重的模型汤（权重平均）实验与评估。

用法：
  python tools/soup.py --eval-only          只在已保存 soup 权重上评估
  python tools/soup.py --make               生成候选 soup 并在验证/演示集上快速评估

由于 r34_352a/352b/320f/384b 等都源自同一 ImageNet 预训练 + 同一 r34_384a 微调谱系，
权重位于同一盆地，可尝试线性插值平均（Model Soups）。
"""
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


def stack_view(imgs, sz):
    return torch.from_numpy(np.stack([letterbox(g, sz)[0] for g in imgs]).astype(np.float32) / 255.0).unsqueeze(1)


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


def avg_state(paths, weights=None):
    if weights is None:
        weights = [1.0] * len(paths)
    ws = np.array(weights, np.float64); ws = ws / ws.sum()
    st = [torch.load(p, map_location="cpu") for p in paths]
    out = {}
    for k in st[0]:
        v = st[0][k]
        if v.dtype.is_floating_point:
            acc = sum(w * s[k].float() for w, s in zip(ws, st))
            out[k] = acc.to(v.dtype)
        else:
            out[k] = v.clone()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="336,368")
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    gv, gd, img_v, img_d = load_meta()
    views = [int(t) for t in args.views.split(",")]
    xv = {s: stack_view(img_v, s) for s in views}
    xd = {s: stack_view(img_d, s) for s in views}

    R = lambda n: os.path.join(BASE, "runs", n)
    soups = {
        "soup_352ab320fc": (["r34_352a.pt.ema", "r34_352b.pt", "r34_320f.pt"], None),
        "soup_ema3": (["r34_352a.pt.ema", "r34_352b.pt.ema", "r34_320f.pt.ema"], None),
        "soup_4": (["r34_352a.pt.ema", "r34_352b.pt.ema", "r34_320f.pt.ema", "r34_384b.pt.ema"], None),
        "soup_352ab": (["r34_352a.pt.ema", "r34_352b.pt"], [0.5, 0.5]),
    }
    for name, (files, ws) in soups.items():
        t = time.time()
        st = avg_state([R(f) for f in files], ws)
        m = resnet.build("resnet34")
        m.load_state_dict(st)
        m.eval()
        out = []
        for tag, x, g in (("val", xv, gv), ("demo", xd, gd)):
            for s in views:
                P = probs_for(m, x[s])
                out.append(f"{tag}@{s} {cnt(P, g)}/{len(P)}({cnt(P, g)/len(P)*100:.2f}%)")
        torch.save(st, R(f"{name}.pt"))
        print(f"{name:18s} " + " | ".join(out) + f"  ({time.time()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
