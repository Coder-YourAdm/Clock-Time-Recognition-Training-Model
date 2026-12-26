"""eval_384c.py —— 评估 384 续训权重（多尺度视图）并与 320-EMA / 224 模型做集成网格

用法：
  PYTHONPATH=. python tools/eval_384c.py --ckpt runs/resnet384c.pt.ema --tag c_ema
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

import resnet

VAL = "runs/val_ids_540.txt"
ROWS = "data/labels_all.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/resnet384c.pt.ema")
    ap.add_argument("--tag", default="c")
    ap.add_argument("--views", default="224,256,320,384")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--reuse-320", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rows = list(csv.DictReader(open(ROWS, encoding="utf-8")))
    vs = set(l.strip() for l in open(VAL) if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    h_gt = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
    m_gt = np.array([int(rows[i]["minute"]) for i in vi])

    def acc(P):
        idx = P.argmax(1)
        hh = idx // 60
        hh = np.where(hh == 0, 12, hh)
        mm = idx % 60
        d = np.abs((mm - m_gt + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - h_gt), 12 - np.abs(hh - h_gt))
        return ((hh == h_gt) & (mm == m_gt)).mean() * 100, int(((hh == h_gt) & (mm == m_gt)).sum()), (d <= 5).mean() * 100

    def probs(ckpt, size):
        cache = f"data/cache{size}/lo.npy"
        arr = np.load(cache, mmap_mode="r")
        x = torch.from_numpy(np.stack([np.array(arr[i]) for i in vi]).astype(np.float32) / 255.0).unsqueeze(1)
        m = resnet.ResNet18()
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        m.eval()
        with torch.no_grad():
            out = F.softmax(torch.cat([m(x[k:k + 24]) for k in range(0, 540, 24)]), 1).numpy()
        return out

    # 320-EMA（最终主力）
    if args.reuse_320 and os.path.exists(f"runs/probs_320e_for_eval.npz"):
        P320 = np.load("runs/probs_320e_for_eval.npz")["P320"]
    else:
        P320 = probs("runs/resnet_best.pt", 320)
        np.savez("runs/probs_320e_for_eval.npz", P320=P320)
    print("320-EMA @320:", ["%.2f" % v for v in acc(P320)], flush=True)

    print("== ckpt", args.ckpt, "==", flush=True)
    Ps = {}
    for sz in [int(t) for t in args.views.split(",")]:
        P = probs(args.ckpt, sz)
        Ps[sz] = P
        print(f"  @{sz}:", ["%.2f" % v for v in acc(P)], flush=True)

    # 单模型多视图平均
    if len(Ps) > 1:
        Pv = np.mean(list(Ps.values()), 0)
        print("  multi-view avg:", ["%.2f" % v for v in acc(Pv)], flush=True)

    # 与 320-EMA 融合（各视图 × 权重）
    best = (acc(P320)[1], "320 only")
    for sz, P in Ps.items():
        for w in (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5):
            a = acc((1 - w) * P320 + w * P)
            print(f"  ens 320*{1-w:.2f}+{args.tag}@{sz}*{w:.2f}: {a[0]:.2f}% ({a[1]}) <=5 {a[2]:.2f}%", flush=True)
            if a[1] > best[0]:
                best = (a[1], f"{args.tag}@{sz} w={w}")
    # 加入 224 旧模型做三模型
    if os.path.exists("runs/probs_final_eval.npz"):
        d = np.load("runs/probs_final_eval.npz")
        P224 = (d["P224"] + d["P256"]) / 2
        for sz, P in Ps.items():
            for w2 in (0.15, 0.25, 0.35):
                for w224 in (0.0, 0.1, 0.2):
                    a = acc((1 - w2 - w224) * P320 + w2 * P + w224 * P224)
                    if a[1] >= best[0]:
                        print(f"  3-model {args.tag}@{sz}*{w2}+224*{w224}: {a[0]:.2f}% ({a[1]})", flush=True)
                        best = (a[1], f"3model {args.tag}@{sz} {w2}+{w224}")
    print("BEST:", best, flush=True)
    np.savez(f"runs/probs_eval_{args.tag}.npz", P320=P320, **{str(k): v for k, v in Ps.items()})


if __name__ == "__main__":
    main()
