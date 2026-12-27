"""eval_checkpoint.py —— 对任意 checkpoint 计算验证集(540)或演示集(200)在多尺度视图下的 softmax 概率。

用法：
    python tools/eval_checkpoint.py --ckpt runs/r34_384a.pt --tag R34_384a --views 304,320,336,352,384
    python tools/eval_checkpoint.py --ckpt runs/r34_384a.pt --tag R34_384a --views 336,352 --set demo
输出：
    runs/probs_<tag>.npz（val）或 runs/probs_demo_<tag>.npz（demo），
    键为 "<tag>@<size>"，形状 [N,720]，顺序与对应标签文件一致。
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import letterbox  # noqa: E402
import resnet  # noqa: E402

VS = "runs/val_ids_540.txt"
ROWS = "data/labels_all.csv"


def detect_arch(sd):
    if "features.0.0.weight" in sd:
        return "convnext_tiny"
    if "layer1.0.conv3.weight" in sd:
        return "resnet50"
    if "layer1.2.conv1.weight" in sd:
        return "resnet34"
    return "resnet18"


def load_set(name):
    if name == "demo":
        rows = list(csv.DictReader(open("demo_test/labels_gt.csv", encoding="utf-8")))
        img_dir = "demo_test"
        vi = list(range(len(rows)))
    else:
        rows = list(csv.DictReader(open(ROWS, encoding="utf-8")))
        vs = set(l.strip() for l in open(VS) if l.strip())
        vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
        img_dir = "data/images/all"
    gh = np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi])
    gm = np.array([int(rows[i]["minute"]) for i in vi])
    grays = [cv2.imread(os.path.join(img_dir, rows[i]["image_id"]), cv2.IMREAD_GRAYSCALE) for i in vi]
    assert all(g is not None for g in grays), "存在读取失败的图片"
    return grays, gh, gm


def acc(P, gh, gm):
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60)
    mm = idx % 60
    ex = (hh == gh) & (mm == gm)
    d = np.abs((mm - gm + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - gh), 12 - np.abs(hh - gh))
    return ex.mean() * 100, int(ex.sum()), (d <= 5).mean() * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="", help="留空按 state_dict 自动识别")
    ap.add_argument("--views", default="304,320,336,352")
    ap.add_argument("--set", default="val", choices=["val", "demo"])
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    grays, gh, gm = load_set(args.set)
    sd = torch.load(args.ckpt, map_location="cpu")
    arch = args.arch or detect_arch(sd)
    m = resnet.build(arch)
    m.load_state_dict(sd)
    m.eval()
    print(f"ckpt {args.ckpt} arch {arch} set {args.set} n {len(grays)}", flush=True)

    out = {}
    for sz in [int(t) for t in args.views.split(",") if t.strip()]:
        arr = np.stack([letterbox(g, sz)[0] for g in grays])
        ps = []
        with torch.no_grad():
            for k in range(0, len(grays), args.batch):
                x = torch.from_numpy(arr[k:k + args.batch].astype(np.float32) / 255.0).unsqueeze(1)
                ps.append(F.softmax(m(x), dim=1).numpy())
        P = np.concatenate(ps)
        out[f"{args.tag}@{sz}"] = P
        e, c, n = acc(P, gh, gm)
        print(f"  {args.tag}@{sz}: exact {e:.2f}% ({c}/{len(grays)}) <=5min {n:.2f}%", flush=True)
    path = f"runs/probs_{'demo_' if args.set == 'demo' else ''}{args.tag}.npz"
    np.savez(path, **out)
    print("saved", path, list(out.keys()), flush=True)


if __name__ == "__main__":
    main()
