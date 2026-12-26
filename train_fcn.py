"""
train_fcn.py —— 在 224 分辨率上微调 FCN 化的 720 类分类模型

数据：data/cache224/lo.npy（全部 7236 张，新增 s3/s4 分片）
验证：runs/val_ids_540.txt（冻结的 540 张，沿用最早 4500 张上的划分，始终不参与训练）
初始化：runs/cls3.pt（160 训练好的 ClsNet，权重等价转为 FCN 卷积头）
增强：光度 + 平移(±shift px) + 缩放(1±zoom)
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
import cls_fcn as cf  # noqa: E402

cv2.setNumThreads(2)


def aug_img(a, rng, shift=12, zoom=0.12, rot=0.0):
    """a: uint8 [S,S] -> 增强后的 uint8 [S,S]（保持方形、边缘 replicate）"""
    S = a.shape[0]
    # 光度（与 dataset.py 同分布）
    if rng.random() < 0.7:
        g = math.exp(rng.uniform(-0.28, 0.28))
        lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)]).astype(np.uint8)
        a = cv2.LUT(a, lut)
    if rng.random() < 0.7:
        c = rng.uniform(0.84, 1.18); b = rng.uniform(-22, 22) if rng.random() < 0.5 else 0.0
        a = np.clip(a.astype(np.float32) * c + b, 0, 255).astype(np.uint8)
    if rng.random() < 0.15:
        a = cv2.GaussianBlur(a, (3, 3), 0)
    # 几何：平移 + 缩放 + 旋转（旋转整张照片不改变钟表读数 -> 标签保持的增强）
    s = 1.0 + rng.uniform(-zoom, zoom) if zoom > 0 else 1.0
    dx = rng.uniform(-shift, shift); dy = rng.uniform(-shift, shift)
    th = math.radians(rng.uniform(-rot, rot)) if rot > 0 else 0.0
    if shift > 0 or zoom > 0 or rot > 0:
        c, sn = math.cos(th) * s, math.sin(th) * s
        c0 = S / 2.0
        M = np.array([[c, -sn, c0 - c * c0 + sn * c0 + dx],
                      [sn, c, c0 - sn * c0 - c * c0 + dy]], np.float32)
        a = cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    return a


@torch.no_grad()
def evaluate(model, arr, idx, gt, batch=24, tta=False):
    model.eval()
    out = []
    for k in range(0, len(idx), batch):
        ids = idx[k:k + batch]
        x = torch.from_numpy(np.stack([np.array(arr[i]) for i in ids]).astype(np.float32) / 255.0).unsqueeze(1)
        l0 = model(x)
        if tta:
            ps = [F.softmax(l0, 1)]
            for sh in ((10, 0), (-10, 0), (0, 10), (0, -10)):
                ps.append(F.softmax(model(torch.roll(x, shifts=sh, dims=(2, 3))), 1))
            out.append(torch.stack(ps).mean(0).numpy())
        else:
            out.append(l0.numpy())
    logits = np.concatenate(out)
    pred = logits.argmax(1)
    hh, mm = cf.class_to_time(pred)
    ex = (hh == gt[0]) & (mm == gt[1])
    d = np.abs((mm - gt[1] + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - gt[0]), 12 - np.abs(hh - gt[0]))
    return ex.mean() * 100.0, (d <= 5).mean() * 100.0, int(ex.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--cache", default="data/cache224")
    ap.add_argument("--val-ids", default="runs/val_ids_540.txt")
    ap.add_argument("--init", default="runs/cls3.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default="runs/fcn224.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--shift", type=float, default=12.0)
    ap.add_argument("--zoom", type=float, default=0.12)
    ap.add_argument("--rot", type=float, default=0.0, help="随机旋转 ±deg（标签保持）")
    ap.add_argument("--ls", type=float, default=0.05, help="label smoothing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="调试：只跑 N 步")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    rows = list(csv.DictReader(open(args.data, encoding="utf-8")))
    val_ids = set(l.strip() for l in open(args.val_ids) if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in val_ids]
    ti = [i for i, r in enumerate(rows) if r["image_id"] not in val_ids]
    gt = np.array([[int(rows[i]["hour"]) % 12 or 12 for i in vi],
                   [int(rows[i]["minute"]) for i in vi]])
    arr = np.load(f"{args.cache}/lo.npy", mmap_mode="r")
    assert len(arr) == len(rows), (len(arr), len(rows))
    print(f"train {len(ti)}  val {len(vi)}  size {arr.shape[1]}", flush=True)

    if args.resume and os.path.exists(args.resume):
        model = cf.ClsNetFCN()
        model.load_state_dict(torch.load(args.resume, map_location="cpu"))
        print("resume", args.resume, flush=True)
    else:
        model = cf.load_fcn_from_cls(args.init)
        print("init from", args.init, flush=True)

    if args.eval_only:
        e0, n0, k0 = evaluate(model, arr, vi, gt, tta=False)
        e1, n1, k1 = evaluate(model, arr, vi, gt, tta=True)
        print(f"eval raw {e0:.2f}% ({k0}/540) <=5min {n0:.2f}% | TTA {e1:.2f}% ({k1}/540) <=5min {n1:.2f}%", flush=True)
        return

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = (len(ti) // args.batch)
    total = args.epochs * steps_per_ep
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, total),
                                              pct_start=0.15, div_factor=10, final_div_factor=20)
    t_start = time.time()
    best = -1.0
    for ep in range(args.epochs):
        model.train()
        perm = ti[:]; rng.shuffle(perm)
        tot = 0.0; nb = 0; t0 = time.time()
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xs = np.stack([aug_img(np.array(arr[i]), rng, args.shift, args.zoom, args.rot) for i in b])
            x = torch.from_numpy(xs.astype(np.float32) / 255.0).unsqueeze(1)
            y = torch.tensor([(int(rows[i]["hour"]) % 12) * 60 + int(rows[i]["minute"]) for i in b],
                             dtype=torch.long)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step(); sch.step()
            tot += loss.item(); nb += 1
            if args.max_steps and nb >= args.max_steps:
                break
        ex, nr, cnt = evaluate(model, arr, vi, gt, tta=False)
        print(f"ep {ep+1:02d}/{args.epochs} loss {tot/max(1,nb):.3f} | val raw exact {ex:.2f}% ({cnt}/540) "
              f"<=5min {nr:.2f}% | {time.time()-t0:.0f}s (total {time.time()-t_start:.0f}s)", flush=True)
        torch.save(model.state_dict(), args.out + ".last")
        if ex > best:
            best = ex
            torch.save(model.state_dict(), args.out)
            print(f"   * best raw {ex:.2f}% -> {args.out}", flush=True)
        if args.max_steps:
            break
    # 结束时用 best 报 TTA
    model.load_state_dict(torch.load(args.out, map_location="cpu"))
    ex, nr, cnt = evaluate(model, arr, vi, gt, tta=True)
    print(f"FINAL(best) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
