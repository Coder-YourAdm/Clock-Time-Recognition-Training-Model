"""
train.py —— 训练 ClockNet（端到端，只用时间标签）

设计成"可被反复重启"的单轮训练器：
  python train.py --epochs 1 --start-epoch 0 --total-epochs 22 --resume runs/clocknet.pt
每轮结束都会保存权重并追加一行指标到 runs/train_log.csv，
外部的 shell 循环负责续跑（低内存环境下避免一次跑太久被杀）。
"""
import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from dataset import ClockDataset, time_from_angles
from model import ClockNet, angles_from_vec


def split_indices(n, val_ratio=0.12, seed=0):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    k = int(n * val_ratio)
    return idx[k:], idx[:k]


def angular_loss(v_pred, v_gt):
    v_pred = v_pred / (v_pred.norm(dim=1, keepdim=True) + 1e-6)
    return (1.0 - (v_pred * v_gt).sum(1)) * 0.5


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n_exact = n_near = n = 0
    errs = []
    for x, x_hi, v_m, v_h, lens, hm, _ploc, _pw in loader:
        p_m, p_h, _, _, _ = model(x.to(device), x_hi.to(device), return_loc=True)
        a_m = angles_from_vec(p_m).cpu().numpy()
        a_h = angles_from_vec(p_h).cpu().numpy()
        gt_h, gt_m = hm[:, 0].numpy(), hm[:, 1].numpy()
        for i in range(len(a_m)):
            ph, pm = time_from_angles(a_m[i], a_h[i])
            th, tm = (12 if gt_h[i] == 0 else int(gt_h[i])), int(gt_m[i])
            d = abs((pm - tm + 30) % 60 - 30) + 60 * min(abs(ph - th), 12 - abs(ph - th))
            n += 1
            n_exact += (ph == th and pm == tm)
            n_near += (d <= 5)
            errs.append(d)
    return n_exact / max(1, n), n_near / max(1, n), float(np.median(errs)) if errs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--img", default="data/images/all")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--total-epochs", type=int, default=22)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default="runs/clocknet.pt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--freeze-loc", action="store_true", help="冻结定位头，只训读数头")
    ap.add_argument("--aux-w", type=float, default=1.0, help="弱监督定位损失权重")
    ap.add_argument("--aux-thr", type=float, default=0.28, help="采用伪标签的置信度阈值")
    ap.add_argument("--pseudo", default="data/pseudo.csv", help="弱监督定位伪标签 csv")
    ap.add_argument("--global-crop", type=float, default=0.0,
                    help=">0 时忽略定位头，固定裁成整图（L=该值），退化为全局读数")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = "cpu"

    ds = ClockDataset(args.data, args.img, train=True, pseudo_thr=args.aux_thr,
                      pseudo_path=args.pseudo)
    tr_idx, va_idx = split_indices(len(ds))
    if args.limit:
        tr_idx = tr_idx[: args.limit]
    tr = Subset(ds, tr_idx)
    if args.val_limit:
        va_idx = va_idx[: args.val_limit]
    va = Subset(ClockDataset(args.data, args.img, train=False, pseudo_thr=args.aux_thr,
                             pseudo_path=args.pseudo), va_idx)

    tl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True)
    vl = DataLoader(va, batch_size=32, shuffle=False, num_workers=args.workers)

    model = ClockNet().to(device)
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=device))
    if args.freeze_loc:
        for n_, p_ in model.named_parameters():
            if n_.startswith("loc."):
                p_.requires_grad = False
        print("[freeze] 定位头已冻结，仅训练读数头", flush=True)
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=args.lr, weight_decay=1e-4)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    log_path = "runs/train_log.csv"
    new_log = (not os.path.exists(log_path)) or os.path.getsize(log_path) == 0
    lf = open(log_path, "a", newline="", encoding="utf-8")
    logw = csv.writer(lf)
    if new_log:
        logw.writerow(["epoch", "loss", "ang", "val_exact", "val_near5", "med_err", "sec"])

    for ep in range(args.start_epoch, args.start_epoch + args.epochs):
        for g in opt.param_groups:      # 按总进度做余弦退火
            g["lr"] = args.lr * 0.5 * (1 + math.cos(math.pi * ep / args.total_epochs))
        model.train()
        t0 = time.time()
        sa = sl = sx = 0.0
        for x, x_hi, v_m, v_h, lens, hm, ploc, pw in tl:
            # 教师强制：有可信伪标签的样本 -> 用伪标签位置（+ 抖动）裁块；
            # 其余样本 -> 用定位头自己的预测（保留端到端信号）
            pwv0 = pw.view(-1)
            jx = (torch.rand_like(ploc[:, 0]) - 0.5) * 0.30 * ploc[:, 2]
            jy = (torch.rand_like(ploc[:, 1]) - 0.5) * 0.30 * ploc[:, 2]
            js = 1.0 + (torch.rand_like(ploc[:, 2]) - 0.5) * 0.5
            if args.global_crop > 0:
                mix = (torch.ones_like(pwv0, dtype=torch.bool), torch.zeros_like(ploc[:, 0]),
                       torch.zeros_like(ploc[:, 1]),
                       torch.full_like(ploc[:, 2], args.global_crop))
            else:
                sel = pwv0 > 0.5
                mix = (sel, ploc[:, 0] + jx, ploc[:, 1] + jy,
                       (ploc[:, 2] * js).clamp(0.04, 0.9))
            out_m, out_h, out_l, (cx, cy, L), _ = model(
                x, x_hi, return_loc=True, crop_mix=mix)
            la = angular_loss(out_m, v_m).mean() * 2.0 + angular_loss(out_h, v_h).mean() * 1.0
            ll = F.l1_loss(out_l, lens)
            # 弱监督定位损失（只在有可信伪标签的样本上回传）
            dloc = (cx - ploc[:, 0]).abs() + (cy - ploc[:, 1]).abs() + \
                   3.0 * (L - ploc[:, 2]).abs()
            lw = args.aux_w * 0.5 * (1 + math.cos(math.pi * ep / max(1, args.total_epochs)))
            pwv = pw.view(-1)                      # [B]，避免 [B]*[B,1] 广播成 B×B
            lloc = (dloc * pwv).sum() / pwv.sum().clamp(min=1.0)
            loss = la + 0.05 * ll + lw * lloc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sa += la.item(); sl += ll.item(); sx += lloc.item()
        ex, near, med = evaluate(model, vl, device)
        dt = time.time() - t0
        print(f"ep {ep+1:02d} lr {opt.param_groups[0]['lr']:.5f} ang {sa/len(tl):.3f} "
              f"loc {sx/max(1,len(tl)):.3f} | val exact {ex*100:.1f}% <=5min {near*100:.1f}% "
              f"med {med:.0f} | {dt:.0f}s",
              flush=True)
        torch.save(model.state_dict(), args.out)
        import json
        best_p, best_v = "runs/best.json", -1.0
        if os.path.exists(best_p):
            try:
                best_v = json.load(open(best_p))["exact"]
            except Exception:
                best_v = -1.0
        if ex > best_v:
            torch.save(model.state_dict(), "runs/best.pt")
            json.dump({"exact": ex, "epoch": ep + 1}, open(best_p, "w"))
            print(f"   * new best exact {ex*100:.1f}% -> runs/best.pt", flush=True)
        logw.writerow([ep + 1, round(sa / len(tl), 4), round(sl / len(tl), 4),
                     round(ex, 4), round(near, 4), med, round(dt)])
        lf.flush()


if __name__ == "__main__":
    main()
