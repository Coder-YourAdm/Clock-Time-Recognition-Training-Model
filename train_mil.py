"""
train_mil.py —— ResNet18MIL（空间 logits 图 + MIL 池化）微调，固定 540 验证集

示例：
  PYTHONPATH=. python train_mil.py --cache data/cache320 --init runs/resnet_best.pt \
      --pool lse --tau 1.0 --epochs 5 --lr 8e-5 --batch 16 --threads 10 --out runs/mil.pt
可用 --pool avg 做等价性校验 / 基线；--pool topk --topk 2 / --pool lse --tau 1.0 为 MIL 变体。
"""
import argparse
import copy
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from resnet_mil import ResNet18MIL
from train_fcn import aug_img, evaluate


def _ema_state(sd):
    return {k: v.detach().clone().float() if v.dtype.is_floating_point else v.detach().clone()
            for k, v in sd.items()}


@torch.no_grad()
def _ema_update(ema, sd, decay):
    for k, v in sd.items():
        if v.dtype.is_floating_point:
            ema[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
        else:
            ema[k].copy_(v.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache224")
    ap.add_argument("--init", default="runs/resnet_best.pt")
    ap.add_argument("--pool", default="lse", choices=["avg", "topk", "lse"])
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--shift", type=float, default=17.0)
    ap.add_argument("--zoom", type=float, default=0.12)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/mil.pt")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
    vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    ti = [i for i, r in enumerate(rows) if r["image_id"] not in vs]
    gt = np.array([[int(rows[i]["hour"]) % 12 or 12 for i in vi],
                   [int(rows[i]["minute"]) for i in vi]])
    arr = np.load(f"{args.cache}/lo.npy", mmap_mode="r")
    print(f"train {len(ti)} val {len(vi)} size {arr.shape[1]} pool={args.pool} "
          f"tau={args.tau} topk={args.topk}", flush=True)

    model = ResNet18MIL(pool=args.pool, tau=args.tau, topk=args.topk)
    if args.init and os.path.exists(args.init):
        model.load_from_resnet(args.init)
        print("init from", args.init, flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(ti) // args.batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps),
                                              pct_start=0.15, div_factor=10, final_div_factor=20)
    ema = _ema_state(model.state_dict()) if args.ema > 0 else None
    best = -1.0; best_ema = -1.0; t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = ti[:]; rng.shuffle(perm)
        tot = 0.0; nb = 0; te = time.time()
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xs = np.stack([aug_img(np.array(arr[i]), rng, args.shift, args.zoom) for i in b])
            x = torch.from_numpy(xs.astype(np.float32) / 255.0).unsqueeze(1)
            y = torch.tensor([(int(rows[i]["hour"]) % 12) * 60 + int(rows[i]["minute"]) for i in b],
                             dtype=torch.long)
            loss = F.cross_entropy(model(x), y, label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step(); sch.step()
            if ema is not None:
                _ema_update(ema, model.state_dict(), args.ema)
            tot += loss.item(); nb += 1
        ex, nr, cnt = evaluate(model, arr, vi, gt, tta=False)
        msg = (f"ep {ep+1:02d}/{args.epochs} loss {tot/max(nb,1):.3f} | val raw {ex:.2f}% ({cnt}/540) "
               f"<=5min {nr:.2f}% | {time.time()-te:.0f}s total {time.time()-t0:.0f}s")
        torch.save(model.state_dict(), args.out + ".last")
        if ex > best:
            best = ex; torch.save(model.state_dict(), args.out)
            msg += f"  * best raw -> {args.out}"
        if ema is not None:
            backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema)
            exe, nre, cnte = evaluate(model, arr, vi, gt, tta=False)
            model.load_state_dict(backup)
            msg += f" | EMA {exe:.2f}% ({cnte}/540) <=5min {nre:.2f}%"
            if exe > best_ema:
                best_ema = exe
                torch.save(ema, args.out + ".ema")
        print(msg, flush=True)
    model.load_state_dict(torch.load(args.out, map_location="cpu"))
    ex, nr, cnt = evaluate(model, arr, vi, gt, tta=True)
    print(f"FINAL(best raw) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
