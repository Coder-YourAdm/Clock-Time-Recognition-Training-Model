"""
train_resnet.py —— ImageNet 预训练 ResNet18 微调（720 类时间分类）

阶段：
  ① --freeze：冻结主干，只训 720 类分类头（快速对齐预训练特征）
  ② 全量微调：解冻全部，label smoothing 0，平移/缩放/光度增强
  ③ 高分辨率续训：--cache data/cache320 --init runs/resnet_best.pt
     （每轮评估 raw + EMA，保存 best raw / best EMA 两套权重）
验证集固定为 runs/val_ids_540.txt（与之前所有实验完全可比）。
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

import resnet
from train_fcn import aug_img, evaluate


def _ema_state(sd):
    return {k: v.detach().clone().float() if v.dtype.is_floating_point else v.detach().clone()
            for k, v in sd.items()}


def _ema_update(ema, sd, decay):
    with torch.no_grad():
        for k, v in sd.items():
            if v.dtype.is_floating_point:
                ema[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                ema[k].copy_(v.detach())


@torch.no_grad()
def evaluate_state(model, state, arr, idx, gt, batch=24, tta=False):
    backup = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    ex, near, cnt = evaluate(model, arr, idx, gt, batch=batch, tta=tta)
    model.load_state_dict(backup)
    return ex, near, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--ls", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--shift", type=float, default=12.0)
    ap.add_argument("--zoom", type=float, default=0.12)
    ap.add_argument("--rot", type=float, default=0.0, help="随机旋转 ±deg（整图旋转不改变读数）")
    ap.add_argument("--cache", default="data/cache224", help="预解码灰度缓存目录（lo.npy）")
    ap.add_argument("--ema", type=float, default=0.0, help="权重 EMA 衰减率（0=关闭，建议 0.999）")
    ap.add_argument("--freeze", action="store_true", help="冻结主干，只训分类头")
    ap.add_argument("--unfreeze", default="", help="部分解冻：逗号分隔的模块名前缀（如 layer3.,layer4.,fc.），其余冻结；优先于 --freeze")
    ap.add_argument("--init", default="", help="继续训练的权重（.pt）")
    ap.add_argument("--pretrained", default="runs/pretrained/resnet18.pth")
    ap.add_argument("--arch", default="resnet18", choices=list(resnet.ARCHS))
    ap.add_argument("--out", default="runs/resnet.pt")
    ap.add_argument("--seed", type=int, default=0)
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
    print(f"train {len(ti)} val {len(vi)} size {arr.shape[1]} cache {args.cache}", flush=True)

    if args.init and os.path.exists(args.init):
        model = resnet.build(args.arch)
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
        print("resume", args.init, "arch", args.arch, flush=True)
    else:
        model = resnet.load_pretrained(args.pretrained, arch=args.arch)
        print("init from ImageNet pretrained", args.pretrained, "arch", args.arch, flush=True)
    if args.unfreeze:
        prefixes = tuple(x.strip() for x in args.unfreeze.split(",") if x.strip())
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(prefixes)
        print(f"[unfreeze] 仅训练前缀 {prefixes} 的参数", flush=True)
    elif args.freeze:
        head = "classifier." if args.arch == "convnext_tiny" else "fc."
        for n, p in model.named_parameters():
            if not n.startswith(head):
                p.requires_grad = False
        print(f"[freeze] 主干冻结，仅训 {head}*", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * (len(ti) // args.batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(1, steps),
                                              pct_start=0.15, div_factor=10, final_div_factor=20)
    ema = _ema_state(model.state_dict()) if args.ema > 0 else None
    best = -1.0
    best_ema = -1.0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = ti[:]; rng.shuffle(perm)
        tot = 0.0; nb = 0; te = time.time()
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xs = np.stack([aug_img(np.array(arr[i]), rng, args.shift, args.zoom, args.rot) for i in b])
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
            exe, nre, cnte = evaluate_state(model, ema, arr, vi, gt, tta=False)
            msg += f" | EMA {exe:.2f}% ({cnte}/540) <=5min {nre:.2f}%"
            if exe > best_ema:
                best_ema = exe
                torch.save(ema, args.out + ".ema")
                msg += f" * best EMA -> {args.out}.ema"
        print(msg, flush=True)
    model.load_state_dict(torch.load(args.out, map_location="cpu"))
    ex, nr, cnt = evaluate(model, arr, vi, gt, tta=True)
    print(f"FINAL(best raw) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {args.out}", flush=True)
    if ema is not None and os.path.exists(args.out + ".ema"):
        model.load_state_dict(torch.load(args.out + ".ema", map_location="cpu"))
        ex, nr, cnt = evaluate(model, arr, vi, gt, tta=True)
        print(f"FINAL(best EMA) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {args.out}.ema", flush=True)


if __name__ == "__main__":
    main()
