"""train_aux.py —— 720 类主头 + 12类小时/60类分钟辅助头（多任务正则），推理只用主头。

权重格式与 ClsNetFCN 完全相同（每轮只保存主网络 state_dict），infer.py 可直接加载。
"""
import argparse, csv, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cls_fcn as cf
from train_fcn import aug_img, evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--aux-w", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--shift", type=float, default=12.0)
    ap.add_argument("--zoom", type=float, default=0.12)
    ap.add_argument("--out", default="runs/aux.pt")
    ap.add_argument("--init", default="runs/fcn224d.pt")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = random.Random(7); np.random.seed(7); torch.manual_seed(7)
    rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
    vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    ti = [i for i, r in enumerate(rows) if r["image_id"] not in vs]
    gt = np.array([[int(rows[i]["hour"]) % 12 or 12 for i in vi],
                   [int(rows[i]["minute"]) for i in vi]])
    arr = np.load("data/cache224/lo.npy", mmap_mode="r")
    print(f"train {len(ti)} val {len(vi)}", flush=True)

    net = cf.ClsNetFCN()
    net.load_state_dict(torch.load(args.init, map_location="cpu"))
    net.train()
    # 辅助头：按主头 720 维权重的 hour/minute 边缘平均初始化
    ah = nn.Conv2d(512, 12, 1); am = nn.Conv2d(512, 60, 1)
    with torch.no_grad():
        W = net.conv2.weight.data; B = net.conv2.bias.data
        ah.weight.copy_(W.view(12, 60, 512, 1, 1).mean(1))
        ah.bias.copy_(B.view(12, 60).mean(1))
        am.weight.copy_(W.view(12, 60, 512, 1, 1).mean(0))
        am.bias.copy_(B.view(12, 60).mean(0))

    opt = torch.optim.AdamW(list(net.parameters()) + list(ah.parameters()) + list(am.parameters()),
                            lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(ti) // args.batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                              pct_start=0.15, div_factor=10, final_div_factor=20)
    best = -1.0
    t0 = time.time()
    for ep in range(args.epochs):
        net.train(); ah.train(); am.train()
        perm = ti[:]; rng.shuffle(perm)
        tot = 0.0; nb = 0; te = time.time()
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xs = np.stack([aug_img(np.array(arr[i]), rng, args.shift, args.zoom) for i in b])
            x = torch.from_numpy(xs.astype(np.float32) / 255.0).unsqueeze(1)
            cls = torch.tensor([(int(rows[i]["hour"]) % 12) * 60 + int(rows[i]["minute"]) for i in b])
            yh = cls // 60; ym = cls % 60
            f = net.backbone(x)
            h = F.relu(net.bn(net.conv1(f)), inplace=True)
            h = net.drop(h)
            logits = net.conv2(h).mean((2, 3))
            lh = ah(h).mean((2, 3)); lm = am(h).mean((2, 3))
            loss = F.cross_entropy(logits, cls) + args.aux_w * (
                F.cross_entropy(lh, yh) + F.cross_entropy(lm, ym))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step(); sch.step()
            tot += loss.item(); nb += 1
        ex, nr, cnt = evaluate(net, arr, vi, gt, tta=False)
        print(f"ep {ep+1:02d}/{args.epochs} loss {tot/max(nb,1):.3f} | val raw {ex:.2f}% ({cnt}/540) "
              f"<=5min {nr:.2f}% | {time.time()-te:.0f}s total {time.time()-t0:.0f}s", flush=True)
        torch.save(net.state_dict(), args.out + ".last")
        if ex > best:
            best = ex; torch.save(net.state_dict(), args.out)
            print(f"   * best raw {ex:.2f}% -> {args.out}", flush=True)
    net.load_state_dict(torch.load(args.out, map_location="cpu"))
    ex, nr, cnt = evaluate(net, arr, vi, gt, tta=True)
    print(f"FINAL(best) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
