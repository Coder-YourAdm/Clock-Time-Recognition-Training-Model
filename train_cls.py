"""
train_cls.py —— 720 类时间分类模型（hour×minute）用于弱读数信号的补充/集成

相比角度回归，分类头：
  - 直接学 720 个时间类的后验，天然吸收标签先验（先验解码不塌）
  - 交叉熵梯度更稳，训练更快
输出 logits[720]（类别 = (h%12)*60 + m）。

python train_cls.py --epochs 14 --lr 2e-3
"""
import argparse, csv, math, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataset import ClockDataset
from model import Backbone


class ClsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        c = self.backbone.out_ch
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c * 10 * 10, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 720),
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def split_idx(n):
    idx = list(range(n)); random.Random(0).shuffle(idx)
    k = int(n * 0.12)
    return idx[k:], idx[:k]


@torch.no_grad()
def evaluate(model, ds, ids):
    model.eval()
    ex = near = n = 0
    for k in range(0, len(ids), 32):
        xs = torch.stack([ds[i][0] for i in ids[k:k + 32]])
        hm = [ds.rows[i] for i in ids[k:k + 32]]
        logits = model(xs)
        p = logits.argmax(1).numpy()
        ph = p // 60; ph = np.where(ph == 0, 12, ph); pm = p % 60
        for j, r in enumerate(hm):
            th, tm = (int(r["hour"]) % 12) or 12, int(r["minute"])
            ph_j = int(ph[j])
            d = abs((pm[j] - tm + 30) % 60 - 30) + 60 * min(abs(ph_j - th), 12 - abs(ph_j - th))
            n += 1; ex += (ph_j == th and pm[j] == tm); near += (d <= 5)
    model.train()
    return ex / n * 100, near / n * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="runs/cls.pt")
    ap.add_argument("--init", default="", help="用回归模型的 backbone 权重初始化")
    ap.add_argument("--resume", default="", help="继续训练已有分类权重")
    ap.add_argument("--aug-shift", type=int, default=0, help="1=加 ±8px 随机平移增强")
    args = ap.parse_args()

    aug_shift = bool(args.aug_shift)
    torch.set_num_threads(args.threads)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    ds = ClockDataset("data/labels_all.csv", "data/images/all", train=True)
    tr, va = split_idx(len(ds))
    if len(va) > 540:
        va = va[:540]

    model = ClsNet()
    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location="cpu"))
        print("resume", args.resume, flush=True)
    if args.init and os.path.exists(args.init):
        sd = torch.load(args.init, map_location="cpu")
        sub = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        miss = model.backbone.load_state_dict(sub, strict=False)
        print("init backbone from", args.init, "missing", len(miss.missing_keys), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr) // args.batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps,
                                              pct_start=0.15, div_factor=10, final_div_factor=20)
    best = 0.0
    os.makedirs("runs", exist_ok=True)

    for ep in range(args.epochs):
        model.train()
        perm = tr[:]; random.Random(ep).shuffle(perm)
        t0 = time.time(); tot = 0.0; nb = 0
        for k in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[k:k + args.batch]
            xs = torch.stack([ds[i][0] for i in b])
            # 平移增强 ±8px（训练曾被为对齐弱监督定位标签而取消；分类分支不吃坐标，加回来）
            if aug_shift:
                xs = torch.stack([torch.roll(xs[j], shifts=(int(torch.randint(-8, 9, (1,))),
                                                             int(torch.randint(-8, 9, (1,)))),
                                             dims=(1, 2)) for j in range(len(xs))])
            y = torch.tensor([((int(ds.rows[i]["hour"]) % 12) * 60 + int(ds.rows[i]["minute"]))
                              for i in b], dtype=torch.long)
            logits = model(xs)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step(); sch.step()
            tot += loss.item(); nb += 1
        ex, nr = evaluate(model, ds, va)
        print(f"ep {ep+1:02d} loss {tot/max(1,nb):.3f} | val exact {ex:.2f}% <=5min {nr:.2f}% | {time.time()-t0:.0f}s", flush=True)
        if ex > best:
            best = ex
            torch.save(model.state_dict(), args.out)
            print(f"   * saved {args.out} ({ex:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
