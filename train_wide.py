import argparse, csv, random, time
import numpy as np, torch, torch.nn.functional as F
import wide
from train_fcn import aug_img, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch", type=int, default=24)
ap.add_argument("--lr", type=float, default=1.5e-4)
ap.add_argument("--threads", type=int, default=5)
ap.add_argument("--shift", type=float, default=12.0)
ap.add_argument("--zoom", type=float, default=0.12)
ap.add_argument("--init", default="runs/fcn224d.pt")
ap.add_argument("--out", default="runs/wide.pt")
a = ap.parse_args()
torch.set_num_threads(a.threads)
rng = random.Random(11); np.random.seed(11); torch.manual_seed(11)
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
ti = [i for i, r in enumerate(rows) if r["image_id"] not in vs]
gt = np.array([[int(rows[i]["hour"]) % 12 or 12 for i in vi],
               [int(rows[i]["minute"]) for i in vi]])
arr = np.load("data/cache224/lo.npy", mmap_mode="r")
net = wide.load_wide_from(a.init)
print(f"train {len(ti)} val {len(vi)} width {net.backbone.out_ch}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * (len(ti)//a.batch)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps,
                                          pct_start=0.15, div_factor=10, final_div_factor=20)
best = -1.0; t0=time.time()
for ep in range(a.epochs):
    net.train(); perm = ti[:]; rng.shuffle(perm); tot=0.0; nb=0; te=time.time()
    for k in range(0, len(perm)-a.batch+1, a.batch):
        b = perm[k:k+a.batch]
        xs = np.stack([aug_img(np.array(arr[i]), rng, a.shift, a.zoom) for i in b])
        x = torch.from_numpy(xs.astype(np.float32)/255.0).unsqueeze(1)
        y = torch.tensor([(int(rows[i]["hour"])%12)*60+int(rows[i]["minute"]) for i in b])
        loss = F.cross_entropy(net(x), y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step(); sch.step(); tot+=loss.item(); nb+=1
    ex,nr,cnt = evaluate(net, arr, vi, gt, tta=False)
    print(f"ep {ep+1:02d}/{a.epochs} loss {tot/max(nb,1):.3f} | val raw {ex:.2f}% ({cnt}/540) "
          f"<=5min {nr:.2f}% | {time.time()-te:.0f}s total {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), a.out+".last")
    if ex>best:
        best=ex; torch.save(net.state_dict(), a.out)
        print(f"   * best raw {ex:.2f}% -> {a.out}", flush=True)
net.load_state_dict(torch.load(a.out, map_location="cpu"))
ex,nr,cnt = evaluate(net, arr, vi, gt, tta=True)
print(f"FINAL(best) TTA exact {ex:.2f}% ({cnt}/540) <=5min {nr:.2f}% -> {a.out}", flush=True)
