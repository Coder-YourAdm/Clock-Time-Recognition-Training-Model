"""eval_ensemble.py —— 在验证集(540)与演示集(200)上比较单视图 / 多视图 / 多模型加权融合。

数据来源：tools/eval_checkpoint.py 生成的 runs/probs_*.npz（val）与 runs/probs_demo_*.npz（demo）。
  * 旧模型 A(resnet_best.pt) / B(resnet384d.pt) 的 val 概率在 runs/probs_scales.npz（键 A@320, B@240 ...）
  * R34c（r34_320c.pt）的 val 概率在 runs/probs_r34_320c.npz
  * 新模型各自在 runs/probs_<tag>.npz / runs/probs_demo_<tag>.npz
用法：python tools/eval_ensemble.py
"""
import csv
import glob
import os

import numpy as np

# ---------------------------------------------------------------- 标签与数据池
rows = list(csv.DictReader(open("data/labels_all.csv", encoding="utf-8")))
vs = set(l.strip() for l in open("runs/val_ids_540.txt") if l.strip())
vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
GV = (np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi]),
      np.array([int(rows[i]["minute"]) for i in vi]))
drows = list(csv.DictReader(open("demo_test/labels_gt.csv", encoding="utf-8")))
GD = (np.array([int(r["hour"]) % 12 or 12 for r in drows]),
      np.array([int(r["minute"]) for r in drows]))

POOL = {"val": {}, "demo": {}}


def _add(set_name, d):
    for k in d.files:
        POOL[set_name][k] = d[k]


for f in sorted(glob.glob("runs/probs_*.npz")):
    if os.path.basename(f).startswith("probs_demo_"):
        continue
    _add("val", np.load(f))
for f in glob.glob("runs/probs_demo_*.npz"):
    d = np.load(f)
    for k in d.files:
        POOL["demo"][k] = d[k]
    # 兼容旧文件名 probs_demo_A.npz 键 A@320 等


def acc(P, g):
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60)
    mm = idx % 60
    ex = (hh == g[0]) & (mm == g[1])
    d = np.abs((mm - g[1] + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - g[0]), 12 - np.abs(hh - g[0]))
    return ex.mean() * 100, int(ex.sum()), (d <= 5).mean() * 100


def correct(P, g):
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60)
    mm = idx % 60
    return (hh == g[0]) & (mm == g[1])


def boot(P1, P0, g, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = correct(P1, g).astype(np.float64) - correct(P0, g).astype(np.float64)
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1) * len(d)
    return m.mean(), (m <= 0).mean()


def blend(spec, set_name):
    """spec: {key: weight} -> 加权概率和"""
    pool = POOL[set_name]
    tot = sum(spec.values())
    P = None
    for k, w in spec.items():
        if k not in pool:
            raise KeyError(f"{set_name} 缺少概率 {k}；现有: {sorted(pool.keys())}")
        q = pool[k] * (w / tot)
        P = q if P is None else P + q
    return P


def show(name, spec, base_spec=None):
    if any(k not in POOL["val"] for k in spec):
        print(f"[skip] {name}: val 缺少 {[k for k in spec if k not in POOL['val']]}")
        return
    Pv = blend(spec, "val")
    av = acc(Pv, GV)
    msg = f"{name:52s} VAL {av[0]:5.2f}% ({av[1]}/540) <=5m {av[2]:5.2f}%"
    if all(k in POOL["demo"] for k in spec):
        Pd = blend(spec, "demo")
        ad = acc(Pd, GD)
        msg += f" | DEMO {ad[0]:5.2f}% ({ad[1]}/200) <=5m {ad[2]:5.2f}%"
        if base_spec is not None and all(k in POOL["val"] for k in base_spec):
            Pv0 = blend(base_spec, "val")
            Pd0 = blend(base_spec, "demo")
            mv, pv = boot(Pv, Pv0, GV)
            md, pd = boot(Pd, Pd0, GD)
            msg += f" | Δval {mv:+.1f} p={pv:.2f}  Δdemo {md:+.1f} p={pd:.2f}"
    else:
        msg += f" | DEMO 缺键 {[k for k in spec if k not in POOL['demo']]}"
    print(msg, flush=True)


if __name__ == "__main__":
    print("== val keys:", sorted(POOL["val"].keys()))
    print("== demo keys:", sorted(POOL["demo"].keys()))
    BASE = {"A@320": 0.20, "B@240": 0.05, "R34c@336": 0.75}
    print("\n-- baseline (previous default 27.41%) --")
    show("baseline A.20+B.05+R34c.75@336", BASE)
