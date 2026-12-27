"""search_ensemble.py —— 在多模型多视图概率上搜索融合权重（验证集 540 + 独立演示集 200 联合）。

用法示例：
  python tools/search_ensemble.py --members "R34_384a@336,R34d@336,R34c@336,A@320,B@240" --n 4000
  python tools/search_ensemble.py --members "R34_384b@336,R34_352a@352,..." --baseline "R34_384a@336=.20,R34d@336=.55,R34c@336=.05,A@320=.15,B@240=.05"
"""
import argparse
import csv
import glob
import os

import numpy as np

VAL_IDS = "runs/val_ids_540.txt"
ROWS = "data/labels_all.csv"
DEMO = "demo_test/labels_gt.csv"


def load_labels():
    rows = list(csv.DictReader(open(ROWS, encoding="utf-8")))
    vs = set(l.strip() for l in open(VAL_IDS) if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    gv = (np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi]),
          np.array([int(rows[i]["minute"]) for i in vi]))
    drows = list(csv.DictReader(open(DEMO, encoding="utf-8")))
    gd = (np.array([int(r["hour"]) % 12 or 12 for r in drows]),
          np.array([int(r["minute"]) for r in drows]))
    return gv, gd


def load_pools():
    V, D = {}, {}
    for f in sorted(glob.glob("runs/probs_*.npz")):
        b = os.path.basename(f)
        d = np.load(f)
        if b.startswith("probs_demo_"):
            for k in d.files:
                D[k] = d[k]
        else:
            for k in d.files:
                V[k] = d[k]
    return V, D


def correct(P, g):
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60)
    mm = idx % 60
    return (hh == g[0]) & (mm == g[1])


def parse_spec(s):
    """'K1=w1,K2=w2' -> {'K1': w1, ...}"""
    out = {}
    if not s:
        return out
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        k, w = item.split("=")
        out[k.strip()] = float(w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True, help="逗号分隔的 member key（如 R34_384b@336）")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--baseline", default="R34_384a@336=.20,R34d@336=.55,R34c@336=.05,A@320=.15,B@240=.05")
    ap.add_argument("--fixed", default="", help="锁定权重成员：'K=w,...'（剩余权重在其余成员上搜索）")
    args = ap.parse_args()
    gv, gd = load_labels()
    V, D = load_pools()
    members = [m.strip() for m in args.members.split(",") if m.strip()]
    for m in members:
        miss = [n for n, pool in (("val", V), ("demo", D)) if m not in pool]
        if miss:
            raise SystemExit(f"{m} 缺少 {miss} 概率；已有 val={sorted(V)} demo={sorted(D)}")

    def counts(spec, pool, g):
        tw = sum(spec.values())
        P = sum((w / tw) * pool[k] for k, w in spec.items())
        idx = P.argmax(1)
        hh = np.where(idx // 60 == 0, 12, idx // 60)
        mm = idx % 60
        return int(((hh == g[0]) & (mm == g[1])).sum())

    base = parse_spec(args.baseline)
    if all(k in V and k in D for k in base):
        bv, bd = counts(base, V, gv), counts(base, D, gd)
        print(f"baseline: val {bv}/540 ({bv/5.4:.2f}%)  demo {bd}/200 ({bd/2:.2f}%)", flush=True)
    else:
        bv = bd = None
        print("baseline keys missing, skip baseline compare", flush=True)

    fixed = parse_spec(args.fixed)
    free = [m for m in members if m not in fixed]
    print(f"fixed={fixed}  free={free}", flush=True)

    Vm = np.stack([V[m].astype(np.float32) for m in members])
    Dm = np.stack([D[m].astype(np.float32) for m in members])
    rng = np.random.default_rng(args.seed)
    n = args.n
    if not free:
        W = np.array([[fixed.get(m, 0.0) for m in members]], np.float64)
        n = 1
    else:
        # Dirichlet over free members
        alpha = rng.uniform(0.4, 1.2, size=len(free))
        Wf = rng.dirichlet(alpha, size=n)
        W = np.zeros((n, len(members)), np.float64)
        for i, m in enumerate(members):
            if m in fixed:
                W[:, i] = fixed[m]
            else:
                W[:, i] = Wf[:, free.index(m)]
    best = []
    for i in range(n):
        w = W[i].astype(np.float32)
        w[w < 1e-4] = 0
        s = w.sum()
        if s <= 0:
            continue
        w /= s
        ww = w[:, None, None]
        Pv = (Vm * ww).sum(0)
        Pd = (Dm * ww).sum(0)
        cv = counts_p = None
        idx = Pv.argmax(1)
        hv = np.where(idx // 60 == 0, 12, idx // 60); mv = idx % 60
        cv = int(((hv == gv[0]) & (mv == gv[1])).sum())
        idx = Pd.argmax(1)
        hd = np.where(idx // 60 == 0, 12, idx // 60); md = idx % 60
        cd = int(((hd == gd[0]) & (md == gd[1])).sum())
        pooled = (cv + cd) / 740.0
        best.append((pooled, cv, cd, w.copy()))
    best.sort(key=lambda t: -t[0])
    print("top pooled (val+demo/740):")
    for pooled, cv, cd, w in best[:20]:
        tag = f" [dval {cv-bv:+d} ddemo {cd-bd:+d}]" if bv is not None else ""
        print(f"  pooled {pooled*100:.2f}%  val {cv}/540  demo {cd}/200{tag}  " +
              " ".join(f"{m}:{x:.3f}" for m, x in zip(members, w) if x > 0), flush=True)
    # 输出单一并列最优的平均权重（前 20 平均，更稳）
    avg = np.mean([x[3] for x in best[:20]], axis=0)
    print("avg of top20 weights: " + ", ".join(f"{m}={x:.3f}" for m, x in zip(members, avg) if x > 0.001), flush=True)
    # 用 avg 权重复核
    spec = {m: float(x) for m, x in zip(members, avg) if x > 0.001}
    print(f"avg weights: val {counts(spec, V, gv)}/540  demo {counts(spec, D, gd)}/200", flush=True)


if __name__ == "__main__":
    main()
