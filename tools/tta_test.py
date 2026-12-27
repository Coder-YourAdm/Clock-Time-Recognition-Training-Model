"""tta_test.py —— 测试平移 TTA（多偏移概率平均）对单模型/融合的影响。"""
import argparse, csv, os, sys, time
import cv2, numpy as np, torch, torch.nn.functional as F
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from dataset import letterbox
import resnet
from tools.eval_checkpoint import detect_arch

def load_meta():
    rows = list(csv.DictReader(open(os.path.join(BASE, "data/labels_all.csv"), encoding="utf-8")))
    vs = set(l.strip() for l in open(os.path.join(BASE, "runs/val_ids_540.txt")) if l.strip())
    vi = [i for i, r in enumerate(rows) if r["image_id"] in vs]
    gv = (np.array([int(rows[i]["hour"]) % 12 or 12 for i in vi]), np.array([int(rows[i]["minute"]) for i in vi]))
    drows = list(csv.DictReader(open(os.path.join(BASE, "demo_test/labels_gt.csv"), encoding="utf-8")))
    gd = (np.array([int(r["hour"]) % 12 or 12 for r in drows]), np.array([int(r["minute"]) for r in drows]))
    iv = [cv2.imread(os.path.join(BASE, "data/images/all/" + rows[i]["image_id"]), cv2.IMREAD_GRAYSCALE) for i in vi]
    idm = [cv2.imread(os.path.join(BASE, "demo_test/" + r["image_id"]), cv2.IMREAD_GRAYSCALE) for r in drows]
    return gv, gd, iv, idm

def shifted(img, dx, dy):
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

@torch.no_grad()
def probs_for(model, x, batch=24):
    ps = []
    for k in range(0, len(x), batch):
        ps.append(F.softmax(model(x[k:k + batch]), dim=1))
    return torch.cat(ps)

def cnt(P, g):
    if isinstance(P, torch.Tensor):
        P = P.numpy()
    idx = P.argmax(1)
    hh = np.where(idx // 60 == 0, 12, idx // 60); mm = idx % 60
    return int(((hh == g[0]) & (mm == g[1])).sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--size", type=int, default=368)
    ap.add_argument("--shifts", default="0:0,-8:0,8:0,0:-8,0:8")
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    gv, gd, iv, idm = load_meta()
    sd = torch.load(args.ckpt, map_location="cpu")
    m = resnet.build(detect_arch(sd)); m.load_state_dict(sd); m.eval()
    shifts = [tuple(int(v) for v in s.split(":")) for s in args.shifts.split(",")]
    for tag, imgs, g in (("val", iv, gv), ("demo", idm, gd)):
        P = None; t = time.time()
        per = []
        for dx, dy in shifts:
            x = torch.from_numpy(np.stack([letterbox(shifted(im, dx, dy), args.size)[0] for im in imgs]).astype(np.float32) / 255.0).unsqueeze(1)
            q = probs_for(m, x)
            per.append(f"({dx},{dy}) {cnt(q, g)}")
            P = q if P is None else P + q
        P = P / len(shifts)
        print(f"{os.path.basename(args.ckpt)}@{args.size} {tag}: TTA {cnt(P, g)}/{len(imgs)} ({cnt(P,g)/len(imgs)*100:.2f}%) | per-shift {' '.join(per)} [{time.time()-t:.0f}s]", flush=True)

if __name__ == "__main__":
    main()
