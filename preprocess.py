"""
preprocess.py —— 一次性把图片解码/letterbox 成定长数组缓存（uint8 memmap）

    python preprocess.py --data data/labels_all.csv --img data/images/all \
                         --out data/cache

生成 cache/lo.npy (N,160,160) 与 cache/hi.npy (N,256,256)。
训练时直接读缓存，避免每轮重复解码 JPEG（在 CPU/低内存环境里这是主要瓶颈）。
"""
import argparse
import csv
import os
import numpy as np
import cv2
from dataset import letterbox, IMG_SIZE, HI_SIZE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--img", default="data/images/all")
    ap.add_argument("--out", default="data/cache")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.data, encoding="utf-8")))
    N = len(rows)
    os.makedirs(args.out, exist_ok=True)
    lo = np.lib.format.open_memmap(f"{args.out}/lo.npy", mode="w+",
                                   dtype=np.uint8, shape=(N, IMG_SIZE, IMG_SIZE))
    hi = np.lib.format.open_memmap(f"{args.out}/hi.npy", mode="w+",
                                   dtype=np.uint8, shape=(N, HI_SIZE, HI_SIZE))
    bad = 0
    for i, r in enumerate(rows):
        p = f"{args.img}/{r['image_id']}"
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((64, 64), 128, np.uint8)
            bad += 1
        a, _, _, _ = letterbox(g, IMG_SIZE)
        b, _, _, _ = letterbox(g, HI_SIZE)
        lo[i] = a
        hi[i] = b
        if i % 500 == 0:
            lo.flush(); hi.flush()
            print(f"{i}/{N}", flush=True)
    lo.flush(); hi.flush()
    print(f"done {N} images ({bad} unreadable) -> {args.out}")


if __name__ == "__main__":
    main()
