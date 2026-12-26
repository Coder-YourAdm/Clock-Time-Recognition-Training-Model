"""build_cache.py —— 按指定边长构建 letterbox 灰度缓存（uint8 memmap）

    python tools/build_cache.py --size 224 --out data/cache224
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import letterbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/labels_all.csv")
    ap.add_argument("--img", default="data/images/all")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cv2.setNumThreads(6)
    rows = list(csv.DictReader(open(args.data, encoding="utf-8")))
    N = len(rows)
    os.makedirs(args.out, exist_ok=True)
    arr = np.lib.format.open_memmap(f"{args.out}/lo.npy", mode="w+",
                                    dtype=np.uint8, shape=(N, args.size, args.size))
    bad = 0
    for i, r in enumerate(rows):
        g = cv2.imread(f"{args.img}/{r['image_id']}", cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((64, 64), 128, np.uint8)
            bad += 1
        arr[i] = letterbox(g, args.size)[0]
        if i % 1000 == 0:
            arr.flush()
            print(f"{i}/{N}", flush=True)
    arr.flush()
    print(f"done {N} images ({bad} bad) -> {args.out} {args.size}x{args.size}")


if __name__ == "__main__":
    main()
