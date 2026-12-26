"""dataset.py —— 钟表数据集与预处理（等比 letterbox，保持指针角度不被拉伸）"""
import csv
import math
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_SIZE = 160          # 定位输入（全图，低分辨率）
HI_SIZE = 384           # 读数裁剪源图（全图，较高分辨率）
MEAN_PIX = 0.45


def letterbox(gray, size=IMG_SIZE):
    """等比缩放并居中填充到 size×size，返回 (img, s, dx, dy)。"""
    h, w = gray.shape[:2]
    s = size / float(max(h, w))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size), int(MEAN_PIX * 255), np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    out[dy:dy + nh, dx:dx + nw] = r
    return out, s, dx, dy


def _shift(a, dy, dx):
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    return cv2.warpAffine(a, M, (a.shape[1], a.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def photometric(a, p):
    """按同一组随机参数做光度增强（lo/hi 需保持一致）。"""
    if p["gamma"] != 1.0:
        lut = np.array([((i / 255.0) ** p["gamma"]) * 255 for i in range(256)]).astype(np.uint8)
        a = cv2.LUT(a, lut)
    if p["c"] != 1.0 or p["b"] != 0.0:
        a = np.clip(a.astype(np.float32) * p["c"] + p["b"], 0, 255).astype(np.uint8)
    if p["blur"]:
        a = cv2.GaussianBlur(a, (p["blur"], p["blur"]), 0)
    if p["noise"]:
        a = np.clip(a.astype(np.float32) + np.random.randn(*a.shape) * p["noise"],
                    0, 255).astype(np.uint8)
    return a


class ClockDataset(Dataset):
    """
    优先从预解码缓存读取（data/cache/{lo,hi}.npy），否则现场解码。
    """

    def __init__(self, csv_path, img_dir, train=True, cache_dir="data/cache",
                 pseudo_path="data/pseudo.csv", pseudo_thr=0.28):
        self.rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
        self.img_dir = img_dir
        self.train = train
        # 弱监督定位伪标签（由 make_pseudo.py 生成）
        self.pseudo = {}
        self.pseudo_thr = pseudo_thr
        if pseudo_path and os.path.exists(pseudo_path):
            for r in csv.DictReader(open(pseudo_path, encoding="utf-8")):
                self.pseudo[r["image_id"]] = (float(r["pcx"]), float(r["pcy"]),
                                              float(r["pL"]), float(r["pscore"]))
        self.lo = self.hi = None
        if cache_dir and os.path.exists(f"{cache_dir}/lo.npy"):
            self.lo = np.load(f"{cache_dir}/lo.npy", mmap_mode="r")
            self.hi = np.load(f"{cache_dir}/hi.npy", mmap_mode="r")
            if len(self.lo) != len(self.rows):
                print(f"[warn] cache 行数 {len(self.lo)} 与标签 {len(self.rows)} 不一致，改用在线解码")
                self.lo = self.hi = None

    def __len__(self):
        return len(self.rows)

    def _load(self, i):
        if self.lo is not None:
            return np.array(self.lo[i]), np.array(self.hi[i])
        img = cv2.imread(f"{self.img_dir}/{self.rows[i]['image_id']}", cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((IMG_SIZE, IMG_SIZE), 128, np.uint8)
        return letterbox(img, IMG_SIZE)[0], letterbox(img, HI_SIZE)[0]

    def __getitem__(self, i):
        r = self.rows[i]
        h, m = int(r["hour"]), int(r["minute"])
        lo, hi = self._load(i)

        if self.train:
            p = dict(
                gamma=math.exp(random.uniform(-0.30, 0.30)) if random.random() < 0.7 else 1.0,
                c=random.uniform(0.82, 1.2) if random.random() < 0.7 else 1.0,
                b=random.uniform(-25, 25) if random.random() < 0.5 else 0.0,
                blur=random.choice([3, 5]) if random.random() < 0.25 else 0,
                noise=random.uniform(2, 3) if random.random() < 0.25 else 0.0,
            )
            lo = photometric(lo, p)
            hi = photometric(hi, p)
            # 注：不做平移抖动，否则弱监督定位伪标签会与图像错位

        x = torch.from_numpy(lo.astype(np.float32) / 255.0).unsqueeze(0)
        x_hi = torch.from_numpy(hi.astype(np.float32) / 255.0).unsqueeze(0)

        a_m = (m % 60) * 6.0
        a_h = ((h % 12) * 30.0 + m * 0.5) % 360.0
        rm, rh = math.radians(a_m), math.radians(a_h)
        v_m = torch.tensor([math.sin(rm), math.cos(rm)], dtype=torch.float32)
        v_h = torch.tensor([math.sin(rh), math.cos(rh)], dtype=torch.float32)
        lens = torch.tensor([1.0, 0.62], dtype=torch.float32)
        hm = torch.tensor([h % 12, m], dtype=torch.long)

        ps = self.pseudo.get(r["image_id"])
        if ps is not None and ps[3] >= self.pseudo_thr:
            ploc = torch.tensor([ps[0], ps[1], ps[2]], dtype=torch.float32)
        else:
            ploc = torch.zeros(3, dtype=torch.float32)
        pw = torch.tensor([1.0 if (ps is not None and ps[3] >= self.pseudo_thr) else 0.0],
                          dtype=torch.float32)
        return x, x_hi, v_m, v_h, lens, hm, ploc, pw


def time_from_angles(a_m, a_h):
    """a_m/a_h 为度。返回 12 小时制 (hour, minute)。"""
    minute = int(round((a_m % 360.0) / 6.0)) % 60
    hour = int(round(((a_h % 360.0) - minute * 0.5) / 30.0)) % 12
    return (12 if hour == 0 else hour), minute
