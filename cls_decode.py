"""
cls_decode.py —— 720 类时间分类模型的批量解码（infer / evaluate 共用）

组成：
  * ClsNet（Backbone + 720 类头），输入 160×160 letterbox 灰度
  * TTA：原图 + 4 个平移（±8px）概率平均
  * 先验解码：log p(h,m|x) + lam * log p_train(h,m)   —— 用训练集标签先验做 MAP
"""
import csv, os
import numpy as np
import torch
import torch.nn.functional as F
from dataset import ClockDataset, letterbox, time_from_angles
from train_cls import ClsNet
from infer import list_images, load_pair


def make_prior(train_csv="data/labels_all.csv", exclude_val=True):
    rows = list(csv.DictReader(open(train_csv, encoding="utf-8")))
    idx = list(range(len(rows))); import random; random.Random(0).shuffle(idx)
    tr = idx[int(len(rows) * 0.12):] if exclude_val else idx
    cnt = np.zeros((12, 60)) + 0.5
    for i in tr:
        cnt[int(rows[i]["hour"]) % 12, int(rows[i]["minute"])] += 1
    return cnt / cnt.sum()


def class_to_time(idx):
    idx = np.asarray(idx)
    h = idx // 60
    h = np.where(h == 0, 12, h)
    return h, idx % 60


@torch.no_grad()
def predict_probs(model, xs, tta=True):
    """xs: [B,1,160,160] -> 概率 [B,720]"""
    ps = [F.softmax(model(xs), dim=1)]
    if tta:
        for sh in ((8, 0), (-8, 0), (0, 8), (0, -8)):
            ps.append(F.softmax(model(torch.roll(xs, shifts=sh, dims=(2, 3))), dim=1))
    return torch.stack(ps).mean(0)


def decode(probs, prior=None, lam=0.0):
    if not torch.is_tensor(probs):
        probs = torch.tensor(probs, dtype=torch.float32)
    logp = torch.log(probs + 1e-12)
    if prior is not None and lam > 0:
        logp = logp + lam * torch.log(torch.tensor(prior, dtype=torch.float32).view(1, -1) + 1e-12)
    idx = logp.argmax(1).numpy()
    return class_to_time(idx)


def load_cls(path="runs/cls2.pt"):
    m = ClsNet()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m
