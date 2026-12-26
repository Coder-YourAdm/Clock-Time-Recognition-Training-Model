"""
cls_fcn.py —— 将 720 类分类模型「FCN 化」，使其可在任意输入分辨率上推理/微调

原理：
  原 ClsNet 的头部是 Flatten(128×10×10) -> Linear(512) -> Linear(720)，
  等价于在 10×10 特征图上做 10×10 卷积（输出 1×1）再 1×1 卷积。
  把两个 Linear 权重 reshape 成卷积核后，同一套权重可以直接作用于更大的特征图
  （224 输入 -> 14×14 特征 -> 5×5 窗口位置，相当于内置 25 个滑窗视角）；
  160 输入下与原模型逐位等价（用于做一致性校验）。
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import Backbone


class ClsNetFCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        c = self.backbone.out_ch
        self.conv1 = nn.Conv2d(c, 512, 10)     # 等价于 Linear(128*10*10 -> 512)
        self.bn = nn.BatchNorm2d(512)
        self.drop = nn.Dropout(0.2)
        self.conv2 = nn.Conv2d(512, 720, 1)    # 等价于 Linear(512 -> 720)

    def forward(self, x, pool="mean"):
        f = self.backbone(x)                   # [B,128,H,W]
        h = F.relu(self.bn(self.conv1(f)), inplace=True)
        h = self.drop(h)
        m = self.conv2(h)                      # [B,720,S,S]
        if pool == "mean":                     # 窗口位置 logits 平均
            return m.mean(dim=(2, 3))
        if pool == "max":
            return m.amax(dim=(2, 3))
        if pool == "prob":                     # 各位置概率平均后取 log
            p = F.softmax(m, dim=1).mean(dim=(2, 3))
            return torch.log(p.clamp_min(1e-12))
        if pool == "logit":                    # 160 下与原始 logits 完全一致
            return m[:, :, 0, 0]
        raise ValueError(pool)


def load_fcn_from_cls(path):
    """从 ClsNet 权重（cls/cls2/cls3.pt）构造等价的 FCN 模型。"""
    sd = torch.load(path, map_location="cpu")
    m = ClsNetFCN()
    miss = m.backbone.load_state_dict(
        {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")})
    with torch.no_grad():
        m.conv1.weight.copy_(sd["head.1.weight"].view(512, 128, 10, 10))
        m.conv1.bias.copy_(sd["head.1.bias"])
        m.bn.weight.copy_(sd["head.2.weight"])
        m.bn.bias.copy_(sd["head.2.bias"])
        m.bn.running_mean.copy_(sd["head.2.running_mean"])
        m.bn.running_var.copy_(sd["head.2.running_var"])
        m.conv2.weight.copy_(sd["head.5.weight"].view(720, 512, 1, 1))
        m.conv2.bias.copy_(sd["head.5.bias"])
    assert not miss.missing_keys
    return m


def class_to_time(idx):
    idx = np.asarray(idx)
    hh = idx // 60
    hh = np.where(hh == 0, 12, hh)
    return hh, idx % 60


def exact_and_near(pred_idx, gt_h, gt_m):
    hh, mm = class_to_time(pred_idx)
    ex = (hh == gt_h) & (mm == gt_m)
    d = np.abs((mm - gt_m + 30) % 60 - 30) + 60 * np.minimum(np.abs(hh - gt_h), 12 - np.abs(hh - gt_h))
    return ex.mean() * 100.0, (d <= 5).mean() * 100.0, ex.sum()


@torch.no_grad()
def logits_of(model, arr, batch=16, tta=True, pool="mean", shifts=None, size=224):
    """arr: uint8 [N,S,S] numpy；返回 [N,720] logits（TTA 为概率平均后取 log）"""
    model.eval()
    N = len(arr)
    if shifts is None:
        d = max(2, int(round(size * 0.05)))
        shifts = ((d, 0), (-d, 0), (0, d), (0, -d))
    out = torch.empty(N, 720)
    for k in range(0, N, batch):
        x = torch.from_numpy(arr[k:k + batch].astype(np.float32) / 255.0).unsqueeze(1)
        l0 = model(x, pool=pool)
        if tta:
            ps = [F.softmax(l0, dim=1)]
            for sh in shifts:
                ps.append(F.softmax(model(torch.roll(x, shifts=sh, dims=(2, 3)), pool=pool), dim=1))
            p = torch.stack(ps).mean(0)
            out[k:k + len(x)] = torch.log(p.clamp_min(1e-12))
        else:
            out[k:k + len(x)] = l0
    return out.numpy()
