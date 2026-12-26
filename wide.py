"""wide.py —— 加宽版 ClsNetFCN（24/48/96/128 -> 32/64/128/160），从原权重做通道扩展初始化。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import conv_bn


class WideBackbone(nn.Module):
    def __init__(self, w=(32, 64, 128, 160)):
        super().__init__()
        self.b1 = nn.Sequential(conv_bn(1, w[0], 5, 2), conv_bn(w[0], w[0]))
        self.b2 = nn.Sequential(conv_bn(w[0], w[1], 3, 2), conv_bn(w[1], w[1]))
        self.b3 = nn.Sequential(conv_bn(w[1], w[2], 3, 2), conv_bn(w[2], w[2]))
        self.b4 = nn.Sequential(conv_bn(w[2], w[3], 3, 2), conv_bn(w[3], w[3]))
        self.out_ch = w[3]

    def forward(self, x):
        return self.b4(self.b3(self.b2(self.b1(x))))


class WideClsNetFCN(nn.Module):
    def __init__(self, w=(32, 64, 128, 160)):
        super().__init__()
        self.backbone = WideBackbone(w)
        c = self.backbone.out_ch
        self.conv1 = nn.Conv2d(c, 512, 10)
        self.bn = nn.BatchNorm2d(512)
        self.drop = nn.Dropout(0.2)
        self.conv2 = nn.Conv2d(512, 720, 1)

    def forward(self, x, pool="mean"):
        f = self.backbone(x)
        h = F.relu(self.bn(self.conv1(f)), inplace=True)
        h = self.drop(h)
        m = self.conv2(h)
        if pool == "mean":
            return m.mean(dim=(2, 3))
        if pool == "prob":
            return torch.log(F.softmax(m, dim=1).mean(dim=(2, 3)).clamp_min(1e-12))
        return m[:, :, 0, 0]


def load_wide_from(path):
    """原 ClsNetFCN 权重 -> 加宽模型；重叠通道保留，新增通道用小随机值。"""
    sd = torch.load(path, map_location="cpu")
    m = WideClsNetFCN()
    ns = m.state_dict()
    for k, v in sd.items():
        if k not in ns:
            continue
        w = ns[k]
        if w.shape == v.shape:
            w.copy_(v)
        elif w.dim() == 4 and v.dim() == 4:
            a, b = min(w.shape[0], v.shape[0]), min(w.shape[1], v.shape[1])
            w[:a, :b].copy_(v[:a, :b])
        elif w.dim() == 1 and v.dim() == 1:
            a = min(w.shape[0], v.shape[0])
            w[:a].copy_(v[:a])
    # 新增 BN 通道保持中性
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.weight.fill_(1.0); mod.bias.zero_()
                mod.running_mean.zero_(); mod.running_var.fill_(1.0)
    # 恢复原有 BN 参数
    for k, v in sd.items():
        if k in ns and ns[k].shape == v.shape:
            ns[k].copy_(v)
    return m
