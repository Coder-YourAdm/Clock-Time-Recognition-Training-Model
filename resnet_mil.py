"""
resnet_mil.py —— ResNet18 + 720 类空间 logits 图 + MIL 池化（弱监督定位式分类）

思路：把 ResNet18 最后的全局平均池化 + Linear(512→720) 换成 1×1 卷积得到 720 类空间 logits 图
      [B,720,h,w]，再用 MIL 池化（LSE / top-k）聚合。等价于让网络自己在特征图上"找那只钟"，
      无需表盘框标注；--pool avg 时与原 ResNet18 数学等价（用于初始化）。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import resnet


class ResNet18MIL(resnet.ResNet18):
    def __init__(self, num_classes=720, pool="lse", tau=1.0, topk=2):
        super().__init__(num_classes=num_classes)
        self.pool_mode = pool
        self.tau = tau
        self.topk = topk
        # 与 fc 等价的 1×1 卷积头
        self.conv_head = nn.Conv2d(512, num_classes, 1)

    def load_from_resnet(self, path):
        sd = torch.load(path, map_location="cpu")
        msd = self.state_dict()
        for k, v in sd.items():
            if k == "fc.weight":
                msd["conv_head.weight"] = v.view(720, 512, 1, 1)
            elif k == "fc.bias":
                msd["conv_head.bias"] = v
            elif k in msd:
                msd[k] = v
        self.load_state_dict(msd)

    def forward(self, x):
        f = super().features(x)                 # [B,512,h,w]
        m = self.conv_head(f)                   # [B,720,h,w]
        B, C, h, w = m.shape
        m = m.flatten(2)                        # [B,720,N]
        N = m.shape[-1]
        if self.pool_mode == "avg":
            return m.mean(-1)
        if self.pool_mode == "topk":
            k = min(self.topk, N)
            return m.topk(k, dim=-1).values.mean(-1)
        # default: LSE-avg, (1/tau)*log(mean_i exp(tau * m_i))
        return (torch.logsumexp(self.tau * m, dim=-1) - math.log(N)) / self.tau
