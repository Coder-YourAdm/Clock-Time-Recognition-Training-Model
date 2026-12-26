"""
model.py —— 指针式钟表读数网络 ClockNet

结构（端到端，只用时间标签监督）：
  灰度图 224×224
    -> 卷积主干（5 个 stage，stride 2）得到 14×14 特征
    -> 定位头：1) 中心热图(soft-argmax) 2) 尺度图(sigmoid)   得到 (cx, cy, L)
    -> 可微裁剪：以 (cx,cy,L) 为中心的 grid_sample 采样 128×128 表盘块
    -> 读数头：卷积 -> GAP -> (分针 cos/sin, 时针 cos/sin, 双针长度)
  梯度可从读数损失一路回传到定位头 —— 网络自己学会"把钟面摆正"。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Backbone(nn.Module):
    def __init__(self, w=(24, 48, 96, 128, 160)):
        super().__init__()
        self.b1 = nn.Sequential(conv_bn(1, w[0], 5, 2), conv_bn(w[0], w[0]))       # 112
        self.b2 = nn.Sequential(conv_bn(w[0], w[1], 3, 2), conv_bn(w[1], w[1]))    # 56
        self.b3 = nn.Sequential(conv_bn(w[1], w[2], 3, 2), conv_bn(w[2], w[2]))    # 28
        self.b4 = nn.Sequential(conv_bn(w[2], w[3], 3, 2), conv_bn(w[3], w[3]))    # 14
        self.out_ch = w[3]

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        return x                     # [B, C, 14, 14]


class LocHead(nn.Module):
    """输出中心热图与尺度图，用 soft-argmax 得到连续坐标。"""

    def __init__(self, cin, in_size=224):
        super().__init__()
        self.in_size = in_size
        self.pre = conv_bn(cin, 64)
        self.hm = nn.Conv2d(64, 1, 1)
        self.rd = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.hm.bias, 0.0)
        # 初始尺度 ~0.16（等价 sigmoid(-1.66)），从小尺度起步更容易学会放大
        nn.init.constant_(self.rd.bias, -1.66)
        nn.init.normal_(self.rd.weight, std=0.01)

    def forward(self, f):
        h = self.pre(f)
        hm = self.hm(h)                                  # [B,1,H,W]
        rd = self.rd(h)
        B, _, H, W = hm.shape
        p = F.softmax(hm.view(B, -1), dim=1).view(B, 1, H, W)
        ys = torch.linspace(-1, 1, H, device=f.device).view(1, H, 1)
        xs = torch.linspace(-1, 1, W, device=f.device).view(1, 1, W)
        cx = (p * xs).sum(dim=(2, 3)).squeeze(1)
        cy = (p * ys).sum(dim=(2, 3)).squeeze(1)
        # 尺度：以"分针长度 / 图短边"的比例表示。
        # 关键：用中心注意力的权重对逐格尺度做加权，梯度不会被 H*W 稀释。
        sm = torch.sigmoid(rd)                                    # [B,1,H,W]
        L = (p * sm).sum(dim=(2, 3)).squeeze(1)
        L = (L * 0.72 + 0.03).clamp(0.03, 0.90)
        return cx, cy, L, hm


class ReadHead(nn.Module):
    def __init__(self, w=(32, 64, 96, 128), crop=160):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(1, w[0], 5, 2),          # 64
            conv_bn(w[0], w[1], 3, 2),       # 32
            conv_bn(w[1], w[1]),
            conv_bn(w[1], w[2], 3, 2),       # 16
            conv_bn(w[2], w[3], 3, 2),       # 8
            conv_bn(w[3], w[3]),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w[3] * (crop // 16) ** 2, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 6),               # cos/sin(分), cos/sin(时), 长度(分/时)
        )

    def forward(self, x):
        return self.head(self.net(x))


class ClockNet(nn.Module):
    def __init__(self, crop=160):
        super().__init__()
        self.crop = crop
        self.backbone = Backbone()
        self.loc = LocHead(self.backbone.out_ch)
        self.read = ReadHead(crop=crop)

    def crop_patch(self, x, cx, cy, L):
        """
        x: [B,1,S,S] 灰度；cx,cy ∈[-1,1]；L ∈ (0,1) 为"分针长度/图短边"。
        裁剪框边长 = 2*span*L （span=2.97 使表盘半径约等于框宽 0.25）
        """
        B = x.shape[0]
        span = 2.5
        half = (L * span).clamp(0.05, 1.5)
        gx = cx.view(B, 1, 1)
        gy = cy.view(B, 1, 1)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, self.crop, device=x.device),
            torch.linspace(-1, 1, self.crop, device=x.device), indexing="ij")
        sx = (gx + grid_x.view(1, self.crop, self.crop) * half.view(B, 1, 1))
        sy = (gy + grid_y.view(1, self.crop, self.crop) * half.view(B, 1, 1))
        grid = torch.stack([sx, sy], dim=-1)
        return F.grid_sample(x, grid, align_corners=True, padding_mode="border",
                             mode="bilinear")

    def forward(self, x, x_hi=None, return_loc=False, crop_mix=None):
        """x: 低分辨率全图（定位用）；x_hi: 高分辨率全图（读数裁剪用，归一化坐标一致）。"""
        if x_hi is None:
            x_hi = x
        f = self.backbone(x)
        cx, cy, L, hm = self.loc(f)
        if crop_mix is None:                 # 正常路径：用自己预测的位置裁剪
            patch = self.crop_patch(x_hi, cx, cy, L)
        else:
            # 教师强制：sel 为 True 的样本用给定的（伪标签）位置裁剪，其余用自身预测
            sel, ox, oy, oL = crop_mix
            patch = self.crop_patch(x_hi,
                                    torch.where(sel, ox, cx),
                                    torch.where(sel, oy, cy),
                                    torch.where(sel, oL, L))
        out = self.read(patch)
        v_m = out[:, 0:2]
        v_h = out[:, 2:4]
        lens = out[:, 4:6]
        v_m = v_m / (v_m.norm(dim=1, keepdim=True) + 1e-6)
        v_h = v_h / (v_h.norm(dim=1, keepdim=True) + 1e-6)
        if return_loc:
            return v_m, v_h, lens, (cx, cy, L), patch
        return v_m, v_h, lens


def angles_from_vec(v):
    """(cos,sin) -> 角度（0=12点，顺时针，度）。"""
    return torch.atan2(v[:, 0], v[:, 1]) * 180.0 / math.pi % 360.0
