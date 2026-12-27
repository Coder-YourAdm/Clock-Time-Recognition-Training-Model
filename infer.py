"""
infer.py —— 指针式钟表批量推理（单文件自包含版，不依赖项目其它 .py）

用法：
    python infer.py --input <测试集图片文件夹> --output demo_predictions.csv

输出（严格两列，表头区分大小写）：
    image_id,pred_time
    test_00001.jpg,03:05
    test_00002.jpg,12:00
    image_id = 图片完整文件名（含后缀）；pred_time = 12 小时制 HH:MM（两位补零，00 写作 12）。

默认模型：3 个 ImageNet 预训练 ResNet34 权重、4 路视图概率融合（--model res）
    ① runs/r34_352a.pt.ema（ResNet34@352 新种子+旋转增强 EMA） 输入 368 → softmax ×0.50
    ② runs/r34_384b.pt.ema（ResNet34@384 续训 EMA）            输入 400 → softmax ×0.30
    ③ runs/r34_384b.pt.ema（同上，另一尺度视图）                输入 336 → softmax ×0.10
    ④ runs/r34_320d.pt（ResNet34@320 续训 raw）                输入 336 → softmax ×0.10
    加权平均后 argmax；验证集 160/540 = 29.63%（≤5 分钟 41.30%），
    独立演示集 200 张 65/200 = 32.50%（≤5 分钟 43.00%）。
    融合列表由 --res-ens 控制，格式 "权重@边长:占比,..."（同一权重可写 @336+400 多视图）；
    传 --res-ens "" 则退回旧版 --res-weights 单/三权重分支。
    权重加载自动识别 ResNet18 / ResNet34 / ResNet50 / ConvNeXt-Tiny（按 state_dict 键名）。
    不依赖表盘定位框。也支持 --model ens（ResNet18 + ClsNetFCN 集成）、
    --model cls（仅 ClsNetFCN）/ --model reg（旧角度回归分支）。
环境：pip install torch opencv-python-headless numpy
"""
import argparse
import csv
import math

DEFAULT_RES_ENS = (
    "runs/r34_352a.pt.ema@368:0.50,"
    "runs/r34_384b.pt.ema@400:0.30,"
    "runs/r34_384b.pt.ema@336:0.10,"
    "runs/r34_320d.pt@336:0.10"
)
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 160          # 160 分支输入边长（等比 letterbox）
IMG_SIZE2 = 224         # 224 分支输入边长
HI_SIZE = 384           # reg 分支裁剪源边长
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}
FILL = 114              # letterbox 填充灰度（与训练时一致）


# ------------------------------------------------------------------ 预处理
def letterbox(gray, size):
    """等比缩放 + 居中填边到 size×size，保持指针夹角不变。"""
    h, w = gray.shape[:2]
    s = size / float(max(h, w))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size), FILL, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    out[dy:dy + nh, dx:dx + nw] = r
    return out


def _to_u8(img):
    """任意位深/通道的 imread 结果统一成 uint8 灰度，避免 16-bit 溢出。"""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return (img.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    if np.issubdtype(img.dtype, np.floating):
        mx = float(img.max()) if img.size else 1.0
        if mx <= 2.0:
            img = img * 255.0
        return np.clip(img, 0, 255).astype(np.uint8)
    return np.clip(img, 0, 255).astype(np.uint8)


def load_gray(path):
    """读灰度图；读不出时返回中灰占位（保证仍输出一行预测，绝不漏行）。
    非 ASCII 路径在 Windows 上 cv2.imread 可能失败，回退到 np.fromfile + imdecode。"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        except Exception:
            img = None
    if img is None:
        return np.full((64, 64), 128, np.uint8)
    return _to_u8(img)


def to_tensor_batch(arrs):
    return torch.from_numpy(np.stack(arrs).astype(np.float32) / 255.0).unsqueeze(1)


def load_pair(path):
    """兼容旧脚本（make_video）：返回 (lo160, hi384) 张量。"""
    g = load_gray(path)
    return (torch.from_numpy(letterbox(g, IMG_SIZE).astype(np.float32) / 255.0).unsqueeze(0),
            torch.from_numpy(letterbox(g, HI_SIZE).astype(np.float32) / 255.0).unsqueeze(0))


# ------------------------------------------------------------------ 网络定义
def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Backbone(nn.Module):
    def __init__(self, w=(24, 48, 96, 128, 160)):
        super().__init__()
        self.b1 = nn.Sequential(conv_bn(1, w[0], 5, 2), conv_bn(w[0], w[0]))
        self.b2 = nn.Sequential(conv_bn(w[0], w[1], 3, 2), conv_bn(w[1], w[1]))
        self.b3 = nn.Sequential(conv_bn(w[1], w[2], 3, 2), conv_bn(w[2], w[2]))
        self.b4 = nn.Sequential(conv_bn(w[2], w[3], 3, 2), conv_bn(w[3], w[3]))
        self.out_ch = w[3]

    def forward(self, x):
        return self.b4(self.b3(self.b2(self.b1(x))))


class ClsNetFCN(nn.Module):
    """720 类时间分类的全卷积形式：等价于 ClsNet 的 Flatten+Linear 头，且支持任意分辨率。
    160 输入 -> 1×1 输出（与原模型逐值等价）；224 输入 -> 5×5 个滑窗位点，对位点 logits 求均值。
    """
    def __init__(self):
        super().__init__()
        self.backbone = Backbone()
        c = self.backbone.out_ch
        self.conv1 = nn.Conv2d(c, 512, 10)
        self.bn = nn.BatchNorm2d(512)
        self.drop = nn.Dropout(0.2)
        self.conv2 = nn.Conv2d(512, 720, 1)

    def forward(self, x, pool="mean"):
        f = self.backbone(x)
        h = F.relu(self.bn(self.conv1(f)), inplace=True)
        h = self.drop(h)
        m = self.conv2(h)                          # [B,720,S,S]
        if pool == "mean":
            return m.mean(dim=(2, 3))
        if pool == "prob":
            return torch.log(F.softmax(m, dim=1).mean(dim=(2, 3)).clamp_min(1e-12))
        if pool == "max":
            return m.amax(dim=(2, 3))
        return m[:, :, 0, 0]                       # "logit"：160 输入下的单点输出


# ---- ResNet18（ImageNet 预训练主干微调，--model res / ens 使用） ----
def _rconv3x3(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)


class _RBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = _rconv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = _rconv3x3(out_ch, out_ch)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNetCls(nn.Module):
    """自包含 ResNet18（1 通道灰度输入，720 类时间分类头），与 train_resnet.py 权重格式一致。"""
    def __init__(self, num_classes=720, in_ch=1, blocks=(2, 2, 2, 2)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make(64, 64, blocks[0], 1)
        self.layer2 = self._make(64, 128, blocks[1], 2)
        self.layer3 = self._make(128, 256, blocks[2], 2)
        self.layer4 = self._make(256, 512, blocks[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make(self, in_ch, out_ch, blocks, stride):
        down = None
        if stride != 1 or in_ch != out_ch:
            down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [_RBasicBlock(in_ch, out_ch, stride, down)]
        for _ in range(1, blocks):
            layers.append(_RBasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))


class _CNLayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class _CNPermute(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class _CNBlock(nn.Module):
    def __init__(self, dim, layer_scale=1e-6):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=True),
            _CNPermute([0, 2, 3, 1]),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 4 * dim, bias=True),
            nn.GELU(),
            nn.Linear(4 * dim, dim, bias=True),
            _CNPermute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)

    def forward(self, x):
        return x + self.layer_scale * self.block(x)


class _RBottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv3 = nn.Conv2d(out_ch, out_ch * 4, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_ch * 4)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet50Cls(nn.Module):
    """自包含 ResNet50（Bottleneck 3/4/6/3，1 通道灰度，720 类头），与 train_resnet.py 一致。"""
    def __init__(self, num_classes=720, in_ch=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make(64, 64, 3, 1)
        self.layer2 = self._make(256, 128, 4, 2)
        self.layer3 = self._make(512, 256, 6, 2)
        self.layer4 = self._make(1024, 512, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)

    def _make(self, in_ch, out_ch, blocks, stride):
        down = None
        if stride != 1 or in_ch != out_ch * 4:
            down = nn.Sequential(
                nn.Conv2d(in_ch, out_ch * 4, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch * 4),
            )
        layers = [_RBottleneck(in_ch, out_ch, stride, down)]
        for _ in range(1, blocks):
            layers.append(_RBottleneck(out_ch * 4, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))


class ConvNeXtTinyCls(nn.Module):
    """自包含 ConvNeXt-Tiny（1 通道灰度输入，720 类时间头），与 train_resnet.py 权重一致。"""
    def __init__(self, num_classes=720, in_ch=1):
        super().__init__()
        dims = (96, 192, 384, 768)
        depths = (3, 3, 9, 3)
        ss = [nn.Sequential(nn.Conv2d(in_ch, dims[0], 4, 4),
                            _CNLayerNorm2d(dims[0], eps=1e-6))]
        for i, (d, n) in enumerate(zip(dims, depths)):
            ss.append(nn.Sequential(*[_CNBlock(d) for _ in range(n)]))
            if i < len(dims) - 1:
                ss.append(nn.Sequential(_CNLayerNorm2d(d, eps=1e-6),
                                        nn.Conv2d(d, dims[i + 1], 2, 2)))
        self.features = nn.Sequential(*ss)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(dims[-1], eps=1e-6),
            nn.Flatten(1),
            nn.Linear(dims[-1], num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        return self.classifier(x)


def load_res_weights(path):
    """加载 ResNet18 / ResNet34 / ResNet50 / ConvNeXt-Tiny 权重（按 state_dict 键名自动识别）。"""
    sd = torch.load(path, map_location="cpu")
    if "features.0.0.weight" in sd:
        m = ConvNeXtTinyCls()
    elif "layer1.0.conv3.weight" in sd:
        m = ResNet50Cls()
    else:
        blocks = (3, 4, 6, 3) if "layer1.2.conv1.weight" in sd else (2, 2, 2, 2)
        m = ResNetCls(blocks=blocks)
    m.load_state_dict(sd)
    m.eval()
    return m


def parse_ensemble(spec):
    """解析融合列表 "权重@边长:占比,..."，例如 "runs/a.pt@336:0.5,runs/b.pt@320:0.5"。
    同一权重可写多个边长（多视图）；返回 [(path, [(size, weight), ...]), ...]。"""
    groups = {}
    order = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        w = 1.0
        if ":" in item:
            item, ws = item.rsplit(":", 1)
            w = float(ws)
        sizes = [320]
        if "@" in item:
            item, ss = item.rsplit("@", 1)
            sizes = [int(t) for t in ss.split("+") if t.strip()]
        for sz in sizes:
            if item not in groups:
                groups[item] = {}
                order.append(item)
            groups[item][sz] = groups[item].get(sz, 0.0) + w
    return [(p, sorted(groups[p].items())) for p in order]


def load_ensemble(spec):
    """加载融合列表并剔除不存在的权重；返回 (entries, 总权重)。"""
    entries = []
    total = 0.0
    for path, specs in parse_ensemble(spec):
        if not os.path.exists(path):
            print(f"[warn] 找不到融合权重，已跳过: {path}", flush=True)
            continue
        m = load_res_weights(path)
        print(f"已加载融合权重 {path} -> " + ", ".join(f"@{sz}×{w:.2f}" for sz, w in specs), flush=True)
        entries.append((m, specs))
        total += sum(w for _, w in specs)
    return entries, total


def ensemble_probs(entries, total_w, buf):
    """对每个成员按各自输入边长前向 softmax，按权重加权平均；边长相同的复用同一输入张量。"""
    xcache = {}

    def x_of(sz):
        if sz not in xcache:
            xcache[sz] = to_tensor_batch([letterbox(g, sz) for g in buf])
        return xcache[sz]

    p = None
    for m, specs in entries:
        for sz, w in specs:
            q = F.softmax(m(x_of(sz)), dim=1) * (w / total_w)
            p = q if p is None else p + q
    return p


def blend_res_probs(m1, m2, buf, sizes1, sizes2, w2, m3=None, sizes3=None, w3=0.0):
    """主 ResNet 权重(多种输入尺度平均) + 可选第二 / 第三 ResNet 权重的概率融合。"""
    x224 = to_tensor_batch([letterbox(g, IMG_SIZE2) for g in buf])

    def probs_of(mres, sizes):
        acc = None
        for sz in sizes:
            xr = x224 if sz == IMG_SIZE2 else to_tensor_batch([letterbox(g, sz) for g in buf])
            q = F.softmax(mres(xr), dim=1)
            acc = q if acc is None else acc + q
        return acc / max(1, len(sizes))

    p1 = probs_of(m1, sizes1)
    if m2 is None:
        return p1
    p2 = probs_of(m2, sizes2)
    if m3 is None or not sizes3 or w3 <= 0:
        return (1.0 - w2) * p1 + w2 * p2
    p3 = probs_of(m3, sizes3)
    return (1.0 - w2 - w3) * p1 + w2 * p2 + w3 * p3


def load_cls_weights(path):
    """加载分类权重：兼容 ClsNet 格式（head.*，自动转 FCN 卷积）与 FCN 格式（conv1/bn/conv2）。"""
    sd = torch.load(path, map_location="cpu")
    m = ClsNetFCN()
    if any(k.startswith("head.") for k in sd.keys()):
        with torch.no_grad():
            m.backbone.load_state_dict(
                {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")})
            m.conv1.weight.copy_(sd["head.1.weight"].view(512, 128, 10, 10))
            m.conv1.bias.copy_(sd["head.1.bias"])
            m.bn.weight.copy_(sd["head.2.weight"])
            m.bn.bias.copy_(sd["head.2.bias"])
            m.bn.running_mean.copy_(sd["head.2.running_mean"])
            m.bn.running_var.copy_(sd["head.2.running_var"])
            m.conv2.weight.copy_(sd["head.5.weight"].view(720, 512, 1, 1))
            m.conv2.bias.copy_(sd["head.5.bias"])
    else:
        m.load_state_dict(sd)
    m.eval()
    return m


# ---- 旧角度回归分支（--model reg，用作对照保留） ----
class LocHead(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.pre = conv_bn(cin, 64)
        self.hm = nn.Conv2d(64, 1, 1)
        self.rd = nn.Conv2d(64, 1, 1)

    def forward(self, f):
        h = self.pre(f)
        hm = self.hm(h)
        rd = self.rd(h)
        B, _, H, W = hm.shape
        p = F.softmax(hm.view(B, -1), dim=1).view(B, 1, H, W)
        ys = torch.linspace(-1, 1, H).view(1, H, 1)
        xs = torch.linspace(-1, 1, W).view(1, 1, W)
        cx = (p * xs).sum(dim=(2, 3)).squeeze(1)
        cy = (p * ys).sum(dim=(2, 3)).squeeze(1)
        L = (p * torch.sigmoid(rd)).sum(dim=(2, 3)).squeeze(1)
        L = (L * 0.72 + 0.03).clamp(0.03, 0.90)
        return cx, cy, L


class ReadHead(nn.Module):
    def __init__(self, w=(32, 64, 96, 128), crop=160):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(1, w[0], 5, 2), conv_bn(w[0], w[1], 3, 2), conv_bn(w[1], w[1]),
            conv_bn(w[1], w[2], 3, 2), conv_bn(w[2], w[3], 3, 2), conv_bn(w[3], w[3]),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w[3] * (crop // 16) ** 2, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 6),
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
        B = x.shape[0]
        half = (L * 2.5).clamp(0.05, 1.5)
        gx = cx.view(B, 1, 1)
        gy = cy.view(B, 1, 1)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, self.crop), torch.linspace(-1, 1, self.crop),
            indexing="ij")
        sx = gx + grid_x.view(1, self.crop, self.crop) * half.view(B, 1, 1)
        sy = gy + grid_y.view(1, self.crop, self.crop) * half.view(B, 1, 1)
        grid = torch.stack([sx, sy], dim=-1)
        return F.grid_sample(x, grid, align_corners=True, padding_mode="border",
                             mode="bilinear")

    def forward(self, x, x_hi):
        f = self.backbone(x)
        cx, cy, L = self.loc(f)
        patch = self.crop_patch(x_hi, cx, cy, L)
        return self.read(patch)


# ------------------------------------------------------------------ 解码
def time_from_angles(a_m, a_h):
    minute = int(round((a_m % 360.0) / 6.0)) % 60
    hour = int(round(((a_h % 360.0) - minute * 0.5) / 30.0)) % 12
    return (12 if hour == 0 else hour), minute


def angles_from_vec(v):
    return torch.atan2(v[:, 0], v[:, 1]) * 180.0 / math.pi % 360.0


def idx_to_time_strings(idx):
    hh = idx // 60
    hh = np.where(hh == 0, 12, hh)
    mm = idx % 60
    return [f"{int(hh[i]):02d}:{int(mm[i]):02d}" for i in range(len(idx))]


@torch.no_grad()
def tta_probs(model, x, pool, shifts):
    """原图 + 平移视图的 softmax 概率平均，返回 [B,720] tensor。"""
    ps = [F.softmax(model(x, pool=pool), dim=1)]
    for sh in shifts:
        ps.append(F.softmax(model(torch.roll(x, shifts=sh, dims=(2, 3)), pool=pool), dim=1))
    return torch.stack(ps).mean(0)


def decode_probs(p, prior=None, lam=0.0):
    logp = torch.log(p.clamp_min(1e-12))
    if prior is not None and lam > 0:
        logp = logp + lam * torch.log(torch.tensor(prior).view(1, -1) + 1e-12)
    return logp.argmax(1).numpy()


def load_prior(csv_path):
    """训练集标签先验（仅 --prior-lam > 0 时用到；缺文件则忽略）"""
    if not csv_path or not os.path.exists(csv_path):
        return None
    cnt = np.zeros((12, 60)) + 0.5
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                cnt[int(r["hour"]) % 12, int(r["minute"])] += 1
            except Exception:
                pass
    return (cnt / cnt.sum()).ravel()


# ------------------------------------------------------------------ 图片枚举
def list_images(root):
    """递归收集图片，返回 [(完整路径, 输出用文件名)]。
    跳过隐藏文件/目录与 macOS 的 __MACOSX，避免测试集带一层子目录时漏图。"""
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
        for fn in sorted(files):
            if fn.startswith(".") or fn.startswith("._"):
                continue
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                out.append((os.path.join(base, fn), fn))
    out.sort(key=lambda t: (t[1], t[0]))
    return out


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser(description="指针式钟表批量推理 → image_id,pred_time CSV")
    ap.add_argument("--input", required=True, help="测试集图片文件夹")
    ap.add_argument("--output", default="pred.csv", help="输出 CSV 路径")
    ap.add_argument("--model", default="res", choices=["res", "ens", "cls", "reg"],
                    help="res=ResNet18 多尺度(默认)；ens=ResNet18+ClsNetFCN 集成；cls=仅 ClsNetFCN；reg=旧回归分支")
    ap.add_argument("--weights", default="", help="单模型权重（res 默认 runs/resnet_best.pt；cls 默认 runs/fcn224d.pt；reg 默认 runs/model.pt）")
    ap.add_argument("--res-ens", default=DEFAULT_RES_ENS, help="多模型融合列表：权重@边长:占比，逗号分隔；传空则使用 --res-weights 旧分支")
    ap.add_argument("--res-weights", default="runs/resnet_best.pt", help="ResNet18 权重（旧版单模型分支）")
    ap.add_argument("--res-sizes", default="320", help="ResNet18 输入边长（逗号分隔多尺度；默认 320）")
    ap.add_argument("--res-weights2", default="runs/resnet384d.pt", help="第二 ResNet18 权重（概率融合用；传空字符串关闭）")
    ap.add_argument("--res-sizes2", default="240", help="第二 ResNet18 输入边长")
    ap.add_argument("--ens-w2", type=float, default=0.05, help="融合中第二 ResNet 概率权重（0~1）")
    ap.add_argument("--res-weights3", default="runs/r34_320c.pt", help="第三 ResNet 权重（默认 ResNet34；传空字符串关闭）")
    ap.add_argument("--res-sizes3", default="336", help="第三 ResNet 输入边长")
    ap.add_argument("--ens-w3", type=float, default=0.75, help="融合中第三 ResNet 概率权重（0~1）")
    ap.add_argument("--cls-weights", default="runs/fcn224d.pt", help="集成用 ClsNetFCN 权重")
    ap.add_argument("--ens-w-res", type=float, default=0.7, help="集成中 ResNet18 概率权重（0~1）")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（调试）")
    ap.add_argument("--no-tta", action="store_true", help="关闭平移 TTA")
    ap.add_argument("--prior-lam", type=float, default=0.0, help="标签先验 MAP 权重（默认 0）")
    ap.add_argument("--prior-csv", default="data/labels_all.csv")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if not os.path.isdir(args.input):
        sys.exit(f"输入目录不存在: {args.input}")
    files = list_images(args.input)
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit(f"目录中没有图片: {args.input}")
    print(f"发现 {len(files)} 张图片", flush=True)

    prior = load_prior(args.prior_csv) if args.prior_lam > 0 else None
    use_tta = not args.no_tta
    sh224 = ((10, 0), (-10, 0), (0, 10), (0, -10))

    m224 = m_res = m_res2 = m_res3 = reg = None
    res_entries, res_total = None, 0.0

    def _load_ens(spec):
        ents, tw = load_ensemble(spec)
        if not ents or tw <= 0:
            sys.exit(f"融合列表中没有可用权重: {spec}")
        return ents, tw

    if args.model in ("ens", "cls"):
        w224_path = args.weights if (args.model == "cls" and args.weights) else args.cls_weights
        if not os.path.exists(w224_path):
            sys.exit(f"找不到 ClsNetFCN 权重文件: {w224_path}")
        m224 = load_cls_weights(w224_path)
        print(f"已加载 ClsNetFCN 权重 {w224_path}", flush=True)
    if args.model == "res" and not args.weights and args.res_ens:
        res_entries, res_total = _load_ens(args.res_ens)
    elif args.model in ("ens", "res"):
        wres_path = args.weights if (args.model == "res" and args.weights) else args.res_weights
        if not os.path.exists(wres_path):
            sys.exit(f"找不到 ResNet18 权重文件: {wres_path}")
        m_res = load_res_weights(wres_path)
        print(f"已加载 ResNet18 权重 {wres_path}", flush=True)
        if args.res_weights2 and os.path.exists(args.res_weights2):
            m_res2 = load_res_weights(args.res_weights2)
            print(f"已加载第二 ResNet18 权重 {args.res_weights2}（融合权重 {args.ens_w2:.2f}）", flush=True)
        if args.res_weights3 and os.path.exists(args.res_weights3):
            m_res3 = load_res_weights(args.res_weights3)
            print(f"已加载第三 ResNet 权重 {args.res_weights3}（融合权重 {args.ens_w3:.2f}）", flush=True)
    if args.model == "reg":
        wreg = args.weights or "runs/model.pt"
        if not os.path.exists(wreg):
            sys.exit(f"找不到权重文件: {wreg}")
        reg = ClockNet()
        reg.load_state_dict(torch.load(wreg, map_location="cpu"))
        reg.eval()
        print(f"已加载回归权重 {wreg}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    n = 0
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "pred_time"])
        buf, buf_names = [], []

        def flush():
            nonlocal n
            if not buf:
                return
            if args.model in ("ens", "cls", "res"):
                p = None
                if res_entries is not None:
                    with torch.no_grad():
                        p = ensemble_probs(res_entries, res_total, buf)
                else:
                    x224 = to_tensor_batch([letterbox(g, IMG_SIZE2) for g in buf])
                    if m224 is not None:
                        with torch.no_grad():
                            p = tta_probs(m224, x224, "mean", sh224) if use_tta \
                                else F.softmax(m224(x224, pool="mean"), dim=1)
                    if m_res is not None:
                        sizes = [int(t) for t in str(args.res_sizes).split(",") if t.strip()]
                        sizes2 = [int(t) for t in str(args.res_sizes2).split(",") if t.strip()]
                        sizes3 = [int(t) for t in str(args.res_sizes3).split(",") if t.strip()]
                        pr = blend_res_probs(m_res, m_res2, buf, sizes, sizes2, args.ens_w2,
                                             m_res3, sizes3, args.ens_w3) \
                            if m_res2 is not None else None
                        if pr is None:
                            pr = None
                            for sz in sizes:
                                xr = x224 if sz == IMG_SIZE2 else \
                                    to_tensor_batch([letterbox(g, sz) for g in buf])
                                q = F.softmax(m_res(xr), dim=1)
                                pr = q if pr is None else pr + q
                            pr = pr / max(1, len(sizes))
                        p = pr if p is None else (args.ens_w_res * pr + (1.0 - args.ens_w_res) * p)
                idx = decode_probs(p, prior, args.prior_lam)
                preds = idx_to_time_strings(idx)
            else:
                x = to_tensor_batch([letterbox(g, IMG_SIZE) for g in buf])
                xh = to_tensor_batch([letterbox(g, HI_SIZE) for g in buf])
                with torch.no_grad():
                    out = reg(x, xh)
                a_m = angles_from_vec(out[:, 0:2]).numpy()
                a_h = angles_from_vec(out[:, 2:4]).numpy()
                preds = []
                for i in range(len(a_m)):
                    h, m = time_from_angles(a_m[i], a_h[i])
                    preds.append(f"{int(h):02d}:{int(m):02d}")
            for nm, pt in zip(buf_names, preds):
                w.writerow([nm, pt])
            n += len(buf)
            f.flush()
            buf.clear()
            buf_names.clear()

        for path_, nm in files:
            try:
                buf.append(load_gray(path_))
            except Exception as e:                 # 极端图片读失败也输出一行占位，绝不漏行
                print(f"[warn] {nm}: {e}", flush=True)
                buf.append(np.full((64, 64), 128, np.uint8))
            buf_names.append(nm)
            if len(buf) >= args.batch:
                before = n
                flush()
                if before // 200 != n // 200:
                    print(f"  {n}/{len(files)}", flush=True)
        flush()

    # 写盘后自检：表头严格一致、行数 = 图片数，防止静默漏行
    with open(args.output, encoding="utf-8") as f:
        got = list(csv.reader(f))
    assert got and got[0] == ["image_id", "pred_time"], f"表头异常: {got[:1]}"
    assert len(got) - 1 == len(files), f"行数 {len(got)-1} != 图片数 {len(files)}"
    print(f"完成：{n} 条预测 -> {args.output}（自检通过：表头/行数正确）", flush=True)


if __name__ == "__main__":
    main()
