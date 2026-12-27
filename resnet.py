"""
resnet.py —— 自包含的 ImageNet 预训练视觉主干（不依赖 torchvision）：
  * ResNet18 / ResNet34（BasicBlock 系列）
  * ConvNeXt-Tiny（深度可分离 7x7 + LayerNorm + GELU + LayerScale 的现代卷积主干）

统一改造成 1 通道灰度输入 + 720 类时间分类头：
  * ResNet：conv1 权重 [64,3,7,7] 按 RGB 通道平均为 [64,1,7,7]；
  * ConvNeXt：stem 卷积 [96,3,4,4] 按 RGB 通道平均为 [96,1,4,4]；
保留 ImageNet 学到的边缘/纹理/形状滤波器，同时兼容本项目的灰度流水线。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_ch, out_ch, stride=1):
    return nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch)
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


class ResNet18(nn.Module):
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
        layers = [BasicBlock(in_ch, out_ch, stride, down)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def features(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x

    def forward(self, x):
        return self.fc(self.avgpool(self.features(x)).flatten(1))


class ResNet34(ResNet18):
    """ResNet34：与 ResNet18 同构，仅 block 数不同（3/4/6/3）。"""
    def __init__(self, num_classes=720, in_ch=1):
        super().__init__(num_classes=num_classes, in_ch=in_ch, blocks=(3, 4, 6, 3))


class Bottleneck(nn.Module):
    """ResNet50 瓶颈块：1x1 降维 -> 3x3 -> 1x1 升维(x4)，带投影 shortcut。"""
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


class ResNet50(nn.Module):
    """自包含 ResNet50（Bottleneck 3/4/6/3，2048 维全局池化后接 720 类头）。"""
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
        layers = [Bottleneck(in_ch, out_ch, stride, down)]
        for _ in range(1, blocks):
            layers.append(Bottleneck(out_ch * 4, out_ch))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(self.avgpool(x).flatten(1))


# ------------------------------------------------------------------ ConvNeXt-Tiny
class LayerNorm2d(nn.LayerNorm):
    """对 [N,C,H,W] 在通道维做 LayerNorm（与 torchvision ConvNeXt 权重格式兼容）。"""
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class Permute(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class CNBlock(nn.Module):
    """ConvNeXt block：7x7 depthwise conv -> LN -> 1x1 (4x) -> GELU -> 1x1 -> LayerScale。"""
    def __init__(self, dim, layer_scale=1e-6):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=True),
            Permute([0, 2, 3, 1]),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 4 * dim, bias=True),
            nn.GELU(),
            nn.Linear(4 * dim, dim, bias=True),
            Permute([0, 3, 1, 2]),
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * layer_scale)

    def forward(self, x):
        return x + self.layer_scale * self.block(x)


class ConvNeXtTiny(nn.Module):
    """ConvNeXt-Tiny（96/192/384/768，深度 3/3/9/3），state_dict 键名与 torchvision 一致。"""
    def __init__(self, num_classes=720, in_ch=1):
        super().__init__()
        dims = (96, 192, 384, 768)
        depths = (3, 3, 9, 3)
        ss = [nn.Sequential(nn.Conv2d(in_ch, dims[0], 4, 4),
                            LayerNorm2d(dims[0], eps=1e-6))]
        for i, (d, n) in enumerate(zip(dims, depths)):
            ss.append(nn.Sequential(*[CNBlock(d) for _ in range(n)]))
            if i < len(dims) - 1:
                ss.append(nn.Sequential(LayerNorm2d(d, eps=1e-6),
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


ARCHS = ("resnet18", "resnet34", "resnet50", "convnext_tiny")


def build(arch="resnet18", num_classes=720, in_ch=1):
    if arch == "resnet34":
        return ResNet34(num_classes=num_classes, in_ch=in_ch)
    if arch == "resnet50":
        return ResNet50(num_classes=num_classes, in_ch=in_ch)
    if arch == "convnext_tiny":
        return ConvNeXtTiny(num_classes=num_classes, in_ch=in_ch)
    return ResNet18(num_classes=num_classes, in_ch=in_ch)


def load_pretrained(path, num_classes=720, arch="resnet18"):
    """加载 ImageNet 权重：RGB 第一层卷积平均成 1 通道，替换分类头为 num_classes 类。"""
    sd = torch.load(path, map_location="cpu")
    m = build(arch, num_classes)
    if arch == "convnext_tiny":
        w = sd["features.0.0.weight"]
        sd["features.0.0.weight"] = w.mean(dim=1, keepdim=True)
        sd.pop("classifier.2.weight", None)
        sd.pop("classifier.2.bias", None)
        miss, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert set(miss) == {"classifier.2.weight", "classifier.2.bias"}, miss
        head = m.classifier[2]
        nn.init.normal_(head.weight, std=0.01)
        nn.init.zeros_(head.bias)
        return m
    # ResNet 系列：3 通道 -> 1 通道平均，去掉原 1000 类 fc
    sd["conv1.weight"] = sd["conv1.weight"].mean(dim=1, keepdim=True)
    sd.pop("fc.weight", None)
    sd.pop("fc.bias", None)
    miss, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert set(miss) == {"fc.weight", "fc.bias"}, miss
    # 分类头初始化（预训练 backbone 已固定，fc 从头学）
    nn.init.normal_(m.fc.weight, std=0.01)
    nn.init.zeros_(m.fc.bias)
    return m
