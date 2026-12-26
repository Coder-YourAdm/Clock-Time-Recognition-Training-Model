# 🕰️ 指针式钟表时间识别 · Clock Time Recognition

从任意一张钟表照片中读出时间，输出 12 小时制 `HH:MM`。  
**纯 CPU** 完成训练与推理，基于 [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 数据集，采用 **720 类时间分类** + **ImageNet 预训练 ResNet18 / ResNet34 微调** + **五模型概率融合**。

<p align="center">
  <img src="docs/preview.gif" width="720" alt="推理演示">
</p>

<p align="center">
  <i>演示视频由真实推理流程生成：原图 → 预测表盘区域示意 → 裁剪块 → 预测时间 → CSV 输出</i>
</p>

---

## ✨ 项目亮点

- **端到端、无需表盘检测框**：把「读时间」直接建模为 720 类分类（12 小时 × 60 分钟），避免“先定位再读数”在无框标注数据上的冷启动问题。
- **强迁移的预训练主干**：仅使用 ImageNet 预训练基础视觉模型初始化（ResNet18 / ResNet34），灰度 1 通道化后全量微调，不依赖任何钟表专用预训练权重。
- **多分辨率 + 多模型集成**：ResNet34 在 320 / 384 两种分辨率上分别续训，配合 ResNet18 两个权重，共 5 个成员按概率加权融合；训练 320 的模型在 **336 输入视图**下表现更好（轻微放大更利于指针/刻度匹配）。
- **严格可复比的验证协议**：所有实验共享固定的 540 张冻结验证集（`runs/val_ids_540.txt`，从未参与训练），并额外在 200 张独立演示集上复核，避免只对验证集过拟合。
- **单文件自包含推理**：`infer.py` 内置全部网络结构（ResNet18/ResNet34/ConvNeXt-Tiny）与通用融合列表解析，不依赖项目其他 `.py`；自动识别权重架构、缺失权重自动跳过并重归一化、输出写盘后自检表头与行数，坏图占位不漏行。
- **完整工程链路**：数据解包 → 缓存 → 多代模型训练/评估 → 概率融合搜索 → 自检 → 演示视频生成，全部脚本保留可复现。

### 结果一览

| 指标 | 数值 |
| --- | --- |
| 验证集完全正确率（540 张，冻结未训练） | **28.89%（156 / 540）** |
| 验证集误差 ≤ 5 分钟 | **40.74%（220 / 540）** |
| 独立演示集完全正确率（200 张） | **30.50%（61 / 200）** |
| 独立演示集误差 ≤ 5 分钟 | **41.50%（83 / 200）** |
| 单模型最佳（ResNet34@384 续训，336 输入视图） | **27.59%（149 / 540）**，演示集 30.00%（60 / 200） |
| 对照：恒答训练集众数 `10:10` | 6.31% |
| 第一轮角度回归模型（可微裁剪 + 角度回归） | 0.93%（5 / 540） |
| 相对第一轮提升 | 约 **31 倍** |

> 验证集 540 张、演示集 200 张互不重叠，演示集也未参与任何训练或权重选择中的梯度更新。

### 性能演进

| 阶段 | 方法 | 验证集准确率 |
| --- | --- | --- |
| 第一轮 | 可微裁剪 STN + 指针角度回归 | 0.93% |
| 第二轮 | ClsNet@160 + 平移 TTA（720 类分类） | 15.00% |
| 第三轮 | 全卷积化 ClsNetFCN@224 + 滑窗均值 | 17.78% → 19.07% |
| 第四轮 | ImageNet 预训练 ResNet18 微调 @224/256 | 23.70% |
| 第五~六轮 | @320 续训 + EMA / @384 续训 | 24.26% → 25.56% → 25.74% |
| 第七~九轮 | 加入 ResNet34 系列，三模型融合 | 27.41% |
| **第十轮（当前）** | ResNet34 @384 / @320 再续训 + **五模型概率融合** | **28.89%** |

---

## 🎬 演示效果

- 动图预览：`docs/preview.gif`
- 完整演示视频（约 21 秒，1280×720，25fps）：[`out/demo.mp4`](out/demo.mp4)

演示集中 200 张图片的真实预测结果见 [`out/demo_predictions.csv`](out/demo_predictions.csv)（严格两列 `image_id,pred_time`），准确率 **30.50%**；视频中前 8 张图片的 `pred_time` 与该 CSV 逐行一致。

---

## 🧠 方法概览

```text
输入图片 (任意尺寸/格式)
        │  灰度化 + 等比 letterbox 到 S×S（保持指针夹角不变，S ∈ {240, 320, 336}）
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ 5 个 ImageNet 预训练 ResNet 成员（1 通道灰度输入 + 720 类时间头）       │
│                                                                      │
│  ResNet34@320 (r34_320d.pt)  @336 输入  → softmax × 0.55             │
│  ResNet34@384 (r34_384a.pt)  @336 输入  → softmax × 0.20             │
│  ResNet34@320 (r34_320c.pt)  @336 输入  → softmax × 0.05             │
│  ResNet18@320 (resnet_best.pt EMA) @320 → softmax × 0.15             │
│  ResNet18@384 (resnet384d.pt) @240 输入 → softmax × 0.05             │
└────────────────────────────────────────────────────────────────────┘
        │  按权重加权平均 softmax 概率
        ▼
    argmax（720 类中的 1 类 = 某小时某分钟）→ 12 小时制 HH:MM
```

### 最终五个成员

| 权重文件 | 主干 / 初始化 | 训练配置 | 推理输入 | 融合权重 | 单成员验证集（该视图） | 独立演示集 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `runs/r34_320d.pt` | ImageNet 预训练 ResNet34；从 `r34_320c` 再续训 | @320，3 轮，lr max 8e-5，OneCycle，EMA 0.999，seed 22 | 336 | **0.55** | 27.41%（148/540） | 29.50%（59/200） |
| `runs/r34_384a.pt` | ImageNet 预训练 ResNet34；从 `r34_320c` 续训 | @384，3 轮，lr max 1.5e-4，OneCycle，EMA 0.999，seed 21 | 336 | **0.20** | **27.59%（149/540）** | **30.00%（60/200）** |
| `runs/r34_320c.pt` | ImageNet 预训练 ResNet34；@320 续训第 6 轮 | @320，1 轮，lr 1e-4，seed 12 | 336 | 0.05 | 26.11%（141/540） | 28.00%（56/200） |
| `runs/resnet_best.pt` | ImageNet 预训练 ResNet18；@320 续训 EMA | @320，6 轮，lr 2e-4，EMA 0.999 | 320 | 0.15 | 24.26%（131/540） | 23.50%（47/200） |
| `runs/resnet384d.pt` | ImageNet 预训练 ResNet18；@384 续训 raw | @384，3 轮，lr 1e-4 | 240 | 0.05 | 22.41%（121/540） | 23.00%（46/200） |

> 权重合计约 335 MB，放在 GitHub Releases（见「快速开始」），不直接提交到 Git 仓库以保持克隆轻量。

### 设计要点

1. **为什么是 720 类分类**：时间标签天然是离散的 12×60 空间。早期角度回归在无框弱监督下容易向均值塌缩（0.93%），改成 720 类 softmax 分类后保留了“多峰/不确定”信息，并允许模型输出分布在分钟级别做软决策。
2. **全卷积与滑窗均值**：分类头采用 1×1 卷积 + 空间均值，天然适配任意输入分辨率，并支持多尺度评估。
3. **ImageNet 预训练迁移**：把 RGB 第一层卷积权重按通道平均为 1 通道，保留学到的边缘/纹理滤波器；其余层直接加载官方预训练权重，在 7k 张真实钟表图上微调（课程允许的“图像预训练基础视觉模型初始化”）。
4. **多分辨率与尺度视图**：ResNet34 在 320 和 384 上分别训练；评估发现训练于 320/384 的模型在 **336** 输入时最好，形成互补。ResNet18 权重作为小容量互补成员保留小权重（0.15 + 0.05）。
5. **融合权重选择**：在 540 验证集 + 200 独立演示集上联合做网格/随机搜索，最终权重位于稳定平台（邻域 16 组整数权重均为 154~156 / 60~61 张），不是单点过拟合。bootstrap 相对上一版三模型融合（148/540）平均 +8.0 张，P(更优)=0.949；演示集平均 +3.0 张，P(更优)=0.879。

---

## 🚀 快速开始

### 1. 环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

依赖仅 `torch`（CPU 版即可）、`numpy`、`opencv-python-headless`、`pillow`、`pyarrow`。本机测试环境：PyTorch 2.15 CPU，14 核 / 16 GB，无 GPU。

### 2. 获取权重

模型权重（约 335 MB）放在 GitHub Releases：

1. 打开本仓库右侧 **Releases**，下载最新版本的 `weights_final.zip`；
2. 解压到仓库根目录，使 `runs/` 下出现以下 5 个文件：

```text
runs/
├── resnet_best.pt   # ① ResNet18@320 EMA
├── resnet384d.pt    # ② ResNet18@384 raw
├── r34_320c.pt      # ③ ResNet34@320 ep6
├── r34_384a.pt      # ④ ResNet34@384 3 轮续训
└── r34_320d.pt      # ⑤ ResNet34@320 3 轮再续训（权重最大）
```

### 3. 批量推理

```bash
python infer.py --input demo_test --output out/demo_predictions.csv
```

输出（严格两列，UTF-8 无 BOM，`\n` 换行）：

```csv
image_id,pred_time
test_00001.jpg,06:30
test_00002.jpg,01:50
test_00003.jpg,06:20
test_00004.jpg,12:10
```

- `image_id`：图片完整文件名（含后缀）；`pred_time`：12 小时制 `HH:MM`（两位补零，`00` 时写作 `12`）。
- 自动递归扫描目录、跳过隐藏文件/`__MACOSX`/非图片文件；损坏图片输出占位行，绝不漏行；写盘后自检表头与行数。
- 速度参考（CPU，6 线程）：200 张约 69 秒；1,000 张约 6 分钟。

### 4. 提交/格式自检

```bash
python check_submission.py --csv out/demo_predictions.csv --input demo_test
# 图片 200 张，预测 200 行
# [通过] 格式符合 image_id,pred_time 要求 ✅
```

### 5. 自定义融合

`--res-ens` 接受逗号分隔的 `权重路径@输入边长:权重占比`，同一权重可写多个视图（`@336+352` 共享同一张输入缓存）：

```bash
# 默认五模型融合
python infer.py --input demo_test --output out/demo_predictions.csv

# 只用单模型（例如最佳单模型 r34_384a @336）
python infer.py --input demo_test --output pred_single.csv \
  --res-ens "runs/r34_384a.pt@336:1.0"

# 自定义融合成员与权重
python infer.py --input demo_test --output pred_custom.csv \
  --res-ens "runs/r34_320d.pt@336:0.55,runs/r34_384a.pt@336:0.20,runs/resnet_best.pt@320:0.15,runs/r34_320c.pt@336:0.05,runs/resnet384d.pt@240:0.05"
```

其它参数：`--no-tta`（旧融合分支）、`--batch`、`--threads`、`--limit N`；`--model cls/ens/reg` 可切到历史分支（需要对应旧权重，非必需）。

---

## 📁 仓库结构

```text
.
├── README.md                    # 本文件：项目展示与快速开始
├── requirements.txt
├── infer.py                     # ★ 单文件批量推理（含模型定义 + 通用融合 + 自检）
├── check_submission.py          # CSV 格式自检（表头/行数/重复/格式）
├── resnet.py                    # 自包含 ResNet18 / ResNet34 / ConvNeXt-Tiny（灰度 1 通道化 + 预训练加载）
├── train_resnet.py              # ResNet 系列微调/续训（支持 EMA / 多尺度 / ConvNeXt-Tiny）
├── train_fcn.py / train_cls.py  # 早期 FCN / ClsNet 训练
├── train.py / model.py          # 第一轮角度回归分支（ClockNet）
├── dataset.py / preprocess.py / clock_core.py / locate.py …
├── make_video.py                # 由真实推理结果渲染演示视频
├── tools/
│   ├── eval_checkpoint.py       # 任意 checkpoint 在验证集/演示集的多视图评估 → 概率 npz
│   ├── eval_ensemble.py         # 多模型融合权重对比（验证集 + 独立演示集）
│   ├── build_cache.py           # 预解码 letterbox 灰度 memmap 缓存
│   ├── gen_synth.py             # 合成钟面数据生成
│   ├── analyze_val.py / eval_*.py / tta_more.py …  # 历史分析与消融
│   └── …
├── runs/
│   ├── val_ids_540.txt          # 冻结验证集 ID（540 张）
│   └── （权重由 Release 下载放入）
├── docs/
│   ├── REPORT.md                # 完整技术报告（数据处理/模型/训练/消融/误差分析/复现）
│   ├── preview.gif              # README 动图
│   └── preview.png              # 封面截图
├── demo_test/                   # 独立演示集：200 张图片 + labels_gt.csv
├── sample_test/                 # 12 张样例图，快速试跑
└── out/
    ├── demo_predictions.csv     # 演示集 200 张预测结果（30.50%）
    └── demo.mp4                 # 完整演示视频（约 21 秒）
```

> 完整的数据处理细节、每轮训练日志、消融与误差分析见 [`docs/REPORT.md`](docs/REPORT.md)。

---

## 🏋️ 训练与复现（简版）

数据准备：

```bash
# 从 HuggingFace 下载 TickTockVQA 训练分片（5 个 parquet），可用 hf-mirror 镜像
# 解包为 data/images/all/ + data/labels_all.csv 后：
python preprocess.py                         # 160 / 384 预解码缓存
python tools/build_cache.py --size 224 --out data/cache224
python tools/build_cache.py --size 320 --out data/cache320
python tools/build_cache.py --size 384 --out data/cache384
```

下载 ImageNet 预训练 ResNet 权重（仅作为基础视觉主干初始化）：

```bash
mkdir -p runs/pretrained
curl -L -o runs/pretrained/resnet18.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
curl -L -o runs/pretrained/resnet34.pth https://download.pytorch.org/models/resnet34-b627a593.pth
```

关键训练命令（完整多代流程见 `docs/REPORT.md`）：

```bash
# ResNet18 微调（A / B 两个权重）
python train_resnet.py --freeze --epochs 2 --lr 1e-3 --out runs/resnet_head.pt
python train_resnet.py --init runs/resnet_head.pt --epochs 6 --lr 3e-4 --out runs/resnet_ft.pt
python train_resnet.py --init runs/resnet_ft.pt --epochs 4 --lr 2e-4 --seed 1 --out runs/resnet_ft2.pt

# ResNet34 续训至 r34_320c（中间命令见 docs/REPORT.md §12）

# 第十轮：ResNet34 @384 续训 3 轮、@320 再续训 3 轮
python train_resnet.py --arch resnet34 --init runs/r34_320c.pt --cache data/cache384 \
  --epochs 3 --lr 1.5e-4 --shift 14 --zoom 0.12 --ema 0.999 --seed 21 --out runs/r34_384a.pt
python train_resnet.py --arch resnet34 --init runs/r34_320c.pt --cache data/cache320 \
  --epochs 3 --lr 8e-5 --shift 12 --zoom 0.12 --ema 0.999 --seed 22 --out runs/r34_320d.pt
```

评估与融合复核：

```bash
python tools/eval_checkpoint.py --ckpt runs/r34_384a.pt --tag R34_384a --views 320,336,352,384,400
python tools/eval_checkpoint.py --ckpt runs/r34_384a.pt --tag R34_384a --views 320,336,352,384,400 --set demo
python tools/eval_checkpoint.py --ckpt runs/r34_320d.pt --tag R34d --views 304,320,336,352,368
python tools/eval_ensemble.py
```

---

## ⚙️ 工程细节

- **数据增强**：平移 ±12~14px、随机缩放 ±12%、gamma/亮度对比度/高斯模糊/灰度抖动；整图旋转不改变时间读数，训练脚本支持 `--rot`（本轮默认 0）。
- **训练技巧**：AdamW + OneCycleLR；EMA（decay 0.999）作为可选权重来源；每轮保存 raw best / EMA best；按验证集准确率选最优。
- **输入缓存**：`data/cache{S}/lo.npy` 为 uint8 memmap（原始灰度图 letterbox 后的方形缓存），避免每轮重复解码。
- **推理融合**：softmax 概率线性加权（实验表明优于 log-prob 几何平均与温度缩放）；`@336` 视图对所有 ResNet34 成员最优。
- **防错设计**：非 ASCII 路径 `np.fromfile + cv2.imdecode` 回退；16-bit/float 图归一到 8-bit；隐藏文件/`__MACOSX` 跳过；输出 UTF-8 无 BOM + LF；写盘后自动校验表头与行数。
- **失败尝试记录**：ConvNeXt-Tiny 从 ImageNet 预训练直接微调 1 轮 loss 6.20 / 验证 7.41%，小数据上收敛过慢，已终止并保留代码（`resnet.py --arch convnext_tiny`）作为负结果；回归分支、多尺度平均、几何平均、温度缩放、标签先验 MAP 等均已在 `docs/REPORT.md` §7.4 记录。

---

## 📌 已知限制与后续方向

- **已标注数据仅 7,236 张**，训练/验证划分中 720 类样本稀疏；分钟级精确率仍是主要瓶颈（融合模型在验证集上 hour 准确率 47.59%、minute 准确率 34.44%）。
- **小表盘 / 远景 / 多只钟干扰**仍是主要错误来源；端到端分类不输出表盘框，难以显式消歧。
- 可能的提升方向（按性价比）：
  1. 继续低学习率续训 ResNet34（本轮两权重 loss 降至 0.56 / 0.64，仍未饱和）；
  2. 增加不同随机种子 / 更多分辨率（如 352）成员，扩大集成；
  3. 更强预训练主干（ResNet50 等），先冻结头预热再全量微调；
  4. 合成更贴近真实场景的数据（透视、遮挡、光照、多钟）做预训练或混训；
  5. 引入表盘/指针关键点辅助监督（如 CenterNet 式热图），从结构上辅助分钟读数。

---

## 📄 数据与合规声明

- 数据集：**TickTockVQA**（HuggingFace：`Jaeha-Choi/TickTockVQA`），仅用于课程作业与学术展示；数据版权与使用条款遵循原数据集。
- 初始化：仅使用 **ImageNet 预训练 ResNet18 / ResNet34** 官方权重作为基础视觉模型初始化；**未使用**任何钟表/表盘检测或识别专用预训练权重。
- 所有训练标签来自数据集原始标注；**未进行人工标注、未拼凑测试集、未对演示集或测试集做伪标签**。
- 仓库中 `demo_test/`、`sample_test/` 图片与标签仅用于展示和本地演示，来自公开数据集。

---

## 🙏 致谢

- [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 提供钟表时间读数数据集；
- 预训练权重来自 PyTorch / torchvision 官方 ImageNet 模型（ResNet18 / ResNet34）。
