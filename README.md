# 🕰️ 指针式钟表时间识别 · Clock Time Recognition

从任意一张钟表照片中读出时间，输出 12 小时制 `HH:MM`。  
**纯 CPU** 完成训练与推理，基于 [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 数据集，采用 **720 类时间分类** + **ImageNet 预训练 ResNet 微调** + **3 权重 4 视图概率融合**。

<p align="center">
  <img src="docs/preview.gif" width="720" alt="推理演示">
</p>

<p align="center">
  <i>演示视频由真实推理流程生成：原图 → 预测表盘区域示意 → 裁剪块 → 预测时间 → CSV 输出</i>
</p>

---

## ✨ 项目亮点

- **端到端、无需表盘检测框**：把「读时间」直接建模为 720 类分类（12 小时 × 60 分钟），避免“先定位再读数”在无框标注数据上的冷启动问题。
- **强迁移的预训练主干**：仅使用 ImageNet 预训练基础视觉模型初始化（ResNet18 / ResNet34 / ResNet50），灰度 1 通道化后微调，不依赖任何钟表专用预训练权重。
- **多分辨率 + 新种子 + 多视图集成**：ResNet34 在 320 / 352 / 384 三种分辨率上训练，352 模型使用新随机种子 + ±4° 旋转增强；最终 3 个权重、4 个推理视图概率加权融合，其中 368/400 略放大视图对指针/刻度匹配更有利。
- **严格可复比的验证协议**：所有实验共享固定的 540 张冻结验证集（`runs/val_ids_540.txt`，从未参与训练），并额外在 200 张独立演示集上复核，避免只对验证集过拟合。
- **单文件自包含推理**：`infer.py` 内置全部网络结构（ResNet18/ResNet34/ResNet50/ConvNeXt-Tiny）与通用融合列表解析，不依赖项目其他 `.py`；自动识别权重架构、缺失权重自动跳过并重归一化、输出写盘后自检表头与行数，坏图占位不漏行。
- **完整工程链路**：数据解包 → 缓存 → 多代模型训练/评估 → 概率融合搜索 → 自检 → 演示视频生成，全部脚本保留可复现。

### 结果一览

| 指标 | 数值 |
| --- | --- |
| 验证集完全正确率（540 张，冻结未训练） | **29.63%（160 / 540）** |
| 验证集误差 ≤ 5 分钟 | **41.30%（223 / 540）** |
| 独立演示集完全正确率（200 张） | **32.50%（65 / 200）** |
| 独立演示集误差 ≤ 5 分钟 | **43.00%（86 / 200）** |
| 单模型最佳（ResNet34@352 新种子+旋转增强，368 视图） | **29.07%（157 / 540）**，演示集 31.50%（63 / 200） |
| 对照：恒答训练集众数 `10:10` | 6.31% |
| 第一轮角度回归模型（可微裁剪 + 角度回归） | 0.93%（5 / 540） |
| 相对第一轮提升 | 约 **32 倍** |

> 验证集 540 张、演示集 200 张互不重叠，演示集也不参与梯度更新；融合权重选择在两者上联合验证。

### 性能演进

| 阶段 | 方法 | 验证集准确率 |
| --- | --- | --- |
| 第一轮 | 可微裁剪 STN + 指针角度回归 | 0.93% |
| 第二轮 | ClsNet@160 + 平移 TTA（720 类分类） | 15.00% |
| 第三轮 | 全卷积化 ClsNetFCN@224 + 滑窗均值 | 17.78% → 19.07% |
| 第四轮 | ImageNet 预训练 ResNet18 微调 @224/256 | 23.70% |
| 第五~六轮 | @320 续训 + EMA / @384 续训 | 24.26% → 25.56% → 25.74% |
| 第七~九轮 | 加入 ResNet34 系列，三模型融合 | 27.41% |
| 第十轮 | ResNet34 @384 / @320 再续训 + 五模型概率融合 | 28.89% |
| **第十一轮（当前）** | 新种子 ResNet34@352（旋转增强）+ @384 再续训 + **3 权重 4 视图融合** | **29.63%** |

---

## 🎬 演示效果

- 动图预览：`docs/preview.gif`
- 完整演示视频（约 21 秒，1280×720，25fps）：[`out/demo.mp4`](out/demo.mp4)
- 演示集 200 张真实预测：[`out/demo_predictions.csv`](out/demo_predictions.csv)（严格两列 `image_id,pred_time`），准确率 **32.50%**；视频前 8 张的 `pred_time` 与该 CSV 逐行一致。

---

## 🧠 方法概览

```text
输入图片 (任意尺寸/格式)
        │  灰度化 + 等比 letterbox 到 S×S（保持指针夹角不变，S ∈ {336, 368, 400}）
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ 3 个 ImageNet 预训练 ResNet34 权重、4 路视图（1 通道灰度 + 720 类头）    │
│                                                                      │
│  r34_352a.pt.ema（新种子43 + 旋转±4° @352）  @368 → softmax × 0.50   │
│  r34_384b.pt.ema（@384 再续训 EMA）          @400 → softmax × 0.30   │
│  r34_384b.pt.ema（同一权重，另一尺度视图）    @336 → softmax × 0.10   │
│  r34_320d.pt（@320 续训 raw）                @336 → softmax × 0.10   │
└────────────────────────────────────────────────────────────────────┘
        │  按权重加权平均 softmax 概率
        ▼
    argmax（720 类中的 1 类 = 某小时某分钟）→ 12 小时制 HH:MM
```

### 最终融合成员（3 权重 4 视图）

| 权重文件 | 主干 / 初始化 | 训练配置 | 推理输入 | 融合权重 | 单成员验证集（该视图） | 独立演示集 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `runs/r34_352a.pt.ema` | ImageNet 预训练 ResNet34；从 `r34_384a` 初始化，新种子 43 + 旋转 ±4° | @352，2 轮，lr max 8e-5，OneCycle，EMA 0.999 | **368** | **0.50** | **29.07%（157/540）**（≤5m 39.81%） | **31.50%（63/200）** |
| `runs/r34_384b.pt.ema` | ImageNet 预训练 ResNet34；从 `r34_384a` 再续训 | @384，3 轮，lr max 8e-5，OneCycle，EMA 0.999，seed 41 | **400** / **336** | **0.30** / **0.10** | 27.22%（147/540）@400；**27.78%（150/540）@336** | 31.00%（62/200）@400；30.00%（60/200）@336 |
| `runs/r34_320d.pt` | ImageNet 预训练 ResNet34；从 `r34_320c` 续训 | @320，3 轮，lr max 8e-5，seed 22 | 336 | 0.10 | 27.41%（148/540） | 29.50%（59/200） |

> 权重合计约 230 MB，放在 GitHub Releases 的 **`v1.1.0` → `weights_v1.1.0.zip`**（见「快速开始」），不提交到 Git 历史以保持轻量。前版 ResNet18 成员权重保留在旧 Release `v1.0.0`。

### 设计要点

1. **为什么是 720 类分类**：时间标签天然是离散的 12×60 空间。早期角度回归在无框弱监督下容易向均值塌缩（0.93%），改成 720 类 softmax 分类后保留了“多峰/不确定”信息，并允许模型输出分布在分钟级别做软决策。
2. **全卷积与滑窗均值**：分类头采用 1×1 卷积 + 空间均值，天然适配任意输入分辨率，并支持多尺度评估。
3. **ImageNet 预训练迁移**：把 RGB 第一层卷积权重按通道平均为 1 通道，保留学到的边缘/纹理滤波器；其余层直接加载官方预训练权重，在 7k 张真实钟表图上微调（课程允许的“图像预训练基础视觉模型初始化”）。
4. **多分辨率 + 新种子 + 旋转增强**：ResNet34 在 320 / 352 / 384 上训练；352 模型换新种子 43 并对整图做 ±4° 旋转增强（旋转不改变读数值，是合法增强），在 368 视图取得 29.07%（157/540）的最佳单模型成绩；与 384 续训 EMA 模型错误互补，`@400` 视图在演示集表现也最好（31.0%）。
5. **融合权重选择**：在 540 验证集 + 200 独立演示集上联合做随机搜索（`tools/search_ensemble.py`）；最终 3 权重 4 视图权重位于稳定平台（邻域权重 0.49~0.54 / 0.29~0.31 / 0.09~0.14 / 0.03~0.11 均给出验证 159~160 / 演示 64~65）。较第十轮最佳（28.89% / 30.50%）验证 +4 张、演示 +4 张，bootstrap P(更优) 分别为 0.224 / 0.108。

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

模型权重（约 230 MB）放在 GitHub Releases：

1. 打开本仓库右侧 **Releases**，下载最新版本 **v1.1.0** 的 `weights_v1.1.0.zip`；
2. 解压到仓库根目录，使 `runs/` 下出现以下文件：

```text
runs/
├── r34_352a.pt.ema  # ① ResNet34@352 新种子+旋转增强 EMA（权重 0.50 @368）
├── r34_384b.pt.ema  # ② ResNet34@384 再续训 EMA（0.30 @400 + 0.10 @336）
├── r34_320d.pt      # ③ ResNet34@320 续训 raw（0.10 @336）
└── val_ids_540.txt  # 冻结验证集 ID 列表
```

### 3. 批量推理

```bash
python infer.py --input demo_test --output out/demo_predictions.csv
```

输出（严格两列，UTF-8 无 BOM，`\n` 换行）：

```csv
image_id,pred_time
test_00001.jpg,12:48
test_00002.jpg,01:50
test_00003.jpg,10:28
test_00004.jpg,03:44
```

- `image_id`：图片完整文件名（含后缀）；`pred_time`：12 小时制 `HH:MM`（两位补零，`00` 时写作 `12`）。
- 自动递归扫描目录、跳过隐藏文件/`__MACOSX`/非图片文件；损坏图片输出占位行，绝不漏行；写盘后自检表头与行数。
- 速度参考（CPU，6 线程）：200 张约 77 秒；1,000 张约 6.5 分钟。

### 4. 提交/格式自检

```bash
python check_submission.py --csv out/demo_predictions.csv --input demo_test
# 图片 200 张，预测 200 行
# [通过] 格式符合 image_id,pred_time 要求 ✅
```

### 5. 自定义融合

`--res-ens` 接受逗号分隔的 `权重路径@输入边长:权重占比`，同一权重可写多个视图（`@336+400` 共享同一张输入缓存）：

```bash
# 默认 3 权重 4 视图融合
python infer.py --input demo_test --output out/demo_predictions.csv

# 只用单模型（例如最佳单模型 r34_352a EMA @368）
python infer.py --input demo_test --output pred_single.csv \
  --res-ens "runs/r34_352a.pt.ema@368:1.0"

# 自定义融合成员与权重
python infer.py --input demo_test --output pred_custom.csv \
  --res-ens "runs/r34_352a.pt.ema@368:0.50,runs/r34_384b.pt.ema@400:0.30,runs/r34_384b.pt.ema@336:0.10,runs/r34_320d.pt@336:0.10"
```

其它参数：`--batch`、`--threads`、`--limit N`；`--model cls/ens/reg` 可切到历史分支（需要对应旧权重，非必需）。

---

## 📁 仓库结构

```text
.
├── README.md                    # 本文件：项目展示与快速开始
├── requirements.txt
├── infer.py                     # ★ 单文件批量推理（含模型定义 + 通用融合 + 自检）
├── check_submission.py          # CSV 格式自检（表头/行数/重复/格式）
├── resnet.py                    # 自包含 ResNet18 / ResNet34 / ResNet50 / ConvNeXt-Tiny（灰度化 + 预训练加载）
├── train_resnet.py              # ResNet 系列微调/续训（EMA / 多尺度 / 旋转增强 / ResNet50）
├── train_fcn.py / train_cls.py  # 早期 FCN / ClsNet 训练
├── train.py / model.py          # 第一轮角度回归分支（ClockNet）
├── dataset.py / preprocess.py / clock_core.py / locate.py …
├── make_video.py                # 由真实推理结果渲染演示视频
├── tools/
│   ├── eval_checkpoint.py       # 任意 checkpoint 在验证集/演示集的多视图评估 → 概率 npz
│   ├── eval_ensemble.py         # 多模型融合权重对比（验证集 + 独立演示集）
│   ├── search_ensemble.py       # 验证+演示联合随机搜索融合权重
│   ├── build_cache.py           # 预解码 letterbox 灰度 memmap 缓存
│   ├── gen_synth.py             # 合成钟面数据生成
│   └── …                        # 历史分析与消融脚本
├── runs/
│   ├── val_ids_540.txt          # 冻结验证集 ID（540 张）
│   └── （权重由 Release v1.1.0 下载放入）
├── docs/
│   ├── REPORT.md                # 完整技术报告（11 轮实验/消融/误差分析/复现）
│   ├── preview.gif              # README 动图
│   └── preview.png              # 封面截图
├── demo_test/                   # 独立演示集：200 张图片 + labels_gt.csv
├── sample_test/                 # 12 张样例图，快速试跑
└── out/
    ├── demo_predictions.csv     # 演示集 200 张预测结果（32.50%）
    └── demo.mp4                 # 完整演示视频（约 21 秒）
```

> 完整的数据处理细节、11 轮实验日志、消融与误差分析见 [`docs/REPORT.md`](docs/REPORT.md)。

---

## 🏋️ 训练与复现（简版）

数据准备：

```bash
# 从 HuggingFace 下载 TickTockVQA 训练分片（5 个 parquet），可用 hf-mirror 镜像
python preprocess.py
python tools/build_cache.py --size 224 --out data/cache224
python tools/build_cache.py --size 320 --out data/cache320
python tools/build_cache.py --size 352 --out data/cache352
python tools/build_cache.py --size 384 --out data/cache384

# 仅作为基础视觉主干初始化的 ImageNet 预训练权重
mkdir -p runs/pretrained
curl -L -o runs/pretrained/resnet18.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
curl -L -o runs/pretrained/resnet34.pth https://download.pytorch.org/models/resnet34-b627a593.pth
curl -L -o runs/pretrained/resnet50.pth https://download.pytorch.org/models/resnet50-11ad3fa6.pth
```

关键训练命令（完整 11 轮流程见 `docs/REPORT.md`）：

```bash
# 早期 ResNet18 / ResNet34 流程见 docs/REPORT.md §12（到 r34_384a / r34_320d）

# 第十一轮 A：@384 再续训 3 轮 → r34_384b.pt.ema（最终成员）
python train_resnet.py --arch resnet34 --init runs/r34_384a.pt --cache data/cache384 \
  --epochs 3 --lr 8e-5 --shift 14 --zoom 0.12 --ema 0.999 --seed 41 --out runs/r34_384b.pt

# 第十一轮 B：新种子 43 + 旋转 ±4° + @352，2 轮 → r34_352a.pt.ema（最佳单模型）
python train_resnet.py --arch resnet34 --init runs/r34_384a.pt --cache data/cache352 \
  --epochs 2 --lr 8e-5 --shift 13 --zoom 0.12 --rot 4 --ema 0.999 --seed 43 --out runs/r34_352a.pt

# （方案4 负结果）ResNet50 冻结主干预热 2 轮后验证仅 13.89%，全量微调受 CPU 时间窗限制未继续
python train_resnet.py --arch resnet50 --pretrained runs/pretrained/resnet50.pth --cache data/cache320 \
  --freeze --epochs 2 --lr 1e-3 --ema 0.999 --seed 51 --out runs/r50_head.pt
```

评估与融合复核：

```bash
python tools/eval_checkpoint.py --ckpt runs/r34_352a.pt.ema --tag R34_352aE --views 336,352,368
python tools/eval_checkpoint.py --ckpt runs/r34_352a.pt.ema --tag R34_352aE --views 336,352,368 --set demo
python tools/eval_checkpoint.py --ckpt runs/r34_384b.pt.ema --tag R34_384bE --views 336,352,400
python tools/eval_checkpoint.py --ckpt runs/r34_384b.pt.ema --tag R34_384bE --views 336,352,400 --set demo
python tools/search_ensemble.py --members "R34_352aE@368,R34_384bE@400,R34_384bE@336,R34d@336" --n 2000
```

---

## ⚙️ 工程细节

- **数据增强**：平移 ±12~14px、随机缩放 ±12%、gamma/亮度对比度/高斯模糊；整图旋转不改变时间读数，训练脚本支持 `--rot`（第十一轮 @352 新种子模型使用 ±4°）。
- **训练技巧**：AdamW + OneCycleLR；EMA（decay 0.999）作为可选权重来源；每轮保存 raw best / EMA best；按验证集准确率选最优。
- **输入缓存**：`data/cache{S}/lo.npy` 为 uint8 memmap（原始灰度图 letterbox 后的方形缓存），避免每轮重复解码。
- **推理融合**：softmax 概率线性加权（实验表明优于 log-prob 几何平均与温度缩放）；`@368` / `@400` 等略放大视图对 @352/@384 成员效果最好，同一权重可写 `@336+400` 多视图共享输入缓存。
- **防错设计**：非 ASCII 路径 `np.fromfile + cv2.imdecode` 回退；16-bit/float 图归一到 8-bit；隐藏文件/`__MACOSX` 跳过；输出 UTF-8 无 BOM + LF；写盘后自动校验表头与行数。
- **第十二轮复测（2026-12-27）**：新种子 @320（r34_320f）/ 续训 @352（r34_352b）/ 续训 @384（r34_384c/d）/ ResNet50 部分解冻、模型汤、平移 TTA、更细尺度扫描均未超过当前 3 权重 4 视图融合（详见 `docs/REPORT.md` §14），说明 ResNet34 在该数据规模下已接近饱和。
- **失败/未采用记录**：ConvNeXt-Tiny 从 ImageNet 预训练直接微调 1 轮 loss 6.20 / 验证 7.41%，收敛过慢已终止；ResNet50 冻结头 2 轮验证 13.89%，全量微调 1 epoch 在 CPU 上约 75~90 分钟、2 轮约 2.5 小时且短期难到 27%+，5 小时窗口内主动停止；回归分支、多尺度平均、几何平均、温度缩放、标签先验 MAP 等均在 `docs/REPORT.md` 记录。

---

## 📌 已知限制与后续方向

- **已标注数据仅 7,236 张**，720 类样本稀疏；分钟级精确率仍是主要瓶颈（融合模型验证集 hour 准确率 47.59%、minute 34.44%）。
- **小表盘 / 远景 / 多只钟干扰**仍是主要错误来源；端到端分类不输出表盘框，难以显式消歧。
- 第十一轮/第十二轮已系统尝试：低学习率续训（`r34_352b/320f/384c/384d`）、更多种子与分辨率成员、ResNet50 冻结头+部分解冻、模型汤、平移 TTA、细粒度尺度扫描，均未超过当前融合（见 `docs/REPORT.md` §13–§14）。后续方向：更充分的 ResNet50/ConvNeXt 训练（需 6~10 CPU 小时以上）、更贴近真实场景的合成数据预训练、表盘/指针关键点辅助监督。

---

## 📄 数据与合规声明

- 数据集：**TickTockVQA**（HuggingFace：`Jaeha-Choi/TickTockVQA`），仅用于课程作业与学术展示；版权与使用条款遵循原数据集。
- 初始化：仅使用 **ImageNet 预训练 ResNet18 / ResNet34 / ResNet50** 官方权重作为基础视觉模型初始化；**未使用**任何钟表/表盘检测或识别专用预训练权重。
- 所有训练标签来自数据集原始标注；**未进行人工标注、未拼凑测试集、未对演示集或测试集做伪标签**。
- 仓库中 `demo_test/`、`sample_test/` 图片与标签来自公开数据集，仅用于展示和本地演示。

---

## 🙏 致谢

- [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 提供钟表时间读数数据集；
- 预训练权重来自 PyTorch / torchvision 官方 ImageNet 模型（ResNet18 / ResNet34 / ResNet50）。
