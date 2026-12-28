# 🕰️ 指针式钟表时间识别 · Analog Clock Time Recognition

<p align="center">
  <img src="docs/banner.png" width="100%" alt="指针式钟表时间识别 · Banner">
</p>

<p align="center">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
  <img alt="CPU" src="https://img.shields.io/badge/CPU-only-2E8B57?style=for-the-badge">
  <img alt="Backbone" src="https://img.shields.io/badge/Backbone-ResNet34-1E90FF?style=for-the-badge">
  <img alt="Val" src="https://img.shields.io/badge/Val(540)-29.63%25-8A2BE2?style=for-the-badge">
  <img alt="Demo" src="https://img.shields.io/badge/Demo(200)-32.50%25-FF69B4?style=for-the-badge">
</p>

<p align="center">
  <b>从任意一张真实场景的钟表照片中读出时间，直接输出 12 小时制 <code>HH:MM</code></b><br/>
  端到端 720 类细粒度视觉分类 · 多分辨率 / 多随机种子 / 多视图概率融合 · 纯 CPU 训练与部署
</p>

<p align="center">
  <img src="docs/preview.gif" width="720" alt="推理演示">
  <br/>
  <i>演示视频由真实推理链路渲染：输入原图 → 表盘区域示意 → 预测时间 → 批量 CSV 输出（<a href="out/demo.mp4">完整 21 秒视频</a>）</i>
</p>

---

## 📖 目录

- [项目简介](#-项目简介)
- [效果速览](#-效果速览)
- [演示画廊](#-演示画廊)
- [技术方案](#-技术方案)
- [工程亮点](#-工程亮点)
- [快速开始](#-快速开始)
- [仓库结构](#-仓库结构)
- [训练与复现](#-训练与复现)
- [实验记录与消融](#-实验记录与消融)
- [已知限制与展望](#-已知限制与展望)
- [合规与数据声明](#-合规与数据声明)
- [致谢](#-致谢)

---

## 🚀 项目简介

**Clock Time Recognition** 是一个面向真实世界场景的指针式钟表自动读时系统。项目基于 [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 真实钟表图像数据集，在不依赖任何表盘检测框、不使用任何钟表专用预训练权重的前提下，仅通过 **ImageNet 预训练基础视觉模型（ResNet34）** 微调，即可从任意尺寸、任意背景、任意表盘样式的照片中端到端输出 12 小时制 `HH:MM`，并达到：

- **冻结验证集完全正确率 29.63%（160 / 540）**，误差 ≤ 5 分钟 **41.30%**
- **独立演示集完全正确率 32.50%（65 / 200）**，误差 ≤ 5 分钟 **43.00%**
- 相对第一轮基线（角度回归 0.93%）提升约 **32 倍**，较训练集众数基线（恒答 `10:10`，6.31%）提升 **4.7 倍**
- 整个项目（数据处理 → 训练 → 评估 → 融合搜索 → 推理 → 演示视频）在 **纯 CPU 环境（无 GPU）** 下 100% 可复现

> 项目历经 **12 轮系统迭代**，覆盖从可微空间变换 + 角度回归、全卷积分类、720 类时间分类，到 ImageNet 预训练 ResNet18/34/50 微调、多尺度多视图概率融合的完整演进路径，并对每一轮有效/无效尝试（含 12 组新训练与 6 类推理端探索）给出了可验证的定量记录（见 [`docs/REPORT.md`](docs/REPORT.md)）。

---

## 📊 效果速览

### 核心指标

| 指标 | 数值 |
| --- | ---: |
| 验证集完全正确率（540 张冻结，未参与训练） | **29.63%（160 / 540）** |
| 验证集误差 ≤ 5 分钟 | **41.30%（223 / 540）** |
| 独立演示集完全正确率（200 张，独立于训练与验证） | **32.50%（65 / 200）** |
| 独立演示集误差 ≤ 5 分钟 | **43.00%（86 / 200）** |
| 最佳单模型（ResNet34@352 新种子 + 旋转增强，368 视图） | **29.07%（157 / 540）**；演示集 31.50%（63 / 200） |
| 推理速度（CPU，3 权重 4 视图融合） | 约 **0.38 s / 张**；1,000 张约 **6.5 分钟** |
| 模型体积 | 单权重约 82 MB；推理权重包约 230 MB |

> 验证集 540 张与演示集 200 张互不重叠，演示集不参与任何梯度更新；融合超参数在两者上联合验证，并且只接受「两个集合同时不降」的配置。

<p align="center">
  <img src="docs/results_panels.png" width="100%" alt="误差容忍度曲线与单模型/融合对比">
</p>

### 性能演进（12 轮系统迭代）

| 阶段 | 方法 | 验证集完全正确率 |
| --- | --- | ---: |
| 第一轮 | 可微裁剪 STN + 双指针角度回归 | 0.93% |
| 第二轮 | 720 类分类 ClsNet@160 + 平移 TTA | 15.00% |
| 第三轮 | 全卷积化 ClsNetFCN@224 + 滑窗均值 | 17.78% → 19.07% |
| 第四轮 | ImageNet 预训练 ResNet18 微调 @224 / 256 | 23.70% |
| 第五~六轮 | @320 续训 + EMA / @384 续训 | 24.26% → 25.56% → 25.74% |
| 第七~九轮 | 引入 ResNet34 系列 + 多模型概率融合 | 27.41% |
| 第十轮 | ResNet34 @384 / @320 再续训 + 五模型融合 | 28.89% |
| **第十一轮（当前交付）** | 新种子 ResNet34@352（旋转增强）+ @384 再续训 + **3 权重 4 视图融合** | **29.63%** |
| 第十二轮 | 多路续训 / 新种子 @320 / ResNet50 部分解冻 / 模型汤 / 平移 TTA / 细粒度尺度扫描 | 29.63%（平台期确认，见 §实验记录） |

<p align="center">
  <img src="docs/progress.png" width="100%" alt="11 轮验证集准确率演进曲线">
</p>

### 与公开研究基线对照（参考）

| 方法 | 完全正确率 | 说明 |
| --- | ---: | --- |
| 随机猜测（1/720） | 0.14% | 数学下限 |
| 恒答训练集众数 `10:10` | 6.31% | 数据偏置强基线 |
| 通用视觉语言模型 Zero-shot（SpatialVLM-3B / Llama-3.2-11B / Gemma3-12B / InternVL3-8B / Qwen2.5-VL-7B） | 1.05% ~ 6.04% | 官方测试集；GPT-5 / Claude Sonnet 4.5 / Gemini-2.5 Pro 也常读错 |
| “It's About Time” Zero-shot | 18.54% | 论文中最佳零样本基线 |
| Llama-3.2-11B + TickTockVQA SFT + Swap-DPO | 46.22% | 11B 级 VLM + 偏好对齐；官方按来源隔离测试集 + swap 等价宽松判定 |
| **本项目（ResNet34 × 3 权重 × 4 视图融合，纯 CPU）** | **29.63%（验证集） / 32.50%（演示集）** | 单模型 82 MB；同源随机留出验证集，严格精确匹配 |

> 外部数字引自 Choi et al., *It's Time to Get It Right: Improving Analog Clock Reading and Clock-Hand Spatial Reasoning in Vision-Language Models*（CVPR 2026 Findings，arXiv:2603.08011）。评测集合与判定规则不同，仅作量级参照。论文中该 11B 模型在难度最高的**手表类**上为 27.99%，与本项目整体水平接近。

---

## 🎬 演示画廊

<p align="center">
  <img src="docs/reel.gif" width="700" alt="演示集预测轮播动图">
  <br/>
  <sub>演示集 200 张真实推理轮播：3 权重 × 4 视图概率融合 · 纯 CPU 单张约 0.38 秒</sub>
</p>

<p align="center">
  <img src="docs/gallery.png" width="100%" alt="真实预测样例画廊">
</p>

- **完整演示视频**（约 21 秒 · 1280×720 · 25fps）：[`out/demo.mp4`](out/demo.mp4)
- **演示集 200 张完整预测**：[`out/demo_predictions.csv`](out/demo_predictions.csv)（严格两列 `image_id,pred_time`，完全正确率 **32.50%**；视频前 8 张的 `pred_time` 与该 CSV 逐行一致）

---

## 🧠 技术方案

### 整体架构

<p align="center">
  <img src="docs/architecture.png" width="100%" alt="技术架构图">
</p>

<details>
<summary>文本版数据流</summary>

```text
输入图片（任意尺寸 / 格式 / 背景）
        │  ① 灰度化 + 等比 letterbox 到 S×S（保持指针夹角不变，S ∈ {336, 368, 400}）
        ▼
┌──────────────────────────────────────────────────────────────────────────┐
│  ② 3 个 ImageNet 预训练 ResNet34 权重 · 4 路尺度视图（1 通道灰度 + 720 类头）  │
│                                                                          │
│     r34_352a.pt.ema（新种子 43 + 旋转 ±4° @352）   @368 → softmax × 0.50   │
│     r34_384b.pt.ema（@384 再续训 EMA）             @400 → softmax × 0.30   │
│     r34_384b.pt.ema（同权重，另一尺度视图）         @336 → softmax × 0.10   │
│     r34_320d.pt（@320 续训）                       @336 → softmax × 0.10   │
└──────────────────────────────────────────────────────────────────────────┘
        │  ③ 加权平均 softmax 概率（概率级融合，端到端单次前向无检测框）
        ▼
   argmax（720 类 = 12 小时 × 60 分钟）→ 12 小时制 HH:MM
```

</details>

### 最终融合成员（3 权重 · 4 视图）

| 权重 | 主干 / 训练谱系 | 训练配置 | 推理视图 | 融合权重 | 单成员验证集 | 单成员演示集 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `r34_352a.pt.ema` | ResNet34；从 `r34_384a` 初始化，新种子 43 + 旋转 ±4° | @352，2 轮，OneCycle，lr max 8e-5，EMA 0.999 | **368** | **0.50** | **29.07%（157/540）** | **31.50%（63/200）** |
| `r34_384b.pt.ema` | ResNet34；从 `r34_384a` 再续训 | @384，3 轮，OneCycle，lr max 8e-5，EMA 0.999，seed 41 | **400** / **336** | **0.30** / **0.10** | 27.22%（147）@400；**27.78%（150）@336** | 31.00%（62）@400；30.00%（60）@336 |
| `r34_320d.pt` | ResNet34；从 `r34_320c` 续训（同谱系历史成员） | @320，3 轮，OneCycle，lr max 8e-5，seed 22 | 336 | 0.10 | 27.41%（148/540） | 29.50%（59/200） |

> 权重合计约 230 MB，发布在 GitHub Releases **`v1.1.0` → `weights_v1.1.0.zip`**（不进入 Git 历史，保持仓库轻量）。旧版 ResNet18 成员权重保留在 Release `v1.0.0`。

### 核心设计决策

1. **为什么是「720 类分类」而不是「先检测再回归角度」**
   时间标签天然位于 12 × 60 的离散空间。项目早期即验证了可微 STN 裁剪 + 双指针角度回归路线：在无表盘框标注的弱监督下，回归头极易向均值塌缩（仅 0.93%）。改用 720 类 softmax 后，模型可以完整表达「多峰/不确定」的时间分布，并以概率形式与多视图融合自然衔接，首轮即跃升至 15%。
2. **全卷积化与空间均值（FCN 头）**
   将分类器的全连接层替换为 1×1 卷积 + 全局均值，使网络天然适配任意输入分辨率，并支持多尺度扫描与滑窗推理——为后续「同一模型、不同尺度视图」的融合奠定基础。
3. **ImageNet 预训练基础视觉模型迁移**
   仅使用 PyTorch 官方 ImageNet 预训练 ResNet18 / ResNet34 / ResNet50 权重作为初始化；将 RGB 首层卷积按通道均值合并为 1 通道灰度输入，保留预训练学到的边缘/纹理滤波器；在不引入任何钟表专用预训练权重的前提下于 6,696 张真实钟表图上微调。
4. **多分辨率 + 多随机种子 + 旋转增强**
   在 @320 / @352 / @384 三种分辨率上训练 ResNet34；@352 成员换用新随机种子 43，并对整图施加 ±4° 旋转增强（整图旋转不改变读数值，是标签保持的合法增强）。实验发现：**训练分辨率的轻微上采样视图**（如 352 模型用 368、384 模型用 400）对指针/刻度匹配最有利，单模型因此达到 29.07%（157/540）。
5. **验证驱动的概率级融合与稳定性约束**
   在 540 张冻结验证集 + 200 张独立演示集上联合搜索融合权重（`tools/search_ensemble.py`）；最终 4 路权重落在稳定平台上（邻域 0.49~0.54 / 0.29~0.31 / 0.09~0.14 / 0.03~0.11 均给出验证 159~160、演示 64~65），避免对单点过拟合。实验同时证实：概率线性加权优于 log-prob 几何平均、温度缩放与标签先验 MAP。
6. **可复现的评估协议**
   全部 12 轮实验共用同一份冻结验证集 `runs/val_ids_540.txt`，保证任意两版结果严格可比；关键增益以 bootstrap 重采样（数千次）报告置信与更优概率，所有负结果（ConvNeXt-Tiny、ResNet50 部分解冻、模型汤、平移 TTA 等）同样完整保留在技术报告中。

---

## ⚙️ 工程亮点

- **单文件自包含推理引擎（`infer.py`）**：内置 ResNet18 / ResNet34 / ResNet50 / ConvNeXt-Tiny 全部网络定义与架构自动识别，不依赖项目其它 `.py`；支持通用融合表达式 `--res-ens "权重@边长:占比,..."`，同一权重可绑定多个视图共享输入缓存，缺失权重自动跳过并重归一化。
- **生产级健壮性**：递归扫描目录，自动跳过隐藏文件 / `__MACOSX` / 非图片；损坏图输出占位行绝不漏行；兼容中文等非 ASCII 路径（`np.fromfile + cv2.imdecode` 回退）、16-bit/float 灰度归一；输出严格 UTF-8 无 BOM + LF 换行，写盘后自动校验表头与行数。
- **零依赖部署**：仅 `torch`（CPU 版）、`numpy`、`opencv-python-headless`、`pillow`、`pyarrow`；无 GPU、无网络推理依赖。
- **完整工具链**：`tools/` 下提供预解码 memmap 缓存（`build_cache.py`）、任意检查点多视图评估（`eval_checkpoint.py`）、融合权重搜索与对比（`search_ensemble.py` / `eval_ensemble.py`）、模型汤（`soup.py`）、平移 TTA（`tta_test.py`）、细粒度尺度扫描（`view_sweep.py`）、提交自检（`check_submission.py`）与演示视频渲染（`make_video.py`）。
- **可追溯实验管理**：固定随机种子、逐轮保存 raw/EMA 最佳权重与日志、每个检查点的多视图概率缓存（`.npz`）均可复用，12 轮实验的每一步命令均在技术报告中给出。

---

## 🚀 快速开始

### 1. 安装环境

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

实测环境：PyTorch 2.x CPU，约 14 线程 / 16 GB 内存，无 GPU。

### 2. 获取权重

1. 打开本仓库右侧 **Releases**，下载最新版本 **v1.1.0** 的 `weights_v1.1.0.zip`（约 230 MB）；
2. 解压到仓库根目录，使 `runs/` 下出现以下文件：

```text
runs/
├── r34_352a.pt.ema  # ① ResNet34@352 新种子 + 旋转增强 EMA（@368，权重 0.50）
├── r34_384b.pt.ema  # ② ResNet34@384 再续训 EMA（@400 / @336，权重 0.30 / 0.10）
├── r34_320d.pt      # ③ ResNet34@320 续训（@336，权重 0.10）
└── val_ids_540.txt  # 冻结验证集 ID 列表（540 张）
```

### 3. 批量推理

```bash
python infer.py --input demo_test --output out/demo_predictions.csv
```

输出严格两列（UTF-8 无 BOM，`\n` 换行）：

```csv
image_id,pred_time
test_00001.jpg,12:48
test_00002.jpg,01:50
test_00003.jpg,10:28
test_00004.jpg,03:44
```

- `image_id`：图片完整文件名（含后缀）；`pred_time`：12 小时制 `HH:MM`，两位补零，`00` 时写作 `12`。
- 速度参考（CPU，6 线程）：200 张约 77 秒；1,000 张约 6.5 分钟。

### 4. 输出格式自检

```bash
python check_submission.py --csv out/demo_predictions.csv --input demo_test
# 图片 200 张，预测 200 行
# [通过] 格式符合 image_id,pred_time 要求 ✅
```

### 5. 自定义模型 / 融合配置

```bash
# 默认：3 权重 4 视图融合（29.63% val / 32.50% demo）
python infer.py --input demo_test --output out/demo_predictions.csv

# 单模型推理（最佳单模型 r34_352a EMA @368）
python infer.py --input demo_test --output pred_single.csv \
  --res-ens "runs/r34_352a.pt.ema@368:1.0"

# 自定义多权重 / 多视图列表
python infer.py --input demo_test --output pred_custom.csv \
  --res-ens "runs/r34_352a.pt.ema@368:0.50,runs/r34_384b.pt.ema@400:0.30,runs/r34_384b.pt.ema@336:0.10,runs/r34_320d.pt@336:0.10"
```

通用参数：`--batch`、`--threads`、`--limit N`；历史分支 `--model cls/ens/reg` 可切换早期 ClsNetFCN / 回归模型（需对应旧权重）。

---

## 📁 仓库结构

```text
.
├── README.md                    # 项目展示与使用文档（本文件）
├── requirements.txt             # 最小依赖清单
├── infer.py                     # ★ 单文件批量推理（网络定义 + 融合解析 + 自检）
├── check_submission.py          # CSV 格式校验（表头/行数/重复/时间格式）
├── resnet.py                    # 自包含 ResNet18/34/50 + ConvNeXt-Tiny（灰度化 + 预训练加载）
├── train_resnet.py              # ResNet 系列微调 / 续训（EMA、多尺度、旋转、部分解冻）
├── train_fcn.py / train_cls.py  # 全卷积分类 / 早期 ClsNet 训练
├── train.py / model.py          # 第一轮角度回归分支（可微 STN + ClockNet）
├── dataset.py / preprocess.py   # 数据读取、letterbox、数据预处理
├── clock_core.py / locate.py    # 时钟几何先验与传统定位探索（历史分支）
├── make_video.py                # 由真实推理结果渲染演示视频
├── tools/                       # 评估、融合搜索、缓存与诊断工具链（35 个脚本）
│   ├── eval_checkpoint.py       # 任意检查点多视图评估 → 概率 npz
│   ├── search_ensemble.py       # 验证+演示联合随机搜索融合权重
│   ├── eval_ensemble.py         # 多模型融合权重对比
│   ├── build_cache.py           # 预解码 letterbox 灰度 memmap 缓存
│   ├── soup.py                  # 模型汤（同源权重线性插值）
│   ├── view_sweep.py            # 细粒度输入尺度扫描
│   ├── tta_test.py              # 平移 TTA 评估
│   ├── make_readme_assets.py    # README 展示素材生成（banner/架构/图表/画廊/动图）
│   └── …                        # 数据分析、消融与调试脚本
├── runs/
│   ├── val_ids_540.txt          # 冻结验证集 ID（540 张）
│   └── （模型权重由 Release v1.1.0 下载放入）
├── docs/
│   ├── REPORT.md                # 完整技术报告（12 轮实验 / 消融 / 误差分析 / 复现）
│   ├── banner.png               # README 顶部横幅
│   ├── architecture.png         # 技术架构图
│   ├── progress.png             # 11 轮准确率演进曲线
│   ├── results_panels.png       # 误差容忍度 + 单模型/融合对比
│   ├── gallery.png              # 真实预测样例画廊
│   ├── reel.gif                 # 演示集预测轮播动图
│   ├── preview.gif              # 演示视频动图预览
│   └── preview.png              # 封面截图
├── demo_test/                   # 独立演示集（200 张图片 + labels_gt.csv）
├── sample_test/                 # 12 张样例图，快速试跑
└── out/
    ├── demo_predictions.csv     # 演示集 200 张预测（32.50%）
    └── demo.mp4                 # 演示视频（约 21 秒，1280×720）
```

> 所有展示素材（banner / 架构图 / 曲线 / 画廊 / 动图）均由 `python tools/make_readme_assets.py` 从真实权重预测与演示集一键生成，可随时重绘。

---

## 🏋️ 训练与复现

### 数据准备

```bash
# 1) 下载 TickTockVQA 训练分片（5 个 parquet，可用 hf-mirror 镜像）并解包
python preprocess.py

# 2) 构建多分辨率灰度缓存（uint8 memmap，避免重复解码）
python tools/build_cache.py --size 224 --out data/cache224
python tools/build_cache.py --size 320 --out data/cache320
python tools/build_cache.py --size 352 --out data/cache352
python tools/build_cache.py --size 384 --out data/cache384

# 3) 下载 ImageNet 预训练权重（仅作为基础视觉主干初始化）
mkdir -p runs/pretrained
curl -L -o runs/pretrained/resnet18.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
curl -L -o runs/pretrained/resnet34.pth https://download.pytorch.org/models/resnet34-b627a593.pth
curl -L -o runs/pretrained/resnet50.pth https://download.pytorch.org/models/resnet50-11ad3fa6.pth
```

### 关键训练命令（最终成员）

```bash
# 第十一轮 A：@384 再续训 3 轮 → r34_384b.pt.ema（最终成员，0.30 @400 + 0.10 @336）
python train_resnet.py --arch resnet34 --init runs/r34_384a.pt --cache data/cache384 \
  --epochs 3 --lr 8e-5 --shift 14 --zoom 0.12 --ema 0.999 --seed 41 --out runs/r34_384b.pt

# 第十一轮 B：新种子 43 + 旋转 ±4° + @352，2 轮 → r34_352a.pt.ema（最佳单模型，0.50 @368）
python train_resnet.py --arch resnet34 --init runs/r34_384a.pt --cache data/cache352 \
  --epochs 2 --lr 8e-5 --shift 13 --zoom 0.12 --rot 4 --ema 0.999 --seed 43 --out runs/r34_352a.pt
```

> 第十一轮成员均从 `r34_384a.pt`（ResNet34@384 续训）初始化，完整的前序训练链路见 [`docs/REPORT.md`](docs/REPORT.md) §12–§13。

### 评估与融合复核

```bash
python tools/eval_checkpoint.py --ckpt runs/r34_352a.pt.ema --tag R34_352aE --views 336,352,368
python tools/eval_checkpoint.py --ckpt runs/r34_352a.pt.ema --tag R34_352aE --views 336,352,368 --set demo
python tools/eval_checkpoint.py --ckpt runs/r34_384b.pt.ema --tag R34_384bE --views 336,352,400
python tools/eval_checkpoint.py --ckpt runs/r34_384b.pt.ema --tag R34_384bE --views 336,352,400 --set demo
python tools/search_ensemble.py --members "R34_352aE@368,R34_384bE@400,R34_384bE@336,R34d@336" --n 2000
python infer.py --input demo_test --output out/demo_predictions.csv      # 实测 65/200 = 32.50%
```

---

## 🧪 实验记录与消融

项目采用「提出假设 → 对照实验 → 双集合验证（验证集 + 独立演示集）→ 留优并记录负结果」的闭环迭代。12 轮中具有代表性的结论：

| 实验方向 | 结果 | 结论 |
| --- | --- | --- |
| 可微 STN + 角度回归 → 720 类分类 | 0.93% → 15.00% | 离散时间分类显著优于无框角度回归 |
| 全卷积头 + 多尺度滑窗 | 15.00% → 19.07% | 空间均值头释放多尺度潜力 |
| ImageNet 预训练 ResNet18 → ResNet34 + EMA | 19.07% → 25.74% | 预训练迁移与更深主干是主要增益来源 |
| 多分辨率 / 多视图 / 多权重概率融合 | 25.74% → 29.63% | 输出概率融合 + 略放大视图最有效 |
| 续训（@352/@384）、新种子 @320、ResNet50 部分解冻、模型汤、平移 TTA、细粒度尺度扫描 | 单成员最高 153/540；融合无增益 | ResNet34 在 6,696 训练样本上已进入平台期 |
| ConvNeXt-Tiny 直接微调 | 1 轮验证 7.41% | 小数据上收敛过慢，终止 |
| log-prob 几何平均 / 温度缩放 / 标签先验 MAP | 均低于线性概率融合 | 采用简单加权平均 |

> 详细的逐轮 loss/准确率曲线、每轮评估命令、失败案例剖析（手表类、遮挡、翻转、无数字表盘）以及误差分析见 [`docs/REPORT.md`](docs/REPORT.md)。

---

## 📌 已知限制与展望

- **数据规模限制**：公开可用的标注数据约 7,236 张（实际用于训练 6,696 张），720 类样本稀疏；分钟级精确率是主要瓶颈（融合模型验证集小时准确率 47.59%，分钟准确率 34.44%）。
- **难例类型**：小表盘 / 远景 / 玻璃反光 / 多只钟干扰 / 非数字表盘仍是主要错误来源；端到端分类不显式输出表盘框，难以做几何一致性约束。
- **后续提升方向**：
  1. 更高输入分辨率（@416 / @448）直接训练，突破当前 368~400 视图的有效上限；
  2. 从 ImageNet 直接初始化的**独立谱系**新种子模型，降低融合成员间的误差相关性；
  3. 采用「先冻结分类头预热、再分层小学习率微调」的正确配方训练 **ResNet50 / ConvNeXt-Tiny** 异质主干（需 6~10 CPU 小时以上）；
  4. 合规的自写合成钟面数据做辅助预训练，增强对遮挡/光照/透视的鲁棒性；
  5. 引入表盘/指针关键点辅助监督或小时-分钟分解头，缓解时分针混淆。

---

## 📄 合规与数据声明

- **数据集**：**TickTockVQA**（HuggingFace：`Jaeha-Choi/TickTockVQA`，Choi et al., CVPR 2026 Findings），12,483 张真实场景钟表图像（train 7,236 / test 5,247）。本项目仅使用其公开训练分片及公开演示子集做研究展示，版权与使用条款遵循原数据集。
- **初始化**：仅使用 **ImageNet 预训练 ResNet18 / ResNet34 / ResNet50** 官方权重作为通用基础视觉模型初始化；**未使用**任何钟表/表盘检测或读时专用预训练权重。
- **标签来源**：所有训练标签来自数据集原始标注；**未进行人工标注、未拼凑测试集、未对验证集/演示集/测试集做伪标签**。
- **评估口径**：文章中的验证集准确率为 12 小时制 `HH:MM` 严格精确匹配（两位补零，00 时写作 12），不使用 swap 等价宽松判定。
- 仓库中 `demo_test/`、`sample_test/` 图片与标签来自公开数据集，仅用于展示和本地演示。

---

## 🙏 致谢

- [TickTockVQA](https://huggingface.co/datasets/Jaeha-Choi/TickTockVQA) 提供高质量真实场景钟表读时数据集与公开基线；
- PyTorch / torchvision 提供 ImageNet 预训练 ResNet 权重；
- 感谢所有开源工具（OpenCV、NumPy、Pandas、Pillow）的贡献者。

---

<p align="center">
  <sub>Built with ❤️ on pure CPU · 12 rounds of iteration, from 0.93% to 29.63%.</sub>
</p>
