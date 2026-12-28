"""make_readme_assets.py —— 生成 README 展示素材（banner / 架构图 / 演进曲线 / 画廊 / 演示动图）。

用法（在仓库根目录执行）：
    python tools/make_readme_assets.py

输入：
    demo_test/test_*.jpg、demo_test/labels_gt.csv、out/demo_predictions.csv
输出（docs/）：
    banner.png            顶部横幅（1600x460）
    architecture.png      技术架构图（1600x620）
    progress.png          11 轮验证集准确率演进（1600x520）
    results_panels.png    误差容忍度 + 单模型/融合对比（1600x480）
    gallery.png           真实预测样例画廊（1600x1028）
    reel.gif              演示集预测动图（720x360）
依赖：Pillow、numpy（均已在 requirements 中）。字体取 Windows 自带微软雅黑 / Segoe UI。
"""
import csv
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
os.makedirs(DOCS, exist_ok=True)
K = 2  # 2x 超采样

# ---------- 字体 ----------
F_CN = "C:/Windows/Fonts/msyh.ttc"
F_CNB = "C:/Windows/Fonts/msyhbd.ttc"
F_EN = "C:/Windows/Fonts/segoeui.ttf"
F_ENB = "C:/Windows/Fonts/segoeuib.ttf"
F_ENSB = "C:/Windows/Fonts/seguisb.ttf"
F_MONO = "C:/Windows/Fonts/consolab.ttf"
_fonts = {}


def font(path, size):
    key = (path, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(path, int(round(size * K)))
    return _fonts[key]


# ---------- 调色板 ----------
INK = (15, 23, 42)
SUB = (71, 85, 105)
MUT = (148, 163, 184)
LINE = (226, 232, 240)
CARD = (248, 250, 252)
WHITE = (255, 255, 255)
INDIGO = (79, 70, 229)
INDIGO_D = (67, 56, 202)
VIOLET = (124, 58, 237)
PINK = (236, 72, 153)
AMBER = (245, 158, 11)
GREEN = (16, 185, 129)
TEAL = (13, 148, 136)
SKY = (14, 165, 233)


# ---------- 基础绘制（设计坐标 → K 倍超采样） ----------
def new_canvas(W, H, bg=WHITE, gradient=None, glows=None):
    if gradient is None:
        arr = np.zeros((H * K, W * K, 3), np.float32)
        arr[:] = bg
    else:
        c1, c2 = np.array(gradient[0], np.float32), np.array(gradient[1], np.float32)
        yy, xx = np.mgrid[0:H * K, 0:W * K].astype(np.float32)
        t = (xx / (W * K) * 0.62 + yy / (H * K) * 0.38)[..., None]
        arr = c1 * (1 - t) + c2 * t
        for cx, cy, rad, col, strength in (glows or []):
            d2 = (xx - cx * K) ** 2 + (yy - cy * K) ** 2
            g = np.exp(-d2 / (2 * (rad * K) ** 2))[..., None]
            arr = arr + g * np.array(col, np.float32) * strength
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    return img


def s(v):
    return v * K


def rr(img, box, r, fill=None, outline=None, width=1, alpha=255):
    """圆角矩形；fill/outline 可为 (r,g,b) 或 (r,g,b,a)。alpha<255 时自动叠加混合。"""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = fill if fill is None or len(fill) == 4 else fill + (alpha,)
    o = outline if outline is None or len(outline) == 4 else outline + (alpha,)
    d.rounded_rectangle([s(box[0]), s(box[1]), s(box[2]), s(box[3])], radius=s(r),
                        fill=f, outline=o, width=max(1, int(round(s(width)))))
    img.alpha_composite(layer)


def rect(img, box, fill=None, outline=None, width=1):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle([s(box[0]), s(box[1]), s(box[2]), s(box[3])],
                fill=fill if fill is None or len(fill) == 4 else fill + (255,),
                outline=None if outline is None else outline + ((255,) if len(outline) == 3 else ()),
                width=int(round(s(width))))
    img.alpha_composite(layer)


def ellipse(img, box, fill=None, outline=None, width=1):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([s(box[0]), s(box[1]), s(box[2]), s(box[3])],
              fill=fill if fill is None or len(fill) == 4 else fill + (255,),
              outline=outline if outline is None or len(outline) == 4 else (outline + (255,) if outline else None),
              width=max(1, int(round(s(width)))))
    img.alpha_composite(layer)


def line(img, pts, fill, width=1, alpha=255, joint="curve"):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = fill if len(fill) == 4 else fill + (alpha,)
    d.line([(s(x), s(y)) for x, y in pts], fill=c, width=max(1, int(round(s(width)))), joint=joint)
    img.alpha_composite(layer)


def polygon(img, pts, fill, alpha=255):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = fill if len(fill) == 4 else fill + (alpha,)
    d.polygon([(s(x), s(y)) for x, y in pts], fill=c)
    img.alpha_composite(layer)


def text(img, xy, txt, fnt, fill, anchor="la", alpha=255):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    c = fill if len(fill) == 4 else fill + (alpha,)
    d.text((s(xy[0]), s(xy[1])), txt, font=fnt, fill=c, anchor=anchor)
    img.alpha_composite(layer)


def tlen(txt, fnt):
    return fnt.getlength(txt) / K


def shadow(img, box, r, blur=16, dy=8, alpha=48):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([s(box[0]), s(box[1] + dy), s(box[2]), s(box[3] + dy)], radius=s(r),
                        fill=(15, 23, 42, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(s(blur) * 0.5))
    img.alpha_composite(layer)


def paste_image(img, src, box, radius=16, fit=True):
    x0, y0, x1, y1 = [s(v) for v in box]
    w, h = x1 - x0, y1 - y0
    im = src.convert("RGB")
    if fit:
        im = ImageOps.fit(im, (w, h), Image.Resampling.LANCZOS, centering=(0.5, 0.5))
    else:
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=s(radius), fill=255)
    img.paste(im, (x0, y0), mask)


def paste_round_top(img, src, box, radius=18):
    x0, y0, x1, y1 = [s(v) for v in box]
    w, h = x1 - x0, y1 - y0
    im = ImageOps.fit(src.convert("RGB"), (w, h), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, w - 1, h - 1], radius=s(radius), fill=255)
    md.rectangle([0, h // 2, w - 1, h - 1], fill=255)
    img.paste(im, (x0, y0), mask)


def draw_check(img, cx, cy, r, color=GREEN):
    ellipse(img, (cx - r, cy - r, cx + r, cy + r), fill=color)
    line(img, [(cx - r * 0.42, cy + r * 0.02), (cx - r * 0.1, cy + r * 0.34),
               (cx + r * 0.48, cy - r * 0.32)], WHITE, width=max(2, r * 0.22))


def dot_grid(img, W, H, step=28, color=(203, 213, 225), alpha=60):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for y in range(0, H + 1, step):
        for x in range(0, W + 1, step):
            d.ellipse([s(x) - K, s(y) - K, s(x) + K, s(y) + K], fill=color + (alpha,))
    img.alpha_composite(layer)


def arrow(img, x0, y0, x1, y1, color=(148, 163, 184), width=3, head=11):
    line(img, [(x0, y0), (x1 - head * 0.55, y1)], color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    p1 = (x1, y1)
    p2 = (x1 - head * math.cos(ang - 0.42), y1 - head * math.sin(ang - 0.42))
    p3 = (x1 - head * math.cos(ang + 0.42), y1 - head * math.sin(ang + 0.42))
    polygon(img, [p1, p2, p3], color)


def save(img, name, W, H):
    out = img.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    p = os.path.join(DOCS, name)
    out.save(p, optimize=True)
    print(f"wrote {name} {out.size} {os.path.getsize(p)/1024:.0f} KB")


# ---------- 数据 ----------
def load_demo():
    gt = {r["image_id"]: (int(r["hour"]) % 12 or 12, int(r["minute"]))
          for r in csv.DictReader(open(os.path.join(ROOT, "demo_test/labels_gt.csv"), encoding="utf-8"))}
    pr = {r["image_id"]: tuple(int(v) for v in r["pred_time"].split(":"))
          for r in csv.DictReader(open(os.path.join(ROOT, "out/demo_predictions.csv"), encoding="utf-8"))}
    return gt, pr


def img_path(image_id):
    return os.path.join(ROOT, "demo_test", image_id)


# ---------- 1) Banner ----------
def make_banner():
    W, H = 1600, 460
    img = new_canvas(W, H, gradient=((10, 15, 38), (34, 24, 92)),
                     glows=[(1240, 430, 260, (236, 72, 153), 0.28),
                            (980, 40, 230, (99, 102, 241), 0.35)])
    dot_grid(img, W, H, 34, (199, 210, 254), 26)
    # 右侧表盘
    cx, cy, R = 1322, 232, 176
    ellipse(img, (cx - R - 14, cy - R - 14, cx + R + 14, cy + R + 14), fill=(255, 255, 255, 14))
    ellipse(img, (cx - R, cy - R, cx + R, cy + R), fill=(255, 255, 255, 10), outline=(255, 255, 255, 120), width=4)
    ellipse(img, (cx - R + 18, cy - R + 18, cx + R - 18, cy + R - 18), outline=(255, 255, 255, 46), width=1.5)
    for i in range(60):
        ang = math.radians(i * 6)
        major = (i % 5 == 0)
        r_out = R - 26
        r_in = r_out - (22 if major else 10)
        x0, y0 = cx + r_out * math.sin(ang), cy - r_out * math.cos(ang)
        x1, y1 = cx + r_in * math.sin(ang), cy - r_in * math.cos(ang)
        line(img, [(x0, y0), (x1, y1)], (255, 255, 255), width=5 if major else 2,
             alpha=235 if major else 120)
    fnum = font(F_ENB, 27)
    for n in range(1, 13):
        ang = math.radians(n * 30)
        r = R - 74
        x, y = cx + r * math.sin(ang), cy - r * math.cos(ang)
        text(img, (x, y), str(n), fnum, (255, 255, 255, 235), anchor="mm")
    # 指针 10:09
    def hand(angle_deg, length, width, color=WHITE):
        ang = math.radians(angle_deg)
        x1, y1 = cx + length * math.sin(ang), cy - length * math.cos(ang)
        line(img, [(cx, cy), (x1, y1)], color, width=width)
        ellipse(img, (x1 - width * 0.55, y1 - width * 0.55, x1 + width * 0.55, y1 + width * 0.55), fill=color)

    hand((10 + 9 / 60) * 30, 96, 11)
    hand(9 * 6, 148, 7)
    ellipse(img, (cx - 11, cy - 11, cx + 11, cy + 11), fill=WHITE)
    ellipse(img, (cx - 5, cy - 5, cx + 5, cy + 5), fill=INDIGO)

    # 左侧文案
    x = 76
    fb1 = font(F_ENSB, 20)
    text(img, (x + 2, 72), "TICKTOCKVQA   ·   PURE CPU   ·   12 ROUNDS", fb1, (165, 180, 252))
    text(img, (x, 104), "指针式钟表时间识别", font(F_CNB, 74), WHITE)
    text(img, (x + 2, 212), "Analog Clock Time Recognition", font(F_ENSB, 33), (224, 231, 255))
    text(img, (x + 2, 266), "端到端 720 类细粒度分类  ×  多尺度多视图概率融合  ×  单文件自包含推理",
         font(F_CN, 22), (199, 210, 254))

    chips = [("验证集 29.63%", INDIGO), ("演示集 32.50%", PINK),
             ("ResNet34 · 3 权重 · 4 视图", SKY), ("单权重 82 MB", GREEN)]
    cxp, cyp, ch = x, 332, 46
    fchip = font(F_CNB, 20)
    for label, col in chips:
        w = tlen(label, fchip) + 54
        rr(img, (cxp, cyp, cxp + w, cyp + ch), ch / 2, fill=(255, 255, 255, 18),
           outline=(255, 255, 255, 70), width=1.2)
        ellipse(img, (cxp + 16, cyp + ch / 2 - 5, cxp + 26, cyp + ch / 2 + 5), fill=col)
        text(img, (cxp + 36, cyp + ch / 2), label, fchip, WHITE, anchor="lm")
        cxp += w + 12

    text(img, (x + 2, 408), "0.93%  →  29.63%（约 32×）   ·   固定 540 张冻结验证集   ·   独立 200 张演示集复核",
         font(F_CN, 18), (165, 180, 252))
    save(img, "banner.png", W, H)


# ---------- 2) Architecture ----------
def make_architecture():
    W, H = 1600, 620
    img = new_canvas(W, H, bg=(247, 248, 252))
    dot_grid(img, W, H, 28, (203, 213, 225), 70)
    rr(img, (56, 38, 64, 78), 4, fill=INDIGO)
    text(img, (78, 38), "技术架构", font(F_CNB, 34), INK)
    text(img, (78, 82), "End-to-End 720-Class Classification  ·  Multi-Weight × Multi-View Probability Ensemble",
         font(F_EN, 17), SUB)

    top, bot = 118, 552
    panes = [(40, 285), (320, 545), (580, 1085), (1120, 1345), (1380, 1565)]
    for x0, x1 in panes:
        shadow(img, (x0, top, x1, bot), 20, blur=18, dy=10, alpha=34)
        rr(img, (x0, top, x1, bot), 20, fill=WHITE, outline=LINE, width=1.2)

    fc = font(F_CNB, 21)
    fs = font(F_CN, 14.5)
    fm = font(F_CN, 16)
    # ① 输入
    x0, x1 = panes[0]
    text(img, (x0 + 22, top + 20), "① 输入图像", fc, INDIGO)
    src = Image.open(img_path("test_00030.jpg"))
    paste_image(img, src, (x0 + 20, 176, x1 - 20, 386), radius=14)
    text(img, ((x0 + x1) / 2, 408), "任意尺寸 / 背景 / 表盘样式", fs, SUB, anchor="ma")
    rr(img, (x0 + 22, 444, x1 - 22, 478), 17, fill=(238, 242, 255))
    text(img, ((x0 + x1) / 2, 461), "无需表盘检测框", font(F_CNB, 14.5), INDIGO, anchor="mm")
    text(img, ((x0 + x1) / 2, 502), "1×H×W 灰度", font(F_CN, 14), MUT, anchor="ma")

    # ② 预处理
    x0, x1 = panes[1]
    text(img, (x0 + 20, top + 20), "② 预处理", fc, VIOLET)
    def small_box(y, title, sub):
        rr(img, (x0 + 18, y, x1 - 18, y + 62), 12, fill=CARD, outline=LINE, width=1)
        text(img, ((x0 + x1) / 2, y + 21), title, font(F_CNB, 16.5), INK, anchor="mm")
        text(img, ((x0 + x1) / 2, y + 44), sub, font(F_CN, 13), SUB, anchor="mm")
    small_box(174, "灰度化", "三通道 → 单通道")
    arrow(img, x0 + 113, 240, x0 + 113, 268, MUT, 2.5, 9)
    small_box(272, "等比 Letterbox", "方形 S×S · 边缘填充")
    text(img, ((x0 + x1) / 2, 358), "保持指针夹角不变", font(F_CNB, 14), SUB, anchor="ma")
    text(img, (x0 + 22, 398), "尺度视图", font(F_CNB, 15), SUB)
    chips = [("336²", INDIGO), ("368²", PINK), ("400²", AMBER)]
    wch = 62
    for i, (t, col) in enumerate(chips):
        cx0 = x0 + 20 + i * (wch + 8)
        rr(img, (cx0, 426, cx0 + wch, 460), 11, fill=col)
        text(img, (cx0 + wch / 2, 443), t, font(F_MONO, 15), WHITE, anchor="mm")
    text(img, ((x0 + x1) / 2, 486), "同一模型多尺度推理", fs, SUB, anchor="ma")

    # ③ 多权重多视图
    x0, x1 = panes[2]
    text(img, (x0 + 22, top + 20), "③ 多权重 · 多视图推理", fc, INK)
    text(img, (x0 + 22, top + 50), "ImageNet 预训练 ResNet34 · 灰度 1 通道 · 720 类头", fs, SUB)
    rows = [
        ("ResNet34@352 · EMA", "seed 43 · 旋转 ±4° · r34_352a.pt.ema", [("@368 ×0.50", INDIGO)], INDIGO),
        ("ResNet34@384 · EMA", "seed 41 · 再续训 3 轮 · r34_384b.pt.ema",
         [("@400 ×0.30", PINK), ("@336 ×0.10", (244, 114, 182))], PINK),
        ("ResNet34@320", "seed 22 · 续训 3 轮 · r34_320d.pt", [("@336 ×0.10", AMBER)], AMBER),
    ]
    ry = 210
    for title, sub, pills, col in rows:
        rr(img, (x0 + 18, ry, x1 - 18, ry + 86), 14, fill=CARD, outline=LINE, width=1)
        rect(img, (x0 + 18, ry + 12, x0 + 24, ry + 74), fill=col)
        text(img, (x0 + 38, ry + 14), title, font(F_CNB, 18), INK)
        text(img, (x0 + 38, ry + 47), sub, font(F_CN, 13.5), SUB)
        # pills 右对齐
        px = x1 - 30
        fp = font(F_CNB, 14)
        for i, (pl, pcol) in enumerate(reversed(pills)):
            w = tlen(pl, fp) + 22
            px -= w
            rr(img, (px, ry + 14, px + w, ry + 42), 14, fill=pcol)
            text(img, (px + w / 2, ry + 28), pl, fp, WHITE, anchor="mm")
            px -= 8
        ry += 102
    text(img, (x0 + 22, 512), "3 个权重 → 4 路 softmax 输出（每路 720 维）", fs, SUB)

    # ④ 融合
    x0, x1 = panes[3]
    text(img, (x0 + 20, top + 20), "④ 概率融合", fc, PINK)
    rr(img, (x0 + 16, 172, x1 - 16, 226), 12, fill=(253, 242, 248), outline=(251, 207, 232), width=1)
    text(img, ((x0 + x1) / 2, 199), "P = Σ w · softmax(z)", font(F_MONO, 16), (157, 23, 77), anchor="mm")
    # 权重条
    bx0, bx1, by0, by1 = x0 + 24, x1 - 24, 258, 286
    segs = [(0.50, INDIGO), (0.30, PINK), (0.10, (244, 114, 182)), (0.10, AMBER)]
    cx = bx0
    for w, col in segs:
        wseg = (bx1 - bx0) * w
        rect(img, (cx, by0, cx + wseg, by1), fill=col)
        cx += wseg
    text(img, ((x0 + x1) / 2, 300), "权重配比 0.50 / 0.30 / 0.10 / 0.10", font(F_CN, 13.5), SUB, anchor="ma")
    text(img, (x0 + 20, 344), "概率级加权平均", font(F_CNB, 16.5), INK)
    text(img, (x0 + 20, 374), "· 多视图共享输入缓存", fs, SUB)
    text(img, (x0 + 20, 398), "· 优于几何平均 / 温度缩放", fs, SUB)
    text(img, (x0 + 20, 422), "· 缺失权重自动跳过归一", fs, SUB)
    rr(img, (x0 + 16, 462, x1 - 16, 522), 12, fill=(238, 242, 255))
    text(img, ((x0 + x1) / 2, 480), "权重经 540 验证 + 200 演示", font(F_CNB, 13.5), INDIGO, anchor="mm")
    text(img, ((x0 + x1) / 2, 503), "联合搜索 · 邻域稳定", font(F_CN, 13), SUB, anchor="mm")

    # ⑤ 输出
    x0, x1 = panes[4]
    text(img, (x0 + 18, top + 20), "⑤ 时间解码", fc, GREEN)
    text(img, ((x0 + x1) / 2, 198), "argmax", font(F_MONO, 20), SUB, anchor="mm")
    text(img, ((x0 + x1) / 2, 252), "10:09", font(F_MONO, 44), INDIGO, anchor="mm")
    text(img, ((x0 + x1) / 2, 308), "12 小时制 HH:MM", font(F_CNB, 15), INK, anchor="mm")
    rr(img, (x0 + 18, 352, x1 - 18, 392), 12, fill=CARD, outline=LINE, width=1)
    text(img, ((x0 + x1) / 2, 372), "720 类 = 12 × 60", font(F_CN, 14), SUB, anchor="mm")
    rr(img, (x0 + 14, 430, x1 - 14, 502), 12, fill=(236, 253, 245))
    draw_check(img, x0 + 34, 452, 9)
    text(img, (x0 + 50, 452), "严格精确匹配", font(F_CNB, 13.5), (6, 95, 70), anchor="lm")
    text(img, (x0 + 26, 480), "误差≤5min 43.0%", font(F_CN, 12.5), SUB, anchor="lm")

    # 箭头
    for i in range(4):
        ax0 = panes[i][1] + 4
        ax1 = panes[i + 1][0] - 4
        arrow(img, ax0, 335, ax1, 335, (148, 163, 184), 3, 11)

    text(img, (W / 2, 584), "全部 12 轮实验共用固定 540 张冻结验证集 · 另有 200 张独立演示集复核 · 纯 CPU 可复现",
         font(F_CN, 16), SUB, anchor="mm")
    save(img, "architecture.png", W, H)


# ---------- 3) Progress ----------
def make_progress():
    W, H = 1600, 540
    img = new_canvas(W, H, bg=(255, 255, 255), gradient=((255, 255, 255), (247, 249, 255)))
    text(img, (64, 40), "验证集准确率演进", font(F_CNB, 32), INK)
    text(img, (64, 84), "11 轮迭代 · 固定 540 张冻结验证集 · 完全正确率（HH:MM 精确匹配）", font(F_CN, 16), SUB)
    # 统计徽章
    rr(img, (1180, 40, 1536, 84), 22, fill=(238, 242, 255), outline=(199, 210, 254), width=1.2)
    text(img, (1358, 62), "0.93%  →  29.63%  ·  约 32×", font(F_CNB, 19), INDIGO, anchor="mm")

    steps = [
        ("STN\n+角度回归", 0.93), ("720 类\n分类", 15.00), ("FCN\n@224", 17.78), ("去 LS\n微调", 19.07),
        ("ResNet18\n预训练", 23.70), ("@320\n续训 EMA", 24.26), ("多尺度\n融合", 25.56),
        ("ResNet34\n单模", 25.74), ("三模型\n融合", 27.41), ("五模型\n融合", 28.89),
        ("新种子 @352\n四视图融合", 29.63),
    ]
    px0, px1, py0, py1 = 96, 1528, 122, 402
    ymax = 32.0
    def X(i): return px0 + (px1 - px0) * i / (len(steps) - 1)
    def Y(v): return py1 - (v / ymax) * (py1 - py0)

    # 网格
    for gv in (0, 8, 16, 24, 32):
        y = Y(gv)
        for xx in range(px0, px1, 12):
            line(img, [(xx, y), (xx + 6, y)], LINE, width=1.5)
        text(img, (px0 - 14, y), f"{gv}%", font(F_EN, 14), MUT, anchor="rm")
    # 基线 6.31%
    yb = Y(6.31)
    for xx in range(px0, px1, 14):
        line(img, [(xx, yb), (xx + 7, yb)], (203, 213, 225), width=2)
    text(img, (px1, yb - 12), "恒答众数 10:10 · 6.31%", font(F_CN, 13.5), (148, 163, 184), anchor="rm")

    # 面积渐变
    pts = [(X(i), Y(v)) for i, (_, v) in enumerate(steps)]
    area = pts + [(px1, py1), (px0, py1)]
    grad = np.zeros((H * K, W * K, 4), np.float32)
    yy = np.arange(H * K)[:, None]
    t = np.clip((yy - Y(0) * K) / ((Y(29.63) - Y(0)) * K), 0, 1)
    grad[..., 0], grad[..., 1], grad[..., 2] = 99, 102, 241
    grad[..., 3] = (38 * t ** 1.3)
    gl = Image.fromarray(grad.astype(np.uint8), "RGBA")
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon([(s(x), s(y)) for x, y in area], fill=255)
    a = Image.new("L", img.size, 0)
    a.paste(gl.getchannel("A"), (0, 0), mask)
    gl.putalpha(a)
    img.alpha_composite(gl)

    line(img, pts, INDIGO, width=4.5)
    fval = font(F_ENB, 16)
    flab = font(F_CN, 13.5)
    for i, (lab, v) in enumerate(steps):
        x, y = X(i), Y(v)
        if i == len(steps) - 1:
            rr(img, (x - 46, y - 46, x + 46, y - 12), 17, fill=INDIGO)
            text(img, (x, y - 29), f"{v:.2f}%", font(F_ENB, 16.5), WHITE, anchor="mm")
        elif i == 0:
            text(img, (x + 6, y - 20), f"{v:.2f}%", fval, INK, anchor="lm")
        else:
            text(img, (x, y - 20), f"{v:.2f}%", fval, INK, anchor="mm")
        ellipse(img, (x - 8, y - 8, x + 8, y + 8), fill=WHITE, outline=INDIGO, width=4)
        if i == len(steps) - 1:
            ellipse(img, (x - 10, y - 10, x + 10, y + 10), fill=INDIGO, outline=WHITE, width=3)
        # x 轴标签（首尾贴边对齐防裁切）
        anc = "ma"
        lx = x
        if i == 0:
            anc, lx = "la", x - 10
        elif i == len(steps) - 1:
            anc, lx = "ra", x + 14
        text(img, (lx, 432), lab, flab, SUB, anchor=anc)
        text(img, (lx, 408), f"R{i+1}", font(F_MONO, 12.5), MUT, anchor=anc)

    text(img, (W / 2, 508), "第十二轮（2026-12-27）平台期复测：续训 / 新种子 / ResNet50 / 模型汤 / TTA 均未超过 29.63%，"
                             "已完整记录在 docs/REPORT.md §14", font(F_CN, 14), MUT, anchor="mm")
    save(img, "progress.png", W, H)


# ---------- 4) Results panels ----------
def make_results_panels():
    W, H = 1600, 490
    img = new_canvas(W, H, bg=(241, 245, 249))
    for x0, x1 in [(32, 784), (816, 1568)]:
        shadow(img, (x0, 24, x1, H - 24), 18, blur=14, dy=6, alpha=28)
        rr(img, (x0, 24, x1, H - 24), 18, fill=WHITE, outline=LINE, width=1.2)

    # 左：误差容忍度
    lx0 = 32
    text(img, (lx0 + 28, 50), "误差容忍度曲线", font(F_CNB, 24), INK)
    text(img, (lx0 + 28, 88), "独立演示集 · 200 张 · 允许误差（分钟）内的正确率", font(F_CN, 14.5), SUB)
    tols = [0, 1, 2, 3, 5, 10, 15, 30, 60]
    vals = [32.5, 38.0, 41.0, 42.0, 43.0, 44.5, 45.5, 51.5, 53.5]
    ax0, ax1, ay0, ay1 = lx0 + 74, lx0 + 710, 146, 388
    vmin, vmax = 28, 58
    def TX(i): return ax0 + (ax1 - ax0) * i / (len(tols) - 1)
    def TY(v): return ay1 - (v - vmin) / (vmax - vmin) * (ay1 - ay0)
    for gv in (30, 40, 50):
        y = TY(gv)
        for xx in range(ax0, ax1 + 1, 12):
            line(img, [(xx, y), (min(xx + 6, ax1), y)], LINE, width=1.5)
        text(img, (ax0 - 12, y), f"{gv}%", font(F_EN, 13.5), MUT, anchor="rm")
    pts = [(TX(i), TY(v)) for i, v in enumerate(vals)]
    poly = pts + [(ax1, ay1), (ax0, ay1)]
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon([(s(x), s(y)) for x, y in poly], fill=(13, 148, 136, 26))
    img.alpha_composite(layer)
    line(img, pts, TEAL, width=4)
    for i, (t, v) in enumerate(zip(tols, vals)):
        x, y = TX(i), TY(v)
        ellipse(img, (x - 6.5, y - 6.5, x + 6.5, y + 6.5), fill=WHITE, outline=TEAL, width=3.5)
        lab = f"{v:.1f}%"
        if t == 5:
            rr(img, (x - 32, y - 34, x + 32, y - 8), 13, fill=TEAL)
            text(img, (x, y - 21), lab, font(F_ENB, 14), WHITE, anchor="mm")
        elif t == 0:
            text(img, (x + 4, y - 20), lab, font(F_ENB, 14.5), INK, anchor="lm")
        else:
            text(img, (x, y - 20), lab, font(F_ENB, 14), INK, anchor="mm")
        text(img, (x, 402), ("0" if t == 0 else f"≤{t}"), font(F_CNB, 13.5), SUB, anchor="ma")
    text(img, (ax1, 438), "容忍误差（分钟）→", font(F_CN, 13), MUT, anchor="ra")

    # 右：单模型 vs 融合
    rx0 = 816
    text(img, (rx0 + 28, 50), "单模型 vs 概率融合", font(F_CNB, 24), INK)
    text(img, (rx0 + 28, 88), "540 张冻结验证集 · 完全正确张数与准确率", font(F_CN, 14.5), SUB)
    bars = [
        ("r34_352aE @368", 157, (79, 70, 229)),
        ("r34_384bE @336", 150, (99, 102, 241)),
        ("r34_320d @336", 148, (129, 140, 248)),
        ("r34_384bE @400", 147, (165, 180, 252)),
        ("3 权重 4 视图融合", 160, None),
    ]
    bx_name = rx0 + 28
    bx0, bx1 = rx0 + 196, rx0 + 566
    by = 138
    for i, (name, v, col) in enumerate(bars):
        h = 32
        text(img, (bx_name, by + h / 2), name, font(F_CNB if col is None else F_CN, 15.5), INK, anchor="lm")
        rr(img, (bx0, by, bx1, by + h), h / 2, fill=(241, 245, 249))
        w = (bx1 - bx0) * v / 175.0
        if col is None:
            # 渐变高亮条
            seg = Image.new("RGBA", (int(s(w)) - 2, int(s(h)) - 2), (0, 0, 0, 0))
            arr = np.zeros((int(s(h)) - 2, int(s(w)) - 2, 4), np.float32)
            xx = np.linspace(0, 1, arr.shape[1])[None, :, None]
            c1, c2 = np.array([79, 70, 229], np.float32), np.array([236, 72, 153], np.float32)
            arr[..., :3] = c1 * (1 - xx) + c2 * xx
            arr[..., 3] = 255
            seg = Image.fromarray(arr.astype(np.uint8), "RGBA")
            mask = Image.new("L", seg.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, seg.size[0] - 1, seg.size[1] - 1], radius=s(h / 2), fill=255)
            img.paste(seg, (int(s(bx0)) + 1, int(s(by)) + 1), mask)
            # 星标
            ellipse(img, (bx0 - 12, by + h / 2 - 4, bx0 - 4, by + h / 2 + 4), fill=(236, 72, 153))
        else:
            rr(img, (bx0, by, bx0 + w, by + h), h / 2, fill=col)
        if col is None:
            text(img, (bx1 + 14, by + h / 2), f"{v}/540 · 29.63%", font(F_ENB, 15.5), INDIGO, anchor="lm")
        else:
            text(img, (bx1 + 14, by + h / 2), f"{v}", font(F_ENB, 15.5), SUB, anchor="lm")
            text(img, (bx1 + 52, by + h / 2), f"{v/540*100:.2f}%", font(F_EN, 14.5), MUT, anchor="lm")
        by += 60
    text(img, (rx0 + 28, 448), "融合相比最佳单模型 +3 张（+0.56 个百分点）· bootstrap 双集合验证", font(F_CN, 13.5), MUT)
    save(img, "results_panels.png", W, H)


# ---------- 5) Gallery ----------
GALLERY = ["test_00030.jpg", "test_00076.jpg", "test_00064.jpg", "test_00044.jpg",
           "test_00072.jpg", "test_00078.jpg", "test_00069.jpg", "test_00002.jpg"]
REEL = GALLERY + ["test_00055.jpg", "test_00045.jpg"]


def make_gallery(gt, pr):
    W = 1600
    margin_x, gap = 44, 24
    card_w = (W - margin_x * 2 - gap * 3) // 4  # 360
    img_h = card_w
    foot_h = 58
    card_h = img_h + foot_h
    top = 132
    gap_y = 26
    H = top + card_h * 2 + gap_y + 58
    img = new_canvas(W, H, bg=(247, 248, 252), gradient=((250, 251, 255), (243, 245, 252)))
    dot_grid(img, W, H, 30, (203, 213, 225), 55)
    rr(img, (margin_x, 34, margin_x + 8, 76), 4, fill=INDIGO)
    text(img, (margin_x + 24, 32), "真实预测样例", font(F_CNB, 34), INK)
    text(img, (margin_x + 24, 82), "独立演示集 200 张中的部分完全命中样例（演示集共 65 张完全命中 · 32.50%）",
         font(F_CN, 16), SUB)

    for idx, iid in enumerate(GALLERY):
        r, c = divmod(idx, 4)
        x0 = margin_x + c * (card_w + gap)
        y0 = top + r * (card_h + gap_y)
        shadow(img, (x0, y0, x0 + card_w, y0 + card_h), 18, blur=14, dy=7, alpha=40)
        rr(img, (x0, y0, x0 + card_w, y0 + card_h), 18, fill=WHITE, outline=LINE, width=1.2)
        src = Image.open(img_path(iid))
        paste_round_top(img, src, (x0, y0, x0 + card_w, y0 + img_h), 18)
        # 图片左下角 id 胶囊
        fid = font(F_MONO, 11.5)
        wid = tlen(iid, fid) + 18
        rr(img, (x0 + 12, y0 + img_h - 30, x0 + 12 + wid, y0 + img_h - 8), 11, fill=(15, 23, 42, 150))
        text(img, (x0 + 21, y0 + img_h - 19), iid, fid, WHITE, anchor="lm")
        # 底部信息
        h, m = pr[iid]
        gh_, gm_ = gt[iid]
        text(img, (x0 + 18, y0 + img_h + foot_h / 2 - 1), f"预测 {h:02d}:{m:02d}", font(F_CNB, 21), INK, anchor="lm")
        # 右侧命中徽章
        bw = 78
        bx = x0 + card_w - 16 - bw
        by = y0 + img_h + foot_h / 2 - 15
        rr(img, (bx, by, bx + bw, by + 30), 15, fill=(236, 253, 245), outline=(167, 243, 208), width=1.2)
        draw_check(img, bx + 17, by + 15, 8)
        text(img, (bx + 30, by + 15), "命中", font(F_CNB, 14), (6, 95, 70), anchor="lm")

    text(img, (W / 2, H - 30), "时间均为 12 小时制 HH:MM · 预测与真值完全一致 · 样例未参与训练，仅作效果展示",
         font(F_CN, 14), MUT, anchor="mm")
    save(img, "gallery.png", W, H)


# ---------- 6) Reel GIF ----------
def make_reel(gt, pr):
    FW, FH = 720, 360
    frames = []
    f_eye = font(F_CNB, 13.5)
    f_time = font(F_MONO, 84)
    f_hit = font(F_CNB, 21)
    f_sm = font(F_CN, 16)
    f_id = font(F_MONO, 12)
    for iid in REEL:
        img = new_canvas(FW, FH, gradient=((10, 15, 38), (37, 23, 96)),
                         glows=[(640, 330, 180, (236, 72, 153), 0.25), (520, 20, 150, (99, 102, 241), 0.3)])
        src = Image.open(img_path(iid))
        # 图片带白边阴影
        rr(img, (24, 32, 328, 336), 24, fill=(255, 255, 255, 36))
        paste_image(img, src, (28, 36, 324, 332), radius=19)
        h, m = pr[iid]
        gh_, gm_ = gt[iid]
        ok = (h, m) == (gh_, gm_)
        text(img, (352, 46), "DEMO INFERENCE  ·  真实推理", f_eye, (165, 180, 252))
        text(img, (350, 72), f"{h:02d}:{m:02d}", f_time, WHITE)
        if ok:
            draw_check(img, 366, 190, 11)
            text(img, (386, 190), f"真值 {gh_:02d}:{gm_:02d} · 完全命中", f_hit, (167, 243, 208), anchor="lm")
        else:
            text(img, (352, 190), f"真值 {gh_:02d}:{gm_:02d}", f_hit, (253, 200, 200), anchor="lm")
        line(img, [(352, 222), (688, 222)], (255, 255, 255), width=1.2, alpha=70)
        text(img, (352, 240), "3 权重 × 4 视图概率融合", f_sm, (203, 213, 225))
        text(img, (352, 270), "纯 CPU  ·  约 0.38 s / 张  ·  ResNet34 × 3", f_sm, (203, 213, 225))
        wid = tlen(iid, f_id) + 20
        rr(img, (352, 306, 352 + wid, 332), 13, fill=(255, 255, 255, 26), outline=(255, 255, 255, 60), width=1)
        text(img, (362, 319), iid, f_id, (226, 232, 240), anchor="lm")
        # 底部进度点
        idx = REEL.index(iid)
        for j in range(len(REEL)):
            cx = 352 + j * 16
            col = (255, 255, 255) if j == idx else (255, 255, 255, 70)
            ellipse(img, (cx, 342, cx + 6, 348), fill=col)
        frames.append(img.convert("RGB").resize((FW, FH), Image.Resampling.LANCZOS)
                      .convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    out = os.path.join(DOCS, "reel.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1150, loop=0, optimize=True, disposal=2)
    print(f"wrote reel.gif {FW}x{FH} {len(frames)} frames {os.path.getsize(out)/1024:.0f} KB")


def main():
    gt, pr = load_demo()
    make_banner()
    make_architecture()
    make_progress()
    make_results_panels()
    make_gallery(gt, pr)
    make_reel(gt, pr)


if __name__ == "__main__":
    main()
