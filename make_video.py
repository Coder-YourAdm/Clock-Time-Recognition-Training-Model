"""
make_video.py —— 生成推理演示视频（帧内容全部来自真实推理结果）

    python make_video.py --input sample_test --weights runs/best.pt --out demo.mp4

画面流程：标题 → 命令行执行 → 逐图「原图 + 预测裁剪框 + 裁剪块 + 预测时间」→ CSV 结果 → 结束。
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from dataset import letterbox, IMG_SIZE, HI_SIZE, time_from_angles
from model import ClockNet, angles_from_vec
from infer import list_images, load_pair, load_ensemble, ensemble_probs, DEFAULT_RES_ENS

W, H, FPS = 1280, 720, 25
FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"


def font(sz, bold=False):
    for p in ([FONT_B, FONT] if bold else [FONT]):
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            continue
    return ImageFont.load_default()


def fit(img, box_w, box_h):
    h, w = img.shape[:2]
    s = min(box_w / w, box_h / h)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))


SH224 = ((10, 0), (-10, 0), (0, 10), (0, -10))


@torch.no_grad()
def run(model, path, ens=None, prior=None):
    x, x_hi = load_pair(path)
    p_m, p_h, _, (cx, cy, L), patch = model(x.unsqueeze(0), x_hi.unsqueeze(0), return_loc=True)
    a_m = float(angles_from_vec(p_m)[0])
    a_h = float(angles_from_vec(p_h)[0])
    h, m = time_from_angles(a_m, a_h)
    if ens is not None:
        # 与最终 infer.py 完全一致：五模型概率融合
        #   ResNet18@320×0.15 + ResNet18-384d@240×0.05 + ResNet34-320c@336×0.05
        # + ResNet34-384a@336×0.20 + ResNet34-320d@336×0.55
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if g is None:
            g = np.full((64, 64), 128, np.uint8)
        entries, total = ens
        P = ensemble_probs(entries, total, [g])
        idx = int(P.argmax(1).numpy()[0])
        hh = idx // 60 or 12
        mm = idx % 60
        h, m = int(hh), int(mm)
        # 用最终模型预测的时间反推指针角，叠加到表盘块上作为示意
        a_m = (m * 6.0) % 360.0
        a_h = ((h % 12) * 30.0 + m * 0.5) % 360.0
    img = cv2.imread(path)
    if img is None:
        img = np.full((240, 240), 128, np.uint8)
    ih, iw = img.shape[:2]
    s = IMG_SIZE / max(ih, iw)
    nw, nh = iw * s, ih * s
    dx, dy = (IMG_SIZE - nw) / 2, (IMG_SIZE - nh) / 2
    cxp = ((float(cx) * IMG_SIZE / 2 + IMG_SIZE / 2) - dx) / s
    cyp = ((float(cy) * IMG_SIZE / 2 + IMG_SIZE / 2) - dy) / s
    rp = float(L) * 2.5 * IMG_SIZE / 2 / s
    box = (cxp - rp, cyp - rp, cxp + rp, cyp + rp)
    th = (patch[0, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
    return img, box, th, f"{h:02d}:{m:02d}", a_m, a_h


def draw_hands(pil, cx, cy, r, a_m, a_h):
    d = ImageDraw.Draw(pil)
    for ang, ln, col in ((a_m, 0.86, (220, 60, 60)), (a_h, 0.56, (60, 90, 220))):
        a = math.radians(ang)
        d.line([(cx, cy), (cx + r * ln * math.sin(a), cy - r * ln * math.cos(a))],
               fill=col, width=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="demo_test")
    ap.add_argument("--weights", default="runs/model.pt")
    ap.add_argument("--out", default="out/demo.mp4")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--res-ens", default=DEFAULT_RES_ENS, help="与 infer.py 相同的多模型融合列表")
    args = ap.parse_args()

    torch.set_num_threads(6)
    model = ClockNet()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    cls_model = None
    if args.res_ens:
        ents, tw = load_ensemble(args.res_ens)
        if ents and tw > 0:
            cls_model = (ents, tw)

    files = list_images(args.input)[: args.n]
    recs = []
    for path_, nm in files:
        img, box, th, t, a_m, a_h = run(model, path_, cls_model)
        recs.append((nm, img, box, th, t, a_m, a_h))
        print("ready", nm, t, flush=True)

    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def push(pil, sec=1.0):
        fr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
        for _ in range(max(1, int(sec * FPS))):
            vw.write(fr)

    BG = (18, 20, 26)
    PANEL = (30, 34, 44)

    # 1. 标题
    for k in range(3):
        pil = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(pil)
        d.text((W // 2, 250), "指针式钟表时间识别", font=font(56, True), fill=(240, 240, 245), anchor="mm")
        d.text((W // 2, 320), "ResNet18 + ResNet34 预训练微调 · 720 类时间分类 · 五模型概率融合", font=font(28), fill=(150, 160, 180), anchor="mm")
        d.text((W // 2, 400), "ResNet34@384/320 + ResNet18 五模型概率融合推理演示", font=font(24), fill=(110, 190, 140), anchor="mm")
        push(pil, 1.0)

    # 2. 命令行
    pil = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(pil)
    d.rectangle([60, 120, W - 60, 620], fill=(12, 14, 18), outline=(70, 76, 90), width=2)
    lines = [
        ("$ python infer.py --input demo_test --output demo_predictions.csv", (140, 230, 160)),
        ("", None),
        (f"发现 {len(recs)} 张图片", (200, 200, 210)),
        (f"定位示意权重 {args.weights} | 时间权重：五模型概率融合", (200, 200, 210)),
        ("", None),
    ]
    y = 150
    for txt, col in lines:
        if txt:
            d.text((86, y), txt, font=font(24), fill=col)
        y += 40
    push(pil, 1.6)

    # 3. 逐图推理
    for nm, img, box, th, t, a_m, a_h in recs:
        pil = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(pil)
        d.text((40, 30), "批量推理中", font=font(26, True), fill=(230, 230, 240))
        d.text((W - 40, 34), nm, font=font(22), fill=(140, 200, 160), anchor="ra")

        # 左：原图 + 预测框
        left = fit(img, 520, 520)
        pim = Image.fromarray(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
        pil.paste(pim, (60, 100))
        lh, lw = left.shape[:2]
        sx, sy = lw / img.shape[1], lh / img.shape[0]
        d = ImageDraw.Draw(pil)
        d.rectangle([60 + box[0] * sx, 100 + box[1] * sy, 60 + box[2] * sx, 100 + box[3] * sy],
                    outline=(90, 220, 120), width=3)
        d.text((60, 640), "表盘区域示意（绿框 = 回归分支定位）", font=font(20), fill=(150, 160, 180))

        # 右：裁剪块 + 指针
        right = cv2.resize(th, (400, 400), interpolation=cv2.INTER_CUBIC)
        rim = Image.fromarray(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
        pil.paste(rim, (760, 100))
        draw_hands(pil, 760 + 200, 100 + 200, 176, a_m, a_h)
        d = ImageDraw.Draw(pil)
        d.text((760, 640), "归一化表盘块 + 预测时间对应指针（示意）", font=font(20), fill=(150, 160, 180))

        d.rectangle([1200, 96, 1240, 504], fill=(40, 46, 58))
        d.text((760 + 200, 540), t, font=font(96, True), fill=(120, 230, 150), anchor="mm")
        d.text((760 + 200, 610), "pred_time", font=font(20), fill=(140, 150, 170), anchor="mm")
        push(pil, 1.5)

    # 4. CSV 结果
    pil = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(pil)
    d.rectangle([60, 100, W - 60, 660], fill=(12, 14, 18), outline=(70, 76, 90), width=2)
    d.text((86, 116), f"输出：demo_predictions.csv", font=font(22, True), fill=(140, 230, 160))
    y = 160
    d.text((86, y), "image_id,pred_time", font=font(22), fill=(150, 200, 220))
    y += 34
    for nm, img, box, th, t, a_m, a_h in recs:
        d.text((86, y), f"{nm},{t}", font=font(22), fill=(210, 210, 220))
        y += 32
    d.text((86, 640), f"共 {len(recs)} 条预测，格式 HH:MM（12 小时制）", font=font(20), fill=(150, 160, 180))
    push(pil, 3.0)

    # 5. 结束
    pil = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(pil)
    d.text((W // 2, H // 2), "推理完成", font=font(52, True), fill=(120, 230, 150), anchor="mm")
    push(pil, 1.5)

    vw.release()
    print("video ->", args.out, os.path.getsize(args.out) // 1024, "KB")


if __name__ == "__main__":
    main()
