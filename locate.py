"""
locate.py —— 表盘定位（纯 numpy/cv2，无 Hough，无内存泄漏）

两步法：
  1) 定圆心：指针是"自圆心出发的细长结构"。对候选中心 c 与已知方向 θ，
     沿固定长度长射线累计结构响应，减去垂直偏移处的背景，得到 contrast(c,θ)。
     与半径无关 -> 先把圆心找准。
  2) 定尺度：以圆心为中心做径向剖面，指针在半径 L 处结束，取能量衰减点得手长 L。

训练期用时间标签给出 θ；推理期由 CNN 定位器直接回归 (cx,cy,L)。
"""
import numpy as np
import cv2

HAND_IN_RATIO = 0.88      # 分针长 / 表盘半径（与 clock_core.HAND_LEN_RATIO 一致）


def structure_map(gray, size=224, ksize=11):
    """细长结构响应（指针整条都亮），返回 (F, scale)。"""
    H, W = gray.shape[:2]
    s = size / float(max(H, W))
    g = cv2.resize(gray, (max(8, int(round(W * s))), max(8, int(round(H * s)))),
                   interpolation=cv2.INTER_AREA)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k).astype(np.float32)
    F = cv2.GaussianBlur(np.maximum(bh, th), (3, 3), 0)
    return np.clip(F / (np.percentile(F, 99) + 1e-6), 0, 1), s


def _bil(F, xs, ys):
    H, W = F.shape
    x = np.clip(xs, 0, W - 1.001)
    y = np.clip(ys, 0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    return (F[y0, x0] * (1 - fx) * (1 - fy) + F[y0, x0 + 1] * fx * (1 - fy) +
            F[y0 + 1, x0] * (1 - fx) * fy + F[y0 + 1, x0 + 1] * fx * fy)


def center_map(gray, angles_deg, step=3, size=224, ray_frac=0.55, n_t=26):
    """与尺度无关的圆心响应图。返回 (M, gx, gy, s)。"""
    F, s = structure_map(gray, size)
    H, W = F.shape
    Rm = ray_frac * min(H, W)
    gy, gx = np.mgrid[step // 2:H:step, step // 2:W:step]
    gx = gx.astype(np.float32)
    gy = gy.astype(np.float32)
    t = np.linspace(0.06, 1.0, n_t).astype(np.float32) * Rm
    M = np.zeros_like(gx)
    dirs = [(np.sin(np.deg2rad(a)), -np.cos(np.deg2rad(a))) for a in angles_deg]
    for (ux, uy) in dirs:
        px = gx[..., None] + ux * t
        py = gy[..., None] + uy * t
        on = _bil(F, px, py).mean(-1)
        off = 0.0
        for o in (4.0, -4.0, 8.0, -8.0):
            off = off + _bil(F, px - uy * o, py + ux * o).mean(-1)
        off = off / 4.0
        M = M + (on - off)
    return M, gx, gy, s


def hand_length(gray, cx, cy, angles_deg, max_frac=0.6):
    """以 (cx,cy) 为中心做径向剖面，估计分针长度 L（原图尺度）。"""
    F, s = structure_map(gray, 320)
    cx_s, cy_s = cx * s, cy * s
    H, W = F.shape
    Rmax = max_frac * min(H, W)
    dirs = [(np.sin(np.deg2rad(a)), -np.cos(np.deg2rad(a))) for a in angles_deg]
    rr = np.arange(2, int(Rmax) + 1, 2, dtype=np.float32)
    prof = []
    for (ux, uy) in dirs:
        for o in (0.0, 1.5, -1.5):
            prof.append(_bil(F, cx_s + ux * rr - uy * o, cy_s + uy * rr + ux * o))
    prof = np.mean(prof, axis=0)
    if prof.max() < 1e-3:
        return Rmax / 2 / s
    prof = prof / prof.max()
    # 从峰值处向外找第一次跌破 0.35 的位置
    pk = int(np.argmax(prof[: max(4, len(prof) // 2)]))
    L = rr[min(len(rr) - 1, pk + 2)]
    for i in range(min(len(rr) - 1, pk + 2), len(rr)):
        if prof[i] < 0.35:
            L = rr[i]
            break
    else:
        L = rr[-1] * 0.75
    return float(L / s)


def locate(gray, angles_deg, step=3, size=224):
    """给定理论指针方向，返回 (cx, cy, L, score)。训练期用。"""
    M, gx, gy, s = center_map(gray, angles_deg, step=step, size=size)
    i = int(np.argmax(M))
    iy, ix = np.unravel_index(i, M.shape)
    cx, cy = float(gx[iy, ix] / s), float(gy[iy, ix] / s)
    # 亚格点细化
    Hs, Ws = gray.shape[:2]
    best = (M[iy, ix], cx, cy)
    for d in (0.5, 1.0, 1.5):
        for dy in (-d, d):
            for dx in (-d, d):
                nx, ny = gx[iy, ix] + dx, gy[iy, ix] + dy
                if 0 <= ny < M.shape[0] and 0 <= nx < M.shape[1]:
                    pass
        # 直接在原始尺度评估更简单
    # 局部精搜（原图尺度，±step 像素）
    F, s2 = structure_map(gray, size)
    base = step / s2
    for k in range(2):
        cur = (best[0], best[1], best[2])
        for dy in (-base / 2, 0, base / 2):
            for dx in (-base / 2, 0, base / 2):
                ccx, ccy = cur[1] + dx, cur[2] + dy
                sc = _center_score(F, ccx * s2, ccy * s2, angles_deg)
                if sc > best[0]:
                    best = (sc, ccx, ccy)
        base = base / 2
    cx, cy = best[1], best[2]
    L = hand_length(gray, cx, cy, angles_deg)
    return cx, cy, L, float(best[0])


def _center_score(F, cx, cy, angles_deg, ray_frac=0.55, n_t=26):
    H, W = F.shape
    Rm = ray_frac * min(H, W)
    t = np.linspace(0.06, 1.0, n_t) * Rm
    tot = 0.0
    for a in angles_deg:
        ux, uy = np.sin(np.deg2rad(a)), -np.cos(np.deg2rad(a))
        px, py = cx + ux * t, cy + uy * t
        en = _bil(F, np.array([px]), np.array([py]))
        on = float(_bil(F, px[None, :], py[None, :]).mean())
        off = 0.0
        for o in (4.0, -4.0, 8.0, -8.0):
            off += float(_bil(F, (px - uy * o)[None, :], (py + ux * o)[None, :]).mean())
        tot += on - off / 4.0
    return tot
