"""
clock_core.py —— 钟面几何与读数核心工具
包含:
  1. 角度/时间互转（12 小时制）
  2. 以表盘中心 + 半径做的方形归一化裁剪
  3. 极坐标展开 + 从圆心向外的连续"前景游程"分析 -> 指针角度
"""
import math
import numpy as np
import cv2

CROP_OUT = 128          # 归一化裁剪边长
CROP_SPAN = 2.2         # 裁剪边长 / 表盘半径
HAND_LEN_RATIO = 0.88   # 分针长度 / 表盘半径（把"手长"换算成表盘半径）
NR = 64                 # 极坐标半径分辨率
NA = 360                # 极坐标角度分辨率


# ---------------------------------------------------------------- 时间/角度
def time_to_angles(hour12: int, minute: int):
    """返回 (时针角, 分针角)，单位度，0=12点方向，顺时针。"""
    a_m = (minute % 60) * 6.0
    a_h = ((hour12 % 12) * 30.0 + minute * 0.5) % 360.0
    return a_h, a_m


def angles_to_time(a_h: float, a_m: float):
    """由两根指针角度推回 12 小时制时间。返回值 (hour12, minute)，hour12∈1..12。"""
    minute = int(round((a_m % 360.0) / 6.0)) % 60
    hour = int(round(((a_h % 360.0) - minute * 0.5) / 30.0)) % 12
    return (12 if hour == 0 else hour), minute


def fmt_time(hour12: int, minute: int) -> str:
    return f"{hour12:02d}:{minute:02d}"


def ang_diff(a, b):
    """带环绕的角度差，返回 [0,180]。"""
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return d


def hand_set_score(a_pred, a_gt, tol=11.0):
    """两组指针角度（无序）的匹配得分，∈[0,1]。用于候选表盘筛选时的无监督校验。"""
    d1 = max(ang_diff(a_pred[0], a_gt[0]), ang_diff(a_pred[1], a_gt[1]))
    d2 = max(ang_diff(a_pred[0], a_gt[1]), ang_diff(a_pred[1], a_gt[0]))
    d = min(d1, d2)
    return float(max(0.0, 1.0 - d / (2.0 * tol)))


# ---------------------------------------------------------------- 归一化裁剪
def crop_clock(gray_or_bgr, cx, cy, r, out=CROP_OUT, span=CROP_SPAN, gray=True):
    """以 (cx,cy) 为中心、边长 span*r 裁剪并缩放到 out×out（等比，无透视校正）。"""
    half = 0.5 * span * r
    x0, y0 = cx - half, cy - half
    M = np.array([[out / (2 * half), 0, -(x0) * out / (2 * half)],
                  [0, out / (2 * half), -(y0) * out / (2 * half)]], np.float32)
    flags = cv2.INTER_AREA if gray else cv2.INTER_LINEAR
    return cv2.warpAffine(gray_or_bgr, M, (out, out), flags=flags,
                          borderMode=cv2.BORDER_REPLICATE)


def crop_from_handlen(gray_or_bgr, cx, cy, L, out=CROP_OUT, span=CROP_SPAN):
    """L 为分针长度（定位器输出），换算成表盘半径后裁剪。"""
    return crop_clock(gray_or_bgr, cx, cy, L / HAND_LEN_RATIO, out=out, span=span,
                      gray=(gray_or_bgr.ndim == 2))


# ---------------------------------------------------------------- 指针读数
_RAY_MAP = None


def _ray_maps(out=CROP_OUT, na=NA, nr=NR):
    """预计算射线采样坐标：输出 [angle, radius]，angle=0 指向 12 点、顺时针。"""
    global _RAY_MAP
    key = (out, na, nr)
    if _RAY_MAP is not None and _RAY_MAP[0] == key:
        return _RAY_MAP[1], _RAY_MAP[2]
    c = out / 2.0
    ang = np.deg2rad(np.arange(na, dtype=np.float32))
    rad = (np.arange(nr, dtype=np.float32) + 1.0) * (c - 1) / nr
    sin_a = np.sin(ang)[:, None]
    cos_a = np.cos(ang)[:, None]
    map_x = (c + sin_a * rad[None, :]).astype(np.float32)
    map_y = (c - cos_a * rad[None, :]).astype(np.float32)
    _RAY_MAP = (key, map_x, map_y)
    return map_x, map_y


def polar_foreground(crop_gray, na=NA, nr=NR):
    """沿射线采样得到 [angle, radius] 的前景强度图（0..1），angle 0=12点顺时针。"""
    img = cv2.resize(crop_gray, (CROP_OUT, CROP_OUT), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    map_x, map_y = _ray_maps(CROP_OUT, na, nr)
    P = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    bg = np.median(P, axis=0, keepdims=True)      # 同一半径上沿角度的中位数 = 表盘底色
    D = np.abs(P - bg)
    scale = np.percentile(D, 96, axis=1, keepdims=True) + 1e-3
    D = np.clip(D / scale, 0, 1)
    D = cv2.blur(D, (3, 1))                       # 角度方向轻度平滑（角度是轴 0）
    return D, nr


def _circular_smooth(x, k=5):
    pad = k // 2
    xp = np.concatenate([x[-pad:], x, x[:pad]])
    ker = np.ones(k) / k
    return np.convolve(xp, ker, mode="valid")


def hand_runs(D, maxr, r_start=0.16, r_end=0.94, thr=0.45, gap=2):
    """
    对每个角度，从圆心向外累计"连续前景"长度（允许 gap 个中断）。
    返回长度数组，单位：半径归一化 0..1。
    """
    nA = D.shape[0]
    rs = int(r_start * maxr)
    re = int(r_end * maxr)
    sub = D[:, rs:re]
    mask = sub > thr
    n = mask.shape[1]
    run = np.zeros(nA, np.float32)
    for a in range(nA):
        m = mask[a]
        # 首个背景点之后视为断开（允许 2 像素空隙）
        last = 0
        miss = 0
        for i in range(n):
            if m[i]:
                last = i + 1
                miss = 0
            else:
                miss += 1
                if miss > gap:
                    break
        run[a] = last
    run = run / max(1e-6, n)                        # 归一化到 [0,1]
    return _circular_smooth(run, 5)


def detect_hands(crop_gray, n_hands=2, min_sep=18.0, min_len=0.18):
    """
    返回按手长降序排列的 [(angle_deg, length_norm, width_deg), ...]
    angle 为 0=12点、顺时针的角度；手长归一化到 [0,1]（相对于 r_end）。
    """
    D, maxr = polar_foreground(crop_gray)
    run = hand_runs(D, maxr)
    order = np.argsort(-run)
    hands = []
    used = []
    for a in order:
        if run[a] < min_len:
            break
        if any(ang_diff(a, u) < min_sep for u in used):
            continue
        used.append(a)
        hands.append(int(a))
        if len(hands) >= n_hands:
            break
    if not hands:
        return []
    out = []
    for a in hands:
        # 在峰值附近做质心细化
        idx = [(a + k) % NA for k in range(-6, 7)]
        w = run[idx]
        ang = np.sum([(i if i < NA // 2 else i - NA) * wi for i, wi in zip(range(-6, 7), w)])
        ang = (a + ang / max(1e-6, w.sum())) % NA
        # 角度宽度（用于区分秒针/细针）
        half = run[a] * 0.5
        wcount = int(np.sum(run[idx] > half))
        out.append((float(ang), float(run[a]), float(wcount * 1.5)))
    out.sort(key=lambda t: -t[1])
    return out


def read_time_classic(crop_gray):
    """
    经典读数：返回 (hour12, minute, a_h, a_m, quality)。
    长手=分针，短手=时针。quality 反映可靠度。
    """
    hands = detect_hands(crop_gray)
    if len(hands) < 2:
        return None
    (a1, l1, w1), (a2, l2, w2) = hands[0], hands[1]
    a_m, l_m = a1, l1
    a_h, l_h = a2, l2
    h, m = angles_to_time(a_h, a_m)
    # 可靠度：两针长度差越明显、游程越强越可信
    quality = float(min(1.0, (l_m - l_h) * 2.0) * min(1.0, l_m / 0.55))
    return h, m, a_h, a_m, quality


# ---------------------------------------------------------------- 候选表盘
def candidate_circles(gray, max_cand=14):
    """
    多尺度 Hough 圆候选，按"边缘支撑"粗略排序。返回 [(cx,cy,r,score)]（原图坐标）。
    """
    H, W = gray.shape[:2]
    s = 480.0 / max(H, W)
    gs = cv2.resize(gray, (max(1, int(W * s)), max(1, int(H * s))))
    gs = cv2.GaussianBlur(gs, (5, 5), 1.2)
    hs = gs.shape[0]
    cands = []
    for p2 in (70, 55, 42):
        cs = cv2.HoughCircles(gs, cv2.HOUGH_GRADIENT, dp=1.5,
                              minDist=max(8, hs * 0.25), param1=120, param2=p2,
                              minRadius=int(hs * 0.07), maxRadius=int(hs * 0.60))
        if cs is None:
            continue
        for c in cs[0][:8]:
            cx, cy, r = c[0] / s, c[1] / s, c[2] / s
            hough_score = float(c[2]) / hs + (p2 / 70.0) * 0.5
            cands.append((float(cx), float(cy), float(r), hough_score))
    # 去重
    cands.sort(key=lambda t: -t[3])
    keep = []
    for c in cands:
        if all(math.hypot(c[0] - k[0], c[1] - k[1]) > 0.3 * k[2] or abs(c[2] - k[2]) > 0.3 * k[2]
               for k in keep):
            keep.append(c)
    return keep[:max_cand]
