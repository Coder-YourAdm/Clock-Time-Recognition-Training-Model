"""
check_submission.py —— 提交前自检：CSV 格式是否完全符合评测要求

    python check_submission.py --csv out/demo_predictions.csv --input demo_test

检查项：
  1. 表头必须严格为 image_id,pred_time（区分大小写、无 BOM、逗号分隔）
  2. image_id 必须是输入目录里的完整文件名（含后缀），且与目录一一对应、无漏行、无重复
  3. pred_time 必须匹配 12 小时制 HH:MM（01:00~12:59，两位补零）
  4. 行数与图片数一致（输入目录可含子目录 / 混有标签等非图片文件，自动忽略）
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter

TIME_RE = re.compile(r"^(0[1-9]|1[0-2]):[0-5]\d$")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}


def list_images(root):
    out = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__MACOSX")
        for fn in sorted(files):
            if fn.startswith(".") or fn.startswith("._"):
                continue
            if os.path.splitext(fn)[1].lower() in EXTS:
                out.append(fn)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--input", required=True)
    args = ap.parse_args()

    errs = []
    raw = open(args.csv, "rb").read()
    if raw.startswith(b"\xef\xbb\xbf"):
        errs.append("文件带 UTF-8 BOM，评测脚本可能把首个列名读成 '\\ufeffimage_id'")
    lines = raw.decode("utf-8", "replace").splitlines()
    if not lines:
        sys.exit("[失败] CSV 为空")
    if lines[0] != "image_id,pred_time":
        errs.append(f"表头不正确：{lines[0]!r}（应为 'image_id,pred_time'，注意不要有多余空格/引号）")

    files = list_images(args.input)
    rows = [r for r in csv.reader(lines[1:]) if r]
    if len(rows) != len(files):
        errs.append(f"行数 {len(rows)} != 图片数 {len(files)}（漏行或多行都会判失败）")

    seen, bad_cols, bad_ids, bad_times = Counter(), [], [], []
    for idx, r in enumerate(rows, 2):
        if len(r) != 2:
            bad_cols.append((idx, r))
            continue
        iid, t = r[0], r[1]
        seen[iid] += 1
        if iid != iid.strip():
            errs.append(f"第 {idx} 行 image_id 带首尾空白：{iid!r}")
        if not TIME_RE.match(t):
            bad_times.append((iid, t))

    file_set = set(files)
    for iid in seen:
        if iid not in file_set:
            bad_ids.append(iid)
    missing = [f for f in files if f not in seen]
    dup_missing = [f for f, c in seen.items() if c > 1 and file_set and files.count(f) < c]

    if bad_cols:
        errs.append(f"{len(bad_cols)} 行列数不是 2，例如：{bad_cols[:3]}")
    if bad_ids:
        errs.append(f"{len(bad_ids)} 个 image_id 不在输入目录中，例如：{bad_ids[:3]}")
    if bad_times:
        errs.append(f"{len(bad_times)} 个 pred_time 格式不合规，例如：{bad_times[:3]}")
    if missing:
        errs.append(f"缺少 {len(missing)} 张图片的预测，例如：{missing[:3]}")
    if dup_missing:
        errs.append(f"重复行（同一图片多行）：{dup_missing[:3]}")

    print(f"图片 {len(files)} 张，预测 {len(rows)} 行")
    if errs:
        print("\n[不通过]")
        for e in errs:
            print("  ✗", e)
        sys.exit(1)
    print("\n[通过] 格式符合 image_id,pred_time 要求 ✅")


if __name__ == "__main__":
    main()
