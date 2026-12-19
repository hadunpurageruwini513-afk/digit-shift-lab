"""Recompute the public claim table from individual validation outcomes."""
import argparse

import numpy as np

from run import ROOT, SRC, check_manifest, load_hits

REPORT = ROOT / "docs" / "checks.md"
DIRECTIONS = ["原图", "左移", "右移", "上移", "下移"]


def counts(before, after):
    """Paired decisions, never a comparison between unmatched totals."""
    if before.shape != after.shape or before.dtype != bool or after.dtype != bool:
        raise ValueError("Expected two aligned Boolean arrays")
    fixed = int((~before & after).sum())
    lost = int((before & ~after).sum())
    if fixed - lost != int(after.sum()) - int(before.sum()):
        raise ArithmeticError("Decision accounting mismatch")
    return fixed, lost


def row(name, before, after):
    fixed, lost = counts(before, after)
    return (f"| {name} | {before.size:,} | {before.mean():.2%} | {after.mean():.2%} | "
            f"{(after.mean()-before.mean())*100:+.2f} | {fixed:,} | {lost:,} | {fixed-lost:+,} |")


def table(title, rows):
    return [f"## {title}", "", "| 条件 | 判断对数 | 原模型 | 改进后 | 差值（百分点） | 纠正 | 新增错误 | 净多认对 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|", *rows, ""]


def render():
    cfg = check_manifest()
    ids, hits = load_hits("validation", cfg)
    t, a = hits["T"], hits["A"]
    images = np.loadtxt(SRC / "data/optdigits.tra", delimiter=",")[ids, :64].reshape(-1, 8, 8)
    edges = [images[:, :, 0], images[:, :, -1], images[:, 0], images[:, -1]]
    lines = ["# 逐图核算｜改动后多认对了多少次？", "",
             "每一对判断都对应同一张图、同一个方向和相同的训练种子。原模型为 T，改进后为 A。",
             "纠正指从错变对，新增错误指从对变错。两者相减，得到净增加的正确判断次数。", "",
             "以下结果来自 765 张 UCI 验证图片。它们参与了选型，表内的重复判断不相互独立。",
             "差值在四舍五入前计算。", ""]
    lines += table("逐个方向", [row(name, t[:, i], a[:, i]) for i, name in enumerate(DIRECTIONS)]
                   + [row("整体", t, a)])
    lines += table("逐次训练", [row(f"种子 {s}", t[i], a[i]) for i, s in enumerate(cfg["seeds"])])
    lines += ["## 如果笔画没有被裁掉呢？", "",
              "按移动前的图像筛选。右移会舍弃最右一列，只有该列全为零，才算完整保留笔画。"
              "对其他方向也按对应边缘做同样检查。下表属于补充分析，未参与模型选择。", ""]
    rows = []
    for j, edge in enumerate(edges, 1):
        keep = (edge == 0).all(axis=1)
        if not keep.any():
            lines.append(f"- {DIRECTIONS[j]}时没有符合条件的图片，无法排除裁切影响。")
            continue
        label = f"{DIRECTIONS[j]}筛选组（{keep.sum()} 张）"
        rows.append(row(label + "原位", t[:, 0, keep], a[:, 0, keep]))
        rows.append(row(label + "移后", t[:, j, keep], a[:, j, keep]))
    lines += [""] + table("同一批完整笔画图片，移动前后分别比较", rows)
    lines += ["两种模型面对的图片相同。完整保留笔画时仍有收益，说明裁切无法解释全部差异。"
              "这项检查没有分离边界填充、采样和特征分布的影响。", "",
              "用 [report.py](../report.py) 从[逐图记录](../results/validation.npz)和原始像素重算。"
              "执行 `python report.py --check` 可检查本页是否与计算结果逐字一致。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on an outdated report")
    args = parser.parse_args()
    result = render()
    if args.check:
        if REPORT.read_text(encoding="utf-8") != result:
            raise SystemExit("Stale report. Review the data and regenerate with python report.py")
        print("PASS: validation gains, regressions, per-seed and intact-ink subsets")
    else:
        REPORT.write_text(result, encoding="utf-8")
