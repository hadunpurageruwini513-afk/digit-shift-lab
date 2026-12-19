"""Render a selected validation example and count both gains and regressions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from run import ROOT, MODELS, load_hits, check_manifest
from train import build, configure, five, load, uci
import torch


@torch.inference_mode()
def main():
    cfg = check_manifest()
    configure("cpu")
    ids, hits = load_hits("validation", cfg)
    x, y, label_ids = uci("val")
    np.testing.assert_array_equal(ids, label_ids)
    t, a = hits["T"], hits["A"]
    # Post-hoc illustration. Both models always correct before translation,
    # only A always correct after shifting right, with no ink lost.
    candidates = (t[:, 0].all(0) & a[:, 0].all(0) & ~t[:, 2].any(0)
                  & a[:, 2].all(0) & (x[:, 0, :, -1].sum(1).numpy() == 0))
    j = int(np.flatnonzero(candidates)[0])
    if ids[j] != 2406 or int(y[j]) != 1:
        raise ValueError("Unexpected sample")
    original = x[j:j+1]
    pair = torch.cat([original, five(original)["right"]])
    preds = {}
    for g in ("T", "A"):
        runs = []
        for s in cfg["seeds"]:
            model = build(g)
            model.load_state_dict(load(MODELS / f"{g}_{s}.pt"))
            runs.append(model.eval()(pair).argmax(1).numpy())
        preds[g] = np.array(runs)
        np.testing.assert_array_equal(preds[g] == int(y[j]), hits[g][:, [0, 2], j])
    print("Fixed", int((~t & a).sum()), "newly wrong", int((t & ~a).sum()))
    print("Errors:", int((~t).sum()), "->", int((~a).sum()))

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei"]
                 if n in fonts), None)
    if not font:
        raise RuntimeError("Install a Chinese font, e.g. Noto Sans CJK SC")
    navy, teal, rust, gray = "#15334B", "#00746C", "#AA3F1A", "#50677A"
    plt.rcParams.update({"font.family": font, "text.color": navy})
    fig = plt.figure(figsize=(11, 3.65), facecolor="#F4F8FA")
    cmap = LinearSegmentedColormap.from_list("digit", ["#E1EAF0", navy])
    for i, label in enumerate(["原图", "向右移一格"]):
        start = .038 + i*.207
        ax = fig.add_axes([start, .255, .161, .485])
        ax.imshow(pair[i, 0], vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
        for k in range(9):
            ax.axvline(k-.5, color="white", lw=1)
            ax.axhline(k-.5, color="white", lw=1)
        ax.set_axis_off()
        fig.text(start+.0805, .805, label, ha="center", size=14, weight="bold")
    fig.text(.222, .495, "→", ha="center", va="center", size=21, color=teal)
    fig.text(.222, .114, "真实标签为 1，移动后笔画完整保留", color=gray, ha="center", size=12)
    fig.text(.466, .81, "同一个数字，五次训练后的识别结果", size=16, weight="bold")
    for x0, label in [(.47, "模型"), (.638, "原图"), (.825, "右移后")]:
        fig.text(x0, .634, label, color=gray, size=12, ha="left" if x0==.47 else "center")
    for i, (g, name, col) in enumerate([("T", "改进前", rust), ("A", "改进后", teal)]):
        y0 = .464 - .173*i
        fig.text(.47, y0, name, size=14, weight="bold")
        fig.text(.638, y0, "全对", size=14, ha="center")
        row = "   ".join(str(v) for v in preds[g][:, 1])
        fig.text(.825, y0, row, ha="center", size=16, weight="bold", color=col)
    fig.text(.47, .114, "UCI 验证集第 2406 号样本（特选案例）", color=gray, size=12)
    fig.savefig(ROOT / "docs" / "case.png", dpi=180)


if __name__ == "__main__":
    main()
