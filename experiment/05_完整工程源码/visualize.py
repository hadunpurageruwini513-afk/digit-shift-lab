"""Illustrate frozen historical T and AB runs. No training or external inference.

Example: python visualize.py --synthetic
The --history branch requires a frozen weight lock and saved predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
import numpy as np
import torch

from dataset import five, uci
from models.build import build


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "10_科研图表" / "figs"
DEMO = OUT / "synthetic"
LOCK = ROOT / "06_模型权重" / "lock.json"
HISTORY = ROOT / "07_实验日志与原始数据" / "history"
GROUPS = ("T", "AB")
SEED = 17
VIEWS = ("clean", "right")
TYPES = ("均正确", "仅 AB 正确", "仅 T 正确", "均错误")
NAVY, TEAL, ORANGE = "#244766", "#087E81", "#B35C24"
DARK, GRAY, LIGHT = "#172F42", "#496374", "#D3DFE6"
WEIGHTS = LinearSegmentedColormap.from_list("attention", ["#F4FAFA", "#94D2CA", TEAL, "#08334B"])
FEATURE = LinearSegmentedColormap.from_list("activation", ["#F8FAFC", "#A7C0D2", NAVY, "#0A2337"])


def style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
                 if f in available), None)
    if not font:
        raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC")
    mpl.rcParams.update({"font.family": font, "font.size": 9, "text.color": DARK,
                         "axes.labelcolor": DARK, "ytick.color": GRAY, "xtick.color": GRAY,
                         "pdf.fonttype": 42, "axes.unicode_minus": False})
    warnings.filterwarnings("error", message="Glyph .* missing from font.*")


def checked_prob(data, ids, y):
    if not np.array_equal(data["ids"], ids) or not np.array_equal(data["y"], y):
        raise ValueError("Historical row order or labels differ from dataset")
    p = data["prob"]
    if p.shape != (27, len(y), 10):
        raise ValueError("Expected all 27 conditions")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Malformed probabilities")
    np.testing.assert_allclose(p.sum(-1), 1., rtol=0., atol=1e-6)
    return p[[0, 2]]  # clean, right


def verify_source(data, label, digest, sums):
    if data["domain"].item() != "history":
        raise ValueError("Expected historical data only")
    if data["label"].item() != label or data["lock"].item() != digest:
        raise ValueError("Wrong group or model version")
    names = data["names"].tolist()
    if len(set(names)) != 27 or names[:5] != ["clean", "left", "right", "up", "down"]:
        raise ValueError("Condition order")
    np.testing.assert_array_equal(data["mass"][:5], sums)


def historical():
    # Only imported here. verify() checks the model, configuration and code
    # hashes; it does not invoke the evaluation runner or any external data.
    from evaluate import verify
    digest = verify()
    spec = json.loads(LOCK.read_text(encoding="utf8"))
    info = json.loads((HISTORY / "info.json").read_text(encoding="utf8"))
    index = json.loads((HISTORY / "index.json").read_text(encoding="utf8"))
    if info.get("domain") != "history" or info.get("lock") != digest:
        raise ValueError("Historical metadata")
    if set(index) != {Path(name).stem + ".npz" for name in spec["weights"]}:
        raise ValueError("Incomplete historical evaluation")
    paths = [HISTORY / f"{g}_{SEED}.npz" for g in GROUPS]
    if not all(p.is_file() and f"{p.stem}.pt" in spec["weights"] for p in paths):
        raise ValueError("Locked weights and historical predictions required")
    x, labels, ids = uci("test")
    if len(np.unique(ids)) != 765 or len(ids) != 765:
        raise ValueError("Historical ID set")
    y = labels.numpy()
    sums = np.stack([v.sum((1, 2, 3)).numpy() for v in five(x).values()])
    models, prob, hashes = [], [], {"lock.json": digest}
    for g, path in zip(GROUPS, paths):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path.name] != index[path.name]:
            raise ValueError(f"Prediction hash mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as data:
            verify_source(data, path.stem, digest, sums)
            prob.append(checked_prob(data, ids, y))
        weight = path.stem + ".pt"
        if hashlib.sha256((LOCK.parent / weight).read_bytes()).hexdigest() != spec["weights"][weight]:
            raise ValueError(f"Weight hash mismatch: {weight}")
        model = build(g)
        model.load_state_dict(torch.load(LOCK.parent / weight, map_location="cpu", weights_only=True))
        hashes[weight] = spec["weights"][weight]
        models.append(model.eval())
    return x, ids, y, models, np.stack(prob), hashes


@torch.inference_mode()
def synthetic():
    # Deliberately constructed cases, used only for testing the renderer.
    torch.manual_seed(77)
    x = torch.rand(20, 1, 8, 8)
    ids = np.arange(1100, 1120)[::-1].copy()
    y = np.arange(len(x)) % 10
    models = [build(g).eval() for g in GROUPS]
    views = five(x)
    for m in models:
        m.head.bias.sub_(m(views["right"]).mean(0))  # vary synthetic labels
    p = np.stack([[m(views[k]).double().softmax(-1).numpy() for k in VIEWS] for m in models])
    fake = np.stack([y + np.isin(y % 4, (1, 3)), y + np.isin(y % 4, (2, 3))]) % 10
    # Test selection separately, never substitute mocked probabilities in real data.
    picked = choose(ids, y, fake, views["right"])
    if [r["count"] for r in picked] != [6, 6, 4, 4]:
        raise AssertionError("Wrong synthetic split")
    tie = choose(ids, y, fake, torch.ones_like(x))
    assert tie[0]["id"] == int(ids[y % 4 == 0].min())
    empty = choose(ids, y, np.stack([y, y]), x)
    assert empty[-1] == {"count": 0}
    payload = dict(ids=ids, y=y, prob=np.repeat(p[0, :1], 27, axis=0))
    checked_prob(payload, ids, y)
    try:
        checked_prob(payload, ids[::-1], y)
    except ValueError:
        pass
    else:
        raise AssertionError("ID mismatch not detected")
    keys = ["clean", "left", "right", "up", "down"] + list(map(str, range(22)))
    sums = np.stack([v.sum((1, 2, 3)).numpy() for v in views.values()])
    source = dict(domain=np.array("history"), names=np.array(keys), label=np.array("T_17"), lock=np.array("abc"), mass=sums)
    verify_source(source, "T_17", "abc", sums)
    for field, value in [("domain", np.array("external")), ("names", np.array(keys[::-1])), ("mass", sums + 1.),
                         ("label", np.array("AB_17")), ("lock", np.array("xyz"))]:
        try:
            verify_source({**source, field: value}, "T_17", "abc", sums)
        except (ValueError, AssertionError):
            continue
        raise AssertionError(field)
    # Exercise both disagreement directions and both agreement states.
    t, ab = p[:, 1].argmax(-1)
    y = t.copy()
    diff = np.flatnonzero(t != ab)
    y[diff[::3]] = ab[diff[::3]]
    for i in diff[1::3]:
        y[i] = next(d for d in range(10) if d not in (t[i], ab[i]))
    if not all(r["count"] for r in choose(ids, y, np.stack([t, ab]), views["right"])):
        raise AssertionError("Synthetic categories incomplete")
    return x, ids, y, models, p, {}


def choose(ids, y, right_pred, moved):
    """Prespecified split by paired correctness, not per-class success stories."""
    t, ab = right_pred == y[None, :]
    masks = (t & ab, ~t & ab, t & ~ab, ~t & ~ab)
    mass = moved.double().sum((1, 2, 3)).numpy()
    rows = []
    for mask in masks:
        ix = np.flatnonzero(mask)
        row = dict(count=len(ix))
        if len(ix):
            middle = np.median(mass[ix])
            j = ix[np.lexsort((ids[ix], np.abs(mass[ix] - middle)))[0]]
            row.update(id=int(ids[j]), index=int(j), median_mass=float(middle))
        rows.append(row)
    if sum(r["count"] for r in rows) != len(ids):
        raise ValueError("Incomplete split")
    return rows


@torch.inference_mode()
def capture(model, images, expected):
    """Check logits on plotted cases, then record both post-ReLU RMS maps."""
    acts, hooks, tokens, verified = [], [], [], []
    if not all(isinstance(model.conv[i], torch.nn.ReLU) for i in (2, 5)):
        raise ValueError("Expected post-ReLU layers")
    def pool(_module, _inputs, z):
        if z.shape[1:] != (32, 4, 4):
            raise ValueError("Unexpected grid")
        rows = torch.stack([z[:, :, i, j] for i in range(4) for j in range(4)], dim=1)
        tokens.append(rows)
    def check_order(_module, inputs):
        torch.testing.assert_close(inputs[0], tokens[0], rtol=0, atol=0)
        verified.append(True)
    hooks.append(model.conv[6].register_forward_hook(pool))
    hooks.append(model.ln1.register_forward_pre_hook(check_order))
    def save(_module, _inputs, out):
        acts.append(out.square().mean(1).sqrt().cpu().numpy())
    for i in (2, 5):
        hooks.append(model.conv[i].register_forward_hook(save))
    previous = model.attn.capture
    try:
        model.eval()
        model.attn.capture = True
        prob = model(images).double().softmax(-1).cpu().numpy()
        matrix = model.attn.weights.cpu().numpy()
    finally:
        for hook in hooks:
            hook.remove()
        model.attn.capture = previous
        model.attn.weights = None
    if len(tokens) != 1 or verified != [True]:
        raise ValueError("Pool and ln1 hooks must each run exactly once")
    np.testing.assert_allclose(prob, expected, atol=1e-4, rtol=0.)
    np.testing.assert_array_equal(prob.argmax(-1), expected.argmax(-1))
    if matrix.shape != (len(images), 4, 16, 16) or len(acts) != 2:
        raise ValueError("Unexpected network layout")
    np.testing.assert_allclose(matrix.sum(-1), 1., atol=1e-6, rtol=0.)
    if not np.isfinite(acts).all() or not np.isfinite(matrix).all() or matrix.min() < 0:
        raise ValueError("Non-finite feature, weight or negative attention")
    return matrix, np.stack(acts, axis=1), float(np.max(np.abs(prob - expected)))


def page(height, subtitle, demo):
    fig = plt.figure(figsize=(175/25.4, height/25.4))
    fig.mm = height
    heading = "合成检查 · 非实验数据" if demo else "历史对照 · 种子 17"
    label(fig, 2, 4, heading, color=ORANGE if demo else NAVY, bold=True, ha="left")
    label(fig, 173, 4, subtitle, color=GRAY, ha="right")
    rule(fig, 8)
    return fig


def label(fig, x, y, s, color=DARK, bold=False, ha="center", size=9):
    fig.text(x/175, 1-y/fig.mm, str(s), va="center", ha=ha, fontsize=size,
             color=color, fontweight="bold" if bold else "normal")


def rule(fig, y):
    fig.add_artist(mpl.lines.Line2D([.01, .99], [1-y/fig.mm]*2, color=LIGHT, linewidth=.6))


def tile(fig, x, y, width, values, palette, high, ticks=False):
    ax = fig.add_axes([(x-width/2)/175, 1-(y+width/2)/fig.mm, width/175, width/fig.mm])
    ax.imshow(values, cmap=palette, interpolation="nearest", vmin=0, vmax=high)
    for edge in ax.spines.values():
        edge.set(color=LIGHT, linewidth=.4)
    if ticks:
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        ax.tick_params(labelsize=7, pad=1, length=1.5, width=.4)
    else:
        ax.set_xticks([])
        ax.set_yticks([])


def scale(fig, x, y, width, cmap, high, text):
    label(fig, x, y, text, size=8, ha="left")
    ax = fig.add_axes([(x+20)/175, 1-(y+1.3)/fig.mm, width/175, 2.6/fig.mm])
    ax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap)
    ax.set_axis_off()
    label(fig, x+18, y, "0", size=8, ha="right")
    label(fig, x+width+22, y, f"{high:.3g}", size=8, ha="left")


def save(fig, directory, stem):
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def percent(x):
    return ">99.9" if .999 < x < 1 else f"{x * 100:.1f}"


def matrices(directory, attn, subtitle, demo):
    fig = page(119, subtitle, demo)
    high = float(attn.max())
    for h in range(4):
        x = 34 + 40*h
        label(fig, x, 13, f"头 {h+1}", NAVY, True)
        for i, group in enumerate(GROUPS):
            y = 32 + i*39
            tile(fig, x, y, 31, attn[i, h], WEIGHTS, high, ticks=True)
            if h == 0:
                label(fig, 6, y, group, TEAL if i else NAVY, True)
    label(fig, 2, 96, "纵轴为查询位置，横轴为键位置。4×4 网格逐行编号 0–15。", ha="left")
    scale(fig, 2, 105, 44, WEIGHTS, high, "权重")
    label(fig, 173, 105, "各行和为 1，八个矩阵共用色标。", GRAY, ha="right", size=8)
    label(fig, 2, 113, "优先展示仅 AB 正确的个例。权重不能证明因果关系，两个模型的同号头未必对应。", ha="left", size=8)
    save(fig, directory, "f18a")


def heatmaps(directory, pixels, attn, features, subtitle, demo):
    fig = page(125, subtitle, demo)
    received = attn.mean(-2).reshape(2, 2, 4, 4, 4)
    np.testing.assert_allclose(received.sum((-1, -2)), 1., atol=1e-6)
    limits = [max(float(features[:, :, layer].max()), 1e-8) for layer in (0, 1)]
    attention_max = float(received.max())
    for i, title in enumerate(["输入", "卷积 1", "卷积 2", "头 1", "头 2", "头 3", "头 4"]):
        label(fig, 33+i*21.5, 13, title, NAVY, True)
    for gi, group in enumerate(GROUPS):
        for v in range(2):
            y = 26 + 21*(gi*2+v)
            label(fig, 2, y, f"{group} " + ("右移" if v else "原图"),
                  TEAL if gi else NAVY, True, "left", size=8.5)
            tile(fig, 33, y, 18.5, pixels[v], "Greys", 1.)
            for layer in (0, 1):
                tile(fig, 54.5+21.5*layer, y, 18.5, features[gi, v, layer], FEATURE, limits[layer])
            for h in range(4):
                tile(fig, 97.5+h*21.5, y, 18.5, received[gi, v, h], WEIGHTS, attention_max)
    rule(fig, 57.5)
    scale(fig, 2, 104, 18, FEATURE, limits[0], "卷积1")
    scale(fig, 59, 104, 18, FEATURE, limits[1], "卷积2")
    scale(fig, 116, 104, 18, WEIGHTS, attention_max, "均值")
    label(fig, 2, 112, "输入为 8×8 墨量（0–1）。卷积图为 8×8，取 ReLU 后各通道的均方根，各层单独定标。", ha="left", size=8)
    label(fig, 2, 119, "4×4 键网格对 16 个查询取平均权重。不同模型的同号头未必对应，权重不能证明因果。", ha="left", size=8)
    save(fig, directory, "f18b")


def cases(directory, rows, x, moved, demo):
    fig = page(120, "右移一格 · 两模型按移动后是否正确分组", demo)
    centers = (16, 36, 54, 74, 95, 114, 135, 160)
    for col, txt in zip(centers, ("结果", "数量", "ID", "原图", "右移", "真值", "T 预测", "AB 预测")):
        label(fig, col, 14, txt, NAVY, True)
    for i, (name, row) in enumerate(zip(TYPES, rows)):
        y = 28 + i*21
        rule(fig, y - 10.5)
        label(fig, centers[0], y, name, (NAVY, TEAL, ORANGE, GRAY)[i], True, size=8.5)
        label(fig, centers[1], y, row["count"])
        if not row["count"]:
            label(fig, 104, y, "本组无样本", GRAY)
            continue
        j = row["index"]
        label(fig, centers[2], y, row["id"])
        tile(fig, centers[3], y, 17, x[j, 0], "Greys", 1.)
        tile(fig, centers[4], y, 17, moved[j, 0], "Greys", 1.)
        label(fig, centers[5], y, row["truth"], bold=True)
        for k, group in enumerate(GROUPS):
            col = centers[6+k]
            before, after = row[group]["predictions"]
            label(fig, col, y-2, f"{before} → {after}", TEAL if after == row["truth"] else ORANGE, True)
            conf = " → ".join(percent(v) for v in row[group]["confidence"])
            label(fig, col, y+4, conf, GRAY, size=7.5)
    rule(fig, 102)
    label(fig, 2, 108, "预测与最高类别概率（%）均按原图 → 右移排列。图像墨量从白到黑对应 0–1。", ha="left", size=8)
    label(fig, 2, 115, "各组取右移后总墨量最接近本组中位数的样本，距离并列取最小 ID。示例不代表总体效果。", ha="left", size=8)
    save(fig, directory, "f19")


def run(demo):
    style()
    torch.set_num_threads(2)
    x, ids, y, models, p, hashes = synthetic() if demo else historical()
    directory = DEMO if demo else OUT
    directory.mkdir(parents=True, exist_ok=True)
    views = five(x)
    if list(views) != ["clean", "left", "right", "up", "down"]:
        raise ValueError("View order")
    moved = views["right"]
    rows = choose(ids, y, p[:, 1].argmax(-1), moved)
    selected = [row["index"] for row in rows if row["count"]]
    # Prefer the AB-correct/T-wrong category. Never switch the direction or seed.
    focus = next(rows[i]["index"] for i in (1, 2, 0, 3) if rows[i]["count"])
    pos = selected.index(focus)
    images = torch.stack([x[selected], moved[selected]], dim=1).flatten(0, 1)
    matrices_all, features_all, deviations = [], [], []
    for k, model in enumerate(models):
        expected = p[k][:, selected].transpose(1, 0, 2).reshape(-1, 10)
        a, f, err = capture(model, images, expected)
        matrices_all.append(a[2*pos:2*pos+2])
        features_all.append(f[2*pos:2*pos+2])
        deviations.append(err)
    a, f = np.stack(matrices_all), np.stack(features_all)
    for row, category in zip(rows, TYPES):
        row["category"] = category
        if row["count"]:
            j = row["index"]
            total = float(x[j].double().sum())
            keep = float(moved[j].double().sum())
            row.update(truth=int(y[j]), original_mass=total, moved_mass=keep,
                       lost_fraction=(1 - keep / total) if total else None)
            for i, group in enumerate(GROUPS):
                pair = p[i, :, j]
                row[group] = dict(predictions=pair.argmax(-1).tolist(), confidence=pair.max(-1).tolist())
    pixels = torch.stack([x[focus, 0], moved[focus, 0]]).numpy()
    subtitle = f"ID {ids[focus]} · 真值 {y[focus]}"
    for i, group in enumerate(GROUPS):
        pred = p[i, 1, focus]
        subtitle += f"    {group} 判 {pred.argmax()} ({percent(pred.max())}%)"
    matrices(directory, a[:, 1], subtitle+" · 右移一格", demo)
    heatmaps(directory, pixels, a, f, subtitle+" · 右移后预测", demo)
    cases(directory, rows, x, moved, demo)
    record = dict(selection="right; nearest median retained mass; tie lowest ID",
                  focus_order=[TYPES[i] for i in (1, 2, 0, 3)], synthetic=demo, seed=None if demo else SEED, source_sha256=hashes,
                  focus_id=int(ids[focus]), groups=GROUPS, views=VIEWS, samples=rows,
                  max_abs_probability_error=deviations)
    np.savez_compressed(directory / "f18_arrays.npz", pixels=pixels, weights=a, rms=f)
    (directory / "f19_cases.json").write_text(json.dumps(record, ensure_ascii=False,
                                                         allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--history", action="store_true")
    run(parser.parse_args().synthetic)
