"""Generate the README figure directly from the per-image audit arrays."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run import ROOT, check_manifest, load_hits


def main():
    cfg = check_manifest()
    _, val = load_hits("validation", cfg)
    _, ext = load_hits("external", cfg)
    navy, teal, rust = "#193650", "#007B70", "#B34920"
    gray = "#526577"
    plt.rcParams.update({"font.size": 11, "text.color": navy, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "xtick.color": gray, "ytick.color": gray})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2))
    fig.subplots_adjust(left=.09, right=.965, bottom=.18, top=.75, wspace=.41)
    for ax in (left, right):
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE7EC", lw=.8)
        ax.set_ylim(4.6, -.6)
    fig.text(.09, .90, "One-pixel shifts on UCI digits", weight="bold", size=15)
    fig.text(.09, .81, "Validation accuracy (%)   /   mean of five seeds", color=gray)
    fig.text(.605, .90, "Transfer to MNIST", weight="bold", size=15)
    fig.text(.605, .81, "AB minus T   /   five-view score difference (pp)", color=gray)
    left.set_yticks(range(5), ["Clean", "Left", "Right", "Up", "Down"])
    left.set_xlim(60, 102)
    left.set_xticks([60, 70, 80, 90, 100])
    for i, (t, a) in enumerate(zip(val["T"].mean((0, 2))*100, val["A"].mean((0, 2))*100)):
        left.plot([t, a], [i, i], color="#A2C1C8", lw=3)
        left.scatter(t, i, s=66, color=navy, label="T   baseline" if i == 0 else None, zorder=3)
        left.scatter(a, i, s=66, marker="D", color=teal, label="A   low-pass" if i == 0 else None, zorder=4)
        if i >= 3:
            left.text((t+a)/2, i-.19, f"+{a-t:.1f}", ha="center", color=teal, weight="bold")
    left.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.055, -.16))
    delta = (ext["AB"].mean((1, 2)) - ext["T"].mean((1, 2))) * 100
    right.set_yticks(range(5), [f"Seed {s}" for s in cfg["seeds"]])
    right.set_xlim(-11, 13)
    right.set_xticks([-10, -5, 0, 5, 10])
    right.axvline(0, lw=1, color=gray)
    for i, d in enumerate(delta):
        color = teal if d > 0 else rust
        right.barh(i, d, height=.45, color=color)
        right.text(d + np.sign(d)*.45, i, f"{d:+.2f}", va="center",
                   ha="left" if d > 0 else "right", color=color, weight="bold")
    fig.text(.605, .043, f"Mean {delta.mean():+.2f} pp    /    seed SD {delta.std(ddof=1):.2f} pp", color=gray)
    fig.savefig(ROOT / "docs" / "evidence.png", dpi=155, facecolor="white")


if __name__ == "__main__":
    main()
