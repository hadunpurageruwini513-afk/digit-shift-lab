"""Render fixed-model diagnostics from completed, locked prediction caches.

Run python fig_domain.py after evaluating both domains. This script never
loads weights or images. Model predictions are not ensembled across seeds.
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from fig_arch import setup, INK, TEAL, RUST, DARK, GRAY, LIGHT, OUT

RUN = Path(__file__).resolve().parents[1] / "07_实验日志与原始数据"
GROUPS = ("T", "A", "B", "AB")
SEEDS = (17, 42, 73, 107, 131)
BASE = ("clean", "left", "right", "up", "down")
EXTRA = ("left_2", "right_2", "up_2", "down_2",
         "rotate_-10", "rotate_10", "rotate_-20", "rotate_20",
         "gaussian_0.05", "gaussian_0.1", "salt_pepper_0.03", "salt_pepper_0.08",
         "occlusion_1", "occlusion_2", "brightness_-0.1", "brightness_0.1",
         "brightness_-0.2", "brightness_0.2", "contrast_0.8", "contrast_1.2",
         "contrast_0.6", "contrast_1.4")
CAPTIONS = ("原图", "左移 1 格", "右移 1 格", "上移 1 格", "下移 1 格",
            "左移 2 格", "右移 2 格", "上移 2 格", "下移 2 格",
            "旋转 −10°", "旋转 +10°", "旋转 −20°", "旋转 +20°",
            "高斯 σ 0.05", "高斯 σ 0.10", "椒盐 3%", "椒盐 8%",
            "遮挡 1×1", "遮挡 2×2", "亮度 −0.1", "亮度 +0.1",
            "亮度 −0.2", "亮度 +0.2", "对比度 0.8", "对比度 1.2",
            "对比度 0.6", "对比度 1.4")


def score(y, prob):
    """Accuracy by condition and joint five-view confusion counts."""
    prob = np.asarray(prob, dtype=np.float64)
    if (not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1 or
            not np.allclose(prob.sum(-1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid probability")
    pred = prob.argmax(-1)
    acc = (pred == y).mean(1) * 100
    codes = (10*y[None, :].astype(np.int64) + pred[:5]).ravel()
    counts = np.bincount(codes, minlength=100).reshape(10, 10)
    expected = 5*np.bincount(y.astype(np.int64), minlength=10)
    if (not np.array_equal(counts.sum(1), expected) or np.any(expected == 0)
            or not np.isclose(counts.trace()/counts.sum()*100, acc[:5].mean())):
        raise ValueError("Five-view aggregation mismatch")
    return acc, counts


def collect(domain):
    n = {"history": 765, "external": 10000}[domain]
    names = BASE + EXTRA if domain == "history" else BASE
    ref = None
    accuracy = np.empty((4, 5, len(names)))
    matrices = np.zeros((4, 10, 10), dtype=np.int64)
    for g, group in enumerate(GROUPS):
        for s, seed in enumerate(SEEDS):
            label = f"{group}_{seed}"
            with np.load(RUN/domain/(label+".npz"), allow_pickle=False) as z:
                ids, y, prob = z["ids"], z["y"], z["prob"]
                lock = z["lock"].item()
                if (not isinstance(lock, str) or not lock.strip() or z["label"].item() != label or z["names"].tolist() != list(names)
                        or ids.shape != (n,) or np.unique(ids).size != n
                        or y.shape != (n,) or y.dtype.kind not in "iu" or y.min() < 0
                        or y.max() > 9 or prob.shape != (len(names), n, 10)):
                    raise ValueError(label)
                if ref is None:
                    ref = (ids, y, lock)
                if (not np.array_equal(ids, ref[0]) or not np.array_equal(y, ref[1])
                        or lock != ref[2]):
                    raise ValueError("Mismatched lock, IDs or labels")
                accuracy[g, s], counts = score(y, prob)
                matrices[g] += counts
    return accuracy, 100*matrices/matrices.sum(2, keepdims=True), ref[2]


def canvas(h):
    fig = plt.figure(figsize=(175/25.4, h/25.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0,175), ylim=(h,0))
    ax.set_axis_off()
    return ax


def txt(ax, x, y, text, size=8.6, color=DARK, bold=False, align="center"):
    ax.text(x, y, text, color=color, fontsize=size, fontweight="bold" if bold else "normal",
            ha=align, va="center")


def box(ax,x,y,w,h,c):
    ax.add_patch(Rectangle((x,y), w,h,facecolor=c,edgecolor="none"))


def gradient(value, color):
    rgb = np.array(mpl.colors.to_rgb(color))
    return 1-(1-rgb)*np.clip(value,0,100)/100


def finish(ax,name,path):
    for ext in ("pdf","png"):
        ax.figure.savefig(path/(name+"."+ext),dpi=300,facecolor="white")
    plt.close(ax.figure)


def with_score(seed_accuracy):
    # Compute each seed's five-view score before measuring across-seed scatter.
    series = np.concatenate((seed_accuracy,seed_accuracy[:,:,:5].mean(2,keepdims=True)),axis=2)
    return series.mean(1),series.std(1,ddof=1)


def history_panel(seed_accuracy, path):
    acc,sd=with_score(seed_accuracy)
    a=canvas(124)
    txt(a,2,5,"历史集  |  27 种条件下的准确率（%）",10,INK,True,"left")
    txt(a,173,5,"765 张图像，均值 ± 5 种子样本标准差",8.3,GRAY,False,"right")
    for x,sequence in ((2,[*range(13),27]),(90,range(13,27))):
        box(a,x,11,83,6,INK)
        for i,s in enumerate(("条件",)+GROUPS):
            txt(a,x+(13 if not i else 26+(i-.5)*14.25),14,s,8.3,"white",True)
        for j,k in enumerate(sequence):
            y=17.4+j*6.1
            box(a,x,y,25.7,5.8,"#EEF4F7")
            txt(a,x+12.85,y+2.9,(CAPTIONS+("五条件均值",))[k],8.1)
            for col,v in enumerate(acc[:,k]):
                left=x+26+14.25*col
                box(a,left,y,13.98,5.8,gradient(v,INK))
                txt(a,left+7,y+2.9,f"{v:.1f}±{sd[col,k]:.1f}",7.0,"white" if v>=62 else "#061E2C")
    txt(a,2,108,"单元格颜色按均值统一映射",8.2,GRAY,False,"left")
    for j in range(101):
        box(a,59+.55*j,106,.58,4,gradient(j,INK))
    txt(a,57,108,"0%",8.2,GRAY,False,"right")
    txt(a,117,108,"100%",8.2,GRAY,False,"left")
    txt(a,173,108,"正角为逆时针旋转",8.2,GRAY,False,"right")
    txt(a,87.5,120,"五条件为原图及四向各移 1 格。",7.9,GRAY)
    txt(a,87.5,115,"每个种子先求五条件均值，再跨种子算标准差。请结合波动判读。亮度和 σ 按 [0, 1] 灰度，遮挡边长单位为像素。",7.9,GRAY)
    finish(a,"f13_acc",path)


def cell_label(v):
    if v==0:
        return "0"
    if v<1:
        return "<1"
    return "99+" if 99.5<=v<100 else f"{v:.0f}"


def domain_panel(seed_accuracy,cm,external,path):
    acc,sd=with_score(seed_accuracy)
    h=155 if external else 120
    a=canvas(h)
    label="外部 MNIST  |  10 000 张" if external else "历史集  |  765 张"
    txt(a,2,5,label,10,INK,True,"left")
    txt(a,173,5,"原图及四向各移 1 格，均值 ± 5 种子样本标准差" if external else "原图及四向各移 1 格，5 个种子等权",8.5,GRAY,False,"right")
    if external:
        for row in range(5):
            y=10+6.4*row
            box(a,2,y,171,6.1,INK if not row else ("#F0F4F7" if row%2 else "#F7F9FB"))
            if row:
                words=[GROUPS[row-1]]+[f"{v:.2f}±{d:.2f}" for v,d in zip(acc[row-1],sd[row-1])]
            else:
                words=("准确率（%）","原图","左移","右移","上移","下移","五条件均值")
            for j,s in enumerate(words):
                txt(a,2+(j+.5)*171/7,y+3.05,s,8.2,"white" if not row else DARK,j==6 or row==0)
    y0=h-99
    w=6.72
    for x0,g in ((11,0),(100,3)):
        txt(a,x0+5*w,y0-6,GROUPS[g]+"   行归一化混淆矩阵（%）",9,INK,True)
        for i in range(10):
            txt(a,x0-3,y0+(i+.5)*w,str(i),8.4,GRAY)
            txt(a,x0+(i+.5)*w,y0+10*w+3,str(i),8.4,GRAY)
            for j in range(10):
                v=cm[g,i,j]
                col=TEAL
                shade=v
                box(a,x0+j*w,y0+i*w,w-.17,w-.17,gradient(shade,col))
                value=cell_label(v)
                txt(a,x0+(j+.5)*w,y0+(i+.5)*w,value,7.3,"white" if shade>78 else ("#92A4AD" if v==0 else "#031B21"))
    for i in range(101):
        box(a,58+i*.58,h-23,.62,3.3,gradient(i,TEAL))
    txt(a,55,h-21.4,"0%",8,GRAY,False,"right")
    txt(a,119,h-21.4,"100%",8,GRAY,False,"left")
    txt(a,87.5,h-15,"仅展示预设主比较 T 与 AB 的混淆矩阵。行是真实类别，列是预测类别。对角线按各类样本量加权得到总体准确率。",7.8,GRAY)
    txt(a,87.5,h-10,"五条件与五种子的计数相加后按行归一，同图重复预测不独立。颜色按比例线性映射。",8.2,GRAY)
    note="非零且不足 1% 单列为 <1，其余按整数百分比显示。"
    if np.any((cm[[0,3]]>=99.5)&(cm[[0,3]]<100)):
        note+="99+ 表示至少 99.5% 且未到 100%。"
    if external:
        note+="五条件均值先在每个种子内求平均，再跨种子计算标准差。"
    txt(a,87.5,h-4,note,7.9,GRAY)
    finish(a,"f14" if external else "f13_cm",path)


def curves(seed_accuracy, path):
    """Use only measured levels. Negative motion means left or up."""
    acc=seed_accuracy.mean(1)
    a=canvas(143)
    txt(a,2,5,"历史集  |  扰动强度与准确率（%）",10,INK,True,"left")
    txt(a,173,5,"765 张图像，5 个种子等权平均",8.3,GRAY,False,"right")
    panels=(
        ("水平位移（格）", (-2,-1,0,1,2), (5,1,0,2,6)),
        ("垂直位移（格）", (-2,-1,0,1,2), (7,3,0,4,8)),
        ("旋转角度（°）", (-20,-10,0,10,20), (11,9,0,10,12)),
        ("亮度偏移", (-.2,-.1,0,.1,.2), (21,19,0,20,22)),
        ("对比度倍数", (.6,.8,1,1.2,1.4), (25,23,0,24,26)),
        ("高斯噪声标准差", (0,.05,.1), (0,13,14)),
        ("椒盐噪声概率（%）", (0,3,8), (0,15,16)),
        ("方形遮挡边长（格）", (0,1,2), (0,17,18)))
    if sorted(i for _,_,ids in panels for i in ids if i)!=list(range(1,27)):
        raise ValueError("Condition count")
    for k,(title,x,indices) in enumerate(panels):
        row,col=divmod(k,3)
        x0,y0=11+56*col,17+40.5*row
        ax=a.figure.add_axes((x0/175,1-(y0+26)/143,47/175,26/143))
        txt(a,x0+23.5,y0-4,title,8.6,INK,True)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-3,103)
        ax.set_yticks((0,25,50,75,100))
        ax.set_xticks(x,labels=[f"{u:g}" for u in x])
        ax.tick_params(length=0,labelsize=7.4,pad=2)
        ax.grid(axis="y",lw=.55,color=LIGHT)
        ax.set_axisbelow(True)
        for g,(color,marker,style) in enumerate(zip(
                (INK,TEAL,RUST,"#71558C"),("o","s","^","D"),("-","--","-.",":"))):
            ax.plot(x,acc[g,list(indices)],color=color,marker=marker,linestyle=style,
                    ms=3.9-.38*g,lw=1.1,mfc="none",mew=.85,label=GROUPS[g])
    handles,legends=ax.get_legend_handles_labels()
    a.legend(handles,legends,ncol=2,loc="center",bbox_to_anchor=(.839,.282),
             frameon=False,fontsize=9,columnspacing=1,handlelength=2.8)
    txt(a,146.5,114,"负值表示向左或向上",8.0,GRAY)
    txt(a,146.5,120,"正角为逆时针旋转",8.0,GRAY)
    txt(a,87.5,134,"各图仅改变一种扰动。对比度 1 或其余扰动 0 对应原图，折线仅连接实测点。亮度与高斯噪声按 [0, 1] 像素尺度。",7.9,GRAY)
    txt(a,87.5,139,"曲线表示均值。部分强扰动下种子差异较大，均值和样本标准差见附录扰动准确率表。",8.1,GRAY)
    finish(a,"f13",path)


def main():
    history,hm,lock=collect("history")
    external,em,remote=collect("external")
    if lock!=remote:
        raise ValueError("Two domains have different weight locks")
    setup()
    curves(history,OUT)
    history_panel(history,OUT)
    domain_panel(history,hm,False,OUT)
    domain_panel(external,em,True,OUT)


if __name__=="__main__":
    main()
