"""Rebuild f01–f06 with python fig_arch.py. No access to held-out image pixels."""
import csv
from pathlib import Path
import warnings
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle
from dataset import DATA, HASH, SPLIT, check

OUT = Path(__file__).resolve().parents[1] / '10_科研图表'
INK, TEAL, RUST = '#244766', '#087E81', '#B35C24'
DARK, GRAY, LIGHT = '#172F42', '#496374', '#D3DFE6'
PALE = {INK:'#EFF4F8', TEAL:'#E6F5F2', RUST:'#FCF0E6'}
def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei')
                 if f in names),None)
    if font is None:
        raise RuntimeError('Install Microsoft YaHei or Noto Sans CJK SC first')
    mpl.rcParams.update({'font.family':font,'font.size':9,'text.color':DARK,'axes.labelcolor':DARK,
                         'ytick.color':GRAY,'xtick.color':GRAY,'pdf.fonttype':42,'mathtext.fontset':'stix',
                         'hatch.linewidth':.55,'axes.unicode_minus':False})
    warnings.filterwarnings('error', message='Glyph .* missing from font.*')

def data():
    meta = list(csv.DictReader(check((DATA/'split.csv').read_bytes(),SPLIT).decode().splitlines()))
    counts = np.array([[sum(r['part']==p and int(r['label'])==i for r in meta)
                       for i in range(10)] for p in ('train','val','test')])
    assert counts.sum(1).tolist()==[2293,765,765]
    ids = np.array([[int(r['id']) for r in meta if r['part']=='train' and int(r['label'])==i][:3]
                    for i in range(10)])
    lines = check((DATA/'optdigits.tra').read_bytes(),HASH).splitlines()
    rows = np.loadtxt([lines[i] for i in ids.ravel()],delimiter=',')
    assert np.array_equal(rows[:,-1],np.repeat(np.arange(10),3))
    return counts, ids, rows[:,:64].reshape(10,3,8,8)/16

def page():
    fig = plt.figure(figsize=(175/25.4,80/25.4))
    ax=fig.add_axes((0,0,1,1),xlim=(0,175),ylim=(0,80))
    ax.axis('off')
    return ax

def save(ax,num):
    for ext in ('pdf','png'):
        ax.figure.savefig(OUT/f'f{num:02d}.{ext}',dpi=300,facecolor='white')
    plt.close(ax.figure)

def label(a,x,y,s,size=9,c=DARK,b=False,ha='center'):
    return a.text(x,y,s,fontsize=size,color=c,fontweight='bold' if b else 'normal',
                  ha=ha,va='center',linespacing=1.35)

def box(a,x,y,w,h,title,desc='',c=INK):
    a.add_patch(Rectangle((x,y),w,h,facecolor=PALE[c],edgecolor=c,lw=.7))
    label(a,x+w/2,y+h*(.69 if desc else .5),title,9,c,True)
    if desc:
        label(a,x+w/2,y+.31*h,desc,8.4)

def arrow(a,x,y,X,Y):
    a.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',lw=.95,
                                mutation_scale=9,shrinkA=.8,shrinkB=.8,color=GRAY))

def chain(a,y,h,items,gap=6,offset=0):
    x=offset+(175-sum(t[0] for t in items)-gap*(len(items)-1))/2
    for i,(w,*args) in enumerate(items):
        if i: arrow(a,x-gap,y+h/2,x,y+h/2)
        box(a,x,y,w,h,*args)
        x+=w+gap

def line(a,y):
    a.plot([2,173],[y,y],lw=.75,color=LIGHT)

def distribution(counts):
    a=page()
    p=a.figure.add_axes([.106,.166,.878,.69])
    p.spines[:].set_visible(False)
    p.set_axisbelow(True)
    p.grid(axis='y',color=LIGHT,lw=.65)
    p.tick_params(length=0)
    base=np.zeros(10)
    for vals,c,fg,hatch,part in zip(counts,[INK,'#A4D6CF','#FCE1C9'],['white',DARK,DARK],
                                     [None,None,'///'],['训练','验证','历史测试']):
        bars=p.bar(np.arange(10),vals,bottom=base,width=.78,color=c,
                   edgecolor=RUST if hatch else 'white',hatch=hatch,lw=.5,
                   label=f'{part}  {vals.sum():,}')
        p.bar_label(bars,labels=vals,label_type='center',color=fg,fontsize=8.8,
                    bbox={'boxstyle':'square,pad=.12','facecolor':c,'edgecolor':'none'})
        base+=vals
    for i,n in enumerate(base):
        p.text(i,n+6,str(int(n)),ha='center',va='bottom',fontsize=8.5,bbox={'facecolor':'white','edgecolor':'none','pad':.4})
    p.set(xlim=(-.55,9.55),ylim=(0,445),xticks=range(10),yticks=range(0,401,100),
          xlabel='数字类别',ylabel='样本数（张）')
    p.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.17),frameon=False)
    save(a,1)

def samples(ids,images):
    a=page()
    for d in range(10):
        x=15+15.8*d
        label(a,x+7.3,75.5,str(d),10,INK,True)
        for j,y in enumerate((55,34,13)):
            a.imshow(images[d,j],extent=(x,x+14.6,y,y+14.6),cmap='gray',
                     vmin=0,vmax=1,interpolation='none',origin='upper')
            label(a,x+7.3,y-2.6,str(ids[d,j]),8,GRAY)
    for j,y in enumerate((55,34,13)):
        label(a,7,y+7.3,f'第{j+1}张',8.3,TEAL,True)
    line(a,6.8)
    label(a,87.5,3.3,'每类按训练集归档顺序取前三张，图下为归档 ID（从 0 起）。灰度由黑到白对应计数 0 至 16。',8.5)
    save(a,2)

def flow():
    a=page()
    for y,title,c in [(69,'内部\n划分',INK),(50,'模型\n开发',TEAL),(28,'锁后\n外测',RUST)]:
        label(a,10,y,title,9,c,True)
    chain(a,61,16,[(33,'UCI 数字图像','3,823 张 · 8×8'),(31,'归一化','像素计数 ÷ 16'),
                    (33,'分层划分','固定归档 ID'),(40,'开发与历史测试','3,058 张与 765 张')],5,9)
    chain(a,42,16,[(34,'训练模型','训练集 2,293 张',TEAL),(32,'验证评分','验证集 765 张',TEAL),
                    (34,'配置选择','仅用验证表现',TEAL),(37,'锁定程序与权重','核对 SHA256',INK)],5,9)
    line(a,39)
    chain(a,20,16,[(35,'MNIST 外测','10,000 张 · 28×28',RUST),(42,'归一化与填边','除 255，四边补零 2 格'),
                    (33,'4×4 均值池化','32×32 至 8×8'),(29,'跨域评测','只作评估',RUST)],4,9)
    label(a,87.5,12,'五条件得分为原图和左、右、上、下各平移一格的准确率均值。平移空位补零。',8.8)
    label(a,87.5,5,'已观察的 765 张历史测试图仅作锁定后对照。历史测试与外部评测均不参与选型。',8.8)
    save(a,3)

def baseline():
    a=page()
    label(a,3,74,'T   卷积、编码与分类',10,INK,True,'left')
    label(a,172,74,'单张输入，特征图按通道 × 高 × 宽表示',8.5,GRAY,False,'right')
    chain(a,49,19,[(27,'灰度图','1×8×8'),(40,'3×3 卷积 · 16','BN + ReLU'),(40,'3×3 卷积 · 32','BN + ReLU'),
                   (42,'2×2 最大池化','步长 2 · 32×4×4',TEAL)])
    arrow(a,154,49,154,41)
    items=[(3,34,'线性分类','32 至 10 类'),(44,34,'均值聚合','沿序列取均值'),
           (85,44,'Transformer','单层 · 4 个头'),(136,36,'空间展开','16×32')]
    for x,w,t,d in items:
        box(a,x,22,w,19,t,d,TEAL if x>=85 else INK)
        if x!=3: arrow(a,x,31.5,x-7,31.5)
    line(a,17)
    label(a,3,11.6,'两层卷积均取步长 1、零填充 1。T 无位置嵌入，TP 在展开后加可学习绝对位置嵌入。',8.7,DARK,False,'left')
    label(a,3,4.7,'CNN 直接对展开的序列取均值。CNNA、TA、TPA 分别在 CNN、T、TP 的训练中加水平平移。',8.7,DARK,False,'left')
    save(a,4)

def combined():
    a=page()
    label(a,3,74,'AB   两处卷积归一化与一次空间采样',10,INK,True,'left')
    label(a,172,74,'编码器、均值聚合与分类头沿用 T',8.8,GRAY,False,'right')
    chain(a,50,18,[(23,'灰度图','1×8×8'),(36,'卷积 · 16','GN + ReLU',TEAL),
                   (36,'卷积 · 32','GN + ReLU',TEAL),(29,'池化与低通','32×4×4',RUST),
                   (25,'展开','16×32')],5)
    line(a,45)
    label(a,3,39,'B   逐样本分组归一化',9.5,TEAL,True,'left')
    label(a,172,39,'各层均分为 4 组，每组跨通道和空间计算均值与方差。',8.8,DARK,False,'right')
    label(a,3,30,'A   采样过程',9.5,RUST,True,'left')
    label(a,172,30,r'固定逐通道滤波核  $h = [1,2,1]^{\mathsf{T}}[1,2,1]/16$',9,DARK,False,'right')
    chain(a,4,19,[(30,'输入特征','32×8×8'),(42,'2×2 最大池化','步长 1 · 32×7×7',RUST),
                  (34,'反射填边 1 格','32×9×9',RUST),(43,'3×3 低通卷积','步长 2 · 32×4×4',RUST)])
    save(a,5)

def transformer():
    a=page()
    label(a,3,74,'Pre-LN   先归一化，再计算分支输出',10,INK,True,'left')
    label(a,172,74,'省略批维度，各残差节点均为 16×32',8.7,GRAY,False,'right')
    for start,title,desc,c in [(10,'多头自注意力','4 头 × 8 维',TEAL),(91,'前馈网络','32 → 64 → 32',RUST)]:
        box(a,start,44,15,16,'LN','',INK)
        arrow(a,start+15,52,start+18,52)
        box(a,start+18,44,29,16,title,desc,c)
        arrow(a,start+47,52,start+50,52)
        box(a,start+50,44,19,16,'Drop','0.1',INK)
        arrow(a,start+69,52,start+73,52)
        a.add_patch(Circle((start+76,52),3,edgecolor=INK,facecolor='white'))
        label(a,start+76,52.3,'+',11,INK,True)
        a.plot([start-1,start-1,start+76],[52,66,66],color=GRAY,lw=.9)
        arrow(a,start+76,66,start+76,55)
        a.plot([start-2,start],[52,52],color=GRAY,lw=.9)
    label(a,4,52,'$X$',11)
    a.plot([6.5,8],[52,52],color=GRAY,lw=.9)
    arrow(a,170,52,174.5,52)
    line(a,39)
    label(a,3,33,'每个头',9.3,TEAL,True,'left')
    label(a,96,33,r'$P=\mathrm{softmax}(QK^{\mathsf{T}}/\sqrt{8}), \quad H=PV, \quad Q,K,V\in \mathbb{R}^{16\times8}, \quad P\in \mathbb{R}^{16\times16}$',10.5)
    label(a,3,23,'合并',9.3,TEAL,True,'left')
    label(a,31,23,'注意力沿键维度归一化，拼接四个头后线性投影至 32 维。',8.8,DARK,False,'left')
    label(a,3,14,'前馈',9.3,RUST,True,'left')
    label(a,31,14,'每个位置共享两层线性变换，中间使用 GELU 激活。',8.8,DARK,False,'left')
    label(a,3,5,'正则化',9.3,INK,True,'left')
    label(a,31,5,'LN 沿特征维归一化。Drop 表示 Dropout，仅训练时随机置零。',8.8,DARK,False,'left')
    save(a,6)

if __name__=='__main__':
    setup()
    counts,ids,images=data()
    distribution(counts)
    samples(ids,images)
    flow()
    baseline()
    combined()
    transformer()

