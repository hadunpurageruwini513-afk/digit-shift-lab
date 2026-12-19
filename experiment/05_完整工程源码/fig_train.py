"""Validation-only figures. Run after formal training and benchmarking."""
import json
from pathlib import Path
import numpy as np
from matplotlib.ticker import NullLocator
from models.build import macs, build
from fig_arch import setup, page, label, save, INK, TEAL, RUST, LIGHT, GRAY, DARK

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'07_实验日志与原始数据'
CORE=('T','A','B','AB')
COLORS=(INK,TEAL,RUST,'#71558C')
MARKS=('o','s','^','D')
LINES=('-','--','-.',':')
VIEWS=('clean','left','right','up','down')

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def collect():
    cfg=read(HERE/'configs/main.json')
    groups=cfg['groups']
    seeds=cfg['seeds']
    rates=cfg['rates']
    pilot,formal=[read(RUN/stage/'summary.json') for stage in ('pilot','formal')]
    lr=formal['selected_lr']
    assert lr==pilot['selected_lr'] and lr in rates
    assert len(groups)==10 and len(seeds)==5 and cfg['epochs']==25
    for summary,n in ((pilot,len(rates)),(formal,len(seeds))):
        assert len(summary['rows'])==len(groups)*n
        for r in summary['rows']:
            assert r['epochs']==25
            assert np.isclose(r['score'],sum(r[k] for k in VIEWS)/3825,rtol=0,atol=1e-12)
    def extract(group,seed,rate,summary):
        row,=[r for r in summary['rows'] if (r['group'],r['seed'],r['lr'])==(group,seed,rate)]
        return row
    search=np.array([[extract(g,cfg['pilot_seed'],r,pilot)['score'] for r in rates] for g in groups])*100
    records=[]
    for g in groups:
        block=[]
        for s in seeds:
            row=extract(g,s,lr,formal)
            log=read(RUN/'formal'/f'{g}_{s}_{lr:g}'/'epochs.json')
            assert [x['epoch'] for x in log]==list(range(1,26))
            assert all(x['lr']==lr for x in log)
            assert all(row[k]==log[-1][k] for k in (*VIEWS,'score'))
            assert all(np.isclose(x['score'],sum(x[k] for k in VIEWS)/3825,rtol=0,atol=1e-12) for x in log)
            block.append(log)
        records.append(block)
    def values(key):
        out=np.array([[[r[key] for r in log] for log in block] for block in records])
        assert np.isfinite(out).all()
        return out
    vote=[sum(sum(extract(g,cfg['pilot_seed'],r,pilot)[k] for k in VIEWS) for g in CORE) for r in rates]
    assert lr==max(zip(vote,rates),key=lambda pair:(pair[0],-pair[1]))[1]
    return groups,seeds,rates,search,values

def axes(x=.124,y=.20,w=.85,h=.645,grid='y'):
    a=page()
    p=a.figure.add_axes((x,y,w,h))
    p.set_axisbelow(True)
    p.grid(axis=grid,lw=.65,color=LIGHT)
    p.spines[['right','top']].set_visible(False)
    for k in ('left','bottom'):
        p.spines[k].set_color(GRAY)
        p.spines[k].set_linewidth(.7)
    p.tick_params(labelsize=8.5,length=2)
    return a,p

def key(a,handles,n,top=.99):
    a.figure.legend(handles=handles,ncol=n,loc='upper center',bbox_to_anchor=(.52,top),
                    frameon=False,fontsize=8.6,columnspacing=1.6,handletextpad=.5)

def curves(groups,values):
    x=np.arange(1,26)
    for i,field,title in [(7,'loss','训练交叉熵'),(8,'score','验证五条件得分（%）')]:
        a,p=axes()
        handles=[]
        for g,c,m,ls in zip(CORE,COLORS,MARKS,LINES):
            y=values(field)[groups.index(g)]*(100 if i==8 else 1)
            h,=p.plot(x,y.mean(0),color=c,ls=ls,marker=m,lw=1.4,ms=4,markevery=4,label=g)
            handles.append(h)
        key(a,handles,4)
        p.set(xlim=(.5,25.5),xticks=[1,5,10,15,20,25],xlabel='训练轮次（曲线为五个种子的均值）',ylabel=title)
        if i==7:
            if np.any(values(field)<=0):
                raise ValueError("Log axis requires strictly positive losses")
            p.set_yscale('log')
            p.set_ylabel('训练交叉熵（对数轴）')
            p.yaxis.set_minor_locator(NullLocator())
            p.set_yticks([1e-4,.001,.01,.1,1],labels=['0.0001','0.001','0.01','0.1','1'])
        else:
            p.set_ylim(0,100)
        save(a,i)
    a,p=axes(y=.2,h=.69)
    y=values('lr')*1000
    assert np.all(y==y[0,0,0])
    p.plot(x,y[0,0],color=TEAL,lw=1.9,marker='o',markevery=4,ms=4)
    p.set(xlim=(.5,25.5),ylim=(0,3.5),xticks=[1,5,10,15,20,25],
          xlabel='训练轮次',ylabel=r'学习率（$\times\,10^{-3}$）')
    label(a,91,76,f'正式训练的 10 组 × 5 个种子均使用恒定学习率 {y[0,0,0]/1000:g}',9,INK,True)
    save(a,9)

def comparison(groups,values):
    a,p=axes()
    x=np.arange(len(groups))
    h=[]
    for dx,field,c,m,title in [(-.14,'clean',INK,'o','原图准确率'),(.14,'score',TEAL,'s','五条件得分')]:
        y=values(field)[:,:,-1]*100/(765 if field=='clean' else 1)
        h.append(p.errorbar(x+dx,y.mean(1),yerr=[y.mean(1)-y.min(1),y.max(1)-y.mean(1)],fmt=m,color=c,
                            ms=3.8,elinewidth=1.15,capsize=3,clip_on=False,label=title))
    key(a,h,2)
    lo=p.dataLim.ymin
    p.set(ylim=(min(70,lo-2),100),xlim=(-.5,9.5),xticks=x,xticklabels=groups,
          ylabel='验证表现（%）',xlabel='模型组别（点为末轮均值，竖线为五种子的最小值至最大值）')
    save(a,10)

def sensitivity(groups,rates,search):
    a,p=axes()
    x=np.arange(10)
    for j,row in enumerate(search):
        p.plot([j-.13,j+.13],row,lw=1,color=GRAY,zorder=1)
    handles=[]
    for dx,y,c,m,r in zip([-.13,.13],search.T,[INK,RUST],['o','x'],rates):
        avg=y[[groups.index(g) for g in CORE]].mean()
        h,=p.plot(x+dx,y,ls='none',marker=m,ms=6,color=c,markerfacecolor='none',
                  label=f'学习率 {r:g}   核心均值 {avg:.2f}%')
        handles.append(h)
    key(a,handles,2)
    p.set(ylim=(min(70,search.min()-2),100),xlim=(-.5,9.5),xticks=x,xticklabels=groups,
          ylabel='验证五条件得分（%）',xlabel='预试组别（固定种子 101，核心组为 T、A、B、AB）')
    save(a,11)

def ablation(groups,values):
    a,p=axes(x=.24,y=.205,w=.73,h=.65,grid='x')
    p.axvline(0,lw=1,c=DARK)
    t,aa,b,ab=[values('score')[groups.index(g),:,-1]*100 for g in CORE]
    diff=np.stack([aa-t,b-t,ab-t,ab-aa-b+t])
    for i,(row,c,m) in enumerate(zip(diff,COLORS,MARKS)):
        p.errorbar(row.mean(),i,xerr=row.std(ddof=1),fmt=m,ms=6,color=c,capsize=4)
        p.scatter(row,i+np.linspace(.11,.32,len(row)),s=15,marker='o',edgecolor=c,facecolor='white')
    p.set(yticks=range(4),yticklabels=['采样   A − T','归一化   B − T','联合   AB − T','交互   AB − A − B + T'],
          ylim=(3.55,-.35),xlabel='验证五条件得分差（百分点）')
    p.margins(x=.12)
    label(a,96,75,'实心点与误差棒表示配对差均值和样本标准差，空心点为各随机种子。',8.6)
    save(a,12)

def stability(groups,seeds,values):
    a,p=axes()
    x=np.arange(len(groups))
    scores=values('score')[:,:,-1]*100
    for j in range(len(groups)):
        p.axvspan(j-.39,j+.39,color='#F0F4F7',zorder=0)
    handles=[]
    for j,(s,c,m) in enumerate(zip(seeds,[*COLORS,'#424242'],[*MARKS,'x'])):
        h,=p.plot(x+(j-2)*.125,scores[:,j],color=c,marker=m,ms=4,ls='none',label=str(s))
        handles.append(h)
    key(a,handles,5)
    p.set(ylim=(min(70,scores.min()-2),100),xlim=(-.5,9.5),xticks=x,xticklabels=groups,
          ylabel='验证五条件得分（%）',xlabel='模型组别（图例为训练种子）')
    save(a,15)

def tradeoffs(groups,values):
    costs=read(RUN/'speed7.json')
    raw=read(RUN/'speed7_raw.json')['rows']
    spread={g:{} for g in groups}
    for g in groups:
        d=costs[g]
        assert d['rounds']==7 and [r['round'] for r in raw[g]]==list(range(1,8))
        assert d['macs']==macs(g)
        for k in ['latency_ms','throughput_ips']:
            v=[r[k] for r in raw[g]]
            spread[g][k]=np.ptp(np.quantile(v,[.25,.75],method='linear'))
            assert np.allclose([d[k],d[k+'_sd']],[np.median(v),np.std(v,ddof=1)],atol=1e-9,rtol=1e-12)
        for k in ['device','hardware','precision','warmup_per_batch_size','repetitions',
                  'latency_batch','throughput_batch','params','macs']:
            assert all(r[k]==d[k] for r in raw[g])
    scores=values('score')[:,:,-1].mean(1)*100
    rows=[costs[g] for g in groups]
    params=np.array([r['params'] for r in rows])
    assert all(sum(p.numel() for p in build(g).parameters())==v for g,v in zip(groups,params))
    ops=np.array([macs(g) for g in groups])
    assert len({r['hardware'] for r in rows})==1
    devices={r['device'] for r in rows}
    if len(devices)!=1 or not next(iter(devices)).startswith(('cuda','cpu')):
        raise ValueError('Use one CPU or CUDA device for every group')
    device=next(iter(devices)).split(':')[0].upper()
    assert all(r['latency_batch']==1 and r['throughput_batch']==128 for r in rows)
    lat=np.array([r['latency_ms'] for r in rows])
    ips=np.array([r['throughput_ips'] for r in rows])
    assert np.all(lat>0) and np.all(ips>0)
    # Aligned dot/bar panels avoid coincident points from equal-size models.
    for i,metric1,metric2 in [(16,('参数量（个）',params,',d'),('主要运算 MAC/张',ops,',d')),
                              (17,('单张延迟（毫秒）',lat,'.3f'),('吞吐量（千张/秒）',ips/1000,'.1f'))]:
        a=page()
        if i==17:
            label(a,87.5,4,f'{device} 同步计时，批量为 1、128。测速栏为 7 轮中位数（四分位距）。波动较大，不据此排名。',8.4)
        for j,((title,v,fmt),c) in enumerate(zip([metric1,metric2,('验证五条件得分（%）',scores,'.2f')],
                                                  [INK,RUST,TEAL])):
            x0=.093+j*.304
            p=a.figure.add_axes((x0,.035 if i==16 else .105,.283,.835 if i==16 else .77))
            p.spines[:].set_visible(False)
            p.tick_params(length=0)
            p.set(xticks=[],yticks=range(10),yticklabels=groups if not j else [],ylim=(9.5,-.5))
            p.set_xlim(0,v.max()*(1.5 if i==16 else 2.1) if j<2 else 131)
            p.barh(np.arange(10),v,height=.54,color=c)
            for k,n in enumerate(v):
                text=format(n,fmt)
                if i==17 and j<2:
                    iqr=spread[groups[k]]['latency_ms'] if j==0 else spread[groups[k]]['throughput_ips']/1000
                    text+=' ('+format(iqr,fmt)+')'
                p.annotate(text,(n,k),xytext=(3,0),textcoords='offset points',
                           ha='left',va='center',fontsize=8.4)
            p.axvline(0,c=GRAY,lw=.8)
            label(a,175*(x0+.13),75,title,9,c,True)
        save(a,i)

if __name__=='__main__':
    setup()
    groups,seeds,rates,search,values=collect()
    curves(groups,values)
    comparison(groups,values)
    sensitivity(groups,rates,search)
    ablation(groups,values)
    stability(groups,seeds,values)
    tradeoffs(groups,values)

