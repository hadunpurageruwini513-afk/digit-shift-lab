"""Recompute all test statistics from cached probabilities, never refit."""
from evaluate import *
from metrics import classification
import csv
ROB=next(ROOT.glob('09_*'))
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def group_stats(h):
    return dict(S=float(h.mean()),sd=float(h.mean((1,2)).std(ddof=1)),
      views=h.mean((0,2)).tolist(),by_seed=h.mean((1,2)).tolist())
def transitions(a,b):
    # a is comparator, b is proposed
    return dict(lost=int((a&~b).sum()),saved=int((~a&b).sum()),both_wrong=int((~a&~b).sum()),both_right=int((a&b).sum()))
def guarded(prob,mass):
    if not np.isfinite(prob).all() or not np.isfinite(mass).all():raise ValueError('nonfinite')
    if np.any(mass[0]<=0) or np.any(mass<0):raise ValueError('invalid mass')
    if np.any(mass[1:5]-mass[0]>1e-12):raise ValueError('mass increased after translation')
    return np.where(np.abs(mass[:5]-mass[0])<=1e-12,0,(mass[0]-mass[:5])/mass[0])
def transfer(a,b):
    d=transitions(a,b)
    if sum(d.values())!=5*a.shape[1]:raise ValueError('transition count')
    return dict(n_eval=5*a.shape[1],**d)
def run(domain):
    lock=verify()
    src=RUN/domain
    index=read(src/'index.json')
    scores=[];detail={};hits={};pred={};base=None
    for g in GROUPS:
        out=[]
        for s in SEEDS:
            name=f'{g}_{s}'
            path=src/(name+'.npz')
            if sha(path)!=index[path.name]:raise ValueError(path)
            with np.load(path) as data:
                if data['label']!=name or data['lock']!=lock:raise ValueError(name)
                current=[data[k] for k in ('ids','y','names','mass')]
                if base is None:base=current
                if not all(np.array_equal(v,w) for v,w in zip(base,current)):raise ValueError('unaligned')
                ids,y,views,mass=current
                p=data['prob']
            if list(views[:5])!=VIEWS or p.shape!=(len(views),len(y),10):raise ValueError('shape')
            losses=guarded(p,mass)
            out.append(p[:5].argmax(-1))
            detail[name]={}
            ref=out[-1][0]
            for k,v in enumerate(views):
                r=classification(y,p[k])
                detail[name][v]={t:r.pop(t) for t in ('per_class','confusion_matrix','calibration')}
                guess=p[k].argmax(1)
                scores.append(dict(group=g,seed=s,view=v,**r,consistent=float((guess==ref).mean()),
                    same_wrong=int(((guess==ref)&(guess!=y)).sum()),**transitions(ref==y,guess==y)))
        pred[g]=np.stack(out)
        hits[g]=pred[g]==y
    table(ROB/(domain+'_scores.csv'),scores)
    atomic(ROB/(domain+'_detail.json'),detail)
    rep=core(hits,ids)
    rep['groups']={g:group_stats(v) for g,v in hits.items()}
    bins=[];classes=[]
    a,b=hits['T'],hits['AB']
    rep['transfer']=transitions(a,b)
    rep['by_view']={}
    for k,v in enumerate(VIEWS):
        rep['by_view'][v]=transitions(a[:,k],b[:,k])
        for label in range(10):
            mask=y==label
            classes.append(dict(view=v,label=label,n=int(mask.sum()),**transfer(a[:,k,mask],b[:,k,mask])))
        if not k:continue
        if np.any(mass[0]<=0):raise ValueError('empty image')
        loss=losses[k]
        for title,mask in [('zero',loss==0),('to10',(loss>0)&(loss<=.10)),('above10',loss>.10)]:
            n=int(mask.sum())
            row=dict(view=v,bin=title,n=n,**transfer(a[:,k,mask],b[:,k,mask]))
            for g in GROUPS:row[g]=float(hits[g][:,k,mask].mean()) if n else None
            bins.append(row)
    table(ROB/(domain+'_bins.csv'),bins)
    table(ROB/(domain+'_classes.csv'),classes)
    atomic(ROB/(domain+'.json'),rep)
if __name__=='__main__':
    for domain in ('history','external'):run(domain)
