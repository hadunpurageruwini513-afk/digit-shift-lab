"""Validate a complete factorial grid, then lock every last-epoch model."""
import shutil
from train import *
from metrics import paired
ROOT=HERE.parent
RUN=next(ROOT.glob('07_*'))
LOCK=next(ROOT.glob('06_*'))
RESULT=next(ROOT.glob('08_*'))
GROUPS=CFG['groups']
SEEDS=CFG['seeds']
VIEWS=['clean','left','right','up','down']
def preflight():
    files=read(LOCK/'pretrain.json')
    for p,h in files.items():
        if sha(ROOT/p)!=h:raise ValueError('Pretrain file changed: '+p)
    for p,h in sources().items():
        if files[HERE.name+'/'+p]!=h:raise ValueError(p)
def grid(stage):
    preflight()
    obj=read(RUN/stage/'summary.json')
    if obj['source']!=sources():raise ValueError('source')
    pilot=stage=='pilot'
    seedset=[CFG['pilot_seed']] if pilot else SEEDS
    rates=CFG['rates'] if pilot else [grid('pilot')['selected_lr']]
    keys=[(g,s,l) for l in rates for s in seedset for g in GROUPS]
    rows=obj['rows']
    if [(r['group'],r['seed'],r['lr']) for r in rows]!=keys:raise ValueError('incomplete grid')
    for (g,s,l),r in zip(keys,rows):
        p=state_path(RUN/stage,g,s,l)
        log=read(p/'epochs.json')
        if len(log)!=25 or r!=read(p/'score.json') or any(r[k]!=log[-1][k] for k in VIEWS):raise ValueError(p)
        if sum(r[k] for k in VIEWS)/3825!=r['score']:raise ValueError('bad score')
    if obj['selected_lr']!=(choose_lr(rows) if pilot else rates[0]):raise ValueError('bad rate')
    return obj
def effects(d):
    return dict(A_T=d['A']-d['T'],B_T=d['B']-d['T'],
        AB_B=d['AB']-d['B'],AB_A=d['AB']-d['A'],interaction=d['AB']-d['A']-d['B']+d['T'])
def choose(hits):
    n=hits['T'][:,0].size
    floor=int(hits['T'][:,0].sum())
    ok=[g for g in GROUPS if 100*(floor-int(hits[g][:,0].sum()))<=n]
    return max(ok,key=lambda g:(int(hits[g].sum()),-sum(p.numel() for p in build(g).parameters() if p.requires_grad)))
def core(hits,ids):
    def pair(x,y):return paired(x,y,ids=(ids,ids),seeds=(SEEDS,SEEDS))
    a,t=hits['AB'],hits['T']
    s=pair(a.mean(1),t.mean(1))
    c=pair(a[:,0],t[:,0])
    return dict(S=s,clean=c,met=bool(100*(int(a.sum())-int(t.sum()))>=a.size and
        100*(int(a[:,0].sum())-int(t[:,0].sum()))>=-a[:,0].size),
        stable=bool(np.all(a.sum((1,2))>t.sum((1,2))) and s['ci95'][0]>0),
        effects=effects({g:float(v.mean()) for g,v in hits.items()}))
def files():
    return [HERE/n for n in ['ablation.py','metrics.py','robustness.py','benchmark.py','evaluate.py']]+[
        LOCK/'pretrain.json',RUN/'pilot/summary.json',RUN/'formal/summary.json',RESULT/'validation.json']
def validate_all():
    obj=grid('formal')
    x,y,ids=uci('val')
    normal={};refresh={};paths={}
    for group in GROUPS:
        normal[group]=[];refresh[group]=[]
        for seed in SEEDS:
            p=state_path(RUN/'formal',group,seed,obj['selected_lr'])
            rec=read(p/'score.json')
            model=build(group)
            model.load_state_dict(load(p/'last.pt'))
            paths[f'{group}_{seed}.pt']=p/'last.pt'
            with np.load(p/'validation.npz') as data:
                if not np.array_equal(ids,data['ids']):raise ValueError('ids')
                for key,d,target in [('hit',normal,rec),('refresh',refresh,rec['refreshed'])]:
                    h=data[key]
                    if h.dtype!=bool or h.shape!=(5,765) or h.sum(1).tolist()!=[target[v] for v in VIEWS]:raise ValueError(p)
                    d[group].append(h)
        normal[group]=np.stack(normal[group]);refresh[group]=np.stack(refresh[group])
    result=dict(choice=choose(normal),lr=obj['selected_lr'])
    for key,d in [('standard',normal),('refresh',refresh)]:
        result[key]=core(d,ids)
        result[key]['groups']={g:dict(S=float(v.mean()),sd=float(v.mean((1,2)).std(ddof=1)),
            by_seed=v.mean((1,2)).tolist(),views=v.mean((0,2)).tolist()) for g,v in d.items()}
        for i,k in [(1,'left'),(2,'right')]:
            keep=(five(x)[k].sum((1,2,3))==x.sum((1,2,3))).numpy()
            result[key][k]=dict(n=int(keep.sum()),means={g:float(v[:,i,keep].mean()) for g,v in d.items()})
    return result,paths
def freeze():
    if (LOCK/'lock.json').exists():raise FileExistsError('Already frozen')
    result,paths=validate_all()
    if result!=read(RESULT/'validation.json'):raise ValueError('validation output changed')
    digest={p.relative_to(ROOT).as_posix():sha(p) for p in files()}
    for name,p in paths.items():shutil.copyfile(p,LOCK/name)
    if any(sha(LOCK/k)!=sha(p) for k,p in paths.items()):raise ValueError('copy error')
    atomic(LOCK/'lock.json',dict(status='frozen',choice=result['choice'],files=digest,
        weights={k:sha(LOCK/k) for k in paths}))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='validate':atomic(RESULT/'validation.json',validate_all()[0])
    elif sys.argv[1]=='check':preflight()
    else:raise ValueError('check | validate | freeze')
