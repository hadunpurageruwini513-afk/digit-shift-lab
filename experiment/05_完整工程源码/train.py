"""Deterministic training. Use pilot, then formal. No test data are requested."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,json,hashlib,sys,time,platform,copy,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from dataset import uci,five,translate,HERE
from models.build import build,AUG

CONFIG=HERE/'configs/main.json'
CFG=json.loads(CONFIG.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources():
    paths=[HERE/x for x in ('train.py','dataset.py','models/base.py','models/build.py','modules/layers.py','configs/main.json','data/split.csv','data/optdigits.tra')]
    return {p.relative_to(HERE).as_posix():sha(p) for p in paths}
def configure(device):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return dict(torch=str(torch.__version__),python=sys.version,platform=platform.platform(),
        cuda=torch.version.cuda,device=device,name=torch.cuda.get_device_name() if device=='cuda' else platform.processor())
def atomic(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp')
    if p.suffix=='.pt':torch.save(o,temp)
    else:temp.write_text(json.dumps(o,indent=1,allow_nan=False),encoding='utf8')
    temp.replace(p)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def prepare(device):
    x,y,_=uci('train');v,z,ids=uci('val')
    return x.to(device),y.to(device),{k:t.to(device) for k,t in five(v).items()},z.to(device),ids

@torch.no_grad()
def validate(m,views,z):
    m.eval()
    out={k:m(v) for k,v in views.items()}
    logits=torch.stack(list(out.values()))
    if not torch.isfinite(logits).all():raise FloatingPointError('validation logits')
    hit=(logits.argmax(-1)==z).cpu().numpy()
    data=dict(zip(views,hit.sum(1).tolist()))
    data['score']=float(hit.mean())
    data['val_loss']=float(nn.functional.cross_entropy(out['clean'],z))
    return data,hit

@torch.no_grad()
def refreshed(m,x):
    clone=copy.deepcopy(m).eval()
    for layer in clone.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.train()
            layer.momentum=1.
    clone(x)
    return clone.eval()
def state_path(out,g,s,lr):return out/f'{g}_{s}_{lr:g}'
def fit(out,g,s,lr,epochs,data,env,stop=None):
    x,y,views,z,ids=data
    device=env['device']
    folder=state_path(out,g,s,lr)
    folder.mkdir(parents=True,exist_ok=True)
    ident=dict(group=g,seed=s,lr=lr,epochs=epochs,env=env,source=sources())
    pointer=folder/'resume.pt'
    torch.manual_seed(s)
    order=torch.Generator().manual_seed(s)
    aug=torch.Generator().manual_seed(s+100)
    model=build(g).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=CFG['decay'],foreach=False)
    log=[];best=-1.
    if not pointer.exists() and (folder/'last.pt').exists():raise RuntimeError('Missing checkpoint')
    if pointer.exists():
        st=load(pointer)
        if st['ident']!=ident:raise RuntimeError('Incompatible checkpoint')
        model.load_state_dict(st['net']);optim.load_state_dict(st['opt'])
        order.set_state(st['order']);aug.set_state(st['aug']);torch.set_rng_state(st['cpu'])
        if device=='cuda':torch.cuda.set_rng_state(st['cuda'])
        log=st['log'];best=st['best']
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    for ep in range(len(log)+1,epochs+1):
        model.train();sync();start=time.perf_counter()
        losses=[];hits=[];norms=[]
        for j in torch.randperm(len(x),generator=order).split(CFG['batch']):
            idx=j.to(device)
            b=x[idx]
            if g in AUG:b=translate(b,dx=torch.randint(-1,2,(len(idx),),generator=aug))
            optim.zero_grad(set_to_none=True)
            pred=model(b)
            loss=nn.functional.cross_entropy(pred,y[idx])
            loss.backward()
            norm=torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None],error_if_nonfinite=True)
            if not torch.isfinite(loss):raise FloatingPointError('training loss')
            optim.step()
            norms.append(norm.detach())
            losses.append(loss.detach()*len(j))
            hits.append((pred.detach().argmax(1)==y[idx]).sum())
        sync()
        seconds=time.perf_counter()-start
        v,_=validate(model,views,z)
        log.append(dict(epoch=ep,lr=lr,train_seconds=seconds,loss=float(sum(losses)/len(x)),
            train_accuracy=float(sum(hits)/len(x)),max_grad=float(torch.stack(norms).max()),**v))
        if v['score']>best:
            best=v['score']
            atomic(folder/'best.pt',dict(net=model.state_dict(),epoch=ep,score=best))
        atomic(pointer,dict(ident=ident,net=model.state_dict(),opt=optim.state_dict(),log=log,best=best,
            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if device=='cuda' else None,
            order=order.get_state(),aug=aug.get_state()))
        atomic(folder/'epochs.json',log)
        if stop==ep:return None
    atomic(folder/"epochs.json",log)
    v,h=validate(model,views,z)
    if v['score']!=log[-1]['score']:raise RuntimeError('reload score')
    atomic(folder/'last.pt',model.state_dict())
    summary=dict(group=g,seed=s,lr=lr,epochs=epochs,seconds=sum(r['train_seconds'] for r in log),**v)
    if out.name=='formal':
        r,rh=validate(refreshed(model,x),views,z)
        summary['refreshed']=r
        for k,hits in [('standard',h),('refresh',rh)]:
            for n,direction in enumerate(views):
                if direction in ('left','right'):
                    keep=(views[direction].sum((1,2,3))==views['clean'].sum((1,2,3))).cpu().numpy()
                    summary[k+'_'+direction+'_unclipped']=float(hits[n,keep].mean()) if keep.any() else None
        np.savez_compressed(folder/'validation.npz',ids=ids,hit=h,refresh=rh)
    atomic(folder/'score.json',summary)
    return summary

def choose_lr(rows):
    def value(r):
        sub=[a for a in rows if a['group'] in ('T','A','B','AB') and a['lr']==r]
        if sorted(a['group'] for a in sub)!=['A','AB','B','T']:raise ValueError('pilot')
        return sum(sum(a[k] for k in ('clean','left','right','up','down')) for a in sub)
    return max(CFG['rates'],key=lambda r:(value(r),-r))
def main(args):
    path=Path(args.out).resolve()
    env=configure(args.device)
    data=prepare(args.device)
    stage=path/args.stage
    if args.stage=='pilot':
        rates=CFG['rates'];seeds=[CFG['pilot_seed']];epochs=CFG['pilot_epochs']
    else:
        pilot=read(path/'pilot/summary.json')
        if pilot['source']!=sources() or pilot['env']!=env:raise RuntimeError('Pilot mismatch')
        rates=[choose_lr(pilot['rows'])];seeds=CFG['seeds'];epochs=CFG['epochs']
    rows=[]
    for lr in rates:
        for seed in seeds:
            for g in CFG['groups']:
                v=fit(stage,g,seed,lr,epochs,data,env)
                print(g,seed,lr,v['score'],flush=True)
                rows.append(v)
    atomic(stage/'summary.json',dict(env=env,source=sources(),rows=rows,rates=rates,
        selected_lr=choose_lr(rows) if args.stage=='pilot' else rates[0]))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','formal'])
    parser.add_argument('--out',default=str(HERE.parent/'07_实验日志与原始数据'))
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    target=Path(args.out)/args.stage/'failure.json'
    if target.exists():raise RuntimeError('Unresolved failure; preserve records and investigate')
    try:main(args)
    except Exception as error:
        atomic(target,dict(error=repr(error),time=time.ctime(),sources=sources()))
        raise

