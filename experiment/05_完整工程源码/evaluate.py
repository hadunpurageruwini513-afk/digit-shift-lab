"""Locked one-pass evaluation. Each cached file is tied to a lock and domain."""
from ablation import *
from dataset import external,frozen
from robustness import perturbations
from benchmark import benchmark
from models.build import macs
def verify():
    spec=frozen(LOCK/'lock.json')
    if set(spec['weights'])!={f'{g}_{s}.pt' for g in GROUPS for s in SEEDS}:raise ValueError('missing models')
    if set(spec['files'])!={p.relative_to(ROOT).as_posix() for p in files()}:raise ValueError('missing hashes')
    for p in files():
        if sha(p)!=spec['files'][p.relative_to(ROOT).as_posix()]:raise ValueError(p)
    preflight()
    if spec['choice']!=read(RESULT/'validation.json')['choice']:raise ValueError('choice')
    return sha(LOCK/'lock.json')
def inputs(x,ids,hist):
    data=five(x)
    if hist:
        for k,r,z in perturbations(x,ids=ids):
            if k in data and r==1:
                if not torch.equal(data[k],z):raise ValueError('shift mismatch')
            else:data[f'{k}_{r}']=z
        if len(data)!=27:raise ValueError(len(data))
    return data
@torch.inference_mode()
def predict(model,v,device):
    model.eval()
    p=torch.cat([model(b.to(device)).double().softmax(-1).cpu() for b in v.split(512)])
    if not torch.isfinite(p).all():raise FloatingPointError('nonfinite predictions')
    return p.numpy()
def evaluate(domain,device):
    if domain not in ('history','external'):raise ValueError(domain)
    digest=verify()
    folder=RUN/domain
    folder.mkdir(exist_ok=True)
    info=dict(env=configure(device),lock=digest,domain=domain)
    meta=folder/'info.json'
    if meta.exists() and read(meta)!=info:raise ValueError('cache metadata')
    atomic(meta,info)
    if domain=='history':x,y,ids=uci('test')
    elif domain=='external':x,y,ids=external(LOCK/'lock.json')
    else:raise ValueError(domain)
    data=inputs(x,ids,domain=='history')
    names=np.array(list(data))
    mass=np.stack([v.double().sum((1,2,3)).numpy() for v in data.values()])
    index=read(folder/'index.json') if (folder/'index.json').exists() else {}
    for group in GROUPS:
        for seed in SEEDS:
            label=f'{group}_{seed}'
            path=folder/(label+'.npz')
            if path.exists():
                if index and sha(path)!=index[path.name]:raise ValueError(path)
                with np.load(path) as z:
                    if (z['domain']!=domain or not np.array_equal(z['mass'],mass) or not np.isfinite(z['prob']).all() or z['lock']!=digest or z['label']!=label or not np.array_equal(z['names'],names)
                        or not np.array_equal(z['ids'],ids) or not np.array_equal(z['y'],y.numpy())
                        or z['prob'].shape!=(len(data),len(y),10)):raise ValueError(path)
                continue
            m=build(group)
            m.load_state_dict(load(LOCK/(label+'.pt')))
            m.to(device)
            probs=np.stack([predict(m,v,device) for v in data.values()])
            tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,ids=ids,y=y.numpy(),names=names,prob=probs,
                lock=digest,label=label,mass=mass,domain=domain)
            tmp.replace(path)
            del m
        print(domain,group,flush=True)
    atomic(folder/'index.json',{p.name:sha(p) for p in sorted(folder.glob('*.npz'))})
def speed(device):
    atomic(RUN/'speed_info.json',dict(lock=verify(),env=configure(device)))
    result={}
    for g in GROUPS:
        m=build(g)
        path=LOCK/f'{g}_{SEEDS[0]}.pt'
        m.load_state_dict(load(path))
        result[g]=dict(**benchmark(m.to(device).eval(),device),macs=macs(g),weight_bytes=path.stat().st_size)
        del m
    atomic(RUN/'efficiency.json',result)
if __name__=='__main__':
    dev=read(RUN/'formal/summary.json')['env']['device']
    if sys.argv[1]=='speed':speed(dev)
    else:evaluate(sys.argv[1],dev)
