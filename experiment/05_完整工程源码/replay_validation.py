"""Independent last-checkpoint replay on validation images only."""
from ablation import *
def replay():
    obj=grid('formal')
    env=configure(obj['env']['device'])
    if env!=obj['env']:raise ValueError('Use the recorded environment for exact replay')
    data=prepare(env['device'])
    x,_,views,z,ids=data
    out={}
    for row in obj['rows']:
        g,s,lr=row['group'],row['seed'],row['lr']
        path=state_path(RUN/'formal',g,s,lr)
        model=build(g).to(env['device'])
        model.load_state_dict(load(path/'last.pt'))
        log=read(path/'epochs.json')
        if not all(np.isfinite(v) for e in log for v in e.values()):raise ValueError(path)
        with np.load(path/'validation.npz') as cache:
            for tag,m in [('hit',model),('refresh',refreshed(model,x))]:
                record,hits=validate(m,views,z)
                if not np.array_equal(cache[tag],hits):raise ValueError(f'{path}: {tag}')
                if tag=='hit' and g in ['B','AB'] and not np.array_equal(cache['refresh'],hits):
                    raise ValueError('unexpected normalization buffers')
        out[path.name]=sha(path/'last.pt')
    atomic(RESULT/'replayed.json',out)
if __name__=='__main__':replay()
