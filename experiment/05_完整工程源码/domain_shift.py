"""Descriptive diagnostics from saved input masses and clean probabilities."""
from summarize import *
def diagnostic(domain):
    path=RUN/domain
    index=read(path/'index.json')
    rows=[]
    with np.load(path/'T_17.npz') as v:
        ink=v['mass'][0]
        y=v['y']
        ids=v['ids']
    for g in GROUPS:
        pred=[];conf=[]
        for s in SEEDS:
            p=path/f'{g}_{s}.npz'
            if sha(p)!=index[p.name]:raise ValueError(p)
            with np.load(p) as z:
                assert np.array_equal(z['ids'],ids) and np.array_equal(z['y'],y) and np.array_equal(z['mass'][0],ink)
                a=z['prob'][0]
            pred.append(a.argmax(1))
            conf.append(a.max(1))
        labels=np.stack(pred)
        high=np.stack(conf)>=.9
        f=np.bincount(labels.ravel(),minlength=10)
        rows.append(dict(domain=domain,group=g,mean_ink=ink.mean(),median_ink=np.median(ink),
            modal_class=int(f.argmax()),modal_share=f.max()/f.sum(),predicted_hist=' '.join(map(str,f)),
            true_modal_share=np.bincount(y).max()/len(y),mean_confidence=np.mean(conf),
            accuracy=(labels==y).mean(),coverage=high.mean(),high_accuracy=(labels==y)[high].mean()))
    return rows
if __name__=='__main__':
    table(ROB/'shift.csv',diagnostic('history')+diagnostic('external'))
