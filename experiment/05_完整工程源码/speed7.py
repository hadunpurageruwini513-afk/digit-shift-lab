"""Seven repeated, rotated measurements on synthetic device-resident data."""
from evaluate import *
if __name__=='__main__':
    digest=verify()
    dev=read(RUN/'formal/summary.json')['env']['device']
    env=configure(dev)
    measurements={g:[] for g in GROUPS}
    for j in range(7):
        i=3*j%len(GROUPS)
        for g in GROUPS[i:]+GROUPS[:i]:
            w=LOCK/f'{g}_{SEEDS[0]}.pt'
            m=build(g)
            m.load_state_dict(load(w))
            metrics=benchmark(m.to(dev).eval(),dev)
            measurements[g].append(dict(**metrics,macs=macs(g),weight_bytes=w.stat().st_size,round=j+1))
            del m
        print(j+1,flush=True)
    atomic(RUN/'speed7_raw.json',dict(env=env,lock=digest,rows=measurements))
    out={}
    for g,rows in measurements.items():
        d=out[g]=dict(rows[0])
        d.pop('round')
        d['rounds']=7
        for k in ['latency_ms','latency_p95_ms','throughput_ips','throughput_seconds','cuda_baseline_bytes','cuda_delta_bytes','peak_memory_bytes','cuda_peak_allocated_bytes','cuda_peak_reserved_bytes','cpu_process_peak_bytes']:
            if rows[0][k] is None:continue
            v=[r[k] for r in rows]
            d[k]=float(np.median(v))
            d[k+'_sd']=float(np.std(v,ddof=1))
    atomic(RUN/'speed7.json',out)
