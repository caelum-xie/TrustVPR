"""Sensitivity analysis. Re-run state and matched quotas on each sampled stream."""
from .exp22_eval import (np,pd,OUT,P,METHODS,e,m,prev,infer,threadpool_limits)


def indices(scene,n):
    def circular(length,seed):
        start=np.random.default_rng(seed).integers(length,size=(e.REPS,(length+19)//20,1))
        return ((start+np.arange(20))%length).reshape(e.REPS,-1)[:,:length]
    if scene=="Tokyo":
        sites=pd.read_csv(prev.OUT/"tokyo_errors.csv").site.to_numpy()
        idx=np.stack([np.flatnonzero(sites==g) for g in np.unique(sites)])
        rng=np.random.default_rng(2121)
        seq=idx[rng.integers(len(idx),size=(e.REPS,len(idx)))].reshape(e.REPS,n)
        # Random arrivals for clustered Tokyo draws.
        seq=rng.permuted(seq,axis=1)
    elif scene=="KITTI":
        frames=pd.read_csv(m.OUT/"kitti_errors.csv").frame.to_numpy()
        runs=np.split(np.arange(n),np.where(np.diff(frames)>2)[0]+1)
        seq=np.hstack([g[circular(len(g),20100+i)] for i,g in enumerate(runs)])
    else:
        seq=circular(n,2000+m.TARGETS.index(e.FAMILY[scene]))
    return np.vstack([np.arange(n),seq])


def dynamic(cp,rp,lower,b,method,base):
    # cp/rp are batch-by-time matrices. The shadow is itself causal.
    n=cp.shape[1]
    if method=="confidence":
        return base
    if method=="pair":
        return e.decisions(rp,b,True)
    shift=rp-cp
    if method!="local":
        shift=np.clip(shift,-P["cap"],P["cap"])
    if method in ("lcb","joint"):
        shift=np.where(lower>0,shift,0)
    if method in ("bounded","lcb"):
        return e.decisions(cp+shift,b,True)
    mask=np.empty_like(base)
    left=np.full(len(cp),n*b//100)
    price=np.full(len(cp),1-b/100)
    extra=np.zeros(len(cp),int)
    removed=extra.copy()
    limit=n*P["swap_pct"]//100
    for i in range(n):
        c=cp[:,i]
        r=np.where(abs(c-price)<=P["window"],c+shift[:,i],c)
        call=(left>0)&((r>=price)|(left==n-i))
        if method=="guard":
            prior=base[:,i]
            call=np.where((call&(extra==limit))|(~call&(removed==limit)),prior,call)
            extra+=call&~prior
            removed+=prior&~call
        mask[:,i]=call
        price+=.05*(call-b/100)
        left-=call
    assert not left.any() and np.all(extra==removed) and np.all(extra<=limit)
    return mask


def main():
    t=pd.read_csv(OUT/"queries.csv.gz",float_precision="round_trip")
    old=np.load(OUT/"calls.npz")
    ni,details,rows=[],[],[]
    diffs={g:{} for g in METHODS[1:]}
    for scene in prev.SCENES:
        z=t[(t.scene==scene)&(t.depth==10)]
        ix=indices(scene,len(z))
        cp,rp,lower=[z[k].values[ix] for k in ("prior_rank","pair_rank","lower")]
        gain=(z["full"].values==0).astype(int)-(z["early"].values==0)
        g=gain[ix]
        data={method:[] for method in METHODS[1:]}
        for j,b in enumerate(e.B):
            base=e.decisions(cp,b,True)
            np.testing.assert_array_equal(base[0],old[f"10_{scene}_confidence"][j])
            for method in METHODS[1:]:
                a=dynamic(cp,rp,lower,b,method,base)
                np.testing.assert_array_equal(a[0],old[f"10_{scene}_{method}"][j])
                d=((a.astype(int)-base)*g).mean(1)*100
                data[method].append(d)
        for method,values in data.items():
            x=np.stack(values)
            diffs[method][scene]=x[:,None,:]
            for j,b in enumerate([*e.B,0]):
                row=dict(scene=scene,method=method,budget=b)
                e.ci(row,"delta_r1",x[j] if b else x.mean(0))
                rows.append(row)
        print(scene,flush=True)
    for method,d in diffs.items():
        infer(10,method,d,ni,details,tag="reroute")
    pd.DataFrame(ni).to_csv(OUT/"reroute_ni.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"reroute_bounds.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"reroute.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
