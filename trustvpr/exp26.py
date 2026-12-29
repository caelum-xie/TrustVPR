"""Frozen EXP-26 replay. Each worker processes one lookahead length."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
from . import exp25 as q, exp26_model as model
from .exp26_model import OUT, METHODS, WINDOWS, m, e, np, threadpool_limits
from .exp25 import prev, pd, json, old, hashlib, Path
from .exp24_model import design, predict

ALL = ("guard","joint",*METHODS,"local_oracle")
MET = ("r1","risk","swaps","harms","local_gap","vs_joint","vs_guard","vs_base",
       "risk_vs_joint","vs_direct","harm_rate","harm_vs_joint")


def shortlist(u,d,ids,ref):
    rows,width = len(ids),min(ids.shape[1],6)
    rr = np.arange(rows)[:,None]
    a = np.argsort(np.where(ref,np.inf,-u[ids,0]),axis=1,kind="stable")[:,:width]
    b = np.argsort(np.where(ref,d[ids,0],np.inf),axis=1,kind="stable")[:,:width]
    ok = (~ref[rr,a])[:,:,None]&ref[rr,b][:,None,:]
    return a,b,ok


def route(ix,base,u,d,tables,w):
    nrows,n = ix.shape
    out = {k:base.copy() for k in tables}
    used = {k:np.zeros(nrows,int) for k in tables}
    rr = np.arange(nrows)
    for lo in range(0,n,w):
        hi = min(lo+w,n)
        cap = ((n//100)*hi+n-1)//n
        ids = ix[:,lo:hi]
        a,b,ok = shortlist(u,d,ids,base[:,lo:hi])
        l,r = ids[rr[:,None],a],ids[rr[:,None],b]
        for name,table in tables.items():
            live = rr[used[name]<cap]
            if not len(live):
                continue
            z = np.where(ok[live],table[l[live,:,None],r[live,None,:]],-np.inf)
            for _ in range(cap):
                i,j = np.divmod(z.reshape(len(live),-1).argmax(1),z.shape[2])
                idx = np.flatnonzero(np.isfinite(z.reshape(len(live),-1).max(1))&(used[name][live]<cap))
                if not len(idx):
                    break
                hits = live[idx]
                out[name][hits,lo+a[hits,i[idx]]] = True
                out[name][hits,lo+b[hits,j[idx]]] = False
                used[name][hits] += 1
                z[idx,i[idx],:] = -np.inf
                z[idx,:,j[idx]] = -np.inf
    return out


def models():
    cfg = json.loads((OUT/"frozen.json").read_text())
    assert cfg["script"]==hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    prev_file = model.SOURCE/"frozen.json"
    assert cfg["exp24"]==hashlib.sha256(prev_file.read_bytes()).hexdigest()
    return cfg["models"],json.loads(prev_file.read_text())["models"]


def benchmark():
    fits,specs = models()
    spec,fit = specs["10_NL"],fits["NL"]
    x = e.data()[322,10]["NL1"][0]
    rows = []
    for w in WINDOWS:
        ids = np.arange(w)[None,:]
        ref = ids%2==0
        timings = {k:[] for k in METHODS}
        rng = np.random.default_rng(26)
        for rep in range(120):
            for key in rng.permutation(METHODS):
                t0 = perf_counter_ns()
                t = (x[rep:rep+w]-spec["center"])/spec["scale"]
                xx = design(t,50)
                u,d = (predict(xx,spec[k]) for k in ("add","drop"))
                i,j,valid = shortlist(u,d,ids,ref)
                l,r = np.where(valid[0])
                feat = model.features(t[i[0,l]],t[j[0,r]],50)
                score = model.scores(feat,fit,key)[key]
                np.argmax(score)
                timings[key].append((perf_counter_ns()-t0)/1e6)
        for k,t in timings.items():
            rows.append(dict(window=w,method=k,median_ms=np.median(t[20:]),p95_ms=np.percentile(t[20:],95)))
    pd.DataFrame(rows).to_csv(OUT/"cpu_proxy.csv",index=False)


def tables_for(x,b,spec,fit):
    u,d,_,joint = q.p.values(x,spec,b)
    n = len(x)
    t = (x-spec["center"])/spec["scale"]
    i,j = np.indices((n,n)).reshape(2,-1)
    feat = model.features(t[i],t[j],b)
    tables = {k:v.reshape(n,n) for k,v in model.scores(feat,fit).items()}
    tables["joint"] = np.where((joint[...,0]>0)&(joint[...,1]>=0),joint[...,0],-np.inf)
    return u,d,tables


def summarize(info,v,count):
    # Sum event counts; average accuracy, risk and stream-level latency percentiles.
    val = v/count
    val[:,2:4] = v[:,2:4]
    gd,joint,direct,oracle = val[0],val[1],val[2],val[-1]
    for name,t in zip(ALL,val):
        data = np.vstack((t[:4],oracle[0]-t[0],t[0]-joint[0],t[0]-gd[0],t[0]-t[4],
                          t[1]-joint[1],t[0]-direct[0],q.rates(t),q.rates(t)-q.rates(joint)))
        rec = q.ci(dict(**info,method=name),MET,data)
        for i,period in enumerate(q.PERIODS):
            yield q.ci(dict(**rec,interval=period),q.TIMES,t[5+5*i:10+5*i])


def run(w):
    with threadpool_limits(limits=1):
        fits,specs = models()
        pool = q.traces()
        bank = e.data()[322,10]
        bank["KITTI"] = prev.prior.kitti()[0][10]
        bank["Tokyo"] = prev.tokyo.load()[0][10]
        charges = pd.read_csv(OUT/"cpu_proxy.csv")
        cost = charges[charges.window==w].set_index("method").median_ms.to_dict()
        cost["joint"] = pd.read_csv(q.OUT/"cpu_proxy.csv").set_index("window").median_ms.loc[w]
        frozen = np.load(q.OUT/"calls.npz")
        t = pd.read_csv(old.SOURCE/"queries.csv.gz",float_precision="round_trip")
        rows,macro,totals,masks,contrasts = [],[],{},{},[]
        for scene in prev.SCENES:
            x,a,f = bank[scene]
            n = len(x)
            dom = e.FAMILY.get(scene,"KITTI")
            spec,fit = specs["10_"+dom],fits[dom]
            assert fit["sources"]==spec["sources"] and scene not in fit["sources"]
            ix = old.indices(scene,n)[:q.REPS+1]
            z = t[(t.scene==scene)&(t.depth==10)]
            np.testing.assert_array_equal(a,z.early)
            np.testing.assert_array_equal(f,z.full)
            cp,rp,lo = [z[c].to_numpy()[ix] for c in ("prior_rank","pair_rank","lower")]
            g,r = ((f==0).astype(int)-(a==0))[ix],(a-f)[ix]
            by_budget = []
            for b in e.B:
                base = e.decisions(cp,b,True)
                assert np.all(base.sum(1)==n*b//100)
                loss = np.where(base,f[ix],a[ix])
                choices = route(ix,base,*tables_for(x,b,spec,fit),w)
                choices["guard"] = old.guarded(cp,rp,lo,base,b,n//100,False)
                choices["local_oracle"] = q.local(g,r,base,w,n//100)
                front,tail = q.services(pool,scene,b,ix)
                stats = []
                for name in ALL:
                    mask = choices[name]
                    win = 1 if name=="guard" else w
                    if name not in METHODS:
                        np.testing.assert_array_equal(mask[0],frozen[f"{scene}_{b}_{win}_{name}"])
                    masks[f"{scene}_{b}_{name}"] = mask[0]
                    v = q.stats(mask,base,g,r,loss,win if win>1 else 0)
                    if name=="local_oracle":
                        assert (v[1]<=loss.mean(1)+1e-10).all()
                    lat = [q.latency(front,tail,mask,win,period,cost.get(name,0.)) for period in q.PERIODS]
                    stats.append(np.vstack((v,(loss==0).mean(1)*100,*lat)))
                X = np.stack(stats)
                rows.extend(summarize(dict(scene=scene,window=w,budget=b,n=n,cap=n//100,
                    timing="trace" if scene in e.N else "proxy"),X,1))
                by_budget.append(X[:,0])
                for scope in (["all","traced8"] if scene in e.N else ["all"]):
                    for budget in (0,b):
                        key = scope,budget
                        totals[key] = totals.get(key,0)+X
            contrasts.append(np.stack(by_budget))
            print(w,scene,flush=True)
        for (scope,b),total in totals.items():
            count = (10 if scope=="all" else 8)*(1 if b else 9)
            macro.extend(summarize(dict(scope=scope,window=w,budget=b),total,count))
        pd.DataFrame(rows).to_csv(OUT/f"cells_{w}.csv",index=False)
        pd.DataFrame(macro).to_csv(OUT/f"macro_{w}.csv",index=False)
        np.savez_compressed(OUT/f"calls_{w}.npz",**masks)
        np.save(OUT/f"r1_{w}.npy",np.stack(contrasts))


def main():
    with threadpool_limits(limits=1):
        benchmark()
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(run,WINDOWS))


if __name__=="__main__":
    main()
