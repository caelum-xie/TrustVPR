"""Frozen EXP-27 replay. Each worker processes one lookahead length."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
from . import exp25 as q, exp27_model as model
from .exp27_model import OUT, METHODS, WINDOWS, m, e, np, threadpool_limits
from .exp25 import prev, pd, json, old, hashlib, Path
from .exp24_model import design, predict

ALL = ("guard","cost",*METHODS,"local_oracle")
from .exp26 import route,shortlist

MET = ("r1","risk","swaps","harms","corrections","added_harms","rescued","base_r1",
       "local_gap","vs_cost","vs_guard","vs_base","risk_vs_cost","extra_correct","extra_harms",
       "add_rate","harm_rate","add_vs_cost","harm_vs_cost")


def models():
    cfg = json.loads((OUT/"frozen.json").read_text())
    assert cfg["script"]==hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    assert cfg["exp26"]==hashlib.sha256((model.prior.OUT/"frozen.json").read_bytes()).hexdigest()
    return cfg["models"],model.prior.models()[1]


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
    n = len(x)
    t = (x-spec["center"])/spec["scale"]
    xx = design(t,b)
    u,d = (predict(xx,spec[k]) for k in ("add","drop"))
    i,j = np.indices((n,n)).reshape(2,-1)
    feat = model.features(t[i],t[j],b)
    tables = {k:v.reshape(n,n) for k,v in model.scores(feat,fit).items()}
    return u,d,tables


def rates(t):
    return np.divide(100*t[[4,3]],t[2],out=np.full_like(t[[4,3]],np.nan),where=t[2]>0)


def metrics(v,count):
    val = v/count
    val[:,2:7] = v[:,2:7]
    gd,cost,oracle = val[0],val[1],val[-1]
    for name,t in zip(ALL,val):
        data = np.vstack((t[:8],oracle[0]-t[0],t[0]-cost[0],t[0]-gd[0],t[0]-t[7],
                          t[1]-cost[1],t[4]-cost[4],t[3]-cost[3],rates(t),rates(t)-rates(cost)))
        yield name,data,t[8:]


def summarize(info,v,count):
    for name,data,lat in metrics(v,count):
        rec = q.ci(dict(**info,method=name),MET,data)
        rec["harm_valid"] = int(np.isfinite(data[-3,1:]).sum())
        rec["paired_rate_valid"] = int(np.isfinite(data[-1,1:]).sum())
        for i,period in enumerate(q.PERIODS):
            yield q.ci(dict(**rec,interval=period),q.TIMES,lat[i*5:i*5+5])


def run(w):
    with threadpool_limits(limits=1):
        fits,specs = models()
        pool = q.traces()
        bank = e.data()[322,10]
        bank["KITTI"] = prev.prior.kitti()[0][10]
        bank["Tokyo"] = prev.tokyo.load()[0][10]
        charges = pd.read_csv(OUT/"cpu_proxy.csv")
        cost = charges[charges.window==w].set_index("method").median_ms.to_dict()
        ref_times = pd.read_csv(model.prior.OUT/"cpu_proxy.csv")
        cost["cost"] = ref_times[(ref_times.window==w)&(ref_times.method=="cost")].median_ms.item()
        frozen = np.load(model.prior.OUT/f"calls_{w}.npz")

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
                        np.testing.assert_array_equal(mask[0],frozen[f"{scene}_{b}_{name}"])
                    masks[f"{scene}_{b}_{name}"] = mask[0]
                    v = q.stats(mask,base,g,r,loss,win if win>1 else 0)
                    if name=="local_oracle":
                        assert (v[1]<=loss.mean(1)+1e-10).all()
                    lat = [q.latency(front,tail,mask,win,period,cost.get(name,0.)) for period in q.PERIODS]
                    add,drop = mask&~base,base&~mask
                    corrected = (add&(g==1)).sum(1)
                    hurt = (add&(g==-1)).sum(1)
                    rescued = (drop&(g==-1)).sum(1)
                    init = (loss==0).mean(1)*100
                    np.testing.assert_allclose(v[0]-init,100*(corrected-hurt+rescued-v[3])/n,atol=1e-10)
                    stats.append(np.vstack((v,corrected,hurt,rescued,init,*lat)))
                X = np.stack(stats)
                rows.extend(summarize(dict(scene=scene,window=w,budget=b,n=n,cap=n//100,
                    timing="trace" if scene in e.N else "proxy"),X,1))
                by_budget.append(X[:,[0,2,3,4]])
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
        np.savez_compressed(OUT/f"paired_{w}.npz",cells=np.stack(contrasts),
                            pooled=np.stack([d for _,d,_ in metrics(totals["all",0],90)]))


def main():
    with threadpool_limits(limits=1):
        benchmark()
    with ProcessPoolExecutor(max_workers=3) as workers:
        list(workers.map(run,WINDOWS))


if __name__=="__main__":
    main()
