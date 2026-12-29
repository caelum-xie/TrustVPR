"""L10 local oracle, bounded lookahead and empirical service-time replay."""
from . import exp24 as p
from .exp24 import e,prev,old,pd,np,Path,json,hashlib,threadpool_limits
from .exp25_oracle import local
from .exp24_model import design,m
from time import perf_counter_ns

OUT = Path("results/exp25")
WINDOWS = (4,8,16,32,64,96)
PERIODS = (20,40)
REPS = 1000
VETO = .20
MET = ("r1","risk","swaps","harms","local_gap","range_gap","global_gap","vs_guard",
       "vs_joint","risk_vs_joint","vs_base","selection_minus_range","harm_rate","harm_vs_joint")
TIMES = ("mean_ms","p50_ms","p95_ms","queue_ms","buffer_ms")


def predictions(x,model,b):
    val = p.values(x,model,b)
    xx = design((x-model["center"])/model["scale"],b)
    cost = m.probabilities(m.logits(xx,model["drop"]["events"]))[:,0]
    return (*val,cost)


def policies(ix,base,val,w):
    a,d,_,joint,cost = val
    rows,n = base.shape
    rr = np.arange(rows)
    cap = n//100
    out = [base.copy(),base.copy()]
    used = np.zeros((2,rows),int)
    for lo in range(0,n,w):
        hi = min(lo+w,n)
        limit = (cap*hi+n-1)//n
        ref,ids = base[:,lo:hi],ix[:,lo:hi]
        width = min(hi-lo,6)
        u = np.argsort(np.where(ref,np.inf,-a[ids,0]),axis=1,kind="stable")[:,:width]
        v = np.argsort(np.where(ref,d[ids,0],np.inf),axis=1,kind="stable")[:,:width]
        add,drop = ids[rr[:,None],u],ids[rr[:,None],v]
        gain = joint[add[:,:,None],drop[:,None,:]]
        valid = (~ref[rr[:,None],u])[:,:,None] & ref[rr[:,None],v][:,None,:]
        valid &= (gain[...,0]>0)&(gain[...,1]>=0)
        for j,mask in enumerate(out):
            ok = valid if j==0 else valid & (cost[drop][:,None,:]<=VETO)
            score = np.where(ok,gain[...,0],-np.inf)
            for _ in range(limit):
                pick = score.reshape(rows,-1).argmax(1)
                i,k = pick//width,pick%width
                hits = rr[(used[j]<limit)&np.isfinite(score[rr,i,k])]
                if not len(hits):
                    break
                mask[hits,lo+u[hits,i[hits]]] = True
                mask[hits,lo+v[hits,k[hits]]] = False
                used[j,hits] += 1
                score[rr,i,:] = -np.inf
                score[rr,:,k] = -np.inf
    return out


def traces():
    pool = []
    for scene in e.N:
        t = pd.read_csv(e.RAW/(scene+".csv.gz"))
        t = t[t.depth==10].copy()
        t["tail"] = t.suffix_ms+t.aggregation+t.full_search
        t["front"] = t.ms-t["tail"]
        assert (t.front>0).all()
        pool.append(t)
    return pd.concat(pool,ignore_index=True)


def services(pool,scene,b,ix):
    # One fixed historical wall-clock prefix per original query. Missing suffix:
    # same query across gates/budgets, then median for that scene.
    t = pool[pool.scene==scene]
    if t.empty:
        src = pool[(pool.budget==b)&(pool.gate_name=="confidence")]
        rng = np.random.default_rng(2500+prev.SCENES.index(scene))
        ids = rng.integers(len(src),size=ix.shape[1])
        front = src.front.to_numpy()[ids]
        tails = pool.loc[pool.call==1,"tail"].to_numpy()
        tail = tails[rng.integers(len(tails),size=ix.shape[1])]
    else:
        src = t[(t.budget==b)&(t.gate_name=="confidence")].sort_values("i")
        assert np.array_equal(src.i,np.arange(ix.shape[1]))
        front = src.front.to_numpy()
        med = t[t.call==1].groupby("i")["tail"].median()
        tail = np.where(src.call==1,src["tail"],med.reindex(src.i).fillna(med.median()))
    return front[ix],tail[ix]


def latency(front,tail,mask,w,period,overhead):
    # Serial device, prefix passes in arrival order, then close window,
    # emit early exits and execute remaining suffixes in FIFO order.
    n = mask.shape[1]
    start = np.arange(0,n,w)
    end = np.r_[start[1:],n]-1
    block = np.arange(n)//w
    arr = np.arange(n)*period
    suffix = mask*tail
    sums = np.add.reduceat(suffix,start,axis=1)
    work = front.copy()
    work[:,start[1:]] += sums[:,:-1]+overhead
    cumulative = work.cumsum(1)
    prior = np.column_stack((np.zeros(len(front)),cumulative[:,:-1]))
    # Suffixes from the last window occupy the machine *before* waiting for
    # the next arrival. Account for this in both the offset and prefix start.
    prior[:,start[1:]] += sums[:,:-1]+overhead
    ready = cumulative+np.maximum.accumulate(arr-prior,axis=1)
    barrier = ready[:,end][:,block]+overhead
    prefix = suffix.cumsum(1)
    prevsum = np.column_stack((np.zeros(len(front)),prefix[:,end[:-1]]))
    response = barrier-arr+mask*(prefix-prevsum[:,block])
    assert response.min()>0
    return np.stack([response.mean(1),*np.percentile(response,[50,95],axis=1),
                     (ready-front-arr).mean(1),(barrier-ready).mean(1)])


def benchmark(x,model):
    # CPU cost on local host for a single frozen decision window. The same
    # median charge is applied to both learned schemes. No oracle solver charge.
    entries = []
    for w in WINDOWS:
        samples = []
        q = np.arange(w)[None,:]
        for i in range(120):
            off = i%(len(x)-w+1)
            mask = q%2==0
            t0 = perf_counter_ns()
            val = predictions(x[off:off+w],model,50)
            # Exercise joint choice including the veto on one short buffer.
            # Padding the stream is unnecessary for this cost proxy.
            av,dv,_,score,cost = val
            u = np.argsort(np.where(mask[0],np.inf,-av[:,0]))[:6]
            v = np.argsort(np.where(mask[0],dv[:,0],np.inf))[:6]
            z = score[u[:,None],v]
            ok = (z[...,1]>=0)&(cost[v]<=VETO)&~mask[0,u,None]&mask[0,v]
            np.argmax(np.where(ok,z[...,0],-np.inf))
            samples.append((perf_counter_ns()-t0)/1e6)
        entries.append(dict(window=w,median_ms=np.median(samples[20:]),p95_ms=np.percentile(samples[20:],95)))
    df = pd.DataFrame(entries)
    df.to_csv(OUT/"cpu_proxy.csv",index=False)
    return dict(zip(df.window,df.median_ms))


def stats(mask,base,g,r,loss,w):
    n = mask.shape[1]
    if w:
        starts = np.arange(0,n,w)
        ends = np.minimum(n,starts+w)
        assert np.array_equal(np.add.reduceat(mask,starts,axis=1),np.add.reduceat(base,starts,axis=1))
        counts = np.add.reduceat(mask&~base,starts,axis=1).cumsum(1)
        assert np.all(counts<=((n//100)*ends+n-1)//n)
    return p.measure(mask,base,g,r,loss,n//100)[[0,1,2,4]]


def rates(v):
    return np.divide(100*v[3],v[2],out=np.full_like(v[2],np.nan),where=v[2]>0)


def metrics(v,joint,oracle,glob,guard,ref):
    gap = oracle[0]-v[0]
    span = glob[0]-oracle[0]
    return np.vstack((v,gap,span,glob[0]-v[0],v[0]-guard[0],v[0]-joint[0],
                      v[1]-joint[1],v[0]-ref[0],gap-span,rates(v),rates(v)-rates(joint)))


def ci(row,names,arr):
    finite = np.isfinite(arr[:,1:]).all(1)
    lows,highs = np.percentile(arr[finite,1:],[2.5,97.5],axis=1)
    for name,value,lo,hi in zip(np.array(names)[finite],arr[finite,0],lows,highs):
        row[name],row[name+"_lo"],row[name+"_hi"] = value,lo,hi
    for i in np.flatnonzero(~finite):
        name = names[i]
        value = arr[i,0]
        valid = arr[i,1:][np.isfinite(arr[i,1:])]
        pair = np.percentile(valid,[2.5,97.5]) if len(valid) and np.isfinite(value) else (np.nan,np.nan)
        row[name],row[name+"_lo"],row[name+"_hi"] = value,*pair
    if "harm_rate" in names:
        row["harm_valid"] = int(np.isfinite(arr[-2,1:]).sum())
    return row


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((p.OUT/"frozen.json").read_text())
    assert hashlib.sha256((p.OUT/"frozen.json").read_bytes()).hexdigest()==json.loads((p.OUT/"audit.json").read_text())["frozen"]
    pool = traces()
    bank = e.data()[322,10]
    bank["KITTI"] = prev.prior.kitti()[0][10]
    bank["Tokyo"] = prev.tokyo.load()[0][10]
    overhead = benchmark(bank["NL1"][0],cfg["models"]["10_NL"])
    frozen = np.load(p.OUT/"calls.npz")
    t = pd.read_csv(old.SOURCE/"queries.csv.gz",float_precision="round_trip")
    rows,macro,agg,masks = [],[],{},{}
    for scene in prev.SCENES:
        print(scene,flush=True)
        x,a,f = bank[scene]
        n = len(a)
        ix = old.indices(scene,n)[:REPS+1]
        model = cfg["models"]["10_"+e.FAMILY.get(scene,"KITTI")]
        z = t[(t.scene==scene)&(t.depth==10)]
        cp,rp,lo = [z[c].to_numpy()[ix] for c in ("prior_rank","pair_rank","lower")]
        g,r = ((f==0).astype(int)-(a==0))[ix],(a-f)[ix]
        for b in e.B:
            key = f"10_{scene}_{b}_2_"
            val = predictions(x,model,b)
            base = e.decisions(cp,b,True)
            loss = np.where(base,f[ix],a[ix])
            guard = old.guarded(cp,rp,lo,base,b,n//100,False)
            np.testing.assert_array_equal(guard[0],frozen[key+"guard"])
            glob = local(g,r,base,n,n//100)
            np.testing.assert_array_equal(glob[0],frozen[key+"safe_oracle"])
            ref,gd,gs = [stats(h,base,g,r,loss,0) for h in (base,guard,glob)]
            front,tail = services(pool,scene,b,ix)
            for w in (1,*WINDOWS):
                if w==1:
                    choices = {"guard":guard,"confidence":base}
                    oracle = gs
                    joint = gd
                else:
                    orc = local(g,r,base,w,n//100)
                    oracle = stats(orc,base,g,r,loss,w)
                    assert np.all(oracle[1]<=ref[1]+1e-10) and np.all(oracle[0]<=gs[0]+1e-10)
                    pred,veto = policies(ix,base,val,w)
                    joint = stats(pred,base,g,r,loss,w)
                    if w==32:
                        np.testing.assert_array_equal(pred[0],frozen[key+"joint"])
                    choices = dict(joint=pred,protected=veto,local_oracle=orc)
                for method,mask in choices.items():
                    v = stats(mask,base,g,r,loss,w if w>1 else 0)
                    masks[f"{scene}_{b}_{w}_{method}"] = mask[0]
                    meta = dict(scene=scene,budget=b,window=w,method=method,
                                timing="trace" if scene in e.N else "proxy")
                    data = metrics(v,joint,oracle,gs,gd,ref)
                    if w==1:
                        data[[4,5,8,9,11,13]] = np.nan
                    row = ci(meta,MET,data)
                    delay = []
                    for period in PERIODS:
                        charge = overhead[w] if method in ("joint","protected") else 0.
                        lat = latency(front,tail,mask,w,period,charge)
                        delay.append(lat)
                        rows.append(ci(dict(**row,interval=period),TIMES,lat))
                    # Pool directional event counts. Other outputs use equal stream weights.
                    chunk = np.vstack((data[:12],joint[2:4],*delay))
                    for scope in (["all","traced8"] if scene in e.N else ["all"]):
                        for budget in (b,0):
                            tag = scope,budget,w,method
                            agg[tag] = agg.get(tag,0)+chunk
    for (scope,b,w,method),total in agg.items():
        count = (10 if scope=="all" else 8)*(1 if b else 9)
        mean = total/count
        mean[2:4] = total[2:4]
        ratio = rates(total)
        diff = ratio-rates(total[10:14]) if w>1 else ratio*np.nan
        row = ci(dict(scope=scope,budget=b,window=w,method=method),MET,np.vstack((mean[:12],ratio,diff)))
        for i,period in enumerate(PERIODS):
            macro.append(ci(dict(**row,interval=period),TIMES,mean[14+5*i:19+5*i]))
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(macro).to_csv(OUT/"macro.csv",index=False)
    np.savez_compressed(OUT/"calls.npz",**masks)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
