"""Fit source-only rolling moment references and apply them to causal prefixes."""
from .exp32_source import assemble,e,p,DOMAINS,np,pd,threadpool_limits
from .exp32_model import pools,population,COLS,OUT as LAST,json,CUTS,calibrate

OUT=LAST.parent/"exp33"
POL=["original","fallback","dynamic","fusion"]


def moments(x,cfg):
    z=np.clip((x-cfg["center"])/cfg["scale"],-4,4)
    return np.column_stack([z,z*z])


def distance(avg,base):
    return np.sqrt(np.mean((avg-base)**2,axis=-1))


def reference(seqs,length):
    x=np.vstack(seqs)
    cfg=dict(center=x.mean(0).tolist(),scale=x.std(0).clip(1e-6).tolist(),count=len(x))
    base=moments(x,cfg).mean(0)
    cfg["base"]=base.tolist()
    sums=[np.vstack([np.zeros(len(base)),moments(v,cfg).cumsum(0)]) for v in seqs]
    cuts=[]
    for k in range(1,length+1):
        blocks=np.vstack([(s[k:]-s[:-k])/k for s in sums])
        assert len(blocks)>0
        cuts.append(float(max(1e-8,np.quantile(distance(blocks,base),.9))))
    cfg["cuts"]=cuts
    return cfg


def rolling(x,stream,cfg):
    """Stream ids are contiguous and ordered. Include the current observation."""
    if not len(stream):return np.empty(0)
    end=np.arange(1,len(stream)+1)
    start=np.maximum.accumulate(np.where(np.r_[True,stream[1:]!=stream[:-1]],end-1,0))
    size=np.minimum(end-start,len(cfg["cuts"]))
    cs=np.vstack([np.zeros(len(cfg["base"])),moments(x,cfg).cumsum(0)])
    avg=(cs[end]-cs[end-size])/size[:,None]
    return distance(avg,cfg["base"])/np.asarray(cfg["cuts"])[size-1]


def mix(raw,score,cfg,dx,dp):
    trust=np.asarray([v["trust"] for v in cfg["reliability"]])[np.searchsorted(CUTS,score)]
    cal=calibrate(raw,cfg["pipeline"])
    utility=cal@cfg["gain"]
    drift=np.maximum(dx,dp)
    for alpha in (np.zeros(len(score)),trust.astype(float),trust*(drift<=1),
                  trust*np.clip(1.5-drift,0,1)):
        q=alpha[:,None]
        yield (1-q)*raw+q*cal,(1-alpha)*score+alpha*utility,alpha


def fit():
    OUT.mkdir(exist_ok=True,parents=True)
    x,_,_,seg,dom=assemble(e.data()[322,10])
    specs=p.models()[1]
    refs={}
    for t in DOMAINS:
        source=pools(t)
        spec=specs["10_"+t]
        norm=(x-spec["center"])/spec["scale"]
        groups=np.unique(seg[np.isin(dom,source)])
        ref=dict(feature=reference([norm[seg==k] for k in groups],16),sources=source)
        frames=[]
        for hold in source:
            train=[v for v in source if v!=hold]
            f=pd.read_pickle(LAST/("fold_"+"_".join(train)+".pkl.gz"))
            frames.append(f[f.domain==hold])
        frame=pd.concat(frames,ignore_index=True)
        assert set(frame.domain)==set(source)
        frame["seg"]=seg[frame.start.to_numpy()]
        for rank in ("tree","rank"):
            pipe=population(frame,rank)["pipeline"].sort_values("start")
            ref[rank]={}
            for w,group in pipe.groupby("window"):
                splits=[v[COLS].to_numpy() for _,v in group.groupby(["seg","budget"])]
                ref[rank][str(w)]=reference(splits,8)
        refs[t]=ref
        print(t,flush=True)
    (OUT/"references.json").write_text(json.dumps(refs,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):fit()
