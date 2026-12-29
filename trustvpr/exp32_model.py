"""Compare calibration populations at fixed source splits and scoring weights."""
from .exp32_source import OUT,LAST,np,pd,pools,DOMAINS,m,threadpool_limits
from .exp31_model import platt,calibrate,logit,json
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize

COLS=["neg","zero","pos"]
CUTS=[-.05,0.,.05]
POL=["original","all","screened","top1","pipeline","restricted","fallback"]


def population(df,rank):
    short=df[df.short]
    screened=short[short.safe]
    def first(z):
        return z.loc[z.groupby(["domain","start","window","budget"])[rank].idxmax()]
    return dict(all=df,screened=screened,top1=first(short),pipeline=first(screened))


def weights(x):
    return m.mass((x.domain+"_"+x.window.astype(str)).to_numpy())


def fit(x):
    w=weights(x)
    y=np.sign(x.gain.to_numpy())
    return [platt(logit(x[col].to_numpy().clip(1e-8,1-1e-8)),(y==k-1).astype(float),w)
            for k,col in enumerate(COLS)]


def logits(score,theta,gain):
    slope,cut,neutral=theta
    z=slope*(score-cut)
    return np.column_stack((-z-np.log(-gain[0]),np.full_like(z,neutral),z-np.log(gain[2])))


def restricted(x,rank,gain):
    w=weights(x)
    y=np.sign(x.gain.to_numpy())+1
    def obj(t):
        lp=log_softmax(logits(x[rank].to_numpy(),t,gain),axis=1)
        return -np.average(lp[np.arange(len(x)),y],weights=w)
    res=minimize(obj,[1.,0.,2.],method="L-BFGS-B",bounds=[(.05,50),(-.02,.02),(-8,8)])
    assert res.success
    return res.x.tolist()


def reliability(x,rank,gain):
    # Cross-fit the calibrator on source predictions. No target stream statistics.
    raw=x[COLS].to_numpy()
    y=np.sign(x.gain.to_numpy())+1
    test=np.zeros_like(raw)
    for d in x.domain.unique():
        hold=(x.domain==d).to_numpy()
        test[hold]=calibrate(raw[hold],fit(x[~hold]))
    bin_id=np.searchsorted(CUTS,x[rank].to_numpy())
    dif=((test-np.eye(3)[y])**2-(raw-np.eye(3)[y])**2).sum(1)
    ans=[]
    for j in range(4):
        sel=bin_id==j
        support=x.loc[sel,"domain"].nunique()
        delta=float(dif[sel].mean()) if sel.any() else None
        trust=bool(sel.sum()>=40 and support>=2 and delta<0)
        ans.append(dict(n=int(sel.sum()),domains=support,brier_delta=delta,trust=trust))
    return ans


def outputs(raw,score,cfg):
    gain=np.asarray(cfg["gain"])
    yield raw,score
    for key in POL[1:5]:
        cal=calibrate(raw,cfg[key])
        yield cal,cal@gain
    ordered=softmax(logits(score,cfg["restricted"],gain),axis=1)
    yield ordered,ordered@gain
    trust=np.array([s["trust"] for s in cfg["reliability"]])[np.searchsorted(CUTS,score)]
    yield np.where(trust[:,None],cal,raw),np.where(trust,cal@gain,score)


def main():
    info=json.loads((LAST/"frozen.json").read_text())["models"]
    cfg={}
    records=[]
    for target in DOMAINS:
        parts=[]
        for held in pools(target):
            train=[d for d in pools(target) if d!=held]
            source=pd.read_pickle(OUT/("fold_"+"_".join(train)+".pkl.gz"))
            assert not set(train).intersection(source.domain)
            parts.append(source[source.domain==held])
        df=pd.concat(parts,ignore_index=True)
        assert set(df.domain)==set(pools(target))
        for rank in ("tree","rank"):
            sets=population(df,rank)
            gain=info[target]["gain"]
            params={k:fit(v) for k,v in sets.items()}
            pipe=sets["pipeline"]
            params.update(gain=gain,restricted=restricted(pipe,rank,gain),
                          reliability=reliability(pipe,rank,gain),sources=pools(target))
            cfg[target+"_"+rank]=params
            for k,v in sets.items():
                for domain,q in [("pooled",v),*v.groupby("domain")]:
                    records.append(dict(target=target,ranker=rank,population=k,source=domain,
                        count=len(q),neg=(q.gain<0).mean(),zero=(q.gain==0).mean(),
                        pos=(q.gain>0).mean(),gain=q.gain.mean(),score=q[rank].mean()))
            print(target,rank,len(pipe),params["restricted"],flush=True)
    pd.DataFrame(records).to_csv(OUT/"source_populations.csv",index=False)
    (OUT/"frozen.json").write_text(json.dumps(cfg,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
