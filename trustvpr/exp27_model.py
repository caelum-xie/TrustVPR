"""Source-only asymmetric exchange training, same examples and gate as EXP-26."""
from . import exp26 as prior
from .exp26_model import (np,m,e,priority,features,linear,value,project,threadpool_limits,
                          json,hashlib,Path,WINDOWS)
from scipy.special import expit

OUT = Path("results/exp27")
METHODS = ("positive","asymmetric","multi","adaptive")


def pairs(spec,bank):
    sets = [e.oof(10)]+[bank[s] for s in spec["sources"][1:]]
    domains = ["NL"]+[e.FAMILY[s] for s in spec["sources"][1:]]
    x,a,f = (np.concatenate(c) for c in zip(*sets))
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(domains,sets)])
    group = np.concatenate([np.repeat(np.arange(6),340)]+[
        np.repeat(j+6,len(t[0])) for j,t in enumerate(sets[1:])])
    x = (x-spec["center"])/spec["scale"]
    v = (np.vstack([bank[s][0] for s in e.VAL])-spec["center"])/spec["scale"]
    cp = np.empty(len(x))
    for d in np.unique(dom):
        tr = dom!=d
        gate = m.linear(x[tr],(a[tr]>0).astype(int),m.mass(dom[tr]))
        cp[~tr] = priority(m.score(x[~tr],gate),m.score(v,gate))
    rng = np.random.default_rng(2601)
    rows = []
    for b in e.B:
        for gid in np.unique(group):
            idx = np.flatnonzero(group==gid)
            ref = e.decisions(cp[None,idx],b,True)[0]
            for w in WINDOWS:
                for lo in range(0,len(idx),w):
                    q = idx[lo:lo+w]
                    take = ref[lo:lo+w]
                    u,d = q[~take],q[take]
                    size = len(u)*len(d)
                    if size:
                        choose = rng.choice(size,min(16,size),replace=False)
                        rows.append(np.column_stack((u[choose//len(d)],d[choose%len(d)],
                                                     np.full(len(choose),b),np.full(len(choose),w))))
    i,j,b,w = np.vstack(rows).T
    assert np.all(group[i]==group[j]) and np.all(i!=j)
    g = (f==0).astype(int)-(a==0)
    r = a-f
    # Positive risk saving is desirable. Count newly severe mistakes on either side.
    severe = ((f[i]==10)&(a[i]!=10))|((a[j]==10)&(f[j]!=10))
    return features(x[i],x[j],b),np.sign(g[i]-g[j]),(r[i]-r[j])/10,dom[i],w,np.column_stack((g[i]==1,g[i]==-1,g[j]==1,g[j]==-1)).astype(int),severe





def cost_weights(y,r,severe):
    return 1+2.*y[:,2]+3.*severe+np.maximum(-r,0)


def normalized(w):
    return w*len(w)/w.sum()


def shared_fit(x,y,w):
    # Reduced-rank weighted least squares, one shared feature subspace for
    # add correction, add damage, revoked correction, rescued error, risk, severe.
    design = np.column_stack((np.ones(len(x)),x))
    scales = np.array([1.,1.,1.3,1.,.5,1.])
    mass = design.T*(w/w.sum())
    gram = mass@design + np.diag([0.]+[.025]*x.shape[1])
    L = np.linalg.cholesky(gram)
    u,s,v = np.linalg.svd(np.linalg.solve(L,mass@(y*scales)),full_matrices=False)
    return (np.linalg.solve(L.T,(u[:,:4]*s[:4])@v[:4])/scales).tolist()


def fit_one(spec,bank,ref):
    x,y,r,domain,w,events,severe = pairs(spec,bank)
    group = np.char.add(domain.astype(str),w.astype(str))
    weights = m.mass(group)
    penalty = cost_weights(events,r,severe)
    assert len(y)==ref["pairs"] and np.bincount(y+1).tolist()==ref["counts"]
    held = np.empty(len(y))
    for d in np.unique(domain):
        tr = domain!=d
        sub = linear(x[tr],y[tr],normalized(m.mass(group[tr])*penalty[tr]))
        held[~tr] = value(x[~tr],sub)
    hard = (y>0)&(events[:,0]==1)&(held<=0)
    positive = linear(x,y,normalized(weights*penalty*(1+2*hard)))
    heads = []
    for j,boost in enumerate((1.5,1.,2.,1.)):
        z = side(x,j)
        lab = events[:,j]
        heads.append(m.linear(z,lab,normalized(weights*(1+(boost-1)*lab)),C=.02))
    multi = shared_fit(x,np.column_stack((events,r,severe)),weights)
    return dict(sources=spec["sources"],n=len(x),positive=positive,heads=heads,multi=multi,
                positive_count=int((y>0).sum()),mined=int(hard.sum()),risk=ref["risk"],cost=ref["cost"])


def side(x,j):
    start = 0 if j<2 else 7
    return np.column_stack((x[:,start:start+7],x[:,-1]))


def adaptive_cost(p,b):
    # More protection when calls are scarce or the two decisions are uncertain.
    ambiguity = 2*(p[:,0]*(1-p[:,0])+p[:,2]*(1-p[:,2]))
    return 1+.65*(1-b)+.75*ambiguity


def scores(x,fit,name=None):
    risk = project(x,fit["risk"])
    raw = {}
    if name in (None,"cost","positive"):
        for key in (("cost","positive") if name is None else (name,)):
            raw[key] = value(x,fit[key])
    if name in (None,"asymmetric"):
        prob = np.column_stack([expit(m.score(side(x,j),head)) for j,head in enumerate(fit["heads"])])
        raw["asymmetric"] = prob[:,0]-prob[:,1]-prob[:,2]+prob[:,3]
    if name in (None,"multi","adaptive"):
        p = project(x,fit["multi"])
        p[:,:4] = np.clip(p[:,:4],0,1)
        utility = p[:,0]-p[:,1]+p[:,3]+.20*p[:,4]-.50*np.clip(p[:,5],0,1)
        if name!="adaptive":
            raw["multi"] = utility-1.25*p[:,2]
        if name!="multi":
            raw["adaptive"] = utility-adaptive_cost(p,x[:,-1]+.5)*p[:,2]
    return {k:np.where((risk>=0)&(v>0),v,-np.inf) for k,v in raw.items()}


def train():
    OUT.mkdir(exist_ok=True,parents=True)
    refs,specs = prior.models()
    bank = e.data()[322,10]
    info = dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        exp26=hashlib.sha256((prior.OUT/"frozen.json").read_bytes()).hexdigest(),
        primary="Compared to same-window cost: more corrected additions, higher correction rate, no increase in harm rate and higher R1. Paired one-sided simultaneous lower bounds across 12 policies per metric.",
        methods=METHODS,windows=WINDOWS,models={})
    for target in m.TARGETS:
        spec = specs["10_"+target]
        assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
        fit = fit_one(spec,bank,refs[target])
        info["models"][target] = fit
        print(target,fit["positive_count"],fit["mined"],flush=True)
    (OUT/"frozen.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        train()
