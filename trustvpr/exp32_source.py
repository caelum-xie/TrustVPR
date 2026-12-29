"""Leave one source family out, including gate, scaling, shortlist, risk and both rankers."""
from .exp31_model import p,e,m,np,features,ridge,project,tree,threadpool_limits,DOMAINS,OUT as LAST
from .exp24_model import side_fit,design,predict,priority
from .exp29_model import HistGradientBoostingRegressor
import pandas as pd

OUT=LAST.parent/"exp32"
W=(4,8,16)


def assemble(bank):
    nl=e.oof(10)
    sets=[("NL",tuple(v[340*k:340*(k+1)] for v in nl)) for k in range(6)]
    sources=p.models()[1]["10_NL"]["sources"][1:]
    sets.extend((e.FAMILY[s],bank[s]) for s in sources)
    x,a,f=(np.concatenate(v) for v in zip(*(v for _,v in sets)))
    ids=np.concatenate([np.full(len(v[0]),i) for i,(_,v) in enumerate(sets)])
    dom=np.array([d for d,_ in sets])[ids]
    return x,a,f,ids,dom


def fold(data,train):
    raw,a,f,seg,dom=data
    tr=np.isin(dom,train)
    x=(raw-raw[tr].mean(0))/raw[tr].std(0).clip(1e-6)
    z=np.empty(len(x))
    for d in np.unique(dom):
        mask=tr&(dom!=d)
        gate=m.linear(x[mask],(a[mask]>0).astype(int),m.mass(dom[mask]))
        z[dom==d]=priority(m.score(x[dom==d],gate),m.score(x[mask],gate))
    calls=[]
    rows=[]
    rng=np.random.default_rng(2601)
    for bi,b in enumerate(e.B):
        base=np.zeros(len(x),bool)
        for k in np.unique(seg):
            idx=np.flatnonzero(seg==k)
            base[idx]=e.decisions(z[None,idx],b,True)[0]
            for w in W:
                for lo in range(0,len(idx),w):
                    q=idx[lo:lo+w]
                    l,r=q[~base[q]],q[base[q]]
                    n=len(l)*len(r)
                    if not n:continue
                    sample=rng.choice(n,min(16,n),replace=False) if tr[q[0]] else np.arange(n)
                    rows.append(np.column_stack((l[sample//len(r)],r[sample%len(r)],
                                np.full(len(sample),bi),np.full(len(sample),w),np.full(len(sample),q[0]))))
        calls.append(base)
    i,j,bi,w,start=np.vstack(rows).T
    b=np.asarray(e.B)[bi]
    g=(f==0).astype(int)-(a==0)
    hit=g[i]-g[j]
    save=(a-f)[i]-(a-f)[j]
    xx=features(x[i],x[j],b)
    t=tr[i]
    assert (tr[j]==t).all()
    mass=m.mass(np.char.add(dom[i[t]],w[t].astype(str)))
    severe=((f[i]==10)&(a[i]!=10))|((a[j]==10)&(f[j]!=10))
    weights=mass*(1+2*(g[j[t]]==1)+3*severe[t]+np.maximum(-save[t]/10,0))
    clf=tree(xx[t],np.sign(hit[t]),weights*t.sum()/weights.sum())
    risk=ridge(xx[t],save[t]/10,mass,.03)
    _,ids,num=np.unique(np.column_stack((start[t],bi[t],w[t])),axis=0,return_counts=True,return_inverse=True)
    mean=np.bincount(ids,weights=hit[t])/num
    n=num[ids]
    active=n>1
    advantage=(hit[t]-mean[ids])*n/np.maximum(1,n-1)
    wt=(mass/n)[active]
    reg=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,learning_rate=.08,
        min_samples_leaf=60,l2_regularization=2,random_state=2901,early_stopping=False)
    reg.fit(xx[t][active],advantage[active],sample_weight=wt*len(wt)/wt.sum())
    layout=np.vstack([design(x,b) for b in e.B])
    labels=np.tile(np.column_stack((m.events(a,f),(a-f)/10)),(len(e.B),1))
    sides=[]
    for pool in (~np.concatenate(calls),np.concatenate(calls)):
        pick=pool&np.tile(tr,len(e.B))
        fit=side_fit(layout[pick],labels[pick],np.tile(dom,len(e.B))[pick])
        sides.append(predict(layout,fit)[:,0].reshape(len(e.B),-1))
    valid=~t
    prob=clf.predict_proba(xx[valid])
    margin=prob[:,2]-prob[:,0]
    frame=pd.DataFrame(dict(domain=dom[i],start=start,window=w,budget=b,add=i,drop=j,
                       addscore=sides[0][bi,i],dropscore=sides[1][bi,j],gain=hit,saved=save))[valid].copy()
    frame["tree"]=margin
    frame["rank"]=margin+.5*reg.predict(xx[valid])
    frame["safe"]=project(xx[valid],risk)>=0
    frame[["neg","zero","pos"]]=prob
    keys=["start","window","budget"]
    for side,asc in [("add",False),("drop",True)]:
        distinct=frame.drop_duplicates(keys+[side])
        order=distinct.groupby(keys)[side+"score"].rank(method="first",ascending=asc)
        frame=frame.join(order.rename(side+"order").set_axis(pd.MultiIndex.from_frame(distinct[keys+[side]])),on=keys+[side])
    frame["short"]=(frame.addorder<=6)&(frame.droporder<=6)
    return frame.sort_values(keys+["addorder","droporder"])


def pools(target):
    return [d for d in DOMAINS if d=="NL" or d!=target]


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        data=assemble(e.data()[322,10])
        todo={tuple(x for x in pools(t) if x!=d) for t in DOMAINS for d in pools(t)}
        for train in sorted(todo):
            print(train,flush=True)
            frame=fold(data,train)
            assert not set(train).intersection(frame.domain)
            frame.to_pickle(OUT/("fold_"+"_".join(train)+".pkl.gz"))
