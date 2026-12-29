"""Nested source folds for decision-level calibration utility."""
from .exp32_source import (OUT as SOURCE,assemble,fold,e,np,pd,threadpool_limits,
                           DOMAINS,pools)
from .exp32_model import population,fit,calibrate,COLS,weights
from functools import lru_cache
OUT=SOURCE.parent/"exp34"
CACHE=SOURCE.parent.parent/"data/features/exp34"


def singles(data):
    # In the innermost fold only one family remains. Split it into contiguous
    # groups for its training correctness gate, preserving external family IDs.
    x,a,f,seg,dom=data
    for d in DOMAINS:
        path=CACHE/(d+".pkl.gz")
        if path.exists():continue
        ids=dom.astype("U32")
        train=[d+str(k) for k in range(3)]
        for name,ix in zip(train,np.array_split(np.where(dom==d)[0],3)):
            ids[ix]=name
        table=fold((x,a,f,seg,ids),train)
        assert d not in set(table.domain)
        table.to_pickle(path)
        print(d,"inner fold",flush=True)


@lru_cache(maxsize=16)
def load(train):
    path=CACHE/(train[0]+".pkl.gz") if len(train)==1 else SOURCE/("fold_"+"_".join(train)+".pkl.gz")
    frame=pd.read_pickle(path)
    assert not set(frame.domain).intersection(train)
    return {rank:population(frame,rank)["pipeline"] for rank in ("tree","rank")}


def oof(train,rank):
    parts=[]
    for d in train:
        others=tuple(v for v in train if v!=d)
        pool=load(others)[rank]
        parts.append(pool[pool.domain==d])
    return pd.concat(parts,ignore_index=True)


def generate(data):
    seg=data[3]
    lengths=np.bincount(seg)
    starts=np.cumsum(lengths)-lengths
    for target in DOMAINS:
        sources=pools(target)
        for rank in ("tree","rank"):
            parts=[]
            for d in sources:
                train=tuple(v for v in sources if v!=d)
                inner=oof(train,rank)
                assert set(inner.domain)==set(train) and d not in train
                params=fit(inner)
                mass=weights(inner)
                sign=np.sign(inner.gain.to_numpy())
                magnitude=[np.average(inner.gain[sign==k],weights=mass[sign==k]) for k in [-1,0,1]]
                test=load(train)[rank]
                q=test[test.domain==d].copy()
                cal=calibrate(q[COLS].to_numpy(),params)
                q[["cn","cz","cp"]]=cal
                q["utility"]=cal@magnitude
                q["score"]=q[rank]
                parts.append(q)
            df=pd.concat(parts,ignore_index=True)
            df["segment"]=seg[df.start]
            df["n"]=lengths[df.segment]
            df["end"]=np.minimum(df.start-starts[df.segment]+df.window,df.n)
            df.sort_values(["segment","budget","window","end"]).to_csv(CACHE/(target+"_"+rank+".csv"),index=False)
            print(target,rank,len(df),flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        data=assemble(e.data()[322,10])
        singles(data)
        generate(data)
