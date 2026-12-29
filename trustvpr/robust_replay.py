"""EXP-15 paired budget replay. Keep independent route apart from historical pools."""
import json
import numpy as np
from .robust_rank import OUT,GATES,PRIMARY,order,cg,prev,paired_masks,calc,B
from .crossfit_replay import METRICS
from .spatial_gain_report import decisions
from .distill_report import N

CACHE = cg.sp.Path("data/features/robust_boot")
ROUTES = [("validation","NL1"),("validation","NL2"),("test","NL1"),("test","NL2"),
          ("external","GP1"),("external","GP2"),("external","GP3"),("independent","Corridor")]


def blocks(n,size,rng):
    if n%size==0:
        start = rng.integers(n//size,size=(N,n//size))*size
    else:
        start = rng.integers(n,size=(N,(n+size-1)//size))
    idx = ((start[:,:,None]+np.arange(size))%n).reshape(N,-1)[:,:n]
    return np.vstack((np.arange(n),idx))


def simulate(split,e,idx,cuts,tag=""):
    z = dict(np.load(OUT/f"{split}_{e}.npz"))
    a,f = [abs(z[k]-z["ids"])[idx] for k in ("first","full")]
    result = np.empty((len(GATES)+1,2,len(B),len(METRICS),N+1),dtype=np.float32)
    calls = np.empty((len(GATES),2,len(B),idx.shape[1]),bool)
    result[-1] = calc(a,f,np.ones_like(f,bool),100)
    for i,g in enumerate(GATES):
        rank = order(z,cuts,g)[idx]
        for j,b in enumerate(B):
            for h,m in enumerate(paired_masks(rank,b)):
                if h:
                    np.testing.assert_array_equal(m[:1],decisions(rank[:1],b,True))
                calls[i,h,j] = m[0]
                result[i,h,j] = calc(a,f,m,b)
    if not tag:
        if e!="Corridor":
            ref = np.load(cg.OUT/f"calls_{split}_{e}.npz")["calls"]
            for g,old in (("confidence","confidence"),(PRIMARY,"pairwise")):
                np.testing.assert_array_equal(calls[GATES.index(g)],ref[-1,cg.METHODS.index(old)])
        np.savez_compressed(OUT/f"calls_{split}_{e}.npz",calls=calls,gates=GATES,frames=z["ids"],
                            policies=prev.POLICIES,budgets=B)
    np.save(CACHE/f"{split}_{e}{tag}.npy",result)
    print(split,e,tag,calls.size,flush=True)
    return calls.size


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    rng = np.random.default_rng(1414)
    indices = {n:blocks(n,20,rng) for n in (340,200,111)}
    cuts = json.loads((OUT/"frozen.json").read_text())["cuts"]
    count = 0
    for split,e in ROUTES:
        n = 111 if e=="Corridor" else 200 if e.startswith("GP") else 340
        count += simulate(split,e,indices[n],cuts)
    for k in (5,10):
        simulate("independent","Corridor",blocks(111,k,rng),cuts,f"_{k}")
    (OUT/"audit.json").write_text(json.dumps(dict(route_decisions=count,exp14_matches=1960*2*2*9,
                                        independent_queries=111,replicates=N),indent=2))


if __name__=="__main__":
    main()
