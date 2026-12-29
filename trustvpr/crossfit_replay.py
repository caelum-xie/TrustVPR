"""EXP-14. Paired block replay at nine budgets. Row 0 is the unresampled route."""
import json
import numpy as np
from .crossfit_gates import OUT,prev,sp,SUBSETS,METHODS,OLD
from .spatial_gain_report import decisions,read
from .risk import loss
from .benchmark import write_table

N = 2000
CACHE = sp.Path("data/features/crossfit_boot")
METRICS = ("r1","risk","severe","full_pct","exit_pct","bias_pp","abs_bias_pp","gap_pp","fixed_pct","spoiled_pct")
B = prev.B


def paired_masks(rank,b):
    raw = decisions(rank,b,False)
    # Until one quota (calls or exits) is hit, both controllers have the same price.
    # From then on all remaining decisions are forced.
    n = rank.shape[1]
    q = n*b//100
    c = raw.cumsum(1,dtype=np.int16)
    exits = np.arange(1,n+1,dtype=np.int16)-c
    matched = (raw & (c<=q)) | (exits>n-q)
    assert np.all(matched.sum(1)==q)
    return raw,matched


def calc(a,f,mask,b):
    hit = a<=2
    err = np.where(mask,f,a)
    ok = err<=2
    rate = mask.mean(1)*100
    risk = (err>2).mean(1)+2*(err>5).mean(1)+7*(err>20).mean(1)
    return np.stack([ok.mean(1)*100,risk,(err>20).mean(1)*100,rate,100-rate,rate-b,
                     abs(rate-b),100*((f<=2).mean(1)-ok.mean(1)),100*(ok&~hit).mean(1),
                     100*(~ok&hit).mean(1)])


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    cuts = json.loads((OUT/"cuts.json").read_text())
    rng = np.random.default_rng(1414)
    indices = {}
    for n in (340,200):
        idx = rng.integers(n//20,size=(N,n//20))*20
        indices[n] = np.vstack([np.arange(n),(idx[:,:,None]+np.arange(20)).reshape(N,n)])
    old = {}
    for r in read("queries.csv"):
        if r["gate"] in OLD:
            old.setdefault((r["split"],r["scene"],r["policy"],r["gate"],int(r["budget"])),[]).append(r["exit"]=="full")
    checks,total = 0,0
    for split,ds,pairs,_ in prev.groups():
        for e in pairs:
            z = dict(np.load(OUT/f"{split}_{e}.npz"))
            ix = indices[len(z["ids"])]
            a,f = [abs(z[k]-z["ids"])[ix] for k in ("first","full")]
            result = np.empty((len(SUBSETS),len(METHODS),2,len(B),len(METRICS),N+1),dtype=np.float32)
            masks = np.empty(result.shape[:4]+(ix.shape[1],),bool)
            for i,s in enumerate(SUBSETS):
                for j,g in enumerate(METHODS):
                    key = s+"_"+g
                    rank = np.interp(z[key],-np.array(cuts[key])[::-1],sp.RANK,left=0,right=1)[ix]
                    for k,b in enumerate(B):
                        for h,mask in enumerate(paired_masks(rank,b)):
                            if h:
                                np.testing.assert_array_equal(mask[0],decisions(rank[:1],b,True)[0])
                            if s=="2" and g in OLD:
                                ref = old.pop((split,e,prev.POLICIES[h],g,b))
                                np.testing.assert_array_equal(mask[0],ref)
                                checks += len(ref)
                            result[i,j,h,k] = calc(a,f,mask,b)
                            masks[i,j,h,k] = mask[0]
            np.save(CACHE/f"{split}_{e}.npy",result)
            np.savez_compressed(OUT/f"calls_{split}_{e}.npz",calls=masks,subsets=SUBSETS,methods=METHODS,
                                policies=prev.POLICIES,budgets=B,frames=z["ids"])
            total += masks.size
            print(split,e,masks.size,flush=True)
    assert not old
    (OUT/"audit.json").write_text(json.dumps(dict(queries=total,exp13_matches=checks,bootstrap=N),indent=2))


if __name__=="__main__":
    main()
