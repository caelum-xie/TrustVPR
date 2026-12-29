"""Cache shared quotas, risk-constrained local ceilings and original candidate IDs."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import exp26 as p, exp25 as q
from .exp28_extract import CACHE,OUT
from .exp28_classify import candidates

REPS = q.REPS


def main():
    refs,specs = p.models()
    t = pd.read_csv(p.old.SOURCE/"queries.csv.gz",float_precision="round_trip")
    bank = p.e.data()[322,10]
    bank["KITTI"] = p.prev.prior.kitti()[0][10]
    bank["Tokyo"] = p.prev.tokyo.load()[0][10]
    frozen = {w:np.load(p.OUT/f"calls_{w}.npz") for w in p.WINDOWS}
    records=[]
    for scene in p.prev.SCENES:
        print(scene,flush=True)
        x,a,f = bank[scene]
        z = t[(t.scene==scene)&(t.depth==10)]
        np.testing.assert_array_equal(a,z.early)
        np.testing.assert_array_equal(f,z.full)
        dom=p.e.FAMILY.get(scene,"NL")
        spec=specs["10_"+dom]
        n=len(x)
        ix = p.old.indices(scene,n)[:REPS+1]
        cp = z.prior_rank.to_numpy()[ix]
        g = (f==0).astype(int)-(a==0)
        r = a-f
        tnorm = (x-spec["center"])/spec["scale"]
        cache = dict(x=tnorm,a=a,f=f,ix=ix.astype(np.int16))
        for b in p.e.B:
            base = p.e.decisions(cp,b,True)
            assert np.all(base.sum(1)==n*b//100)
            cache[f"base{b}"]=base
            u,d = (p.predict(p.design(tnorm,b),spec[k]) for k in ("add","drop"))
            cache[f"u{b}"]=u
            cache[f"d{b}"]=d
            for w in p.WINDOWS:
                key=f"{b}_{w}"
                oracle = q.local(g[ix],r[ix],base,w,n//100)
                np.testing.assert_array_equal(oracle[0],frozen[w][f"{scene}_{b}_local_oracle"])
                cache["oracle"+key]=oracle
                ij = candidates(u,d,base[0],w)
                i,j=ij.T
                assert np.all(~base[0,i]&base[0,j]) and np.all(i//w==j//w)
                cache["pairs"+key]=ij
                y=np.sign(g[i]-g[j])
                records.append(dict(scene=scene,window=w,budget=b,n=len(y),
                              positive=int((y>0).sum()),negative=int((y<0).sum()),neutral=int((y==0).sum())))
        np.savez_compressed(CACHE/f"control_{scene}.npz",**cache)
    pd.DataFrame(records).to_csv(OUT/"candidates.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
