"""Check fitted signs and classify routing errors with known full-path predictions."""
import json
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from . import robust_rank as rr
from .exit18_report import OUT,RAW,DEPTHS,N,K


def main():
    trained = json.loads((RAW/"gates.json").read_text())["trained"]
    heads = torch.load(RAW/"heads.pt",map_location="cpu",weights_only=True)
    rows = []
    for k in DEPTHS:
        assert heads[k]["weight"].shape==(256,768)
        assert all(torch.isfinite(t).all() for t in heads[k].values())
        m = trained[str(k)]
        z = np.load(RAW/f"oof{k}.npz")
        x = torch.from_numpy(z["features"])
        x = ((x-x.mean(0))/x.std(0).clamp_min(1e-6)).numpy()
        a,b = z["early"],z["full"]
        y = rr.prev.targets(a,b)
        for g,target in zip(m["models"],[(a>2).astype(int),y["gain"],10*y["gain"]+y["risk"]]):
            if g=="confidence":
                fit = rr.cg.fit(x,target)
            else:
                i,j = rr.sample_pairs(x,target,"within")
                diff = x[i]-x[j]
                fit = rr.cg.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(i)))
            for field in ("w","bias"):
                np.testing.assert_allclose(fit[field],m["models"][g][field],atol=.005)
        for fold in range(3):
            ix = slice(fold*680,(fold+1)*680)
            rows.append(dict(depth=k,fold=fold,n=680,early_hits=sum(a[ix]<=2),full_hits=sum(b[ix]<=2),
                             corrections=sum(y["gain"][ix]==1),spoiled=sum(y["gain"][ix]==-1)))
    pd.DataFrame(rows).to_csv(OUT/"supervision.csv",index=False)
    records = []
    for name in N:
        z = pd.read_csv(RAW/f"{name}.csv.gz")
        z["hit"] = z.error.le(25 if name.startswith("Oxford") else 2).astype(int)
        full = z[z.depth==0].hit.values
        for key,q in z[z.depth>0].groupby(K):
            diff = full-q.hit.values
            assert not diff[q.call.values==1].any()
            records.append(dict(scene=name,**dict(zip(K,key)),early_exits=len(q)-q.call.sum(),
                                missed_corrections=sum(diff==1),avoided_harm=sum(diff==-1),
                                missed_pp=100*(diff==1).mean(),avoided_pp=100*(diff==-1).mean()))
    report = pd.DataFrame(records)
    report.to_csv(OUT/"routing_errors.csv",index=False)
    print(report[(report.depth==10)&(report.budget==50)].groupby("gate_name")[["missed_pp","avoided_pp"]].mean())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
