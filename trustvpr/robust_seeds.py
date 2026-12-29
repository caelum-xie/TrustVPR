"""Sensitivity to training-pair randomness on Corridor. No reselection."""
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .robust_rank import OUT,cg,prev,sp,d,B,GATES,PRIMARY,order,sample_pairs,write_table
from .robust_replay import decisions,calc


def main():
    frozen = json.loads((OUT/"frozen.json").read_text())
    head = torch.load(sp.OUT/"model.pt",map_location="cpu",weights_only=True)[0]["gem"]["10"]
    data = [dict(np.load(cg.OUT/f"fold{i}.npz")) for i in range(3)]
    x = torch.from_numpy(np.vstack([v["x"] for v in data]))
    center,scale = x.mean(0),x.std(0).clamp_min(1e-6)
    train = ((x-center)/scale).numpy()
    y = {g:np.concatenate([v[g] for v in data]) for g in ("gain","risk")}
    y["multi"] = 10*y["gain"]+y["risk"]
    val = np.vstack([f.numpy() for _,_,f in prev.features("validation",d.nl.NL_EXPERIMENTS,head)])
    z = dict(np.load(OUT/"independent_Corridor.npz"))
    vx,qx = [(v.astype(float)-center.numpy())/scale.numpy() for v in (val,z["features"])]
    a,f = [abs(z[k]-z["ids"])[None,:] for k in ("first","full")]
    rows = []
    for seed in range(1401,1411):
        for g in GATES:
            if g=="confidence":
                r = order(z,frozen["cuts"],g)
            else:
                s,t = g.split("_")
                i,j = sample_pairs(train,y[t],s,seed)
                diff = train[i]-train[j]
                model = cg.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(diff)))
                w,c = np.array(model["w"])[0],model["bias"][0]
                cuts = d.thresholds(-(vx@w+c)[:,None])
                r = order({g:qx@w+c},{g:[cuts[str(b)][0] for b in B]},g)
                if seed==1401:
                    np.testing.assert_allclose(r,order(z,frozen["cuts"],g),atol=1e-6)
            v = np.mean([calc(a,f,decisions(r[None,:],b,True),b)[:,0] for b in B],0)
            if g=="confidence":
                base = v
            rows.append(dict(seed=seed,gate=g,r1=v[0],risk=v[1],severe=v[2],
                             delta_r1=v[0]-base[0],delta_risk=v[1]-base[1],delta_severe=v[2]-base[2]))
    write_table(OUT/"seeds.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
