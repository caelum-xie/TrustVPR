"""EXP-15. Fit ranking variants and lock the Nordland validation choice."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from . import crossfit_gates as cg
from .crossfit_gates import prev,sp,d,write_table
from .crossfit_replay import B,paired_masks,calc

OUT = Path("results/robust_rank")
SAMPLERS = ("within","balanced","cross","hard")
OBJECTIVES = ("gain","risk","multi")
GATES = ("confidence",)+tuple(s+"_"+o for s in SAMPLERS for o in OBJECTIVES)
PRIMARY = "within_gain"


def sample_pairs(x,y,method,seed=1401):
    rng = np.random.default_rng(seed)
    edges = []
    for u in range(6):
        # Each 340-query group is one held-out fold and direction.
        dest = [v for v in range(6) if v!=u and v%2==u%2] if method=="cross" else [u]
        for v in dest:
            a,b = u*340,v*340
            ii,jj = np.where(y[a:a+340,None]>y[None,b:b+340])
            if not len(ii):
                raise ValueError("No valid pairs for a training group")
            count = 4096//len(dest)
            if method=="within":
                count = min(count,len(ii))
            take = rng.choice(len(ii),count,replace=count>len(ii))
            i,j = ii[take]+a,jj[take]+b
            if method=="hard":
                # Preserve positive anchors. Choose the most similar lower-gain
                # query among 16 candidates in standardized gate-feature space.
                for level in np.unique(y[i]):
                    where = np.flatnonzero(y[i]==level)
                    pool = np.flatnonzero(y[b:b+340]<level)+b
                    candidates = rng.choice(pool,(len(where),16))
                    distance = ((x[i[where],None]-x[candidates])**2).sum(2)
                    j[where] = candidates[np.arange(len(where)),distance.argmin(1)]
            edges.append(np.column_stack((i,j)))
    i,j = np.vstack(edges).T
    assert np.all(y[i]>y[j])
    return i,j


def train():
    folds = [dict(np.load(cg.OUT/f"fold{k}.npz")) for k in cg.FOLDS]
    raw = torch.from_numpy(np.vstack([f["x"] for f in folds]))
    center,scale = raw.mean(0),raw.std(0).clamp_min(1e-6)
    x = ((raw-center)/scale).numpy()
    y = {g:np.concatenate([f[g] for f in folds]) for g in ("gain","risk")}
    y["multi"] = 10*y["gain"]+y["risk"]
    old = json.loads((cg.OUT/"gates.json").read_text())["012"]
    np.testing.assert_allclose(center,old["center"])
    models = {"confidence":old["models"]["confidence"]}
    audit = []
    for s in SAMPLERS:
        for target in OBJECTIVES:
            i,j = sample_pairs(x,y[target],s)
            diff = x[i]-x[j]
            g = s+"_"+target
            models[g] = cg.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(i)))
            if g==PRIMARY:
                np.testing.assert_allclose(models[g]["w"],old["models"]["pairwise"]["w"],atol=1e-6)
            audit.append(dict(method=g,pairs=len(i),distinct=len(np.unique(i*len(x)+j)),
                              distance=np.linalg.norm(diff,axis=1).mean(),
                              **{f"fold{k}":int((i//680==k).sum()) for k in range(3)}))
    write_table(OUT/"pairs.csv",audit)
    return dict(center=center.tolist(),scale=scale.tolist(),models=models)


def scores(f,trained):
    x = (f.numpy().astype(float)-trained["center"])/trained["scale"]
    return {g:x@np.array(m["w"])[0]+m["bias"][0] for g,m in trained["models"].items()}


def order(z,cuts,g):
    return np.interp(z[g],-np.array(cuts[g])[::-1],sp.RANK,left=0,right=1)


def lock(val,trained):
    cuts,rows = {},[]
    for g in GATES:
        t = d.thresholds(-np.concatenate([z[g] for z in val.values()])[:,None])
        cuts[g] = [t[str(b)][0] for b in B]
        values = []
        for z in val.values():
            a,f = [abs(z[k]-z["ids"])[None,:] for k in ("first","full")]
            for b in B:
                mask = paired_masks(order(z,cuts,g)[None,:],b)[1]
                values.append(calc(a,f,mask,b)[:3,0])
        r,risk,severe = np.mean(values,0)
        rows.append(dict(gate=g,r1=r,risk=risk,severe=severe))
    pick = min(rows[1:],key=lambda v:(-v["r1"],v["risk"]))["gate"]
    write_table(OUT/"validation.csv",rows)
    (OUT/"frozen.json").write_text(json.dumps(dict(primary=PRIMARY,validation_pick=pick,
                                                trained=trained,cuts=cuts),indent=2))
    print("validation pick",pick,flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    trained = train()
    head = torch.load(sp.OUT/"model.pt",weights_only=True,map_location="cpu")[0]["gem"]["10"]
    for split,ds,pairs,_ in prev.groups():
        records = {}
        for e,z,f in prev.features(split,pairs,head):
            z.update(scores(f,trained))
            ref = dict(np.load(cg.OUT/f"{split}_{e}.npz"))
            for k in ("ids","first","full"):
                np.testing.assert_array_equal(z[k],ref[k])
            for k,old in (("confidence","012_confidence"),(PRIMARY,"012_pairwise")):
                np.testing.assert_allclose(z[k],ref[old],atol=1e-5)
            records[e] = z
            np.savez(OUT/f"{split}_{e}.npz",**z)
        if split=="validation":
            lock(records,trained)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
