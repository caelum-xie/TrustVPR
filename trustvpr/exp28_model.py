"""Fixed EXP-26 cost-sensitive training. Feature standardization on sources only."""
import json
import hashlib
import joblib
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from . import exp26 as p
from .exp28_fit import fit as optimized
from .exp26_model import e,m,priority,linear,features,WINDOWS
from .exp28_features import OUT,VARIANTS,select,NAMES

TAGS = (*VARIANTS,"refit_F0","tree_F0","tree_DCXL")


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
    return features(x[i],x[j],b),np.sign(g[i]-g[j]),(r[i]-r[j])/10,dom[i],w,g[j]==1,severe,i,j,b





def pair_xy(base,extra,i,j,b,tag):
    use = select(tag.removeprefix("tree_").removeprefix("refit_"))
    if not use.any():
        return base
    # Preserve the baseline columns, add the same four transforms per new input.
    aug = extra[:,use]
    return np.column_stack((base,features(aug[i],aug[j],b)[:,:-1]))


def tree(x,y,weights):
    fit = HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,min_samples_leaf=60,
        learning_rate=.08,l2_regularization=2.,early_stopping=False,random_state=2801)
    fit.fit(x,y,sample_weight=weights)
    np.testing.assert_array_equal(fit.classes_,[-1,0,1])
    return fit


def setup(spec,ref,bank):
    base,y,r,domain,w,harm,severe,i,j,b = pairs(spec,bank)
    weights = m.mass(np.char.add(domain.astype(str),w.astype(str)))
    mass = weights*(1+2.*harm+3.*severe+np.maximum(-r,0))
    weights = mass*len(y)/mass.sum()
    assert np.bincount(y+1).tolist()==ref["counts"]
    return base,y,weights,i,j,b


def fit(target,bank,aug,refs,specs):
    spec,ref = specs["10_"+target],refs[target]
    assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
    x = np.vstack([aug[key] for key in spec["sources"]])
    center,scale = x.mean(0),x.std(0).clip(1e-6)
    extra = (x-center)/scale
    base,y,weights,i,j,b = setup(spec,ref,bank)
    info = dict(sources=spec["sources"],center=center.tolist(),scale=scale.tolist(),
                count=len(y),cost=ref["cost"],risk=ref["risk"],models={"F0":ref["cost"]})
    for tag in TAGS[1:]:
        data = pair_xy(base,extra,i,j,b,tag)
        print(target,tag,data.shape,flush=True)
        if tag.startswith("tree"):
            dest = OUT/f"{target}_{tag}.joblib"
            joblib.dump(tree(data,y,weights),dest,compress=3)
            info["models"][tag] = hashlib.sha256(dest.read_bytes()).hexdigest()
        else:
            info["models"][tag] = optimized(data,y,weights,ref["cost"])
        del data
    return info


def main(overlap=False):
    refs,specs = p.models()
    bank = e.data()[322,10]
    from .exp28_features import build
    from time import sleep,monotonic
    def wait_for(key):
        if overlap:
            start = monotonic()
            while not (OUT.parent.parent/"data/features/exp28"/(key+".npz")).exists():
                if monotonic()-start>3600:
                    raise TimeoutError(key)
                sleep(5)
            sleep(1)
    # NL and the two independently held-out sets have identical training supervision.
    assert specs["10_NL"]["sources"]==specs["10_KITTI"]["sources"]
    assert refs["NL"]==refs["KITTI"]
    cfg = dict(variants=TAGS,names=NAMES,depth=10,targets=["Oxford","NL","GP","Corridor"],

               protocol="Primary DCXL minus F0, other comparisons exploratory. Pooled budgets per scene-window, scenes equally weighted. Frozen shortlist, risk veto, quota and windows.",
               models={})
    for target in cfg["targets"]:
        wait_for("Corridorq" if target=="Oxford" else "Oxford_Dayq")
        aug = build(specs["10_"+target]["sources"])
        dest = OUT/f"fit_{target}.json"
        cfg["models"][target] = fit(target,bank,aug,refs,specs)
        dest.write_text(json.dumps(cfg["models"][target]))
    wait_for("Tokyo")
    build()
    cfg["features_sha"]=hashlib.sha256((OUT/"features.npz").read_bytes()).hexdigest()
    (OUT/"frozen.json").write_text(json.dumps(cfg,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        import sys
        main("--overlap" in sys.argv)
