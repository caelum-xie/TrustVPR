"""Paired cluster intervals for frozen EXP-06 replay paths."""
from threadpoolctl import threadpool_limits
import numpy as np
from .temporal import OUT, PREV, schedules, configs, MODELS, est, og, r, B


def weights(n):
    rng = np.random.default_rng(og.SEED)
    parts = n//og.BLOCK
    w = rng.multinomial(parts,np.full(parts,1/parts),og.REPS)
    return np.vstack([np.ones(parts),w])


def cluster(pack,condition,t,m,c):
    idx = pack[condition]
    n = len(pack["ids"])
    mask = np.unpackbits(pack["_".join((t,m,c,condition))],axis=2,count=idx.shape[1]).astype(bool)
    first = r.loss(pack["first"]-pack["ids"])[idx]
    full = r.loss(pack["full"]-pack["ids"])[idx]
    loss = np.where(mask,full[:,None,:],first[:,None,:])
    # Count visits and outcomes by original 20-frame spatial block, including revisits.
    membership = np.eye(n//og.BLOCK)[idx.ravel()//og.BLOCK]
    vals = np.stack([100*(loss==0),loss,100*(loss==10)],axis=-1)
    totals = membership.T @ vals.transpose(0,2,1,3).reshape(idx.size,-1)
    return membership.sum(0), totals, vals.mean(2)


def aggregate(parts,w):
    denom = w @ sum(p[0] for p in parts)
    assert np.all(denom>0)
    values = ((w @ sum(p[1] for p in parts))/denom[:,None]).reshape(len(w),len(B),3)
    return np.concatenate([values,values.mean(1,keepdims=True)],axis=1)


def append(table,common,v):
    lo,hi = np.percentile(v[1:],(2.5,97.5),axis=0)
    for j,b in enumerate((*B,"mean")):
        row = dict(common,budget_pct=b)
        for k,name in enumerate(r.METRICS):
            row[name],row[name+"_lo95"],row[name+"_hi95"] = v[0,j,k],lo[j,k],hi[j,k]
        table.append(row)


def main():
    choice = {(v["architecture"],v["target"],v["model"]):v["config"]
              for v in og.read(PREV/"validation_choice.csv")}
    rows,diffs,degradation,variation = [],[],[],[]
    old = {(v["experiment"],v["architecture"],v["target"],v["model"],v["config"],int(v["budget_pct"])):v
           for v in og.read(PREV/"summary.csv")}
    for a in og.ARCH:
        packs = {e:dict(np.load(OUT/(e+"_"+a+".npz"))) for e in og.SIZES}
        for t in est.TARGETS:
            for m in MODELS:
                best = choice[a,t,m]
                ref = {}
                for cond in schedules(200):
                    cfgs = configs(best)
                    data = {(e,c):cluster(packs[e],cond,t,m,c) for e in packs for c in cfgs}
                    for name,scenes in og.GROUPS.items():
                        n = og.SIZES[scenes[0]]
                        repeats,length = packs[scenes[0]][cond].shape
                        meta = dict(experiment=name,architecture=a,target=t,model=m,condition=cond,
                                    repetitions=repeats,queries_per_run=length*len(scenes),validation_choice=best)
                        w = weights(n)
                        values = {c:aggregate([data[e,c] for e in scenes],w) for c in cfgs}
                        for c,v in values.items():
                            append(rows,dict(meta,config=c),v)
                            if cond=="natural":
                                for j,b in enumerate(B):
                                    prev = old[name,a,t,m,c,b]
                                    np.testing.assert_allclose(v[0,j],[float(prev[k]) for k in r.METRICS],atol=1e-10)
                        for c,other in dict.fromkeys([(c,"F0") for c in cfgs[1:]]+
                                                       [("ABC","AB"),(best,best.replace("C",""))]):
                            if c==other:
                                continue
                            contrast = values[c]-values[other]
                            key = name,c,other
                            if cond=="natural":
                                ref[key] = contrast
                            common = dict(meta,config=c,baseline=other)
                            append(diffs,common,contrast)
                            append(degradation,common,contrast-ref[key])
                            if repeats>1 and name in og.SCOPES:
                                per = np.mean([data[e,c][2]-data[e,other][2] for e in scenes],axis=(0,2))
                                for i,results in enumerate(per):
                                    variation.append(dict(common,run=i,**dict(zip(r.METRICS,results))))
                print(a,t,m,flush=True)
    for file,table in [("summary",rows),("contrasts",diffs),("interaction",degradation)]:
        for suffix,mean in [("",False),("_mean",True)]:
            est.write_table(OUT/(file+suffix+".csv"),[v for v in table if (v["budget_pct"]=="mean")==mean])
    est.write_table(OUT/"per_run.csv",variation)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
