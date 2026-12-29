"""EXP-16. Frozen gates, GPS-based hits, paired stream bootstrap."""
import json
import csv
import numpy as np
from .oxford_eval import OUT,GATES,SCENES,LIMITS,rr,digest
from .robust_replay import blocks,paired_masks,decisions,B,N
from .benchmark import write_table

METRICS = ("r1","risk","severe","full_pct","exit_pct","bias_pp","abs_bias_pp","fixed_pct","spoiled_pct","error_m")
POLICIES = ("online","matched")
METHODS = (*GATES,"salad","gem10")


def metrics(a,f,mask,b):
    x = np.where(mask,f,a)
    hit,medium,high = LIMITS
    good = x<=hit
    rate = 100*mask.mean(1)
    risk = (x>hit).mean(1)+2*(x>medium).mean(1)+7*(x>high).mean(1)
    return np.stack([100*good.mean(1),risk,100*(x>high).mean(1),rate,100-rate,rate-b,abs(rate-b),
                     100*(good&(a>hit)).mean(1),100*(~good&(a<=hit)).mean(1),x.mean(1)])


def replay(name,z,lock,k):
    n = len(z["ids"])
    ix = blocks(n,k,np.random.default_rng(1600+k))
    a,f = z["first"][ix],z["full"][ix]
    stats = np.empty((5,2,9,len(METRICS),N+1))
    radius = np.empty((3,2,9,4,N+1))
    queries = []
    for i,g in enumerate(GATES):
        rank = rr.order(z,lock["cuts"],g)[ix]
        for j,b in enumerate(B):
            for h,mask in enumerate(paired_masks(rank,b)):
                np.testing.assert_array_equal(mask[0],decisions(rank[:1],b,bool(h))[0])
                stats[i,h,j] = metrics(a,f,mask,b)
                selected = np.where(mask,f,a)
                for w,r in enumerate((15,20,25,30)):
                    radius[i,h,j,w] = (selected<=r).mean(1)*100
                if k==20:
                    for t,stamp in enumerate(z["ids"]):
                        queries.append(dict(scene=name,timestamp=stamp,gate=g,policy=POLICIES[h],budget=b,
                                            priority=z[g][t],full_call=int(mask[0,t]),error_m=selected[0,t],
                                            hit=int(selected[0,t]<=25)))
    stats[3] = metrics(a,f,np.ones_like(a,bool),100)
    stats[4] = metrics(a,f,np.zeros_like(a,bool),0)
    return stats,radius,queries


def summarize(name,k,x,radius,rows,diffs,sens,family):
    data = np.concatenate((x,x.mean(2,keepdims=True)),axis=2)
    for h,p in enumerate(POLICIES):
        for i,g in enumerate(METHODS):
            if i>=3 and (h or k!=20):
                continue
            for j,b in enumerate((*B,"mean")):
                if i>=3 and j:
                    continue
                meta = dict(scene=name,gate=g,policy=p if i<3 else "base",
                            budget=b if i<3 else (100 if i==3 else 0))
                def emit(dest,ref,v):
                    ci = np.percentile(v[:,1:],[2.5,97.5],axis=1)
                    item = dict(**meta,reference=ref)
                    for t,key in enumerate(METRICS):
                        item[key],item[key+"_lo"],item[key+"_hi"] = v[t,0],ci[0,t],ci[1,t]
                    dest.append(item)
                if k==20:
                    emit(rows,"absolute",data[i,h,j])
                    if i<3:
                        emit(diffs,"salad",data[i,h,j]-data[3,h,j])
                        if i:
                            emit(diffs,"confidence",data[i,h,j]-data[0,h,j])
                if i in (1,2) and b=="mean":
                    for t,r in enumerate((15,20,25,30)):
                        d = (radius[i,h,:,t]-radius[0,h,:,t]).mean(0)
                        lo,hi = np.percentile(d[1:],[2.5,97.5])
                        sens.append(dict(**meta,block=k,radius_m=r,delta_pp=d[0],lo=lo,hi=hi))
                    if k==20 and p=="matched":
                        family.append((name,g,data[i,h,j,0]-data[0,h,j,0]))


def main():
    lock = json.loads((OUT/"locked.json").read_text())
    assert lock["manifest_sha256"]==digest(OUT/"manifest.csv")
    rows,diffs,sens,family,queries = [],[],[],[],[]
    for name in SCENES[1:]:
        z = dict(np.load(OUT/f"{name}.npz"))
        for k in lock["blocks"]:
            x,r,q = replay(name,z,lock,k)
            summarize(name,k,x,r,rows,diffs,sens,family)
            queries.extend(q)
    # Bonferroni intervals preserve dependence between traversals on the same road.
    joint = []
    for name,g,v in family:
        lo,hi = np.percentile(v[1:],[2.5/len(family),100-2.5/len(family)])
        joint.append(dict(scene=name,gate=g,delta_pp=v[0],sim_lo=lo,sim_hi=hi))
    for file,records in (("summary",rows),("paired",diffs),("sensitivity",sens),
                         ("family",joint),("queries",queries)):
        write_table(OUT/(file+".csv"),records)
    print("verified",len(queries),"query decisions",flush=True)


if __name__=="__main__":
    main()
