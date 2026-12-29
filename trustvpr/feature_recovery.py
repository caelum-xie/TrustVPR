"""EXP-05: fixed-quota overlap with the six EXP-04 offline rankings."""
import json
from collections import defaultdict
import numpy as np
from .feature_ablation import OUT, MODELS, CONFIGS, est, og, r


def ranks(values):
    return 1 + np.argsort(np.argsort(-np.array(values),kind="stable"))


def selections():
    params = json.loads((OUT/"calibration.json").read_bytes())
    out = []
    for a in og.ARCH:
        for t in est.TARGETS:
            for m in MODELS:
                options = [p for p in params if (p["architecture"],p["target"],p["model"])==(a,t,m)]
                assert [p["config"] for p in options]==list(CONFIGS)
                best = max(options,key=lambda p:p["validation_total"])
                out.append(dict(architecture=a,target=t,model=m,config=best["config"],
                                validation_total=best["validation_total"],F0_total=options[0]["validation_total"]))
    est.write_table(OUT/"validation_choice.csv",out)
    return out


def main():
    selections()
    scores,ref = defaultdict(list),defaultdict(list)
    for row in og.read(OUT/"scores.csv"):
        scores[row["experiment"],row["architecture"],row["target"],row["model"]].append(row)
    for row in og.read(est.OUT/"evaluated_scores.csv"):
        ref[row["experiment"],row["architecture"],row["target"]].append(row)
    old = {(v["experiment"],v["architecture"],v["target"],int(v["budget_pct"])):int(v["all_missed"])
           for v in og.read(est.OUT/"overlap.csv")}
    groups = defaultdict(list)
    frames = []
    for (e,a,t),rr in ref.items():
        q,x,y = [np.array([int(p[k]) for p in rr]) for k in ("query_frame","first_frame","full_frame")]
        first,full = r.loss(x-q),r.loss(y-q)
        utility = (full==0).astype(int)-(first==0).astype(int) if t=="gain" else first-full
        positive = utility>0
        six = np.min([ranks([float(v[m]) for v in rr]) for m in est.GRIDS],axis=0)
        for m in MODELS:
            rows = scores[e,a,t,m]
            assert [int(v["query_frame"]) for v in rows]==q.tolist()
            rank = {c:ranks([float(v[c]) for v in rows]) for c in CONFIGS}
            for b in og.BUDGETS:
                k = len(rr)*b//100
                missed = (six>k)&positive
                assert missed.sum()==old[e,a,t,b]
                baseline = rank["F0"]<=k
                for i in np.flatnonzero(missed):
                    frames.append(dict(experiment=e,architecture=a,target=t,model=m,budget_pct=b,
                                       query_frame=q[i],first_error=abs(x[i]-q[i]),full_error=abs(y[i]-q[i]),
                                       benefit=utility[i],six_best_rank=six[i],cutoff=k,
                                       **{c:rank[c][i] for c in CONFIGS}))
                for c in CONFIGS:
                    chosen = rank[c]<=k
                    added = chosen&~baseline
                    removed = baseline&~chosen
                    assert added.sum()==removed.sum()
                    fields = dict(common=missed,recovered=missed&chosen,
                                  severe_recovered=missed&chosen&(first==10)&(full<10),
                                  added_positive=added&positive,displaced_positive=removed&positive,
                                  new_harm=added&(utility<0),avoided_harm=removed&(utility<0),
                                  net_utility=(chosen.astype(int)-baseline.astype(int))*utility)
                    groups[e,a,t,m,c,b] = np.column_stack(list(fields.values())).astype(int)
    out = []
    rng = np.random.default_rng(og.SEED)
    for scopes in og.SCOPES.values():
        n = og.SIZES[scopes[0]]
        idx = og.samples(n,rng)
        weights = np.stack([np.bincount(i,minlength=n) for i in idx])[...,::og.BLOCK]
        for name,names in [(e,[e]) for e in scopes]+[(s,v) for s,v in og.SCOPES.items() if v==scopes]:
            for a in og.ARCH:
                for t in est.TARGETS:
                    for m in MODELS:
                        for c in CONFIGS:
                            for b in og.BUDGETS:
                                x = sum(groups[e,a,t,m,c,b] for e in names)
                                totals = weights @ x.reshape(-1,og.BLOCK,len(fields)).sum(1)
                                row = dict(experiment=name,architecture=a,target=t,model=m,config=c,budget_pct=b)
                                row.update(dict(zip(fields,totals[0])))
                                valid = totals[:,0]>0
                                rate = np.divide(totals[:,1],totals[:,0],out=np.full(len(totals),np.nan),where=valid)
                                est.rank.interval(row,"recovery",rate)
                                out.append(row)
    est.write_table(OUT/"recovery.csv",out)
    est.write_table(OUT/"missed_frames.csv",frames)


if __name__=="__main__":
    main()
