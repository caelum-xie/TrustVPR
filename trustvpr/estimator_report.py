"""EXP-04 paired block inference. Replay online decisions and rerank within each sample."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np

from .estimators import OUT, GRIDS, TARGETS, r, rank, write_table
from . import oracle_gap as og

B = np.array(og.BUDGETS)


def evaluate(rows,key,idx,prior,previous):
    def col(k):
        return np.array([int(row[k]) for row in rows])
    ids = col("query_frame")
    assert len(ids)==idx.shape[1] and np.all(np.diff(ids)>0)
    first = r.loss(col("first_frame")-ids)
    full = r.loss(col("full_frame")-ids)
    scores = np.array([float(row[key]) for row in rows])
    assert np.isfinite(scores).all()
    priority = scores[idx]
    mask = og.online(-priority,prior)
    for j,b in enumerate(B):
        np.testing.assert_array_equal(mask[0,j],r.allocate(scores,b,prior))
        if key=="logistic":
            np.testing.assert_array_equal(mask[0,j],previous[b])
    cost = np.where(mask,full[idx][:,None,:],first[idx][:,None,:])
    online = [(cost==0).sum(2),cost.sum(2),(cost==10).sum(2)]
    del cost,mask
    base = (first[idx]==0).astype(int)
    delta = (full[idx]==0).astype(int)-base
    metrics = rank.measure(priority,delta,base)
    risk = (first-full)[idx]
    # Linear relevance shifted to [0,20] for risk, [0,2] for binary gain.
    def dcg(x):
        n = x.shape[1]
        return ((x+10)/np.log2(np.arange(n)+2)).cumsum(axis=1)[:,n*B//100-1]
    ordered = np.take_along_axis(risk,np.argsort(-priority,axis=1,kind="stable"),axis=1)
    return metrics,online,rank.correlation(priority,risk),dcg(ordered),dcg(np.sort(risk)[:,::-1])


def pool(parts):
    values,counts = rank.pool([p[0] for p in parts])
    values.pop("r1")
    values["risk_rho"] = np.broadcast_to(np.mean([p[2] for p in parts],axis=0)[:,None],values["ndcg"].shape)
    values["risk_ndcg"] = rank.ratio(sum(p[3] for p in parts),sum(p[4] for p in parts))
    for j,m in enumerate(r.METRICS):
        values[m] = sum(p[1][j] for p in parts)*[100,1,100][j]/counts["queries"]
    return values


def append(rows,common,metrics,baseline=None):
    for j,b in enumerate([*B,"mean"]):
        row = dict(common,budget_pct=b)
        for name,arr in metrics.items():
            x = arr if baseline is None else arr-baseline[name]
            rank.interval(row,name,x.mean(axis=1) if b=="mean" else x[:,j])
        rows.append(row)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for audits")
    saved = json.loads((OUT/"selected.json").read_bytes())
    priors = {(p["architecture"],p["target"],p["model"]):{int(k):v for k,v in p["prior"].items()} for p in saved}
    raw,prev = defaultdict(list),defaultdict(lambda:defaultdict(list))
    for row in og.read(OUT/"scores.csv"):
        raw[row["experiment"],row["architecture"],row["target"]].append(row)
    # Reuse the EXP-03 logistic baselines bit-for-bit, including their original priors.
    risk_models = json.loads((r.OUT/"models.json").read_bytes())
    for a,folder in zip(og.ARCH,("gain_routing","shared_backbone")):
        gain = json.loads(Path("results",folder,"models.json").read_bytes())["gain"]
        for t,m in (("gain",gain),("risk",risk_models[a])):
            chosen = next(p for p in saved if (p["architecture"],p["target"],p["model"])==(a,t,"logistic"))
            assert chosen["param"]==m["C"]
            priors[a,t,"logistic"] = {int(k):v for k,v in m["prior"].items()}
    frozen = []
    for row in og.read(r.OUT/"per_query.csv"):
        if row["gate"]!="margin" and row["budget_pct"]=="10":
            stream = raw[row["experiment"],row["architecture"],row["gate"]]
            item = stream[len(prev[row["experiment"],row["architecture"],row["gate"]][10])]
            assert all(item[k]==row[k] for k in ("query_frame","first_frame","full_frame"))
            item["logistic"] = row["priority"]
            frozen.append(item)
        prev[row["experiment"],row["architecture"],row["gate"]][int(row["budget_pct"])].append(int(row["called"]))
    assert len(frozen)==5120
    write_table(OUT/"evaluated_scores.csv",frozen)
    rng = np.random.default_rng(og.SEED)
    samples = {}
    for scenes in og.SCOPES.values():
        idx = og.samples(og.SIZES[scenes[0]],rng)
        samples.update(dict.fromkeys(scenes,idx))
    rows,contrasts = [],[]
    for a in og.ARCH:
        for t in TARGETS:
            reference = {}
            for key in GRIDS:
                data = {e:evaluate(raw[e,a,t],key,samples[e],priors[a,t,key],prev[e,a,t]) for e in og.SIZES}
                for group,names in og.GROUPS.items():
                    metrics = pool([data[e] for e in names])
                    common = dict(experiment=group,architecture=a,target=t,model=key)
                    append(rows,common,metrics)
                    if key=="logistic":
                        reference[group] = metrics
                    else:
                        append(contrasts,common,metrics,reference[group])
                print(a,t,key,flush=True)
    for name,table in [("summary",rows),("minus_logistic",contrasts)]:
        write_table(OUT/(name+".csv"),[row for row in table if row["budget_pct"]!="mean"])
        write_table(OUT/(name+"_mean.csv"),[row for row in table if row["budget_pct"]=="mean"])


if __name__=="__main__":
    main()
