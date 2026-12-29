"""Trace validation choices through online quotas and the frozen EXP-04 missed set."""
import json
from collections import defaultdict
import numpy as np
from .feature_ablation import OUT, CONFIGS, og, est, r


def main():
    records = json.loads((OUT/"calibration.json").read_bytes())
    priors = {(v["architecture"],v["target"],v["model"],v["config"]):
              {int(k):p for k,p in v["prior"].items()} for v in records}
    choice = {(v["architecture"],v["target"],v["model"]):v["config"]
              for v in og.read(OUT/"validation_choice.csv")}
    raw = defaultdict(list)
    for row in og.read(OUT/"scores.csv"):
        raw[row["experiment"],row["architecture"],row["target"],row["model"]].append(row)
    missed = defaultdict(set)
    for v in og.read(OUT/"missed_frames.csv"):
        missed[v["experiment"],v["architecture"],v["target"],v["model"],int(v["budget_pct"])].add(int(v["query_frame"]))
    stream = {}
    for (e,a,t,m),rr in raw.items():
        q,x,y = [np.array([int(p[k]) for p in rr]) for k in ("query_frame","first_frame","full_frame")]
        assert len(q)==og.SIZES[e] and (np.diff(q)>0).all()
        first,full = r.loss(x-q),r.loss(y-q)
        gain = (full==0).astype(int)-(first==0).astype(int)
        value = gain if t=="gain" else first-full
        for c in CONFIGS:
            priority = np.array([float(v[c]) for v in rr])
            masks = og.online(-priority[None,:],priors[a,t,m,c])[0]
            for b,mask in zip(og.BUDGETS,masks):
                common = np.isin(q,list(missed[e,a,t,m,b]))
                assert np.all(value[common]>0)
                if c=="F0":
                    stream[e,a,t,m,b,"base"] = mask
                base = stream[e,a,t,m,b,"base"]
                loss = np.where(mask,full,first)
                fields = dict(hits=loss==0,risk=loss,severe=loss==10,common=common,
                              selected_common=mask&common,gained_common=mask&~base&common,
                              dropped_common=base&~mask&common,extra_positive=mask&~base&(value>0),
                              displaced_positive=base&~mask&(value>0))
                stream[e,a,t,m,b,c] = np.array([v.sum() for v in fields.values()])
    rows = []
    for name,scenes in og.GROUPS.items():
        for (a,t,m),chosen in choice.items():
            for c in CONFIGS:
                for b in og.BUDGETS:
                    totals = sum(stream[e,a,t,m,b,c] for e in scenes)
                    n = sum(og.SIZES[e] for e in scenes)
                    rows.append(dict(experiment=name,architecture=a,target=t,model=m,config=c,
                        validation_choice=int(c==chosen),budget_pct=b,queries=n,**dict(zip(fields,totals))))
    est.write_table(OUT/"online_counts.csv",rows)


if __name__=="__main__":
    main()
