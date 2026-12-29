"""EXP-05 paired intervals conditional on features computed in natural route order."""
from collections import defaultdict
import json
import numpy as np
from . import estimator_report as report
from .feature_ablation import OUT, CONFIGS, MODELS, og, est


def main():
    params = json.loads((OUT/"calibration.json").read_bytes())
    prior = {(p["architecture"],p["target"],p["model"],p["config"]):
             {int(k):v for k,v in p["prior"].items()} for p in params}
    raw = defaultdict(list)
    for row in og.read(OUT/"scores.csv"):
        raw[row["experiment"],row["architecture"],row["target"],row["model"]].append(row)
    old = {(v["experiment"],v["architecture"],v["target"],v["model"],v["budget_pct"]):v
           for v in og.read(est.OUT/"summary.csv")}
    rng = np.random.default_rng(og.SEED)
    samples = {}
    for scenes in og.SCOPES.values():
        samples.update(dict.fromkeys(scenes,og.samples(og.SIZES[scenes[0]],rng)))
    rows,delta = [],[]
    for a in og.ARCH:
        for t in est.TARGETS:
            for m in MODELS:
                base = {}
                for c in CONFIGS:
                    data = {e:report.evaluate(raw[e,a,t,m],c,samples[e],prior[a,t,m,c],None)
                            for e in og.SIZES}
                    for group,names in og.GROUPS.items():
                        metrics = report.pool([data[e] for e in names])
                        common = dict(experiment=group,architecture=a,target=t,model=m,config=c)
                        report.append(rows,common,metrics)
                        if c=="F0":
                            base[group] = metrics
                            for item in rows[-10:-1]:
                                ref = old[group,a,t,m,str(item["budget_pct"])]
                                for k in metrics:
                                    for suffix in ("","_lo95","_hi95"):
                                        field = k+suffix
                                        assert str(item[field])==ref[field], (common,field,item[field],ref[field])
                        else:
                            report.append(delta,common,metrics,base[group])
                print(a,t,m,len(rows),flush=True)
    for name,table in [("summary",rows),("minus_F0",delta)]:
        for suffix,mean in [("",False),("_mean",True)]:
            est.write_table(OUT/(name+suffix+".csv"),[v for v in table if (v["budget_pct"]=="mean")==mean])


if __name__=="__main__":
    main()
