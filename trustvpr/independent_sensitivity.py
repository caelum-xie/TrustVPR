"""Separate realized-stream uncertainty from replay-order effects."""
import json
import numpy as np
from .independent_report import OUT,GATES,SCENES,B,blocks,rr,paired_masks,N,write_table,metrics,METRICS


def main():
    lock = json.loads((OUT/"locked.json").read_text())
    rows,shifts = [],[]
    for scene in SCENES[1:]:
        z = dict(np.load(OUT/(scene+".npz")))
        n = len(z["ids"])
        ix = (np.arange(n)[:,None]+np.arange(n))%n
        raw = {}
        for g in GATES:
            rank = rr.order(z,lock["cuts"],g)[ix]
            for b in B:
                mask = paired_masks(rank,b)[1]
                err = np.where(mask,z["full"][ix],z["first"][ix])
                raw[g,b] = err
        for g in GATES[1:]:
            for b in (*B,"mean"):
                budgets = B if b=="mean" else (b,)
                delta = np.mean([100*((raw[g,k]<=25).mean(1)-(raw["confidence",k]<=25).mean(1)) for k in budgets],0)
                shifts.append(dict(scene=scene,gate=g,budget=b,observed=delta[0],min_pp=delta.min(),
                                   median_pp=np.median(delta),max_pp=delta.max(),positive_pct=100*(delta>1e-10).mean()))
                def values(m):
                    v = np.stack([raw[m,k][0] for k in budgets])
                    return np.stack([100*(v<=25).mean(0),(v>25).mean(0)+2*(v>50).mean(0)+7*(v>200).mean(0),
                                     100*(v>200).mean(0)])
                diff = values(g)-values("confidence")
                for length in lock["blocks"]:
                    ids = blocks(n,length,np.random.default_rng(1600+length))
                    v = diff[:,ids].mean(2)
                    assert abs(delta[0]-v[0,0])<1e-8
                    row = dict(scene=scene,gate=g,budget=b,block=length)
                    for k,key in enumerate(("r1","risk","severe")):
                        row[key] = v[k,0]
                        row[key+"_lo"],row[key+"_hi"] = np.percentile(v[k,1:],[2.5,97.5])
                    rows.append(row)
    write_table(OUT/"fixed_decisions.csv",rows)
    write_table(OUT/"origins.csv",shifts)


if __name__=="__main__":
    main()
