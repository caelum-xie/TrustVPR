"""Offline matched-compute sensitivity analysis. No labels used for ranking."""
import numpy as np
from threadpoolctl import threadpool_limits
from .distill import B, MODES, OUT, read, retrieve, groups, torch, write_table
from .distill_report import DOMAINS, ALL, N, sample
from .risk import loss


def matched(score,b):
    n = len(score)
    early = n-n*b//100
    route = np.full(n,2)
    first = np.argsort(-score[:,0],kind="stable")[:early//2]
    route[first] = 0
    survivors = np.flatnonzero(route==2)
    order = np.argsort(-score[survivors,1],kind="stable")
    route[survivors[order[:early-len(first)]]] = 1
    return route


@torch.inference_mode()
def main():
    heads,gates = torch.load(OUT/"frozen.pt",map_location="cpu",weights_only=True)
    rng = np.random.default_rng(1114)
    weights = {n:rng.multinomial(n,np.full(n,1/n),N)/n for n in (10,17)}
    results,rows,diagnostics = {},[],[]
    for split,ds,pairs,part in groups():
        for e,pair in pairs.items():
            a,q = [read(split,k) for k in pair]
            ids = q["ids"].numpy()
            for mode in MODES:
                p,s = retrieve(a,q,mode,heads,gates)
                for j,k in enumerate(("8","10")):
                    prob = 1/(1+np.exp(-s[:,j].astype(float)))
                    diagnostics.append(dict(split=split,scene=e,method=mode,layer=k,
                                            predicted_correct_pct=100*prob.mean(),
                                            actual_correct_pct=100*(abs(p[:,j]-ids)<=2).mean()))
                if split=="validation":
                    continue
                for b in B:
                    route = matched(s,b)
                    assert np.count_nonzero(route==2)==len(ids)*b//100
                    err = abs(p[np.arange(len(ids)),route]-ids)
                    data = dict(r1=100*(err<=2),risk=loss(err),severe=100*(err>20))
                    results[e,mode,b] = {k:sample(v,weights[len(v)//20]) for k,v in data.items()}
    for domain,scenes in {**DOMAINS,"all":ALL,**{e:(e,) for e in ALL}}.items():
        for b in B:
            row = dict(scene=domain,budget=b,exit8=(100-b)/2,exit10=(100-b)/2)
            for k in ("r1","risk","severe"):
                x,y = [np.mean([results[e,m,b][k] for e in scenes],axis=0) for m in MODES]
                for label,d in (("cls",x),("kd",y),("kd_minus_cls",y-x)):
                    col = label+"_"+k
                    row[col] = d[0]
                    row[col+"_lo"],row[col+"_hi"] = np.percentile(d[1:],[2.5,97.5])
            rows.append(row)
    write_table(OUT/"matched_offline.csv",rows)
    write_table(OUT/"gate_calibration.csv",diagnostics)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
