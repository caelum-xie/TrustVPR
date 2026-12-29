"""EXP-39: sequential local search with an optional replacement veto."""
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import pandas as pd
from .exp38 import SCENES, B, KEY, load, OUT as PREV
from .exp37_report import select

OUT = Path("results/exp39")
POLICIES = ("stop5_guard","dynamic","dynamic_guard","dynamic_strict","sequential","sequential_guard","sequential_vote","balanced","balanced_soft","balanced_guard","balanced5","balanced5_guard")


def search(c, supports, policy):
    """Consume a lazy iterator. Only the global scores are known ahead of time."""
    fixed = policy in ("stop5","stop5_guard","stop3","K10")
    f = np.zeros(10,int)
    matches = np.zeros(10,int)
    for k in range(1,11):
        item = next(supports)
        if isinstance(item,tuple):
            f[k-1],matches[k-1] = item
        else:
            f[k-1] = item
        if k<10:
            if fixed and k not in {"stop5":(5,), "stop5_guard":(5,), "stop3":(3,5), "K10":()}[policy]:
                continue
            if policy.startswith("balanced5") and k<5:continue
            if k<(3 if policy.startswith(("sequential","balanced")) else 2):continue
        j = select(f[:k],c[:k],True)
        scores = np.log1p(f[:k].astype(float))+10*c[:k]
        lead = scores[j]-np.delete(scores,j).max()
        if k==10:
            reason = "limit"
            break
        if f[j]>=16 and lead>=np.log(1.5):
            reason = "clear"
            break
        if (policy.startswith("dynamic") and k>=3) or (policy.startswith("balanced") and k>=5):
            # Optimistic support estimate for the next candidate, not a formal bound.
            estimate = min(512,max(16,1.5*f[:k].max()))
            if policy.startswith("balanced"):
                estimate = min(512,max(32,3*f[:k].max()))
            if scores[j]>=np.log1p(estimate)+10*c[k]:
                reason = "low_potential"
                break
    proposed = j
    if j and policy.endswith(("_guard","_strict")):
        minimum,ratio = (16,1.25) if policy.endswith("_strict") else (12,1.10)
        if f[j]<minimum or scores[j]-scores[0]<np.log(ratio):
            j = 0
    if j and policy.endswith("_vote") and matches[j]<=matches[0]:
        j = 0
    if j and policy.endswith("_soft") and scores[j]-scores[0]<np.log(1.05):
        j = 0
    return k,j,proposed,reason


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = load()
    pairs = pd.read_csv("results/exp37/pairs.csv")
    for s,a in data.items():
        g = pairs[(pairs.scene==s)&(pairs["size"]==640)&(pairs.cap==512)].sort_values(["i","rank"])
        np.testing.assert_array_equal(g.F.to_numpy().reshape(-1,10),a["f"])
        a["matches"] = g.matches.to_numpy().reshape(-1,10)
    old = pd.read_csv(PREV/"queries.csv")
    old = old[old.gate.isin(["SALAD","all","margin"]) & (old.policy!="K5")].copy()
    old["proposal"] = old.chosen_rank
    old["reason"] = np.where(~old.call,"skip",np.where(old.pairs==10,"limit","clear"))
    old["veto"] = old["saved_harm"] = old["lost_fix"] = False
    logs = [old]
    for s,a in data.items():
        z = old[(old.scene==s)&(old.policy=="stop5")].copy()
        for policy in POLICIES:
            new = z.copy()
            new["policy"] = policy
            rows = []
            for v in z.itertuples():
                i = v.i
                k = j = proposal = 0
                decision = 0.
                reason = "skip"
                if v.call:
                    t = perf_counter_ns()
                    k,j,proposal,reason = search(a["c"][i],zip(a["f"][i],a["matches"][i]),policy)
                    decision = (perf_counter_ns()-t)/1e6
                if policy=="stop5_guard":
                    assert (k,proposal+1)==(v.pairs,v.chosen_rank)
                risk = a["risk"][i,j]
                proposed = a["risk"][i,proposal]
                net = int(v.base_risk>0)-int(risk>0)
                match = a["match"][i,:k].sum()
                verify = a["verify"][i,:k].sum()
                local = v.extract_ms+match+verify+decision
                rows.append(dict(pairs=k,chosen_rank=j+1,chosen_file=a["file"][i,j],risk=risk,
                    proposal=proposal+1,reason=reason,veto=j!=proposal,
                    saved_harm=(j!=proposal and proposed>0 and v.base_risk==0),
                    lost_fix=(j!=proposal and proposed==0 and v.base_risk>0),
                    net=net,hit=risk==0,corrected=net==1,harmed=net==-1,match_ms=match,
                    verify_ms=verify,decision_ms=decision,local_ms=local,total_ms=v.global_ms+v.gate_ms+local))
            vals = pd.DataFrame(rows,index=z.index)
            new[vals.columns] = vals
            logs.append(new)
    q = pd.concat(logs,ignore_index=True)
    assert len(q)==675*(1+10*(3+len(POLICIES))) and not q.duplicated(["scene","i"]+KEY).any()
    assert (q.groupby(["scene","budget","i"]).call.nunique()==1).all()
    assert (q.chosen_rank<=q.pairs.clip(lower=1)).all()
    assert (q.pairs.gt(0)==q.call).all()
    assert np.allclose(q.total_ms,q.global_ms+q.gate_ms+q.local_ms)
    q.to_csv(OUT/"queries.csv",index=False)
    q[q.veto].to_csv(OUT/"vetoes.csv",index=False)
    print(len(q))


if __name__=="__main__":
    run()




