"""Paired cross-scene validation using frozen prefix rules and matched online routing."""
from time import perf_counter_ns
import json
import numpy as np
import pandas as pd
from .exp40_local import CACHE,OUT,DEV,NEW,SOURCE,SCENES,freeze
from .exp38 import B,schedule,sg,OUT as PRIOR
from .exp39 import search,OUT as ORIGINAL
from .exp38_report import stats,pareto,row,plt

STRICT = tuple(s for s in NEW if not s.startswith("GP"))
POLICIES = ("K10","stop3","stop5","balanced5")


def priors(candidates):
    prior = json.loads((PRIOR/"models.json").read_text())
    g = candidates[candidates.scene.isin(DEV)].sort_values(["scene","i","rank"])
    c = g.cosine.to_numpy().reshape(-1,10)
    t = sg.d.thresholds((c[:,0]-c[:,1])[:,None])
    pooled = [t[str(b)][0] for b in B]
    return {s:prior[s]["cuts"]["margin"] if s in DEV else pooled for s in SCENES}


def scene_data(s,df):
    base = df[df.scene==s].sort_values(["i","rank"])
    live = pd.read_csv(f"data/features/exp36/{s}_global.csv").sort_values("i")
    if s in DEV:
        p = pd.read_csv("results/exp37/pairs.csv")
        p = p[(p.scene==s)&(p["size"]==640)&(p.cap==512)]
    else:
        p = pd.concat([pd.read_csv(CACHE/s/f"{b}.csv") for b in sorted(set(base.i//10))])
    keys = ["scene","i","rank"]
    cols = ["matches","F","extract_ms","match_ms","F_ms"]
    assert len(base)==len(p)==10*len(live)
    g = base.merge(p[keys+cols],on=keys,how="left",validate="1:1")
    assert (g[cols]>=0).all().all() and (g.F<=g.matches).all()
    np.testing.assert_array_equal(g.i,np.repeat(live.i,10))
    np.testing.assert_array_equal(g["rank"],np.tile(np.arange(1,11),len(live)))
    np.testing.assert_array_equal(g.query_file.iloc[::10],live.query_file)
    np.testing.assert_array_equal(g.positive,g.risk==0)
    a = {k:g[k].to_numpy().reshape(-1,10) for k in cols+["cosine","risk","ref_file","ref_index"]}
    a.update(c=a["cosine"],r=a["ref_index"],query=live.query_file.to_numpy(),global_ms=live.global_ms.to_numpy())
    assert (np.diff(a["c"],axis=1)<=1e-6).all()
    return a,g


def replay(s,a,b,route,policy):
    rows = []
    for i,(call,score,price,gate_ms) in enumerate(route):
        k,j,decision,reason = 0,0,0.,"skip"
        if call:
            t = perf_counter_ns()
            k,j,_,reason = search(a["c"][i],zip(a["F"][i],a["matches"][i]),policy)
            decision = (perf_counter_ns()-t)/1e6
        base,risk = a["risk"][i,[0,j]]
        net = int(base>0)-int(risk>0)
        extract = a["extract_ms"][i,0] if call else 0
        match = a["match_ms"][i,:k].sum()
        verify = a["F_ms"][i,:k].sum()
        cost = extract+match+verify+decision
        rows.append(dict(scene=s,i=i,query_file=a["query"][i],budget=b,policy=policy,call=call,
                         score=score,price=price,pairs=k,reason=reason,chosen_rank=j+1,
                         chosen_file=a["ref_file"][i,j],base_risk=base,risk=risk,hit=risk==0,
                         corrected=net==1,harmed=net==-1,net=net,global_ms=a["global_ms"][i],
                         gate_ms=gate_ms,extract_ms=extract,match_ms=match,verify_ms=verify,
                         decision_ms=decision,local_ms=cost,total_ms=a["global_ms"][i]+gate_ms+cost))
    return pd.DataFrame(rows)


def collect(scenes):
    freeze()
    df = pd.read_csv(SOURCE/"candidates.csv")
    cuts = priors(df)
    (OUT/"cuts.json").write_text(json.dumps(cuts,indent=2))
    logs,pairs = [],[]
    for s in scenes:
        a,g = scene_data(s,df)
        pairs.append(g)
        for b in (0,*B,100):
            gate = "margin" if 0<b<100 else "base"
            route = list(schedule(a,{},dict(margin=np.array(cuts[s])),gate,b))
            assert sum(int(x[0]) for x in route)==len(route)*b//100
            for policy in POLICIES if b else ("SALAD",):
                logs.append(replay(s,a,b,route,policy))
    q = pd.concat(logs,ignore_index=True)
    assert not q.duplicated(["scene","i","budget","policy"]).any()
    assert (q.groupby(["scene","budget","i"]).call.nunique()==1).all()
    assert (q.chosen_rank<=q.pairs.clip(lower=1)).all()
    assert np.allclose(q.total_ms,q.global_ms+q.gate_ms+q.local_ms)
    old = pd.read_csv(ORIGINAL/"queries.csv")
    keys = ["scene","budget","policy","i"]
    dev = q[(q.budget>0)&q.scene.isin(DEV)].set_index(keys)
    test = old.set_index(keys).loc[dev.index]
    for col in ("call","pairs","chosen_rank","risk","corrected","harmed"):
        np.testing.assert_array_equal(dev[col],test[col])
    # Keep no-call, fixed-rule and adaptive losses separate.
    for control in ("stop5","K10"):
        ref = q[q.policy==control].set_index(["scene","budget","i"])
        idx = pd.MultiIndex.from_frame(q[["scene","budget","i"]])
        for col in ("corrected","harmed","hit","pairs","chosen_rank","risk"):
            q[f"{control}_{col}"] = ref[col].reindex(idx,fill_value=0).to_numpy().astype(int)
        q["miss_"+control] = q[control+"_corrected"].eq(1)&~q.corrected
        q["extra_"+control] = q.corrected&q[control+"_corrected"].eq(0)
        q["new_harm_"+control] = q.harmed&q[control+"_harmed"].eq(0)
        q["prevent_"+control] = q[control+"_harmed"].eq(1)&~q.harmed
    full = q[(q.policy=="K10")&(q.budget==100)].set_index(["scene","i"])
    q["uncalled_fix"] = (~q.call)&full.corrected.reindex(pd.MultiIndex.from_frame(q[["scene","i"]])).to_numpy()
    bal = q[q.policy=="balanced5"].copy()
    assert (bal.pairs<=bal.stop5_pairs).all()
    bal["cause"] = np.select([bal.K10_chosen_rank>bal.pairs,bal.K10_chosen_rank<=bal.pairs],
                            ["winner_unseen","replacement_rejected"],default="other")
    bal[bal.miss_K10|bal.miss_stop5].to_csv(OUT/"misses.csv",index=False)
    bal[bal.chosen_rank!=bal.stop5_chosen_rank].to_csv(OUT/"changes.csv",index=False)
    q.to_csv(OUT/"queries.csv",index=False)
    pd.concat(pairs).to_csv(OUT/"pairs.csv",index=False)
    return q


COUNTS = ["call","corrected","harmed","net","comparisons","uncalled_fix"]+[
    m+"_"+control for control in ("stop5","K10") for m in ("miss","extra","new_harm","prevent")]


def summarize(q,scenes):
    raw = {}
    for s in scenes:
        ix = np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        raw[s] = {}
        for key,g in q[q.scene==s].groupby(["budget","policy"]):
            np.testing.assert_array_equal(g.i,ix[0])
            x = stats(g,ix)
            for k in ("at3","at5","at10"):del x[k]
            x["comparisons"] = g.pairs.to_numpy()[ix].sum(1)
            for k in COUNTS[5:]:x[k] = g[k].to_numpy()[ix].sum(1)
            raw[s][key] = x
    groups = {s:[s] for s in scenes}
    groups["dev3"] = DEV
    if set(scenes)==set(SCENES):
        groups.update(new7=NEW,strict5=STRICT,macro10=SCENES)
    rows,contrasts = [],[]
    for scope,group in groups.items():
        data = {}
        for key in raw[group[0]]:
            samples = [raw[s][key] for s in group]
            x = {m:(np.sum if m in COUNTS else np.mean)([r[m] for r in samples],axis=0) for m in samples[0]}
            x["pairs_called"] = np.divide(x["comparisons"],x["call"],out=np.full_like(x["pairs"],np.nan),where=x["call"]>0)
            data[key] = x
        for (b,policy),x in data.items():
            meta = dict(scope=scope,budget=b,policy=policy)
            if b:
                ref = data[b,"stop5"]
                x["saved_pct"] = 100*(1-x["total_ms"]/ref["total_ms"])
                x["delta_pp"] = x["r1"]-ref["r1"]
                x["risk_delta"] = x["risk"]-ref["risk"]
                if policy=="balanced5":
                    for other in ("stop5","stop3","K10"):
                        d = {m:x[m]-data[b,other][m] for m in ("r1","risk","pairs","pairs_called","total_ms","total_p95","harmed","corrected")}
                        contrasts.append(row(dict(meta,control=other),d))
            rows.append(row(meta,x))
    d = pd.DataFrame(rows)
    for m in ("r1","risk"):
        d["front_"+m] = np.concatenate([pareto(g,m) for _,g in d.groupby("scope",sort=False)])
    d.to_csv(OUT/"summary.csv",index=False)
    d[d.front_r1|d.front_risk].to_csv(OUT/"pareto.csv",index=False)
    d["scope budget policy call_pct pairs pairs_called r1 risk corrected harmed total_ms total_p95 saved_pct delta_pp delta_pp_lo delta_pp_hi miss_stop5 miss_K10 uncalled_fix new_harm_stop5 prevent_stop5".split()].to_csv(OUT/"main.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv",index=False)
    return d


if __name__=="__main__":
    print(summarize(collect(SCENES),SCENES).shape)
