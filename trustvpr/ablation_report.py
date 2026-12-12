"""Validate live paths and replay all nine budgets without imputing missing latency."""
from collections import defaultdict
import hashlib
import json
from itertools import combinations

import numpy as np

from .ablation import OUT, MODELS, CAL, CONFIGS, FACTORS, LEVELS, BUDGETS, control
from .benchmark import write_table
from .budget_pareto import read
from .gain_t4_report import bootstrap
from .online_budget_report import SCOPES, SIZES

FULL = ("shared","gain","online")
DIRECT = ("salad","none","none",100)
VARIANTS = {"architecture":("separate","gain","online"),"gain":("shared","margin","online"),
            "quota":("shared","gain","fixed"),"reuse":("recompute","gain","online")}
GROUPS = {**SCOPES, **{k:[k] for k in SIZES}}
AXES = ("architecture","gate","control")


def adjusted(first,full,call,b):
    """Expected hits after random top-up or removal to match the same exact quota."""
    y = np.where(call,full,first).astype(float)
    delta = len(y)*b//100-int(call.sum())
    if delta:
        mask = ~call if delta>0 else call
        other = full if delta>0 else first
        y[mask] += (other[mask]-y[mask])*abs(delta)/mask.sum()
    return y


def audit():
    proto = json.loads((OUT/"protocol.json").read_text())
    assert "T4" in proto["gpu"]
    for k,path in {**MODELS,"margin":CAL}.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==proto["sha256"][k]
    models = {k:json.loads(v.read_text())["gain"] for k,v in MODELS.items()}
    cal = json.loads(CAL.read_text())
    raw = defaultdict(list)
    for r in read(OUT/"per_query.csv"):
        raw[r["experiment"],(r["architecture"],r["gate"],r["control"],int(r["budget_pct"]))].append(r)
    assert len(raw)==len(SIZES)*len(CONFIGS)
    previous = {(r["experiment"],r["policy"],int(r["budget_pct"]),r["query_frame"]):r
                for r in read(OUT.parent/"shared_t4"/"per_query.csv") if r["policy"] in MODELS}
    data,checks = {},[]
    for e,n in SIZES.items():
        direct = raw[e,DIRECT]
        frames = [int(r["query_frame"]) for r in direct]
        assert len(set(frames))==n and frames==sorted(frames)
        if e.startswith("NL"):
            assert frames==list(range(251,591))
        for i in range(n):
            assert sorted(int(raw[e,c][i]["slot"]) for c in CONFIGS)==list(range(1,len(CONFIGS)+1))
        full = np.array([int(r["predicted_frame"]) for r in direct])
        second = (abs(full-frames)<=2).astype(int)
        for c in CONFIGS:
            rr = raw[e,c]
            arch,gate,rule,b = c
            assert len(rr)==n
            ctl = control(c,n,models,cal)
            diff = 0
            for i,r in enumerate(rr):
                assert int(r["position"])==i+1 and int(r["query_frame"])==frames[i]
                assert 0<float(r["latency_ms"])<np.inf
                call = int(r["full_called"])
                assert (ctl.step(float(r["score"])) if ctl else True)==call
                if ctl:
                    base = "shared" if arch=="recompute" else arch
                    ref = raw[e,(base,gate,"online",50)][i]
                    assert (r["score"],r["first_frame"])==(ref["score"],ref["first_frame"])
                    if gate=="gain" and rule=="online":
                        old = previous[e,base,b,r["query_frame"]]
                        diff += any(old[k]!=r[k] for k in ("full_called","predicted_frame"))
                    if arch=="recompute":
                        pair = raw[e,(*FULL,b)][i]
                        assert all(pair[k]==r[k] for k in ("score","full_called","predicted_frame"))
                pred = full[i] if call else int(r["first_frame"])
                assert pred==int(r["predicted_frame"]) and (abs(pred-frames[i])<=2)==int(r["correct"])
            checks.append(dict(experiment=e,architecture=arch,gate=gate,control=rule,budget_pct=b,
                               queries=n,previous_gain_online_changes=diff if gate=="gain" and rule=="online" else ""))
            if arch in ("salad","recompute"):
                data[e,c] = dict(hit=np.array([int(r["correct"]) for r in rr]),
                                 call=np.array([bool(int(r["full_called"])) for r in rr]),
                                 ms=np.array([float(r["latency_ms"]) for r in rr]))
        for m in FACTORS:
            ref = raw[e,(*m,50)]
            first = (abs(np.array([int(r["first_frame"]) for r in ref])-frames)<=2).astype(int)
            for b in BUDGETS:
                c = (*m,b)
                ctl = control(c,n,models,cal)
                calls = np.array([ctl.step(float(r["score"])) for r in ref])
                if m[2]=="online":
                    assert calls.sum()*100==b*n
                hits = np.where(calls,second,first)
                data[e,c] = dict(hit=hits,call=calls,matched=adjusted(first,second,calls,b))
                if b in LEVELS:
                    rr = raw[e,c]
                    np.testing.assert_array_equal(hits,[int(r["correct"]) for r in rr])
                    np.testing.assert_array_equal(calls,[int(r["full_called"]) for r in rr])
                    data[e,c]["ms"] = np.array([float(r["latency_ms"]) for r in rr])
    write_table(OUT/"audit.csv",checks)
    return data


def summarize(data):
    rng = np.random.default_rng(42)
    rows,contrasts,factorial = [],[],[]
    for scope,names in GROUPS.items():
        def arr(c,key):
            return np.array([data[e,c][key] for e in names],dtype=float)
        def add_ci(row,x,name):
            lo,hi = bootstrap(x,rng)
            row.update({name:x.mean(),name+"_lo95":lo,name+"_hi95":hi})
        for c in [(*m,b) for b in BUDGETS for m in FACTORS]+[c for c in CONFIGS if c[0] not in MODELS]:
            arch,gate,rule,b = c
            obs = c in CONFIGS
            hit,call = arr(c,"hit"),arr(c,"call")
            ms = arr(c,"ms") if obs else None
            rows.append(dict(experiment=scope,architecture=arch,gate=gate,control=rule,budget_pct=b,
                             source="T4" if obs else "score_replay",queries=hit.size,correct=int(hit.sum()),
                             recall_at_1=hit.mean(),full_calls=int(call.sum()),actual_rate=call.mean(),
                             budget_error_pp=(100*call.sum()-b*call.size)/call.size,
                             matched_recall_expectation=arr(c,"matched").mean() if arch in MODELS else "",
                             mean_ms=ms.mean() if obs else "",p50_ms=np.median(ms) if obs else "",
                             p95_ms=np.percentile(ms,95) if obs else ""))
        for b in BUDGETS:
            main = (*FULL,b)
            for module,m in VARIANTS.items():
                if module=="reuse" and b not in LEVELS:
                    continue
                other = (*m,b)
                row = dict(experiment=scope,budget_pct=b,removed=module,
                           source="T4" if b in LEVELS else "score_replay",
                           full_recall=arr(main,"hit").mean(),ablated_recall=arr(other,"hit").mean(),
                           full_rate=arr(main,"call").mean(),ablated_rate=arr(other,"call").mean(),
                           rate_change_pp=100*(arr(main,"call")-arr(other,"call")).mean())
                add_ci(row,100*(arr(main,"hit")-arr(other,"hit")),"recall_pp")
                row["vs_random_adjusted_fixed_pp"] = (100*(arr(main,"hit")-arr(other,"matched")).mean()
                                                      if module=="quota" else "")
                if b in LEVELS:
                    add_ci(row,arr(main,"ms")-arr(other,"ms"),"mean_ms")
                    row["p95_ms"]=np.percentile(arr(main,"ms"),95)-np.percentile(arr(other,"ms"),95)
                else:
                    row.update(mean_ms="",mean_ms_lo95="",mean_ms_hi95="",p95_ms="")
                contrasts.append(row)
            # 2^3 orthogonal contrasts: mean of four plus cells minus mean of four minus cells.
            for size in (1,2,3):
                for indexes in combinations(range(3),size):
                    signs = [np.prod([1 if m[i]==FULL[i] else -1 for i in indexes]) for m in FACTORS]
                    def contrast(key):
                        return sum(sign*arr((*m,b),key) for m,sign in zip(FACTORS,signs))/4
                    row = dict(experiment=scope,budget_pct=b,effect="*".join(AXES[i] for i in indexes),
                               rate_pp=100*contrast("call").mean())
                    add_ci(row,100*contrast("hit"),"recall_pp")
                    if b in LEVELS:
                        add_ci(row,contrast("ms"),"mean_ms")
                    else:
                        row.update(mean_ms="",mean_ms_lo95="",mean_ms_hi95="")
                    factorial.append(row)
    write_table(OUT/"summary.csv",rows)
    write_table(OUT/"contrasts.csv",contrasts)
    write_table(OUT/"factorial.csv",factorial)
    return rows,contrasts


def plot(rows,contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(3,2,figsize=(13,10))
    for j,scope in enumerate(SCOPES):
        a,g,q = axes[:,j]
        group = [r for r in rows if r["experiment"]==scope]
        def pick(arch,gate="gain",rule="online"):
            return [r for r in group if (r["architecture"],r["gate"],r["control"])==(arch,gate,rule)]
        for ax in (a,g,q):
            ax.axhline(0,lw=1,ls="--",color="#566879")
            ax.spines[:].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            ax.set_axisbelow(True)
        a.set_title(scope,loc="left",weight="bold",fontsize=13)
        for key,color,label,offset in (("architecture","#355f9f","vs separate encoders",-1.5),
                                       ("reuse","#007e69","vs repeated ViT-B",1.5)):
            r = [x for x in contrasts if x["experiment"]==scope and x["removed"]==key and x["budget_pct"] in LEVELS]
            y = np.array([-x["mean_ms"] for x in r])
            x = np.array(LEVELS)+offset
            a.vlines(x,[-v["mean_ms_hi95"] for v in r],[-v["mean_ms_lo95"] for v in r],lw=2,color=color)
            a.scatter(x,y,color=color,label=label,s=48,zorder=3)
        a.set_xticks(LEVELS)
        a.set_xlim(9,91)
        a.set_ylabel("Shared model time saved (ms)")
        for arch,col,label in [("shared","#007e69","Shared"),("separate","#355f9f","Separate")]:
            change = [100*(x["recall_at_1"]-y["recall_at_1"]) for x,y in
                      zip(pick(arch),pick(arch,"margin"),strict=True)]
            g.plot(BUDGETS,change,marker="o",color=col,label=label,lw=2)
        g.set_ylabel("Net gain − margin (pp)")
        r = [x for x in contrasts if x["experiment"]==scope and x["removed"]=="quota"]
        for k,c,l in (("recall_pp","#a35312","vs fixed threshold"),
                      ("vs_random_adjusted_fixed_pp","#007e69","vs quota-matched fixed")):
            q.plot(BUDGETS,[v[k] for v in r],marker="o",color=c,label=l,lw=2)
        q.set_ylabel("Online control gain (pp)")
        q.set_xlabel("Target full aggregation rate (%)")
        for ax in (g,q):
            ax.set_xticks(BUDGETS)
        for ax in (a,g,q):
            ax.margins(y=.2)
            ax.legend(loc="best",fontsize=8.5,frameon=True,framealpha=.94,ncol=2)
    fig.suptitle("TrustVPR   /   What does each component contribute?",fontsize=17,weight="bold",y=.977)
    fig.text(.08,.027,"T4 timing at 20%, 50%, 80% with paired 95% intervals. Other budgets use chronological score replay. "
             "Quota matching adjusts fixed calls uniformly in expectation.",fontsize=9,color="#345067")
    fig.subplots_adjust(left=.08,right=.975,bottom=.108,top=.89,hspace=.28,wspace=.23)
    fig.savefig(OUT/"ablation.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot(*summarize(audit()))
