"""Audit matched queries and report costs, accuracy and within-session uncertainty."""
import hashlib
import json
from collections import defaultdict

import numpy as np

from .benchmark import write_table
from .budget_pareto import read, dominates
from .gain_t4 import MODEL, OUT, REPEATS
from .gain_routing import PriorityBudget
from .online_budget import BUDGETS, MarginBudget, SRC, thresholds
from .online_budget_report import SCOPES, SIZES

CONFIGS = [(p,b) for b in BUDGETS for p in ("margin","gain")] + [("salad",100)]
GROUPS = {**SCOPES, **{k:[k] for k in SIZES}}
STAGES = ("decode_ms","first_stage_ms","salad_ms","routing_and_sync_ms")


def audit():
    protocol = json.loads((OUT/"protocol.json").read_text())
    assert "T4" in protocol["gpu"]
    for name,path in (("model",MODEL),("threshold",SRC/"thresholds.csv")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == protocol[name+"_sha256"]
    model = json.loads(MODEL.read_text())["gain"]
    prior = thresholds()
    replay = {(r["experiment"],int(r["query_frame"]),int(r["budget_pct"])):r
              for r in read(MODEL.parent/"per_query.csv")}
    streams, gates = defaultdict(list), defaultdict(list)
    for r in read(OUT/"per_query.csv"):
        streams[r["experiment"],r["policy"],int(r["budget_pct"])].append(r)
    for r in read(OUT/"gate_samples.csv"):
        gates[r["experiment"],r["policy"],int(r["repeat"])].append(r)
    assert len(streams)==len(CONFIGS)*len(SIZES) and len(gates)==2*REPEATS*len(SIZES)
    diagnostics = []
    for exp,n in SIZES.items():
        direct = streams[exp,"salad",100]
        frames = [int(r["query_frame"]) for r in direct]
        assert len(set(frames))==n and frames==sorted(frames)
        for j in range(n):
            assert {int(streams[exp,p,b][j]["slot"]) for p,b in CONFIGS}==set(range(1,20))
        for p,b in CONFIGS:
            rows = streams[exp,p,b]
            assert len(rows)==n and sum(int(r["salad_called"]) for r in rows)*100==n*b
            ctl = PriorityBudget(model,n,b) if p=="gain" else MarginBudget(n,b,prior) if p=="margin" else None
            route_diff = hit_diff = 0
            for j,r in enumerate(rows):
                assert int(r["position"])==j+1 and int(r["query_frame"])==frames[j]
                total = float(r["latency_ms"])
                assert total>0 and abs(sum(float(r[k]) for k in STAGES)-total)<1e-6
                call = int(r["salad_called"])
                if ctl:
                    assert ctl.step(float(r["score"]))==call
                    prev = replay[exp,frames[j],b]
                    route_diff += int(prev[p+"_call"])!=call
                    hit_diff += prev[p+"_hit"]!=r["correct"]
                    assert r["first_frame"]==streams[exp,"margin",50][j]["first_frame"]
                if call:
                    assert r["salad_frame"]==direct[j]["predicted_frame"]
                assert r["predicted_frame"]==(r["salad_frame"] if call else r["first_frame"])
                assert int(r["correct"])==(abs(int(r["predicted_frame"])-frames[j])<=2)
            diagnostics.append(dict(experiment=exp,policy=p,budget_pct=b,queries=n,
                                    changed_calls_vs_replay=route_diff,changed_hits_vs_replay=hit_diff))
        for p in ("margin","gain"):
            for rep in range(1,REPEATS+1):
                rows = gates[exp,p,rep]
                assert len(rows)==n
                for a,c in zip(rows,streams[exp,p,50],strict=True):
                    assert float(a["gate_us"])>0
                    assert all(a[k]==c[k] for k in ("query_frame","first_frame","salad_called","score"))
    write_table(OUT/"audit.csv",diagnostics)
    return streams,gates


def bootstrap(x,rng):
    # Aligned directions share the same sampled geographical blocks.
    blocks = x.mean(axis=0).reshape(-1,20).mean(axis=1)
    means = rng.choice(blocks,(10000,len(blocks))).mean(axis=1)
    return np.percentile(means,[2.5,97.5])


def report(streams,gates):
    rng = np.random.default_rng(42)
    summary,comparison,gate_summary = [],[],[]
    for scope,exps in GROUPS.items():
        group = {}
        def values(p,b,key):
            return np.array([[float(r[key]) for r in streams[e,p,b]] for e in exps])
        for p,b in CONFIGS:
            lat = values(p,b,"latency_ms")
            group[p,b] = dict(experiment=scope,policy=p,budget_pct=b,queries=lat.size,
                              recall_at_1=values(p,b,"correct").mean(),call_rate=values(p,b,"salad_called").mean(),
                              mean_ms=lat.mean(),p50_ms=np.median(lat),p95_ms=np.percentile(lat,95),
                              **{"mean_"+k:values(p,b,k).mean() for k in STAGES})
        for row in group.values():
            for k in ("mean_ms","call_rate","p95_ms"):
                row["pareto_"+k] = int(not any(dominates(a,row,[k]) for a in group.values()))
            summary.append(row)
        for b in BUDGETS:
            gain = group["gain",b]
            r = dict(experiment=scope,budget_pct=b,queries=gain["queries"])
            for p,q in (("gain",b),("margin",b),("salad",100)):
                other = group[p,q]
                for k in ("recall_at_1","call_rate","mean_ms","p50_ms","p95_ms"):
                    r[p+"_"+k]=other[k]
                if p=="gain":
                    continue
                delta = values("gain",b,"latency_ms")-values(p,q,"latency_ms")
                lo,hi = bootstrap(delta,rng)
                prefix = "gain_minus_"+p
                r.update({prefix+"_recall_pp":100*(gain["recall_at_1"]-other["recall_at_1"]),
                          prefix+"_mean_ms":delta.mean(),prefix+"_low95_ms":lo,prefix+"_high95_ms":hi,
                          prefix+"_p95_ms":gain["p95_ms"]-other["p95_ms"]})
            comparison.append(r)
        def timings(p):
            return np.array([[[float(r["gate_us"]) for r in gates[e,p,rep]]
                              for rep in range(1,REPEATS+1)] for e in exps])
        a,c = timings("margin"),timings("gain")
        lo,hi = bootstrap((c-a).mean(axis=1),rng)
        gate_summary.append(dict(experiment=scope,queries=a.size//REPEATS,paired_runs=a.size,
            margin_mean_us=a.mean(),gain_mean_us=c.mean(),paired_mean_us=(c-a).mean(),
            paired_low95_us=lo,paired_high95_us=hi,paired_median_us=np.median(c-a),
            margin_p50_us=np.median(a),gain_p50_us=np.median(c),
            margin_p95_us=np.percentile(a,95),gain_p95_us=np.percentile(c,95)))
    for name,rows in (("summary",summary),("comparison",comparison),("gate_summary",gate_summary)):
        write_table(OUT/(name+".csv"),rows)
    return summary,comparison,gate_summary


def plot(summary, comparison, gates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes = plt.subplots(2,2,figsize=(12.8,8.4),gridspec_kw={"height_ratios":[1.35,1]})
    colors = {"gain":"#00836f","margin":"#3267a4","salad":"#c44c1a"}
    for i,scope in enumerate(SCOPES):
        ax,bx = axes[:,i]
        selected = [r for r in summary if r["experiment"]==scope]
        front = sorted((r["mean_ms"],100*r["recall_at_1"]) for r in selected if r["pareto_mean_ms"])
        ax.plot(*zip(*front),ls="--",color="#626c78",lw=1.3,zorder=1)
        for p,m in (("margin","o"),("gain","s"),("salad","D")):
            records = [r for r in selected if r["policy"]==p]
            x = [r["mean_ms"] for r in records]
            y = [100*r["recall_at_1"] for r in records]
            ax.scatter(x,y,color=colors[p],marker=m,s=60,edgecolor="white",linewidth=.6,zorder=3)
            if p=="gain":
                for r,x0,y0 in zip(records,x,y):
                    if r["budget_pct"] in (10,50,80):
                        offset = (14,-13) if i==0 else (0,9)
                        ax.annotate(str(r["budget_pct"])+"%",(x0,y0),xytext=offset,textcoords="offset points",
                                    ha="center",color=colors[p],fontsize=9,weight="bold")
        ax.set_title(scope,loc="left",weight="bold",color="#17374d")
        ax.set_xlabel("Measured mean latency (ms/query)")
        ax.set_ylabel("Recall@1 (%)")
        ax.margins(x=.09,y=.14)
        records = [r for r in comparison if r["experiment"]==scope]
        prefix = "gain_minus_margin_"
        bx.axhline(0,color="#354555",ls="--",lw=1)
        bx.vlines(BUDGETS,[r[prefix+"low95_ms"] for r in records],
                  [r[prefix+"high95_ms"] for r in records],color="#78b8ad",lw=2.5)
        bx.scatter(BUDGETS,[r[prefix+"mean_ms"] for r in records],color=colors["gain"],zorder=3)
        bx.set_ylabel("Mean latency difference (ms)")
        bx.set_xticks(BUDGETS)
        bx.set_xlabel("SALAD call rate (%)")
        bx.set_title("Net gain − margin    /    gate alone  "+f'{gates[i]["paired_mean_us"]:+.0f} µs',
                     fontsize=11,loc="left",color="#17374d")
        for a in (ax,bx):
            a.spines[:].set_visible(False)
            a.grid(alpha=.23)
            a.set_axisbelow(True)
    legend = [Line2D([],[],marker=m,ls="none",color=colors[k],label=label)
              for m,k,label in [("o","margin","Margin"),("s","gain","Net gain"),("D","salad","Direct SALAD")]]
    legend.append(Line2D([],[],ls="--",color="#626c78",label="Pareto frontier"))
    fig.suptitle("TrustVPR   /   Accuracy and latency on a single Tesla T4",weight="bold",fontsize=16,y=.975)
    fig.legend(handles=legend,ncol=4,loc="upper center",bbox_to_anchor=(.5,.94),frameon=False)
    fig.subplots_adjust(left=.08,right=.98,top=.835,bottom=.135,wspace=.24,hspace=.48)
    fig.text(.08,.035,"Bars show paired 95% block bootstrap intervals for end-to-end mean differences. "
             "Gate-only timings use the 50% setting.",color="#374c60",fontsize=10)
    fig.savefig(OUT/"deployment.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*report(*audit()))
