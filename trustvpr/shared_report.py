"""Audit exact quotas and compare shared, independent and full paths."""
import hashlib
import json
from collections import defaultdict

import numpy as np

from .benchmark import write_table
from .budget_pareto import read, dominates
from .gain_t4_report import bootstrap
from .online_budget_report import SCOPES,SIZES
from .shared_t4 import CONFIGS, OUT, MODELS, PriorityBudget, BUDGETS


def audit():
    proto = json.loads((OUT/"protocol.json").read_text())
    assert "T4" in proto["gpu"] and proto["checked_frames"]==40
    models = {}
    for key,path in MODELS.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==proto["model_sha256"][key]
        models[key] = json.loads(path.read_text())["gain"]
    streams = defaultdict(list)
    for r in read(OUT/"per_query.csv"):
        streams[r["experiment"],r["policy"],int(r["budget_pct"])].append(r)
    assert len(streams)==len(SIZES)*len(CONFIGS)
    previous = {(r["experiment"],int(r["query_frame"]),int(r["budget_pct"])):r
                for r in read(MODELS["separate"].parent/"per_query.csv")}
    checks = []
    for name,n in SIZES.items():
        direct = streams[name,"salad",100]
        token = streams[name,"token",0]
        frames = [int(r["query_frame"]) for r in direct]
        assert len(set(frames))==n and frames==sorted(frames)
        if name.startswith("NL"):
            assert frames==list(range(251,591))
        for j in range(n):
            assert sorted(int(streams[name,p,b][j]["slot"]) for p,b in CONFIGS)==list(range(1,21))
        for p,b in CONFIGS:
            rows = streams[name,p,b]
            matched,changed = 0,0
            assert len(rows)==n and sum(int(r["full_called"]) for r in rows)*100==n*b
            ctl = PriorityBudget(models[p],n,b) if p in models else None
            for i,r in enumerate(rows):
                assert int(r["query_frame"])==frames[i] and int(r["position"])==i+1
                lat = float(r["latency_ms"])
                assert np.isfinite(lat) and lat>0 and 0<=float(r["full_branch_ms"])<=lat
                call = int(r["full_called"])
                if ctl:
                    assert call==ctl.step(float(r["score"]))
                if p=="shared":
                    assert r["first_frame"]==token[i]["predicted_frame"]
                if p=="separate":
                    old = previous[name,frames[i],b]
                    changed += old["gain_call"]!=r["full_called"] or old["gain_hit"]!=r["correct"]
                if call:
                    matched += r["full_frame"]==direct[i]["predicted_frame"]
                pred = r["full_frame"] if call else r["first_frame"]
                assert r["predicted_frame"]==pred
                assert int(r["correct"])==(abs(frames[i]-int(pred))<=2)
            checks.append(dict(experiment=name,policy=p,budget_pct=b,queries=n,
                               full_calls=n*b//100,matching_full_predictions=matched,
                               separate_route_or_hit_changes=changed))
    write_table(OUT/"audit.csv",checks)
    return streams


def report(streams):
    summary,comp = [],[]
    rng = np.random.default_rng(42)
    for scope,names in {**SCOPES,**{name:[name] for name in SIZES}}.items():
        group = {}
        def matrix(p,b,key):
            return np.array([[float(r[key]) for r in streams[name,p,b]] for name in names])
        for p,b in CONFIGS:
            lat = matrix(p,b,"latency_ms")
            called = matrix(p,b,"full_called").astype(bool)
            def mean_if(values,mask):
                return values[mask].mean() if mask.any() else ""
            group[p,b] = dict(experiment=scope,policy=p,budget_pct=b,queries=lat.size,
                              recall_at_1=matrix(p,b,"correct").mean(),full_rate=called.mean(),
                              vit_s_calls=int(p=="separate")*lat.size,
                              vit_b_calls=called.sum() if p=="separate" else lat.size,
                              mean_ms=lat.mean(),p50_ms=np.median(lat),p95_ms=np.percentile(lat,95),
                              mean_skip_ms=mean_if(lat,~called),mean_called_ms=mean_if(lat,called),
                              mean_full_branch_ms=mean_if(matrix(p,b,"full_branch_ms"),called))
        for row in group.values():
            for k in ("mean_ms","p95_ms","full_rate"):
                row["pareto_"+k]=int(not any(dominates(a,row,[k]) for a in group.values()))
            summary.append(row)
        for b in BUDGETS:
            s = group["shared",b]
            row = dict(experiment=scope,budget_pct=b)
            for p,q in (("shared",b),("separate",b),("salad",100),("token",0)):
                other = group[p,q]
                for k in ("recall_at_1","mean_ms","p50_ms","p95_ms"):
                    row[p+"_"+k] = other[k]
                if p=="shared":
                    continue
                prefix = "shared_minus_"+p
                for metric,key,scale in (("latency_ms","ms",1),("correct","pp",100)):
                    x = scale*(matrix("shared",b,metric)-matrix(p,q,metric))
                    lo,hi = bootstrap(x,rng)
                    row[prefix+"_"+key]=x.mean()
                    row[prefix+"_low95_"+key]=lo
                    row[prefix+"_high95_"+key]=hi
                row[prefix+"_p95_ms"]=s["p95_ms"]-other["p95_ms"]
                row["speedup_vs_"+p]=other["mean_ms"]/s["mean_ms"]
            comp.append(row)
    write_table(OUT/"summary.csv",summary)
    write_table(OUT/"comparison.csv",comp)
    return summary,comp


def plot(summary,comp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    styles = {"shared":("#00836f","s","Shared ViT-B"),"separate":("#386bad","o","Separate ViT-S + ViT-B"),
              "token":("#8855a5","^","Global token only"),"salad":("#cf5515","D","Full SALAD")}
    fig,axes = plt.subplots(2,2,figsize=(13,8.4))
    for i,scope in enumerate(SCOPES):
        ax,bx = axes[:,i]
        group = [r for r in summary if r["experiment"]==scope]
        for p,(color,marker,label) in styles.items():
            points = [r for r in group if r["policy"]==p]
            x = [r["budget_pct"] for r in points]
            for a,k,m in ((ax,"recall_at_1",100),(bx,"mean_ms",1)):
                y = [m*r[k] for r in points]
                if p=="salad":
                    a.axhline(y[0],color=color,ls="--",lw=1.2,alpha=.75)
                a.plot(x,y,marker=marker,color=color,lw=2,ms=6)
        ax.set_title(scope,loc="left",weight="bold",color="#16334d")
        ax.set_ylabel("Recall@1 (%)")
        bx.set_ylabel("Mean latency (ms/query)")
        bx.set_xlabel("Full SALAD aggregation rate (%)")
        for a in (ax,bx):
            a.set_xticks(range(0,101,10))
            a.set_axisbelow(True)
            a.spines[:].set_visible(False)
            a.grid(alpha=.2)
            a.margins(y=.14)
    fig.suptitle("TrustVPR   /   Reuse the backbone or run a second encoder?",weight="bold",fontsize=16,y=.97)
    handles = [Line2D([],[],lw=2,marker=m,color=c,label=l) for c,m,l in styles.values()]
    fig.legend(handles=handles,ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,.934))
    fig.subplots_adjust(left=.075,right=.975,top=.825,bottom=.135,wspace=.21,hspace=.22)
    fig.text(.075,.036,"Single T4, batch 1. Shared runs ViT-B once per query. Separate runs ViT-S on every query "
             "and ViT-B only on fallback. Dashed lines show full SALAD.",fontsize=9.5,color="#43586b")
    fig.savefig(OUT/"shared.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    plot(*report(audit()))
