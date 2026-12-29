"""EXP-43 paired estimates conditional on fixed routing and fitted source folds."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp43 import OUT,SCENES,METHODS
from .exp42_report import GROUPS,metrics,row,COUNT,pareto

PRIMARY=("fixed8","dynamic","spatial","guard")
LABELS=["Fixed 8","EXP-42 dynamic","Spatial reranking","Spatial veto"]
COLORS=["#42546c","#ce692d","#007f71","#8955ab"]
COST=("extra_ms","recompute_ms","geometry_ms","texture_ms","adjust_ms")
TRANS=("saved_harm","new_harm","new_fix","lost_fix")


def summarize(q):
    raw={}
    for s in SCENES:
        ix=np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        raw[s]={}
        for key,g in q[q.scene==s].groupby(["budget","method"]):
            np.testing.assert_array_equal(g.i,ix[0])
            x=metrics(g,ix)
            for k in TRANS:x[k]=g[k].to_numpy()[ix].sum(1)
            for k in COST:x[k]=g[k].to_numpy()[ix].mean(1)
            raw[s][key]=x
    rows,deltas=[],[]
    for scope,scenes in GROUPS.items():
        pooled={}
        for key in raw[scenes[0]]:
            v=[raw[s][key] for s in scenes]
            x={k:(np.sum if k in COUNT+TRANS else np.mean)([a[k] for a in v],axis=0) for k in v[0]}
            x["pairs_called"]=np.divide(x["comparisons"],x["call"],out=np.full_like(x["pairs"],np.nan),where=x["call"]>0)
            pooled[key]=x
        for (b,m),x in pooled.items():
            meta=dict(scope=scope,budget=b,method=m)
            for control in ("fixed8","dynamic","spatial"):
                ref=pooled[b,control]
                np.testing.assert_array_equal(x["comparisons"],ref["comparisons"])
                delta={k:x[k]-ref[k] for k in ("r1","risk","corrected","harmed","total_ms","p95")}
                if control=="fixed8":
                    x["gain_pp"]=delta["r1"]
                    x["risk_delta"]=delta["risk"]
                    x["cost_pct"]=100*delta["total_ms"]/ref["total_ms"]
                    np.testing.assert_array_equal(delta["harmed"],x["new_harm"]-x["saved_harm"])
                    np.testing.assert_array_equal(delta["corrected"],x["new_fix"]-x["lost_fix"])
                if m!=control:deltas.append(row(dict(meta,control=control),delta))
            rows.append(row(meta,x))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"summary.csv",index=False)
    df["scope budget method call_pct pairs r1 risk corrected harmed saved_harm new_harm new_fix lost_fix total_ms p95 extra_ms cost_pct gain_pp gain_pp_lo gain_pp_hi risk_delta".split()].to_csv(OUT/"main.csv",index=False)
    pd.DataFrame(deltas).to_csv(OUT/"contrasts.csv",index=False)
    return df


def charts(df):
    g=df[(df.scope=="macro10")&(df.budget<=90)&df.method.isin(PRIMARY)].copy()
    fig,axes=plt.subplots(2,2,figsize=(13,8.7),layout="constrained")
    for ax,m,title in zip(axes.ravel(),["r1","risk","harmed","extra_ms"],
                           ["Recall@1 (%)","Mean localization risk","Correct to wrong (count)","Added CPU time vs fixed 8 (ms)"]):
        for name,label,color,marker in zip(PRIMARY,LABELS,COLORS,["o","x","s","+"]):
            a=g[g.method==name]
            ax.plot(a.budget,a[m],marker=marker,label=label,color=color,markerfacecolor="none",lw=1.6)
            if name=="spatial":
                ax.fill_between(a.budget,a[m+"_lo"],a[m+"_hi"],color=color,alpha=.09)
        ax.set_xticks(range(10,100,10))
        ax.set_xlabel("Target call budget (%)")
        ax.set_title(title,loc="left",weight="bold")
        ax.grid(alpha=.16)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4)
    fig.suptitle("EXP-43   |   Matched balanced5 prefixes   •   Shading: spatial reranking 95% intervals")
    fig.savefig(OUT/"budgets.png",dpi=145)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,m in zip(axes,["r1","risk"]):
        front=g[pareto(g,m)].sort_values("total_ms")
        ax.step(front.total_ms,front[m],where="post",color="#455467",lw=1)
        for name,label,color,marker in zip(PRIMARY,LABELS,COLORS,["o","x","s","+"]):
            a=g[g.method==name]
            ax.plot(a.total_ms,a[m],marker=marker,ls="none",ms=9,label=label,color=color,markerfacecolor="none")
        ax.set_xlabel("Mean CPU stage latency (ms)")
        ax.set_ylabel("Recall@1 (%)" if m=="r1" else "Mean risk")
        ax.grid(alpha=.15)
        g["front_"+m]=pareto(g,m)
    g[g.front_r1|g.front_risk].to_csv(OUT/"pareto.csv",index=False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=4)
    fig.suptitle("EXP-43   |   Observed Pareto frontiers across ten scenes")
    fig.savefig(OUT/"pareto.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    charts(summarize(pd.read_csv(OUT/"queries.csv")))
