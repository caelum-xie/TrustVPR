"""Paired scene blocks, independent folds and observed efficiency frontiers."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp42 import OUT,FAMILIES,METHODS,SCENES
from .exp38_report import row,pareto

GROUPS={**{s:[s] for s in SCENES},**{"fold_"+n:v for n,v in FAMILIES.items()},
        "macro10":SCENES,"new7":[s for s in SCENES if s not in ("GP3","Tokyo","KITTI")],
        "strict5":["NL1","NL2","Oxford_Day","Oxford_Night","Corridor"]}
COUNT=("call","corrected","harmed","improved","worsened","changed","comparisons")
COLORS=dict(fixed10="#5e6879",fixed8="#037c72",dynamic="#cb6926",learned="#7148ae")
LABELS=dict(fixed10="Fixed 10",fixed8="Fixed 8",dynamic="Reliability",learned="Pairwise")


def metrics(g,ix):
    def values(k):return g[k].to_numpy()[ix]
    x={k:values(k).sum(1) for k in COUNT if k!="comparisons"}
    x["comparisons"]=values("pairs").sum(1)
    x["pairs"]=values("pairs").mean(1)
    x["call_pct"]=100*values("call").mean(1)
    x["r1"]=100*values("hit").mean(1)
    for k in ("risk","fusion_ms","total_ms","global_ms","local_ms","gate_ms"):
        x[k]=values(k).mean(1)
    x["p50"],x["p95"]=np.percentile(values("total_ms"),[50,95],axis=1)
    return x


def summarize(q):
    raw={}
    for s in SCENES:
        ix=np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        raw[s]={}
        for key,g in q[q.scene==s].groupby(["budget","method"]):
            np.testing.assert_array_equal(ix[0],g.i)
            raw[s][key]=metrics(g,ix)
    rows,contrasts=[],[]
    for scope,scenes in GROUPS.items():
        pooled={}
        for key in raw[scenes[0]]:
            v=[raw[s][key] for s in scenes]
            x={k:(np.sum if k in COUNT else np.mean)([z[k] for z in v],axis=0) for k in v[0]}
            x["pairs_called"]=np.divide(x["comparisons"],x["call"],out=np.full_like(x["pairs"],np.nan),where=x["call"]>0)
            pooled[key]=x
        for (b,m),x in pooled.items():
            meta=dict(scope=scope,budget=b,method=m)
            for control in ("fixed10","fixed8"):
                ref=pooled[b,control]
                np.testing.assert_array_equal(x["comparisons"],ref["comparisons"])
                delta={k:x[k]-ref[k] for k in ("r1","risk","corrected","harmed","total_ms","p95","pairs")}
                if control=="fixed10":
                    x["gain_pp"]=delta["r1"]
                    x["risk_delta"]=delta["risk"]
                    x["extra_ms"]=delta["total_ms"]
                if m!=control:contrasts.append(row(dict(meta,control=control),delta))
            rows.append(row(meta,x))
    df=pd.DataFrame(rows)
    for metric in ("r1","risk"):
        df["front_"+metric]=np.concatenate([pareto(g,metric) for _,g in df.groupby("scope",sort=False)])
        df["front_pairs_"+metric]=np.concatenate([pareto(g.assign(total_ms=g.pairs),metric) for _,g in df.groupby("scope",sort=False)])
    df.to_csv(OUT/"summary.csv",index=False)
    df[df.front_r1|df.front_risk|df.front_pairs_r1|df.front_pairs_risk].to_csv(OUT/"pareto.csv",index=False)
    df["scope budget method call_pct pairs pairs_called r1 risk corrected harmed improved worsened total_ms p50 p95 extra_ms gain_pp gain_pp_lo gain_pp_hi risk_delta risk_delta_lo risk_delta_hi".split()].to_csv(OUT/"main.csv",index=False)
    pd.DataFrame(contrasts).to_csv(OUT/"contrasts.csv",index=False)
    return df


def plots(d):
    fig,axes=plt.subplots(2,3,figsize=(15,8.2),layout="constrained")
    for j,(s,name) in enumerate([("macro10","All ten scenes"),("new7","Seven scenes outside EXP-39"),("strict5","Five scenes excluding Gardens")]):
        a=d[(d.scope==s)&(d.budget<=90)].copy()
        for i,metric in enumerate(("r1","risk")):
            ax=axes[i,j]
            f=a[pareto(a,metric)].sort_values("total_ms")
            ax.step(f.total_ms,f[metric],where="post",color="#233346",lw=1.35,label="Frontier",zorder=1)
            for m,marker in zip(METHODS,("s","o","+","x")):
                g=a[a.method==m]
                ax.scatter(g.total_ms,g[metric],marker=marker,s=58 if m=="dynamic" else 36,
                           edgecolor=COLORS[m] if marker in "so" else None,
                           facecolor="none" if marker in "so" else COLORS[m],lw=1.6,label=LABELS[m])
            if i==0:ax.set_title(name,weight="bold")
            if j==0:ax.set_ylabel("Recall@1 (%)" if not i else "Mean risk")
            if i:ax.set_xlabel("Mean CPU stage latency (ms)")
            ax.grid(alpha=.17)
            ax.ticklabel_format(useOffset=False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=5)
    fig.suptitle("EXP-42    |    balanced5    •    10–90% call budgets    •    paired CPU replay",size=16)
    fig.savefig(OUT/"pareto.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
    for m,shift in zip(METHODS[1:],(-1.5,0,1.5)):
        a=d[(d.method==m)&(d.budget<=90)&(d.scope=="macro10")]
        axes[0].errorbar(a.budget+shift,a.gain_pp,yerr=[a.gain_pp-a.gain_pp_lo,a.gain_pp_hi-a.gain_pp],
                    color=COLORS[m],marker="o",ms=4,capsize=2,label=LABELS[m])
        b=d[(d.method==m)&(d.budget==70)&d.scope.isin(SCENES)].set_index("scope").loc[list(SCENES)]
        axes[1].barh(np.arange(len(b))+shift*.16,b.gain_pp,height=.23,color=COLORS[m])
    axes[1].set_yticks(np.arange(len(b)),b.index)
    axes[1].set_xlabel("Recall@1 change (pp)")
    axes[0].set_ylabel("Recall@1 change (pp)")
    axes[0].set_xlabel("Target budget (%)")
    axes[0].set_title("Scene mean and paired 95% intervals")
    axes[1].set_title("Scene changes at 70%")
    axes[0].axhline(0,color="#455467",lw=.8)
    axes[1].axvline(0,color="#455467",lw=.8)
    axes[0].legend()
    fig.suptitle("EXP-42    |    Change vs fixed weight 10")
    fig.savefig(OUT/"deltas.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plots(summarize(pd.read_csv(OUT/"queries.csv")))
