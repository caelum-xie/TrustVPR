"""EXP-05 figures and compressed validation-selected tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/features")
SETS = ("Nordland test","Gardens Point external")
ARCH = ("separate","shared")
TARGET = ("gain","risk")
MODELS = ("logistic","boosting","mlp")
CONFIGS = ("F0","A","B","C","AB","AC","BC","ABC")
COLORS = ("#6b6f78","#01796e","#bd5009")


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def key(row):
    return row["architecture"],row["target"],row["model"]


def draw_matrix(means):
    # All rows include both datasets, columns use the same color scale in each metric.
    fig,axes = plt.subplots(2,4,figsize=(18,11))
    keys = [(a,t,m) for a in ARCH for t in TARGET for m in MODELS]
    def lookup(e,metric):
        out = []
        for a,t,m in keys:
            name = ("spearman" if t=="gain" else "risk_rho") if metric=="target" else metric
            out.append([float(means[e,a,t,m,c][name]) for c in CONFIGS[1:]])
        return np.array(out)
    for j,(metric,title) in enumerate(zip(("target","r1_pct","mean_risk","severe_pct"),
                     ("Target Spearman","Recall@1 (pp)","Mean loss","Severe errors (pp)"))):
        mats = [lookup(e,metric) for e in SETS]
        scale = np.max(np.abs(mats))*1.3
        for i,mat in enumerate(mats):
            ax = axes[i,j]
            ax.imshow(mat if j<2 else -mat,cmap="BrBG",vmin=-scale,vmax=scale,aspect="auto")
            for (y,x),v in np.ndenumerate(mat):
                ax.text(x,y,format(v,"+.2f"),ha="center",va="center",fontsize=8,
                        color="white" if abs(v)>scale*.53 else "#172838")
            ax.set_xticks(range(7),CONFIGS[1:])
            ax.xaxis.tick_top()
            ax.tick_params(length=0)
            ax.set_yticks(range(12),[("Dual" if a=="separate" else "Shared")+" / "+t+" / "+m
                                     for a,t,m in keys] if not j else [""]*12)
            for y in (2.5,5.5,8.5):
                ax.axhline(y,c="#ffffff",lw=2)
            if not j:
                ax.set_ylabel(SETS[i],weight="bold")
            if i==0:
                ax.set_title(title,weight="bold",pad=12)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle("EXP-05    /    Change from the seven-feature baseline",weight="bold",fontsize=19)
    fig.text(.5,.016,"A: historical percentiles     B: candidate spread     C: temporal consistency      •      Teal = improvement, brown = decline. Nine budgets weighted equally.",ha="center")
    fig.tight_layout(rect=(0,.04,1,.96))
    fig.savefig(OUT/"ablation.png",dpi=160)
    plt.close(fig)


def draw_curves(chosen,rows,a):
    fig,axes=plt.subplots(4,4,figsize=(16,11))
    for i,(e,t) in enumerate((e,t) for e in SETS for t in TARGET):
        for j,(metric,title) in enumerate(zip(("ndcg" if t=="gain" else "risk_ndcg","r1_pct","mean_risk","severe_pct"),
                                                ("Target NDCG@K","Online R@1 (pp)","Mean loss","Severe rate (pp)"))):
            ax = axes[i,j]
            ax.axhline(0,color="#455463",lw=1)
            for m,color in zip(MODELS,COLORS):
                c = chosen[a,t,m]
                part = [rows[e,a,t,m,c,str(b)] for b in range(10,100,10)]
                v,l,h = [[float(r[metric+s]) for r in part] for s in ("","_lo95","_hi95")]
                ax.plot(range(10,100,10),v,"o-",ms=3,color=color,label=m)
                ax.fill_between(range(10,100,10),l,h,color=color,alpha=.09)
            ax.set_xticks(range(10,100,20))
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
            if i==0:
                ax.set_title(title,weight="bold")
            if not j:
                ax.set_ylabel(e.split()[0]+" / "+t,weight="bold")
    fig.suptitle("EXP-05    /    "+a.capitalize()+" backbone    •    Validation choice minus F0",weight="bold",fontsize=17)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
    fig.text(.5,.01,"Aggregation budget (%)     •     Shading: paired 95% intervals with frozen feature histories. Negative loss and severe-rate changes are improvements.",ha="center")
    fig.tight_layout(rect=(0,.035,1,.91))
    fig.savefig(OUT/(a+".png"),dpi=150)
    plt.close(fig)


def main():
    choice = {key(row):row["config"] for row in read("validation_choice")}
    def tag(r):
        return (r["experiment"],*key(r),r["config"])
    means = {tag(r):r for r in read("minus_F0_mean")}
    draws = {(*tag(r),r["budget_pct"]):r for r in read("minus_F0")}
    baseline = {tag(r):r for r in read("summary_mean")}
    save("selected_mean",[dict(experiment=e,architecture=a,target=t,model=m,config=c,
            **{k+"_"+s:baseline[e,a,t,m,conf][k] for k in ("spearman","risk_rho","ndcg","risk_ndcg",
            "r1_pct","mean_risk","severe_pct") for s,conf in (("base","F0"),("selected",c))},
            **{k:v for k,v in means[e,a,t,m,c].items() if k.endswith(("_lo95","_hi95"))})
            for (a,t,m),c in choice.items() for e in SETS])
    draw_matrix(means)
    for a in ARCH:
        draw_curves(choice,draws,a)


if __name__=="__main__":
    main()
