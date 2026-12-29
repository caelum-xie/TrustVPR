"""Seven-feature generalization and shared misses. No refitting or test-based selection."""
from collections import defaultdict
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import oracle_gap as og
from .estimators import OUT, GRIDS, TARGETS, write_table, r

POOLS = list(og.SCOPES)
NAMES = ["Logistic","Ridge","Forest","Boosting","Pairwise","MLP"]


def overlap():
    by = defaultdict(list)
    for row in og.read(OUT/"evaluated_scores.csv"):
        by[row["experiment"],row["architecture"],row["target"]].append(row)
    out = []
    for (scene,a,t),rows in by.items():
        q,x,y = [np.array([int(p[k]) for p in rows]) for k in ("query_frame","first_frame","full_frame")]
        gain = (r.loss(y-q)==0).astype(int)-(r.loss(x-q)==0).astype(int)
        risk = r.loss(x-q)-r.loss(y-q)
        delta = gain if t=="gain" else risk
        ranks = np.array([np.argsort(np.argsort([-float(p[k]) for p in rows],kind="stable"))+1 for k in GRIDS])
        for b in og.BUDGETS:
            k = len(rows)*b//100
            missed = (ranks>k).all(0)
            out.append(dict(experiment=scene,architecture=a,target=t,budget_pct=b,
                            positive=int((delta>0).sum()),capacity=k,
                            all_missed=int(((delta>0)&missed).sum()),
                            lr_missed=int(((delta>0)&(ranks[0]>k)).sum()),
                            all_missed_severe=int(((abs(x-q)>20)&(abs(y-q)<=20)&missed).sum()),
                            all_pick_harm=int(((delta<0)&(ranks<=k).all(0)).sum())))
    write_table(OUT/"overlap.csv",out)


def plot():
    data = og.read(OUT/"summary_mean.csv")
    fig,axs = plt.subplots(4,4,figsize=(15,11))
    for i,(arch,target) in enumerate((a,t) for a in og.ARCH for t in TARGETS):
        for j,(metric,title) in enumerate([
                ("spearman" if target=="gain" else "risk_rho","Target Spearman ↑"),
                ("r1_pct","Online Recall@1 (%) ↑"), ("mean_risk","Mean loss ↓"),
                ("severe_pct","Severe errors (%) ↓")]):
            ax = axs[i,j]
            values = np.array([[float(next(row[metric] for row in data if
                (row["experiment"],row["architecture"],row["target"],row["model"])==(e,arch,target,m)))
                for e in POOLS] for m in GRIDS])
            change = (values-values[0])*(1 if j<2 else -1)
            scale = np.maximum(np.abs(change).max(axis=0),1e-10)
            ax.imshow(change/scale,cmap="BrBG",aspect="auto",vmin=-1.9,vmax=1.9)
            for (l,c),value in np.ndenumerate(values):
                ax.text(c,l,format(value,".3f" if j in (0,2) else ".2f"),ha="center",va="center",fontsize=10)
            ax.set_xticks([0,1],["Nordland","Gardens Point"])
            ax.set_yticks(range(6),NAMES if j==0 else [""]*6)
            ax.tick_params(length=0)
            if i==0:
                ax.set_title(title,weight="bold",pad=10)
            if j==0:
                ax.set_ylabel(("Dual" if arch=="separate" else "Shared")+" / "+target,weight="bold")
            for sp in ax.spines.values():
                sp.set_visible(False)
    fig.suptitle("EXP-04    /    Six estimators with the same seven inputs",fontsize=19,weight="bold")
    fig.text(.5,.012,"Equal-weight means across nine budgets. Teal = better than logistic, brown = worse. Color intensity scaled within each column and panel.",ha="center")
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(OUT/"comparison.png",dpi=155)
    plt.close(fig)


def curves():
    data = og.read(OUT/"summary.csv")
    for arch in og.ARCH:
        fig,axs = plt.subplots(4,4,figsize=(16,11))
        for i,(e,target) in enumerate((e,t) for e in POOLS for t in TARGETS):
            for j,(k,title) in enumerate([("ndcg" if target=="gain" else "risk_ndcg","Target NDCG@K"),
                                          ("r1_pct","Recall@1 (%)"), ("mean_risk","Mean risk"),
                                          ("severe_pct","Severe errors (%)")]):
                ax = axs[i,j]
                for model,label,color,style in zip(GRIDS,NAMES,
                        ["#343642","#938282","#25825f","#ce5a1d","#a975bb","#196bc3"],
                        ["o--","v:","s-","^-","x--","D-"]):
                    rows = [p for p in data if (p["experiment"],p["target"],p["architecture"],p["model"])==(e,target,arch,model)]
                    ax.plot(og.BUDGETS,[float(p[k]) for p in rows],style,label=label,color=color,ms=3.4,lw=1.65)
                if not i:
                    ax.set_title(title,weight="bold")
                if not j:
                    ax.set_ylabel(e.split()[0]+" / "+target,weight="bold")
                ax.spines[["right","top"]].set_visible(False)
                ax.grid(axis="y",alpha=.2)
                ax.set_xticks(og.BUDGETS)
        fig.suptitle("EXP-04    /    "+arch.capitalize()+" backbone",size=17,weight="bold")
        fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",ncol=6,frameon=False,bbox_to_anchor=(.5,.95))
        fig.text(.5,.012,"Full aggregation budget (%)   •   Ranking is offline. Recall and risk are online. See summary.csv for pointwise 95% intervals.",ha="center")
        fig.tight_layout(rect=(0,.03,1,.916))
        fig.savefig(OUT/(arch+".png"),dpi=150)
        plt.close(fig)


if __name__=="__main__":
    overlap()
    plot()
    curves()
