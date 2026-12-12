"""Paired block resampling of observed hit differences, conditional on the routed streams."""
import numpy as np

from .benchmark import write_table
from .budget_pareto import read
from .online_budget import BUDGETS
from .online_budget_report import SCOPES


def intervals(output):
    data = read(output/"per_query.csv")
    rng = np.random.default_rng(42)
    estimates = []
    for scope, names in SCOPES.items():
        def values(name,b):
            return [[int(r["gain_hit"])-int(r[p+"_hit"]) for p in ("margin","error")]
                    for r in data if r["experiment"]==name and int(r["budget_pct"])==b]
        # Resample aligned positions jointly across directions, budgets and methods.
        x = np.array([[values(k,b) for b in BUDGETS] for k in names]).mean(axis=0)*100
        x = np.concatenate([x,x.mean(axis=0,keepdims=True)],axis=0)
        for size in (10,20):
            blocks = x.reshape(len(BUDGETS)+1,-1,size,2).mean(axis=2)
            n = blocks.shape[1]
            weights = rng.multinomial(n,np.full(n,1/n),size=10000)/n
            dist = np.einsum("nb,ibk->nik",weights,blocks)
            low,high = np.percentile(dist,[2.5,97.5],axis=0)
            for i,b in enumerate((*BUDGETS,"mean")):
                for j,p in enumerate(("margin","error")):
                    estimates.append(dict(experiment=scope,budget_pct=b,baseline=p,block_frames=size,
                                          gain_delta_pp=x[i,:,j].mean(),low95_pp=low[i,j],high95_pp=high[i,j]))
    write_table(output/"paired_intervals.csv", estimates)
    return estimates


def report(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = intervals(output)
    fig, axes = plt.subplots(2,2,figsize=(12,7.8),sharex=True,gridspec_kw={"height_ratios":[1.65,1]})
    for i,scope in enumerate(SCOPES):
        group = [r for r in rows if r["experiment"]==scope]
        ax,bx = axes[:,i]
        ax.set_title(scope,loc="left",weight="bold",color="#1e354d")
        for key,label,color,marker,ls in [
            ("random_expected","Random expectation","#88949f",None,"--"),
            ("margin","Margin","#3370aa","o","-"),
            ("error","Error probability","#9a63ac","^","-"),
            ("gain","Net gain","#00836f","s","-")]:
            ax.plot(BUDGETS,[100*r[key+"_recall"] for r in group],ls,marker=marker,ms=5,color=color,
                    lw=2.4 if key=="gain" else 1.6,label=label)
        ci = [r for r in stats if r["experiment"]==scope and r["baseline"]=="margin"
              and r["block_frames"]==20 and r["budget_pct"]!="mean"]
        bx.axhline(0,color="#627185",lw=1,ls="--")
        bx.vlines(BUDGETS,[r["low95_pp"] for r in ci],[r["high95_pp"] for r in ci],color="#73b4a3",lw=3)
        bx.scatter(BUDGETS,[r["gain_delta_pp"] for r in ci],color="#007664",zorder=4)
        bx.set_xlabel("Actual SALAD call rate (%)")
        ax.set_ylabel("Recall@1 (%)")
        bx.set_ylabel("Net gain − margin (pp)")
        bx.set_xticks(BUDGETS)
        for a in (ax,bx):
            a.grid(axis="y",alpha=.22)
            a.spines[:].set_visible(False)
            a.set_axisbelow(True)
    fig.suptitle("TrustVPR   /   Which queries benefit from SALAD?",fontsize=17,weight="bold",y=.977)
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,.942))
    fig.subplots_adjust(top=.84,bottom=.14,left=.08,right=.975,wspace=.22,hspace=.16)
    fig.text(.08,.035,"Intervals: paired 95% block bootstrap over observed hits, 20 aligned frames per block. "
             "All learned routes use DINOv2 features only.",color="#344a60",fontsize=9.5)
    fig.savefig(output/"priority.png",dpi=180)
    plt.close(fig)
