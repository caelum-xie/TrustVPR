"""EXP-07 temporal stress plots."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/fusion")
NAMES = dict(natural="Natural",stride="Stride 2",drop="Drop 30%",variable="Variable speed",
             stop="Stops",reverse="Reverse",jumps="Block jumps",
             reset_features="Feature reset",reset_both="Both reset",shuffle="Shuffled")
POOLS = ("Nordland test","Gardens Point external")
FIELDS = ("r1_pct","mean_risk","severe_pct")


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def curves():
    data = {(v["experiment"],v["condition"],v["policy"],int(v["budget_pct"])):v
            for v in read("summary") if v["architecture"]=="shared" and v["model"]=="boosting"
            and v["target"]=="gain" and v["experiment"] in POOLS}
    for e in POOLS:
        fig,axes = plt.subplots(5,6,figsize=(20,14))
        for i,(cond,name) in enumerate(NAMES.items()):
            for j,(field,title) in enumerate(zip(FIELDS,("R@1 (%)","Mean loss","Severe (%)"))):
                ax = axes[i//2,3*(i%2)+j]
                for c,col,ls in [("F0","#59636d","s--"),("AB","#b45212","^-"),("ABC","#007976","o-"),("hard","#4d57b9","x-"),("soft","#bd2867","d:")]:
                    b = range(10,100,10)
                    y,lo,hi = [[float(data[e,cond,c,k][field+s]) for k in b] for s in ("","_lo95","_hi95")]
                    ax.plot(b,y,ls,label=c,color=col,lw=1.6,ms=3.5)
                    ax.fill_between(b,lo,hi,color=col,alpha=.055)
                ax.spines[["right","top"]].set_visible(False)
                ax.set_xticks(range(10,100,20))
                ax.tick_params(labelsize=8)
                ax.grid(axis="y",alpha=.17)
                ax.set_title(name+"  /  "+title,fontsize=10,fontweight="bold")
        fig.suptitle(e+"    •    Shared backbone, gain target, gradient boosting",fontsize=19,weight="bold")
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.955),ncol=3,frameon=False)
        fig.text(.5,.012,"Aggregation budget (%)    •    Shading: paired spatial block 95% intervals conditional on replay paths. Panel scales vary.",ha="center")
        fig.tight_layout(rect=(0,.03,1,.925))
        fig.savefig(OUT/(e.split()[0]+"_curves.png"),dpi=140)
        plt.close(fig)



def focus():
    data = {(v["experiment"],v["condition"],v["policy"]):v for v in read("paired_mean")
            if v["model"]=="boosting" and v["architecture"]=="shared" and v["target"]=="gain"
            and v["baseline"]=="ABC"}
    fig,axs = plt.subplots(1,2,figsize=(13,7.8),sharey=True)
    for ax,e in zip(axs,POOLS):
        ax.axvline(0,color="#465765",lw=1)
        for j,(c,col,label) in enumerate([("hard","#4d57b9","Hard"),("soft","#bd2867","Soft"),
                           ("history_hard","#007976","History hard*"),("history_soft","#b45212","History soft*")]):
            y = np.arange(len(NAMES))+(j-1.5)*.18
            x,l,h = [[float(data[e,k,c]["r1_pct"+s]) for k in NAMES] for s in ("","_lo95","_hi95")]
            ax.hlines(y,l,h,color=col,lw=1.4)
            ax.scatter(x,y,color=col,s=22,label=label)
        ax.set_yticks(np.arange(len(NAMES)),NAMES.values())
        ax.set_title(e,weight="bold")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_xlabel("Recall@1 change vs ABC (percentage points)")
    axs[0].invert_yaxis()
    fig.suptitle("Does adaptive fusion preserve the benefit of temporal features?",weight="bold",fontsize=17)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.94),ncol=4,frameon=False)
    fig.text(.5,.013,"Shared backbone, gain target, gradient boosting. Nine-budget mean and 95% paired block intervals. *Exploratory follow-up.",ha="center")
    fig.tight_layout(rect=(0,.04,1,.9))
    fig.savefig(OUT/"focus.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    curves()
    focus()
