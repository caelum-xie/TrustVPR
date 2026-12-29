"""EXP-06 temporal stress plots."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/temporal")
NAMES = dict(natural="Natural",stride="Stride 2",drop="Drop 30%",variable="Variable speed",
             stop="Stops",reverse="Reverse",jumps="Block jumps",
             reset_features="Feature reset",reset_both="Both reset",shuffle="Shuffled")
POOLS = ("Nordland test","Gardens Point external")
FIELDS = ("r1_pct","mean_risk","severe_pct")


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def matrix():
    rows = read("contrasts_mean")
    labels = ["Dual","Shared"]
    fig,axes = plt.subplots(2,3,figsize=(17,10))
    for i,e in enumerate(POOLS):
        for j,(config,base,title) in enumerate([("ABC","F0","ABC − F0"),("ABC","AB","ABC − AB"),("selected","F0","Validation pick − F0")]):
            ax = axes[i,j]
            part = [v for v in rows if v["experiment"]==e and v["baseline"]==base and
                    v["config"]==(v["validation_choice"] if config=="selected" else config)]
            lookup = {(v["architecture"],v["target"],v["model"],v["condition"]):v for v in part}
            keys = [(a,t,m) for a in ("separate","shared") for t in ("gain","risk")
                    for m in ("logistic","boosting","mlp")]
            mat = np.array([[float(lookup[(*k,c)]["r1_pct"]) for c in NAMES] for k in keys])
            ax.imshow(mat,cmap="BrBG",vmin=-4,vmax=4,aspect="auto")
            for (y,x),v in np.ndenumerate(mat):
                ax.text(x,y,f"{v:+.1f}",ha="center",va="center",fontsize=8,
                        color="white" if abs(v)>2.55 else "#122836")
            ax.set_xticks(range(len(NAMES)),NAMES.values(),rotation=37,ha="right")
            ax.set_yticks(range(12),[("Dual" if a=="separate" else "Shared")+" "+t+" "+m for a,t,m in keys] if not j else [""]*12)
            ax.tick_params(length=0,labelsize=9)
            if not j:
                ax.set_ylabel(e,weight="bold")
            if not i:
                ax.set_title(title,weight="bold")
            for h in (2.5,5.5,8.5):
                ax.axhline(h,lw=1.5,color="white")
    fig.suptitle("EXP-06   /   Recall@1 change under temporal stress",fontsize=18,weight="bold")
    fig.text(.5,.01,"Paired differences in percentage points, averaged across nine budgets. Teal = higher recall. Colors saturate at ±4 pp.",ha="center")
    fig.tight_layout(rect=(0,.035,1,.965))
    fig.savefig(OUT/"stress.png",dpi=150)
    plt.close(fig)


def curves():
    data = {(v["experiment"],v["condition"],v["config"],int(v["budget_pct"])):v
            for v in read("summary") if v["architecture"]=="shared" and v["model"]=="boosting"
            and v["target"]=="gain" and v["experiment"] in POOLS}
    for e in POOLS:
        fig,axes = plt.subplots(5,6,figsize=(20,14))
        for i,(cond,name) in enumerate(NAMES.items()):
            for j,(field,title) in enumerate(zip(FIELDS,("R@1 (%)","Mean loss","Severe (%)"))):
                ax = axes[i//2,3*(i%2)+j]
                for c,col,ls in [("F0","#59636d","s--"),("AB","#b45212","^-"),("ABC","#007976","o-")]:
                    b = range(10,100,10)
                    y,lo,hi = [[float(data[e,cond,c,k][field+s]) for k in b] for s in ("","_lo95","_hi95")]
                    ax.plot(b,y,ls,label=c,color=col,lw=1.6,ms=3.5)
                    ax.fill_between(b,lo,hi,color=col,alpha=.08)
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
    data = [v for v in read("contrasts_mean") if v["architecture"]=="shared" and v["model"]=="boosting"
            and v["target"]=="gain" and v["config"]=="ABC" and v["experiment"] in POOLS]
    fig,axs = plt.subplots(1,2,figsize=(12,6),sharey=True)
    for ax,e in zip(axs,POOLS):
        ax.axvline(0,lw=1,color="#4d5457")
        for base,col,offset,marker in (("F0","#c16b27",-.13,"s"),("AB","#007b79",.13,"o")):
            rows = {v["condition"]:v for v in data if v["experiment"]==e and v["baseline"]==base}
            y = np.arange(len(NAMES))+offset
            x,lo,hi = [np.array([float(rows[k]["r1_pct"+suffix]) for k in NAMES]) for suffix in ("","_lo95","_hi95")]
            ax.hlines(y,lo,hi,color=col,lw=1.7)
            ax.scatter(x,y,marker=marker,color=col,s=34,label="ABC minus "+base,zorder=3)
        ax.set_yticks(np.arange(len(NAMES)),NAMES.values())
        ax.set_xlim(-2.3,4.2)
        ax.set_xlabel("Recall@1 change (percentage points)")
        ax.set_title(e,weight="bold")
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axs[0].invert_yaxis()
    fig.suptitle("Does temporal consistency help under disrupted query order?",weight="bold",size=16)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.92),ncol=2,frameon=False)
    fig.text(.5,.012,"Shared backbone, gain target, gradient boosting. Nine-budget mean with 95% paired spatial block intervals.",ha="center")
    fig.tight_layout(rect=(0,.05,1,.87))
    fig.savefig(OUT/"focus.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    focus()
    matrix()
    curves()
