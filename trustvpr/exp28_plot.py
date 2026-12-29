"""Figures for feature comparisons on a fixed candidate set."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/exp28")
TAGS = ["D","C","X","L","DCXL","tree_DCXL"]
NAMES = ["Descriptor","Candidate structure","Cross-layer","Local visual","All • linear","All • trees"]


def main():
    z = pd.read_csv(OUT/"ablation.csv")
    s = z[(z.scope=="all")&(z.window==0)]
    fig,axes = plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    for ax,key,label,scale in zip(axes,["auc","ap","r1"],["AUROC","Average precision","Recall@1"],[100,100,1]):
        for j,tag in enumerate(TAGS):
            ref = "F0" if j<5 else "tree_F0"
            r = s[(s.method==tag)&(s.reference==ref)].iloc[0]
            col = "#006e65" if r[key]>0 else "#af481b"
            ax.hlines(j,scale*r[key+"_lo"],scale*r[key+"_hi"],lw=2,color=col)
            ax.scatter(scale*r[key],j,s=35,c=col,zorder=3)
        ax.axvline(0,color="#4b5660",lw=.8,ls="--")
        ax.axhline(3.5,color="#bec3cc",lw=.8)
        ax.set_yticks(range(len(TAGS)),NAMES if key=="auc" else [])
        ax.set_ylim(5.6,-.6)
        ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(label,loc="left",weight="bold",fontsize=11)
        ax.set_xlabel("Change (percentage points)")
    fig.suptitle("EXP-28    /    Changes from the seven-feature baseline    •    Paired 95% intervals")
    fig.savefig(OUT/"ablation.png",dpi=175)
    plt.close(fig)
    scene = z[(z.window==0)&(z.method=="DCXL")&(z.reference=="F0")&~z.scope.isin(["all","independent","legacy"])].sort_values("auc")
    fig,axes = plt.subplots(1,3,figsize=(12,5.4),layout="constrained")
    for ax,key,label,scale in zip(axes,["auc","r1","risk"],["AUROC (pp)","Recall@1 (pp)","Mean risk"],[100,1,-1]):
        val = scale*scene[key]
        pos = np.arange(len(scene))
        ax.barh(pos,val,color=np.where(val>=0,"#007369","#b24b1e"),height=.62)
        ax.axvline(0,color="#222d3c",lw=.9)
        ax.set_yticks(pos,scene.scope if key=="auc" else [])
        ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(label if scale>0 else "Risk reduction",loc="left",weight="bold",fontsize=11)
    fig.suptitle("Full linear model vs. baseline    /    Positive values favor the added features")
    fig.savefig(OUT/"scenes.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
