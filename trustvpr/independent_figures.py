"""EXP-16 frozen Oxford comparisons and deployment diagnostics."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from .independent_report import OUT,GATES,SCENES,POLICIES,B,write_table

LABELS = ("Correctness","Net gain","Multi-objective")
COLORS = ("#46557a","#c36528","#008475")


def main():
    with (OUT/"summary.csv").open() as f:
        data = {(r["scene"],r["gate"],r["policy"],r["budget"]):r for r in csv.DictReader(f)}
    with (OUT/"paired.csv").open() as f:
        diffs = {(r["scene"],r["gate"],r["policy"],r["budget"]):r for r in csv.DictReader(f)
                 if r["reference"]=="confidence"}
    compact = []
    for s in SCENES[1:]:
        for p in POLICIES:
            for g in GATES:
                a = data[s,g,p,"mean"].copy()
                for k in ("r1","risk","severe"):
                    for suffix in ("","_lo","_hi"):
                        a["delta_"+k+suffix] = diffs[s,g,p,"mean"][k+suffix] if g!=GATES[0] else 0
                compact.append(a)
    write_table(OUT/"overview.csv",compact)
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for panels,s in zip(axes,SCENES[1:]):
        for ax,k,label in zip(panels,("r1","risk","severe"),("Recall@1 (%)","Mean risk","Errors over 200 m (%)")):
            for g,title,col in zip(GATES,LABELS,COLORS):
                ax.plot(B,[float(data[s,g,"matched",str(b)][k]) for b in B],".-",color=col,label=title)
            ax.axhline(float(data[s,"salad","base","100"][k]),ls=":",color="black",label="Full SALAD")
            ax.set(title=s.replace("_"," ")+" / "+label,xlabel="Target full calls (%)",xticks=B)
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Oxford RobotCar subset  |  Equal full-call counts")
    fig.savefig(OUT/"matched.png",dpi=155)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for panels,s in zip(axes,SCENES[1:]):
        for g,title,col in zip(GATES,LABELS,COLORS):
            panels[0].plot(B,[float(data[s,g,"online",str(b)]["full_pct"]) for b in B],".-",color=col,label=title)
        panels[0].plot(B,B,"k:",label="Target")
        panels[0].set(title=s.replace("_"," ")+" / Online full calls (%)")
        for ax,g,title,col in zip(panels[1:],GATES[1:],LABELS[1:],COLORS[1:]):
            seq = [diffs[s,g,"matched",str(b)] for b in B]
            ax.axhline(0,ls=":",color="black")
            ax.plot(B,[float(r["r1"]) for r in seq],".-",color=col)
            ax.fill_between(B,*[[float(r["r1"+z]) for r in seq] for z in ("_lo","_hi")],color=col,alpha=.16)
            ax.set(title=s.replace("_"," ")+" / "+title+" (pp)")
        for ax in panels:
            ax.set(xticks=B,xlabel="Target full calls (%)")
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Online budget tracking and matched Recall@1 differences from correctness (95% intervals)")
    fig.savefig(OUT/"paired.png",dpi=155)


if __name__=="__main__":
    main()
