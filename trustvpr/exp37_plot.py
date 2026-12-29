"""Plot paired changes and the observed cost of local reranking."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from .exp37_report import OUT, SCENES, SIZES, CAPS, PRIMARY, KEY


def plots():
    df = pd.read_csv(OUT/"summary.csv")
    runs = df[df.rule!="base"]
    settings = [(s,c) for s in SIZES for c in CAPS]
    cols = [(g,r) for g in ["matches","H","F"] for r in ["local","joint"]]
    fig,axes = plt.subplots(2,3,figsize=(14,10),layout="constrained")
    for i,k in enumerate([5,10]):
        for ax,scene in zip(axes[i],SCENES):
            t = runs[(runs.scope==scene)&(runs.k==k)].set_index(KEY[1:])
            a = np.array([[t.at[u+v,"gain_pp"] for v in cols] for u in settings])
            im = ax.imshow(a,vmin=-10,vmax=10,cmap="RdBu",aspect="auto")
            for (y,x),v in np.ndenumerate(a):
                ax.text(x,y,f"{v:+.1f}",ha="center",va="center",color="white" if abs(v)>=6 else "#182232")
            ax.set_xticks(range(6),["LG","LG+","H","H+","F","F+"])
            ax.set_yticks(range(9),[f"{s} / {c}" for s,c in settings])
            ax.set_title(f"{scene}    Top-{k}",loc="left",weight="bold")
            for pos in [2.5,5.5]:
                ax.axhline(pos,color="#64748b",lw=1)
            ax.add_patch(plt.Rectangle((2.5,3.5),1,1,fill=False,ec="#e7a722",lw=3))
    fig.colorbar(im,ax=axes,label="Recall@1 change (pp)",shrink=.75,extend="both")
    fig.suptitle("EXP-37    Recall@1 change vs SALAD (pp)\nLong edge / keypoint cap    •    LG = matches, H = homography, F = fundamental matrix    •    + includes global score",fontsize=14)
    fig.savefig(OUT/"ablation.png",dpi=165)
    plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(14,4.8),layout="constrained")
    for ax,scene in zip(axes,SCENES):
        t = runs[runs.scope==scene]
        ax.axhline(0,color="#455568",lw=.9)
        for k,color in [(5,"#167a80"),(10,"#c34d32")]:
            g = t[t.k==k].sort_values("local_ms")
            ax.scatter(g.local_ms,g.gain_pp,color=color,alpha=.45,s=24,label=f"Top-{k}")
            f = g[g.gain_pp>g.gain_pp.cummax().shift(fill_value=-np.inf)]
            ax.step(f.local_ms,f.gain_pp,where="post",color=color)
            m = g.set_index(KEY).loc[(k,*PRIMARY[1:])]
            ax.errorbar(m.local_ms,m.gain_pp,yerr=[[m.gain_pp-m.gain_pp_lo],[m.gain_pp_hi-m.gain_pp]],
                        color=color,fmt="D",mec="black",capsize=4)
        ax.set_title(scene,weight="bold")
        ax.set_xlabel("Mean local CPU time (ms)")
        ax.grid(alpha=.15)
        ax.legend()
    axes[0].set_ylabel("Recall@1 change vs SALAD (pp)")
    fig.suptitle("Observed reranking frontier    •    Diamonds show 640 / 512 H+ with paired 95% intervals")
    fig.savefig(OUT/"cost.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    plots()
